"""
train_solubility_real.py
========================
Retraining script for the Solubility Meta-Ensemble Stack using REAL PUBCHEM DATA.
"""

import os
import sys
import warnings
import logging
import joblib
import pickle
import numpy as np
import pandas as pd

warnings.filterwarnings('ignore')
logging.getLogger("mlflow").setLevel(logging.ERROR)

# Paths
base_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
data_dir  = os.path.join(base_dir, "data")
models_dir = os.path.join(base_dir, "models")

from rdkit import Chem, DataStructs, RDLogger
from rdkit.Chem import Descriptors, AllChem, Crippen, rdMolDescriptors
RDLogger.DisableLog('rdApp.*')

import optuna
optuna.logging.set_verbosity(optuna.logging.WARNING)

from lightgbm import LGBMRegressor
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error, r2_score, mean_absolute_error

def get_lgbm_features_with_real(smiles, real_dict):
    """
    Computes 2,227 features. For MW, LogP, TPSA, HBD, HBA, and RotatableBonds,
    it uses the REAL PubChem data if available in real_dict. Otherwise it falls back to RDKit.
    """
    if not isinstance(smiles, str) or smiles.strip() in ('', 'nan'):
        return np.zeros(2227)
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        return np.zeros(2227)
    
    real_vals = real_dict.get(smiles, {})
    
    try:
        desc = [
            real_vals.get('pubchem_mw', Descriptors.MolWt(mol)) if not pd.isna(real_vals.get('pubchem_mw', np.nan)) else Descriptors.MolWt(mol),
            real_vals.get('pubchem_xlogp', Crippen.MolLogP(mol)) if not pd.isna(real_vals.get('pubchem_xlogp', np.nan)) else Crippen.MolLogP(mol),
            real_vals.get('pubchem_tpsa', Descriptors.TPSA(mol)) if not pd.isna(real_vals.get('pubchem_tpsa', np.nan)) else Descriptors.TPSA(mol),
            real_vals.get('pubchem_hbd', Descriptors.NumHDonors(mol)) if not pd.isna(real_vals.get('pubchem_hbd', np.nan)) else Descriptors.NumHDonors(mol),
            real_vals.get('pubchem_hba', Descriptors.NumHAcceptors(mol)) if not pd.isna(real_vals.get('pubchem_hba', np.nan)) else Descriptors.NumHAcceptors(mol),
            Descriptors.FractionCSP3(mol),
            real_vals.get('pubchem_rotbonds', Descriptors.NumRotatableBonds(mol)) if not pd.isna(real_vals.get('pubchem_rotbonds', np.nan)) else Descriptors.NumRotatableBonds(mol),
            Descriptors.NumAromaticRings(mol),
            Crippen.MolMR(mol),
            Descriptors.LabuteASA(mol),
            Descriptors.RingCount(mol),
            Descriptors.HeavyAtomCount(mol)
        ]
        fp    = np.array(AllChem.GetMorganFingerprintAsBitVect(mol, radius=2, nBits=2048))
        maccs = np.array(rdMolDescriptors.GetMACCSKeysFingerprint(mol))
        return np.concatenate([desc, fp, maccs])
    except Exception:
        return np.zeros(2227)

def main():
    print("=" * 60)
    print("   SOLUBILITY RETRAINING ON REAL PUBCHEM DATA (SUBSET)")
    print("=" * 60)

    data_path = os.path.join(data_dir, "real_properties_dataset.csv")
    if not os.path.exists(data_path):
        print(f"Error: {data_path} not found.")
        sys.exit(1)

    print("\n[STEP 0] Loading Real Dataset Subset...")
    df = pd.read_csv(data_path)
    # Filter to only the ones we successfully fetched PubChem data for
    df = df.dropna(subset=['pubchem_mw'])
    df = df.rename(columns={'Solubility': 'logS'})
    print(f"         Total molecules with real data: {len(df)}")
    
    if len(df) < 50:
        print("Not enough data to split and train!")
        sys.exit(1)

    real_dict = {}
    for _, row in df.iterrows():
        smi = row['SMILES']
        real_dict[smi] = {
            'pubchem_mw': row.get('pubchem_mw'),
            'pubchem_xlogp': row.get('pubchem_xlogp'),
            'pubchem_tpsa': row.get('pubchem_tpsa'),
            'pubchem_hbd': row.get('pubchem_hbd'),
            'pubchem_hba': row.get('pubchem_hba'),
            'pubchem_rotbonds': row.get('pubchem_rotbonds'),
        }

    df['logS_decile'] = pd.qcut(df['logS'], q=5, labels=False, duplicates='drop') # 5 quantiles for small data
    X = df[['SMILES']]
    y = df['logS']
    strat = df['logS_decile']

    X_train, X_temp, y_train, y_temp, s_train, s_temp = train_test_split(
        X, y, strat, test_size=0.30, stratify=strat, random_state=42
    )
    X_val, X_test, y_val, y_test = train_test_split(
        X_temp, y_temp, test_size=0.50, stratify=s_temp, random_state=42
    )
    print(f"         Train: {len(X_train)} | Val: {len(X_val)} | Test: {len(X_test)}")

    print("\n[STEP 1] Computing Features using REAL properties...")
    train_smiles = X_train['SMILES'].tolist()
    val_smiles   = X_val['SMILES'].tolist()
    test_smiles  = X_test['SMILES'].tolist()

    X_tr = np.vstack([get_lgbm_features_with_real(s, real_dict) for s in train_smiles])
    X_vl = np.vstack([get_lgbm_features_with_real(s, real_dict) for s in val_smiles])
    X_te = np.vstack([get_lgbm_features_with_real(s, real_dict) for s in test_smiles])

    print("\n[STEP 2] Fast LightGBM Training (Subset Mode)...")
    # For a small subset, Optuna overfits easily, so we use default/simple params
    params = {
        'n_estimators': 100,
        'learning_rate': 0.05,
        'num_leaves': 15,
        'random_state': 42,
        'verbose': -1,
        'n_jobs': -1
    }
    final_lgbm = LGBMRegressor(**params)
    final_lgbm.fit(X_tr, y_train)

    preds_lgbm_val = final_lgbm.predict(X_vl)
    preds_lgbm_test = final_lgbm.predict(X_te)
    
    lgbm_test_rmse = np.sqrt(mean_squared_error(y_test, preds_lgbm_test))
    lgbm_test_r2 = r2_score(y_test, preds_lgbm_test)
    
    print(f"         [LightGBM on REAL Data] Test RMSE : {lgbm_test_rmse:.4f}")
    print(f"         [LightGBM on REAL Data] Test R2   : {lgbm_test_r2:.4f}")

    print("\n[STEP 3] Saving REAL data model...")
    os.makedirs(models_dir, exist_ok=True)
    model_path = os.path.join(models_dir, "lgbm_real.pkl")
    joblib.dump(final_lgbm, model_path)
    print(f"         Model saved successfully to: {model_path}")

if __name__ == '__main__':
    main()

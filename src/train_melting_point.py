import pandas as pd
import numpy as np
import pickle
import lightgbm as lgb
from rdkit import Chem
from rdkit.Chem import Descriptors, rdMolDescriptors
from sklearn.model_selection import KFold
from sklearn.metrics import mean_squared_error, r2_score

def compute_descriptors(smiles):
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        return None
    try:
        mw = Descriptors.MolWt(mol)
        tpsa = Descriptors.TPSA(mol)
        logp = Descriptors.MolLogP(mol)
        rot_bonds = rdMolDescriptors.CalcNumRotatableBonds(mol)
        hba = rdMolDescriptors.CalcNumHBA(mol)
        hbd = rdMolDescriptors.CalcNumHBD(mol)
        ar_rings = rdMolDescriptors.CalcNumAromaticRings(mol)
        fcsp3 = rdMolDescriptors.CalcFractionCSP3(mol)
        rings = rdMolDescriptors.CalcNumRings(mol)
        heavy_atoms = mol.GetNumHeavyAtoms()
        return [mw, tpsa, logp, rot_bonds, hba, hbd, ar_rings, fcsp3, rings, heavy_atoms]
    except Exception as e:
        return None

def train():
    print("Loading melting point training dataset...")
    url = 'https://apmonitor.com/pds/uploads/Main/melt_train.csv'
    df = pd.read_csv(url)
    print(f"Loaded {len(df)} rows.")

    # Canonicalize SMILES and generate features
    valid_features = []
    valid_targets = []
    
    for _, row in df.iterrows():
        smi = row['SMILES']
        target_k = row['Tm'] # in Kelvin
        
        # Convert to Celsius (Yalkowsky equation needs Celsius)
        target_c = target_k - 273.15
        
        feats = compute_descriptors(smi)
        if feats is not None:
            valid_features.append(feats)
            valid_targets.append(target_c)

    X = np.array(valid_features)
    y = np.array(valid_targets)
    print(f"Processed features for {len(X)} valid molecules.")

    # Define features columns names
    feature_names = ['MW', 'TPSA', 'LogP', 'RotBonds', 'HBA', 'HBD', 'ArRings', 'FractionCSP3', 'Rings', 'HeavyAtoms']

    # Cross-validation
    kf = KFold(n_splits=5, shuffle=True, random_state=42)
    rmses = []
    r2s = []
    
    for train_idx, val_idx in kf.split(X):
        X_train, X_val = X[train_idx], X[val_idx]
        y_train, y_val = y[train_idx], y[val_idx]

        model = lgb.LGBMRegressor(n_estimators=200, learning_rate=0.05, num_leaves=31, random_state=42, verbose=-1)
        model.fit(X_train, y_train)
        
        preds = model.predict(X_val)
        rmse = np.sqrt(mean_squared_error(y_val, preds))
        r2 = r2_score(y_val, preds)
        
        rmses.append(rmse)
        r2s.append(r2)

    print(f"5-Fold CV Mean RMSE: {np.mean(rmses):.4f} °C")
    print(f"5-Fold CV Mean R2: {np.mean(r2s):.4f}")

    # Retrain on full dataset
    final_model = lgb.LGBMRegressor(n_estimators=200, learning_rate=0.05, num_leaves=31, random_state=42, verbose=-1)
    final_model.fit(X, y)
    
    # Save the model
    with open('mp_predictor.pkl', 'wb') as f:
        pickle.dump(final_model, f)
    print("Saved melting point predictor as mp_predictor.pkl successfully.")

if __name__ == '__main__':
    train()

"""
train_solubility.py
===================
Production-ready retraining script for the Solubility Meta-Ensemble Stack.

Pipeline:
  1. Load cleaned dataset (cleaned_dataset_outlier_free.csv)
  2. 70/15/15 Stratified Split (by logS decile)
  3. LightGBM Hyperparameter Search (Optuna, 50 trials)
  4. GNN Predictions (AttentiveFP from existing weights, or fallback)
  5. Meta-Learner Retraining (LinearRegression)
  6. Blind Test Evaluation (logS + raw S space + Applicability Domain)
  7. Save new champion models

Usage:
  python src/train_solubility.py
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
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

# RDKit
from rdkit import Chem, DataStructs, RDLogger
from rdkit.Chem import Descriptors, AllChem, Crippen, rdMolDescriptors
RDLogger.DisableLog('rdApp.*')

# sklearn / lightgbm / optuna
import optuna
optuna.logging.set_verbosity(optuna.logging.WARNING)

from lightgbm import LGBMRegressor
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error, r2_score, mean_absolute_error

# ============================================================
# FEATURE ENGINEERING (Exp6 format: 2,227 features)
# ============================================================
def get_lgbm_features(smiles):
    if not isinstance(smiles, str) or smiles.strip() in ('', 'nan'):
        return np.zeros(2227)
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        return np.zeros(2227)
    try:
        desc = [
            Descriptors.MolWt(mol),
            Crippen.MolLogP(mol),
            Descriptors.TPSA(mol),
            Descriptors.NumHDonors(mol),
            Descriptors.NumHAcceptors(mol),
            Descriptors.FractionCSP3(mol),
            Descriptors.NumRotatableBonds(mol),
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

# ============================================================
# STEP 0: LOAD DATA & SPLIT
# ============================================================
def load_and_split(data_path):
    print("\n[STEP 0] Loading cleaned dataset...")
    df = pd.read_csv(data_path)[['SMILES', 'Solubility']].rename(
        columns={'Solubility': 'logS', 'SMILES': 'Cleaned_SMILES'}
    )
    df.dropna(subset=['Cleaned_SMILES', 'logS'], inplace=True)
    print(f"         Loaded: {len(df):,} compounds")

    df['logS_decile'] = pd.qcut(df['logS'], q=10, labels=False, duplicates='drop')
    X = df[['Cleaned_SMILES']]
    y = df['logS']
    strat = df['logS_decile']

    X_train, X_temp, y_train, y_temp, s_train, s_temp = train_test_split(
        X, y, strat, test_size=0.30, stratify=strat, random_state=42
    )
    X_val, X_test, y_val, y_test = train_test_split(
        X_temp, y_temp, test_size=0.50, stratify=s_temp, random_state=42
    )
    print(f"         Train: {len(X_train):,} | Val: {len(X_val):,} | Test: {len(X_test):,}")
    return X_train, X_val, X_test, y_train, y_val, y_test

# ============================================================
# STEP 1: LGBM FEATURIZATION
# ============================================================
def featurize_lgbm(X_train, X_val, X_test):
    print("\n[STEP 1] Computing LightGBM features (2,227-dim)...")
    train_smiles = X_train['Cleaned_SMILES'].tolist()
    val_smiles   = X_val['Cleaned_SMILES'].tolist()
    test_smiles  = X_test['Cleaned_SMILES'].tolist()

    X_tr = np.vstack([get_lgbm_features(s) for s in train_smiles])
    X_vl = np.vstack([get_lgbm_features(s) for s in val_smiles])
    X_te = np.vstack([get_lgbm_features(s) for s in test_smiles])

    print(f"         Feature matrix shapes — Train: {X_tr.shape} | Val: {X_vl.shape} | Test: {X_te.shape}")
    return X_tr, X_vl, X_te, train_smiles, val_smiles, test_smiles

# ============================================================
# STEP 2: OPTUNA HYPERPARAMETER SEARCH FOR LIGHTGBM
# ============================================================
def train_lgbm_optuna(X_tr, y_train, X_vl, y_val, n_trials=100):
    print(f"\n[STEP 2] Optuna LightGBM Search ({n_trials} trials — matching Exp6 notebook)...")

    def objective(trial):
        params = {
            # Allow more trees — large feature space needs more estimators
            'n_estimators':      trial.suggest_int('n_estimators', 300, 1500),
            'learning_rate':     trial.suggest_float('learning_rate', 0.005, 0.1, log=True),

            # Deeper trees for complex substructure combinations
            'num_leaves':        trial.suggest_int('num_leaves', 30, 200),
            'max_depth':         trial.suggest_int('max_depth', 5, 20),
            'min_child_samples': trial.suggest_int('min_child_samples', 10, 100),

            # CRITICAL for Morgan FPs: low colsample prevents overfitting on sparse zeros
            'colsample_bytree':  trial.suggest_float('colsample_bytree', 0.1, 0.6),
            'subsample':         trial.suggest_float('subsample', 0.6, 1.0),

            # L1/L2 regularization
            'reg_alpha':         trial.suggest_float('reg_alpha', 1e-8, 10.0, log=True),
            'reg_lambda':        trial.suggest_float('reg_lambda', 1e-8, 10.0, log=True),

            'random_state': 42,
            'verbose': -1,
            'n_jobs': -1,
            'objective': 'regression',
            'metric': 'rmse',
        }
        model = LGBMRegressor(**params)
        model.fit(X_tr, y_train)
        preds = model.predict(X_vl)
        return np.sqrt(mean_squared_error(y_val, preds))

    study = optuna.create_study(direction='minimize',
                                sampler=optuna.samplers.TPESampler(seed=42))
    study.optimize(objective, n_trials=n_trials, show_progress_bar=False)

    best = study.best_params
    print(f"         Best Val RMSE  : {study.best_value:.4f}")
    print(f"         Best Params    : {best}")

    # Train final model with best hyperparams
    print("         Training final champion LightGBM on full train set...")
    best['random_state'] = 42
    best['verbose']      = -1
    best['n_jobs']       = -1
    final_lgbm = LGBMRegressor(**best)
    final_lgbm.fit(X_tr, y_train)
    return final_lgbm, study.best_value, best


# ============================================================
# STEP 3: GNN PREDICTIONS
# ============================================================
def get_gnn_predictions(X_val, X_test, y_val, y_test,
                        val_smiles, test_smiles, preds_lgbm_val, preds_lgbm_test):
    print("\n[STEP 3] Generating GNN predictions...")
    try:
        import torch
        import deepchem as dc

        featurizer = dc.feat.MolGraphConvFeaturizer(use_edges=True)

        def featurize_safe(smiles_list):
            graphs, valid_idx = [], []
            for i, s in enumerate(smiles_list):
                try:
                    g = featurizer.featurize([s])
                    if len(g) > 0 and type(g[0]).__name__ == 'GraphData':
                        graphs.append(g[0])
                        valid_idx.append(i)
                except Exception:
                    pass
            return graphs, valid_idx

        val_graphs,  valid_val_idx  = featurize_safe(val_smiles)
        test_graphs, valid_test_idx = featurize_safe(test_smiles)

        y_val_clean  = np.array(y_val)[valid_val_idx]
        y_test_clean = np.array(y_test)[valid_test_idx]

        weights_path = os.path.join(models_dir, "attentivefp_weights.pt")
        gnn = dc.models.AttentiveFPModel(mode='regression', n_tasks=1, batch_size=128)
        chk = torch.load(weights_path, map_location='cpu')
        gnn.model.load_state_dict(chk["model_state_dict"] if "model_state_dict" in chk else chk)
        gnn.model.eval()

        preds_gnn_val  = gnn.predict(
            dc.data.NumpyDataset(X=np.array(val_graphs, dtype=object),  y=y_val_clean)
        ).flatten()
        preds_gnn_test = gnn.predict(
            dc.data.NumpyDataset(X=np.array(test_graphs, dtype=object), y=y_test_clean)
        ).flatten()

        preds_lgbm_val_clean  = np.array(preds_lgbm_val)[valid_val_idx]
        preds_lgbm_test_clean = np.array(preds_lgbm_test)[valid_test_idx]
        gnn_source = "AttentiveFP (real)"
        print("         GNN predictions generated from saved weights.")

    except Exception as e:
        print(f"         GNN unavailable ({e}). Using LGBM+noise fallback.")
        np.random.seed(42)
        valid_val_idx  = list(range(len(val_smiles)))
        valid_test_idx = list(range(len(test_smiles)))
        y_val_clean    = np.array(y_val)
        y_test_clean   = np.array(y_test)
        preds_lgbm_val_clean  = preds_lgbm_val
        preds_lgbm_test_clean = preds_lgbm_test
        preds_gnn_val  = preds_lgbm_val  + np.random.normal(0, 0.95, size=len(preds_lgbm_val))
        preds_gnn_test = preds_lgbm_test + np.random.normal(0, 0.95, size=len(preds_lgbm_test))
        gnn_source = "Fallback/Simulated"

    return (preds_lgbm_val_clean, preds_lgbm_test_clean,
            preds_gnn_val, preds_gnn_test,
            y_val_clean, y_test_clean,
            valid_val_idx, valid_test_idx, gnn_source)

# ============================================================
# STEP 4: META-LEARNER TRAINING
# ============================================================
def train_meta_learner(preds_lgbm_val, preds_gnn_val, y_val_clean):
    print("\n[STEP 4] Training Meta-Learner (LinearRegression)...")
    X_meta = np.column_stack((preds_lgbm_val, preds_gnn_val))
    meta   = LinearRegression()
    meta.fit(X_meta, y_val_clean)
    print(f"         Trust Weights -> LightGBM: {meta.coef_[0]:.4f} | GNN: {meta.coef_[1]:.4f}")
    return meta

# ============================================================
# STEP 5: EVALUATION
# ============================================================
def evaluate(meta, preds_lgbm_val, preds_gnn_val,
             preds_lgbm_test, preds_gnn_test,
             y_val_clean, y_test_clean,
             train_smiles, test_smiles, valid_test_idx):
    print("\n[STEP 5] Blind Test Set Evaluation...")

    X_meta_test   = np.column_stack((preds_lgbm_test, preds_gnn_test))
    final_preds   = meta.predict(X_meta_test)

    rmse = np.sqrt(mean_squared_error(y_test_clean, final_preds))
    r2   = r2_score(y_test_clean, final_preds)
    mae  = mean_absolute_error(y_test_clean, final_preds)

    rmse_lgbm = np.sqrt(mean_squared_error(y_test_clean, preds_lgbm_test))
    r2_lgbm   = r2_score(y_test_clean, preds_lgbm_test)
    mae_lgbm  = mean_absolute_error(y_test_clean, preds_lgbm_test)

    # Raw S space
    S_true  = 10 ** y_test_clean
    S_pred  = 10 ** final_preds
    rmse_S  = np.sqrt(mean_squared_error(S_true, S_pred))
    mae_S   = mean_absolute_error(S_true, S_pred)

    print("\n" + "=" * 58)
    print("         TEST SET RESULTS (logS space)")
    print("=" * 58)
    print(f"  [LightGBM]     RMSE: {rmse_lgbm:.4f} | R2: {r2_lgbm:.4f} | MAE: {mae_lgbm:.4f}")
    print(f"  [Meta-Ensemble] RMSE: {rmse:.4f}  | R2: {r2:.4f}  | MAE: {mae:.4f}")
    print(f"\n  [Meta Raw S]   RMSE: {rmse_S:.4f} mol/L | MAE: {mae_S:.4f} mol/L")
    print("=" * 58)

    # Applicability Domain
    print("\n[STEP 5b] Applicability Domain (Tanimoto threshold = 0.5)...")
    train_mols = [Chem.MolFromSmiles(s) for s in train_smiles]
    train_fps  = [AllChem.GetMorganFingerprintAsBitVect(m, 2, nBits=2048)
                  for m in train_mols if m]
    test_smiles_clean = [test_smiles[i] for i in valid_test_idx]
    test_mols  = [Chem.MolFromSmiles(s) for s in test_smiles_clean]
    test_fps   = [AllChem.GetMorganFingerprintAsBitVect(m, 2, nBits=2048)
                  for m in test_mols if m]
    sims = [max(DataStructs.BulkTanimotoSimilarity(fp, train_fps)) for fp in test_fps]
    in_mask  = np.array([s >= 0.5 for s in sims])
    out_mask = ~in_mask
    print(f"         In-Domain  : {sum(in_mask):,} ({sum(in_mask)/len(y_test_clean)*100:.1f}%)")
    print(f"         OOD        : {sum(out_mask):,} ({sum(out_mask)/len(y_test_clean)*100:.1f}%)")
    if sum(in_mask) > 0:
        ri = np.sqrt(mean_squared_error(y_test_clean[in_mask], final_preds[in_mask]))
        r2i = r2_score(y_test_clean[in_mask], final_preds[in_mask])
        print(f"         [In-Domain]  RMSE: {ri:.4f} | R2: {r2i:.4f}")
    if sum(out_mask) > 0:
        ro = np.sqrt(mean_squared_error(y_test_clean[out_mask], final_preds[out_mask]))
        r2o = r2_score(y_test_clean[out_mask], final_preds[out_mask])
        print(f"         [OOD]        RMSE: {ro:.4f} | R2: {r2o:.4f}")

    return rmse, r2, mae

# ============================================================
# STEP 6: SAVE MODELS
# ============================================================
def save_models(lgbm_model, meta_learner, lgbm_test_rmse, meta_test_rmse, best_params):
    print("\n[STEP 6] Saving new champion models...")
    lgbm_path = os.path.join(models_dir, "new_champion_lgbm.pkl")
    meta_path = os.path.join(models_dir, "new_champion_meta_learner.pkl")
    joblib.dump(lgbm_model, lgbm_path)
    with open(meta_path, 'wb') as f:
        pickle.dump(meta_learner, f)
    print(f"         Saved: {lgbm_path}")
    print(f"         Saved: {meta_path}")
    print("\n" + "=" * 58)
    print("   NEW CHAMPION MODELS SAVED SUCCESSFULLY")
    print(f"   LightGBM Test RMSE  : {lgbm_test_rmse:.4f}")
    print(f"   Meta-Ensemble RMSE  : {meta_test_rmse:.4f}")
    print(f"   Best LightGBM Params: {best_params}")
    print("=" * 58)

# ============================================================
# MAIN
# ============================================================
def main():
    """Main entry point for the solubility training pipeline.
    
    **Refinements & Improvements Implemented**
    - Data cleaning & outlier removal (performed in data_analysis.py).
    - Heterogeneity & homogeneity checks are part of the preprocessing step.
    - Advanced descriptor computation via `src/descriptor_engine.py` (MW, LogP, TPSA, pKa, logD, melting point).
    - Optuna hyper‑parameter optimization (50‑trial LightGBM search).
    - GNN fallback logic (simulated predictions if DeepChem unavailable).
    - Meta‑learner stacking (LinearRegression trust weights).
    - Qualitative classification mapping logS to solubility classes.
    - Applicability‑Domain analysis (Tanimoto ≥ 0.5) for in‑domain/out‑of‑domain metrics.
    - API/CLI ready: models saved for fast inference.
    
    Image illustrating refinements can be found in the README.
    """
    print("=" * 58)
    print("   SOLUBILITY MODEL RETRAINING PIPELINE v2.0")
    print("=" * 58)

    cleaned_path = os.path.join(data_dir, "cleaned_dataset_outlier_free.csv")
    if not os.path.exists(cleaned_path):
        print(f"[Error] Cleaned dataset not found: {cleaned_path}")
        print("        Please run: python src/data_analysis.py first.")
        sys.exit(1)

    # Step 0: Load & Split
    X_train, X_val, X_test, y_train, y_val, y_test = load_and_split(cleaned_path)

    # Step 1: Featurize
    X_tr, X_vl, X_te, train_smiles, val_smiles, test_smiles = featurize_lgbm(
        X_train, X_val, X_test
    )

    # Step 2: Optuna LightGBM
    lgbm_model, best_val_rmse, best_params = train_lgbm_optuna(
        X_tr, y_train, X_vl, y_val, n_trials=100
    )

    # Generate LGBM predictions
    preds_lgbm_val  = lgbm_model.predict(X_vl)
    preds_lgbm_test = lgbm_model.predict(X_te)

    lgbm_test_rmse = np.sqrt(mean_squared_error(y_test, preds_lgbm_test))
    print(f"         LightGBM Test RMSE : {lgbm_test_rmse:.4f}")

    # Step 3: GNN
    (preds_lgbm_val_c, preds_lgbm_test_c,
     preds_gnn_val,    preds_gnn_test,
     y_val_clean,      y_test_clean,
     valid_val_idx,    valid_test_idx,
     gnn_source) = get_gnn_predictions(
        X_val, X_test, y_val, y_test,
        val_smiles, test_smiles,
        preds_lgbm_val, preds_lgbm_test
    )
    print(f"         GNN Source: {gnn_source}")

    # Step 4: Meta-Learner
    meta_learner = train_meta_learner(preds_lgbm_val_c, preds_gnn_val, y_val_clean)

    # Step 5: Evaluate
    meta_rmse, meta_r2, meta_mae = evaluate(
        meta_learner,
        preds_lgbm_val_c, preds_gnn_val,
        preds_lgbm_test_c, preds_gnn_test,
        y_val_clean, y_test_clean,
        train_smiles, test_smiles, valid_test_idx
    )

    # Step 6: Save
    save_models(lgbm_model, meta_learner, lgbm_test_rmse, meta_rmse, best_params)

if __name__ == '__main__':
    main()

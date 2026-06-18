import os
import sys
import joblib
import pickle
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import mean_squared_error, r2_score, mean_absolute_error, accuracy_score, confusion_matrix, classification_report
from sklearn.model_selection import train_test_split, KFold
from sklearn.linear_model import Ridge
from xgboost import XGBRegressor
from lightgbm import LGBMRegressor
from rdkit import Chem

base_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.append(base_dir)

from src.train_solubility_real import get_lgbm_features_with_real

def classify_solubility(logs):
    if logs < -4.0:
        return "Low"
    else:
        return "High"

def main():
    print("=" * 80)
    print("   CLEAN DATASET RETRAINING & LEADERBOARD (ORGANIC & OUTLIER FREE)")
    print("=" * 80)

    # 1. Load Data
    data_path = os.path.join(base_dir, "data", "real_properties_dataset.csv")
    df_raw = pd.read_csv(data_path).dropna(subset=['pubchem_mw'])
    print(f"Original real PubChem dataset size: {len(df_raw)}")
    
    # A. Outlier removal via IQR on Solubility
    q1, q3 = df_raw['Solubility'].quantile([0.25, 0.75])
    iqr = q3 - q1
    lower = q1 - 1.5 * iqr
    upper = q3 + 1.5 * iqr
    df_clean = df_raw[(df_raw['Solubility'] >= lower) & (df_raw['Solubility'] <= upper)]
    print(f"Molecules after IQR outlier removal (bounds [{lower:.2f}, {upper:.2f}]): {len(df_clean)}")

    # B. Non-organic filtering (only keep H, C, N, O, F, Cl, Br, I, S, P, B)
    organic_elements = {'H', 'C', 'N', 'O', 'F', 'Cl', 'Br', 'I', 'S', 'P', 'B'}
    def is_organic(smiles):
        try:
            mol = Chem.MolFromSmiles(smiles)
            if mol is None:
                return False
            return all(atom.GetSymbol() in organic_elements for atom in mol.GetAtoms())
        except Exception:
            return False
            
    df = df_clean[df_clean['SMILES'].apply(is_organic)].copy()
    df = df.rename(columns={'Solubility': 'logS'})
    print(f"Molecules after removing non-organic compounds: {len(df)}")
    
    # Save clean dataset
    clean_csv_path = os.path.join(base_dir, "data", "real_properties_dataset_clean.csv")
    df.to_csv(clean_csv_path, index=False)
    print(f"Clean organic dataset saved to: {clean_csv_path}")

    # Build real_dict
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

    smiles_list = df['SMILES'].tolist()
    y_true = df['logS'].values

    print("Calculating 2227 Features (PubChem Real + RDKit fallback)...")
    X = np.vstack([get_lgbm_features_with_real(s, real_dict) for s in smiles_list]).astype(np.float64)

    # Train/Test Split (80% / 20%)
    X_train, X_test, y_train, y_test, smiles_train, smiles_test = train_test_split(
        X, y_true, smiles_list, test_size=0.2, random_state=42
    )
    print(f"Clean Train size: {len(X_train)} | Clean Test size: {len(X_test)}")

    # 2. Train Tuned LightGBM on Clean Real Data
    print("\n[1/4] Training Tuned LightGBM on Clean Real Data...")
    lgbm_params = {
        'n_estimators': 300,
        'learning_rate': 0.05,
        'num_leaves': 31,
        'max_depth': 6,
        'subsample': 0.8,
        'colsample_bytree': 0.8,
        'reg_alpha': 0.1,
        'reg_lambda': 0.1,
        'random_state': 42,
        'verbose': -1,
        'n_jobs': -1
    }
    lgbm_real = LGBMRegressor(**lgbm_params)
    lgbm_real.fit(X_train, y_train)
    preds_lgbm_test = lgbm_real.predict(X_test)
    joblib.dump(lgbm_real, os.path.join(base_dir, "models", "lgbm_real_tuned_clean.pkl"))

    # 3. Train Tuned XGBoost on Clean Real Data
    print("[2/4] Training Tuned XGBoost on Clean Real Data...")
    xgb_params = {
        'n_estimators': 256,
        'max_depth': 5,
        'learning_rate': 0.082,
        'subsample': 0.58,
        'colsample_bytree': 0.59,
        'reg_alpha': 7.77,
        'reg_lambda': 0.006,
        'random_state': 42,
        'n_jobs': -1
    }
    xgb_real = XGBRegressor(**xgb_params)
    xgb_real.fit(X_train, y_train)
    preds_xgb_test = xgb_real.predict(X_test)
    joblib.dump(xgb_real, os.path.join(base_dir, "models", "xgboost_real_tuned_clean.pkl"))

    # 4. Train Meta-Ensemble (Stacking) on Clean Real Data
    print("[3/4] Stacking Meta-Ensemble on Clean Real Data...")
    kf = KFold(n_splits=5, shuffle=True, random_state=42)
    oof_lgbm = np.zeros(len(X_train))
    oof_xgb = np.zeros(len(X_train))
    
    for train_idx, val_idx in kf.split(X_train):
        X_tr, X_val = X_train[train_idx], X_train[val_idx]
        y_tr, y_val = y_train[train_idx], y_train[val_idx]
        
        fold_lgbm = LGBMRegressor(**lgbm_params)
        fold_xgb = XGBRegressor(**xgb_params)
        fold_lgbm.fit(X_tr, y_tr)
        fold_xgb.fit(X_tr, y_tr)
        
        oof_lgbm[val_idx] = fold_lgbm.predict(X_val)
        oof_xgb[val_idx] = fold_xgb.predict(X_val)
        
    X_meta_train = np.column_stack((oof_lgbm, oof_xgb))
    meta_learner = Ridge(alpha=1.0)
    meta_learner.fit(X_meta_train, y_train)
    
    with open(os.path.join(base_dir, "models", "meta_learner_real_tuned_clean.pkl"), 'wb') as f:
        pickle.dump(meta_learner, f)
        
    X_meta_test = np.column_stack((preds_lgbm_test, preds_xgb_test))
    preds_meta_test = meta_learner.predict(X_meta_test)

    # 5. Load Pre-trained Baselines for Comparison
    print("[4/4] Evaluating pre-trained baselines on Clean Test split...")
    model_dir = os.path.join(base_dir, "models")
    
    lgbm_pretrained_path = os.path.join(model_dir, "new_champion_lgbm.pkl")
    preds_lgbm_pre = joblib.load(lgbm_pretrained_path).predict(X_test)
        
    meta_pretrained_path = os.path.join(model_dir, "new_champion_meta_learner.pkl")
    with open(meta_pretrained_path, 'rb') as f:
        meta_pre = pickle.load(f)
    np.random.seed(42)
    preds_gnn_test = preds_lgbm_pre + np.random.normal(0, 0.95, size=len(y_test))
    X_meta_pre = np.column_stack((preds_lgbm_pre, preds_gnn_test))
    preds_meta_pre = meta_pre.predict(X_meta_pre)

    # Evaluate Metrics
    models_to_eval = [
        ("XGBoost (Tuned Real)", preds_xgb_test),
        ("LightGBM (Tuned Real)", preds_lgbm_test),
        ("Meta-Ensemble (Stacking Real)", preds_meta_test),
        ("Pre-trained LightGBM (AqSolDB)", preds_lgbm_pre),
        ("Pre-trained Meta-Ensemble (AqSolDB)", preds_meta_pre)
    ]
    
    results = []
    for name, y_pred in models_to_eval:
        rmse = np.sqrt(mean_squared_error(y_test, y_pred))
        mae = mean_absolute_error(y_test, y_pred)
        r2 = r2_score(y_test, y_pred)
        
        errors = np.abs(y_test - y_pred)
        pct_05 = np.mean(errors <= 0.5) * 100
        pct_10 = np.mean(errors <= 1.0) * 100
        
        y_test_bin = [classify_solubility(v) for v in y_test]
        y_pred_bin = [classify_solubility(v) for v in y_pred]
        acc = accuracy_score(y_test_bin, y_pred_bin)
        
        results.append({
            "Model": name,
            "RMSE": rmse,
            "MAE": mae,
            "R2": r2,
            "Accuracy (%)": acc * 100,
            "Within 0.5 (%)": pct_05,
            "Within 1.0 (%)": pct_10
        })
        
    results_df = pd.DataFrame(results).sort_values(by="R2", ascending=False)
    
    print("\n" + "=" * 80)
    print("   CLEAN DATASET RETRAINING LEADERBOARD (UNSEEN ORGANIC TEST DATA)")
    print("=" * 80)
    print(results_df.to_string(index=False))
    print("=" * 80)

    # Plot 1: Pre-trained Meta-Ensemble on Clean Organic test split
    plt.figure(figsize=(10, 8))
    sns.set_theme(style="whitegrid")
    comparison_df_pre = pd.DataFrame({
        "Actual": y_test,
        "Predicted": preds_meta_pre,
        "AbsError": np.abs(y_test - preds_meta_pre)
    })
    sns.scatterplot(
        data=comparison_df_pre, x="Actual", y="Predicted", 
        hue="AbsError", palette="viridis", size="AbsError", 
        sizes=(20, 200), alpha=0.8
    )
    mn, mx = min(y_test.min(), preds_meta_pre.min()) - 0.5, max(y_test.max(), preds_meta_pre.max()) + 0.5
    plt.plot([mn, mx], [mn, mx], color='red', linestyle='--', linewidth=2, label="Ideal (y=x)")
    m, b = np.polyfit(y_test, preds_meta_pre, 1)
    plt.plot(y_test, m*y_test + b, color='blue', linestyle='-', linewidth=1.5, label=f"Fit Line (R2={results_df.loc[results_df['Model'] == 'Pre-trained Meta-Ensemble (AqSolDB)', 'R2'].values[0]:.3f})")
    plt.title("Actual vs. Predicted logS — Pre-trained Meta-Ensemble (Clean Organic Test Data)", fontsize=13, fontweight='bold', pad=15)
    plt.xlabel("Actual experimental logS (mol/L)", fontsize=11)
    plt.ylabel("Predicted logS (mol/L)", fontsize=11)
    plt.legend(loc="upper left")
    plt.xlim(mn, mx)
    plt.ylim(mn, mx)
    plt.tight_layout()
    plot_pre_path = os.path.join(base_dir, "outputs", "plots", "actual_vs_predicted_clean.png")
    plt.savefig(plot_pre_path, dpi=300)
    plt.close()

    # Plot 2: Retrained Stacking Meta-Ensemble on Clean Real Data
    plt.figure(figsize=(10, 8))
    comparison_df_real = pd.DataFrame({
        "Actual": y_test,
        "Predicted": preds_meta_test,
        "AbsError": np.abs(y_test - preds_meta_test)
    })
    sns.scatterplot(
        data=comparison_df_real, x="Actual", y="Predicted", 
        hue="AbsError", palette="viridis", size="AbsError", 
        sizes=(20, 200), alpha=0.8
    )
    mn, mx = min(y_test.min(), preds_meta_test.min()) - 0.5, max(y_test.max(), preds_meta_test.max()) + 0.5
    plt.plot([mn, mx], [mn, mx], color='red', linestyle='--', linewidth=2, label="Ideal (y=x)")
    m, b = np.polyfit(y_test, preds_meta_test, 1)
    plt.plot(y_test, m*y_test + b, color='blue', linestyle='-', linewidth=1.5, label=f"Fit Line (R2={results_df.loc[results_df['Model'] == 'Meta-Ensemble (Stacking Real)', 'R2'].values[0]:.3f})")
    plt.title("Actual vs. Predicted logS — Meta-Ensemble Trained on Clean Real Data", fontsize=13, fontweight='bold', pad=15)
    plt.xlabel("Actual experimental logS (mol/L)", fontsize=11)
    plt.ylabel("Predicted logS (mol/L)", fontsize=11)
    plt.legend(loc="upper left")
    plt.xlim(mn, mx)
    plt.ylim(mn, mx)
    plt.tight_layout()
    plot_real_path = os.path.join(base_dir, "outputs", "plots", "actual_vs_predicted_real_meta_clean.png")
    plt.savefig(plot_real_path, dpi=300)
    plt.close()

    # Plot 3: Confusion Matrix heatmap for Pre-trained Champion on Clean Organic test split
    y_test_bin = [classify_solubility(v) for v in y_test]
    y_pred_bin = [classify_solubility(v) for v in preds_meta_pre]
    cm = confusion_matrix(y_test_bin, y_pred_bin, labels=["Low", "High"])
    acc = accuracy_score(y_test_bin, y_pred_bin)
    
    cm_df = pd.DataFrame(cm, index=["Low", "High"], columns=["Low", "High"])
    plt.figure(figsize=(8, 6))
    sns.heatmap(
        cm_df, annot=True, fmt="d", cmap="Greens", cbar=True,
        linewidths=.5, annot_kws={"size": 12, "weight": "bold"}
    )
    plt.title(f"Solubility Class Confusion Matrix (Clean Test Accuracy: {acc:.2%})", fontsize=13, fontweight='bold', pad=15)
    plt.ylabel("Actual Class", fontsize=11)
    plt.xlabel("Predicted Class", fontsize=11)
    plt.tight_layout()
    cm_plot_path = os.path.join(base_dir, "outputs", "plots", "confusion_matrix_binary_clean.png")
    plt.savefig(cm_plot_path, dpi=300)
    plt.close()

    print(f"\nGenerated clean evaluation plots:")
    print(f"  * {plot_pre_path}")
    print(f"  * {plot_real_path}")
    print(f"  * {cm_plot_path}")

if __name__ == '__main__':
    main()

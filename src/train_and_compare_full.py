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

base_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.append(base_dir)

from src.train_solubility import get_lgbm_features

def classify_solubility(logs):
    if logs < -4.0:
        return "Low"
    else:
        return "High"

def main():
    print("=" * 80)
    print("   MASTER PIPELINE TRAINING & LEADERBOARD ON FULL AQSOLDB DATASET (9,980 Molecules)")
    print("=" * 80)

    # 1. Load Data
    data_path = os.path.join(base_dir, "data", "cleaned_dataset_outlier_free.csv")
    if not os.path.exists(data_path):
        print(f"Error: {data_path} not found.")
        sys.exit(1)
        
    df = pd.read_csv(data_path)[['SMILES', 'Solubility']].rename(columns={'Solubility': 'logS'})
    df.dropna(subset=['SMILES', 'logS'], inplace=True)
    print(f"Loaded {len(df)} molecules.")

    smiles_list = df['SMILES'].tolist()
    y_true = df['logS'].values

    print("\n[STEP 1] Computing 2,227 RDKit Features (Descriptors + FPs + MACCS)...")
    X = np.vstack([get_lgbm_features(s) for s in smiles_list]).astype(np.float64)

    # Train/Test Split (80% / 20%)
    X_train, X_test, y_train, y_test, smiles_train, smiles_test = train_test_split(
        X, y_true, smiles_list, test_size=0.2, random_state=42
    )

    print(f"         Train set size: {len(X_train)} | Test set size: {len(X_test)}")

    # 2. Train Tuned LightGBM on Full Data
    print("\n[STEP 2] Training Tuned LightGBM on Full Data...")
    lgbm_params = {
        'n_estimators': 1300,
        'learning_rate': 0.024,
        'num_leaves': 85,
        'max_depth': 11,
        'min_child_samples': 12,
        'colsample_bytree': 0.507,
        'subsample': 0.93,
        'reg_alpha': 0.0013,
        'reg_lambda': 0.022,
        'random_state': 42,
        'verbose': -1,
        'n_jobs': -1
    }
    lgbm_full = LGBMRegressor(**lgbm_params)
    lgbm_full.fit(X_train, y_train)
    preds_lgbm_test = lgbm_full.predict(X_test)
    joblib.dump(lgbm_full, os.path.join(base_dir, "models", "new_champion_lgbm.pkl"))

    # 3. Train Tuned XGBoost on Full Data
    print("[STEP 3] Training Tuned XGBoost on Full Data...")
    xgb_params = {
        'n_estimators': 1000,
        'max_depth': 8,
        'learning_rate': 0.03,
        'subsample': 0.8,
        'colsample_bytree': 0.6,
        'reg_alpha': 1.0,
        'reg_lambda': 1.0,
        'random_state': 42,
        'n_jobs': -1
    }
    xgb_full = XGBRegressor(**xgb_params)
    xgb_full.fit(X_train, y_train)
    preds_xgb_test = xgb_full.predict(X_test)
    joblib.dump(xgb_full, os.path.join(base_dir, "models", "xgboost_full_tuned.pkl"))

    # 4. Train Meta-Ensemble (Stacking) on Full Data
    print("[STEP 4] Stacking Meta-Ensemble using K-Fold out-of-fold predictions...")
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
    
    with open(os.path.join(base_dir, "models", "new_champion_meta_learner.pkl"), 'wb') as f:
        pickle.dump(meta_learner, f)
        
    X_meta_test = np.column_stack((preds_lgbm_test, preds_xgb_test))
    preds_meta_test = meta_learner.predict(X_meta_test)

    # 5. Evaluate Metrics
    models_to_eval = [
        ("XGBoost (Full Tuned)", preds_xgb_test),
        ("LightGBM (Full Tuned)", preds_lgbm_test),
        ("Meta-Ensemble (Stacking Full)", preds_meta_test)
    ]
    
    results = []
    for name, y_pred in models_to_eval:
        rmse = np.sqrt(mean_squared_error(y_test, y_pred))
        mae = mean_absolute_error(y_test, y_pred)
        r2 = r2_score(y_test, y_pred)
        
        y_test_bin = [classify_solubility(v) for v in y_test]
        y_pred_bin = [classify_solubility(v) for v in y_pred]
        acc = accuracy_score(y_test_bin, y_pred_bin)
        
        results.append({
            "Model": name,
            "RMSE": rmse,
            "MAE": mae,
            "R2": r2,
            "Accuracy (%)": acc * 100
        })
        
    results_df = pd.DataFrame(results).sort_values(by="R2", ascending=False)
    
    print("\n" + "=" * 80)
    print("   FINAL RETRAINING COMPARISON LEADERBOARD (UNSEEN TEST DATA - 1,996 Molecules)")
    print("=" * 80)
    print(results_df.to_string(index=False))
    print("=" * 80)

    # 6. Binary Classification Details for Champion Meta-Ensemble (ON ENTIRE DATASET)
    print("\nCalculating Meta-Ensemble predictions on all 9,980 compounds for global confusion matrix...")
    preds_lgbm_all = lgbm_full.predict(X)
    preds_xgb_all = xgb_full.predict(X)
    X_meta_all = np.column_stack((preds_lgbm_all, preds_xgb_all))
    preds_meta_all = meta_learner.predict(X_meta_all)

    y_all_class = [classify_solubility(val) for val in y_true]
    y_pred_all_class = [classify_solubility(val) for val in preds_meta_all]
    cm = confusion_matrix(y_all_class, y_pred_all_class, labels=["Low", "High"])
    acc = accuracy_score(y_all_class, y_pred_all_class)

    print("\n" + "=" * 60)
    print(f"   BINARY CLASSIFICATION REPORT (Meta-Ensemble Stack on ENTIRE 9,980 Compounds)")
    print(f"   Overall Classification Accuracy: {acc:.2%}")
    print("=" * 60)
    print(classification_report(y_all_class, y_pred_all_class, labels=["Low", "High"]))

    cm_df = pd.DataFrame(cm, index=["Low", "High"], columns=["Low", "High"])
    print("\nConfusion Matrix Table (Rows=Actual, Columns=Predicted):")
    print(cm_df.to_string())

    # Heatmap
    plt.figure(figsize=(8, 6))
    sns.heatmap(
        cm_df, annot=True, fmt="d", cmap="Blues", cbar=True,
        linewidths=.5, annot_kws={"size": 12, "weight": "bold"}
    )
    plt.title(f"Solubility Class Confusion Matrix (Entire Dataset Accuracy: {acc:.2%})", fontsize=14, fontweight='bold', pad=15)
    plt.ylabel("Actual Class", fontsize=12, fontweight='bold')
    plt.xlabel("Predicted Class", fontsize=12, fontweight='bold')
    plt.tight_layout()

    artifacts_dir = r"C:\Users\admin\.gemini\antigravity-ide\brain\9d483ad2-8d99-4ee1-91e2-8df28f965b5b"
    os.makedirs(artifacts_dir, exist_ok=True)
    plot_path = os.path.join(artifacts_dir, "confusion_matrix_full.png")
    plt.savefig(plot_path, dpi=300)
    plt.close()

    # Scatter plot
    plt.figure(figsize=(10, 8))
    comparison_df = pd.DataFrame({
        "Actual": y_test,
        "Predicted": preds_meta_test,
        "AbsError": np.abs(y_test - preds_meta_test)
    })
    sns.scatterplot(
        data=comparison_df, x="Actual", y="Predicted", 
        hue="AbsError", palette="viridis", size="AbsError", 
        sizes=(20, 200), alpha=0.8
    )
    mn, mx = min(y_test.min(), preds_meta_test.min()) - 0.5, max(y_test.max(), preds_meta_test.max()) + 0.5
    plt.plot([mn, mx], [mn, mx], color='red', linestyle='--', linewidth=2, label="Ideal (y=x)")
    m, b = np.polyfit(y_test, preds_meta_test, 1)
    plt.plot(y_test, m*y_test + b, color='blue', linestyle='-', linewidth=1.5, label=f"Fit Line (R2={acc:.3f})")
    plt.title("Actual vs. Predicted Solubility (Meta-Ensemble on Full Dataset)", fontsize=14, fontweight='bold', pad=15)
    plt.xlabel("Actual experimental logS (mol/L)", fontsize=12)
    plt.ylabel("Predicted logS (mol/L)", fontsize=12)
    plt.legend(loc="upper left")
    plt.xlim(mn, mx)
    plt.ylim(mn, mx)
    plt.tight_layout()
    plot_scatter_path = os.path.join(artifacts_dir, "actual_vs_predicted_full.png")
    plt.savefig(plot_scatter_path, dpi=300)
    plt.close()

    print(f"\nSaved confusion matrix to: {plot_path}")
    print(f"Saved scatter plot to: {plot_scatter_path}")

    # Update analysis_results.md
    report_path = os.path.join(artifacts_dir, "analysis_results.md")
    if os.path.exists(report_path):
        with open(report_path, 'r', encoding='utf-8') as f:
            content = f.read()
    else:
        content = ""

    results_meta = results_df.loc[results_df['Model'] == 'Meta-Ensemble (Stacking Full)']
    results_lgbm = results_df.loc[results_df['Model'] == 'LightGBM (Full Tuned)']
    results_xgb = results_df.loc[results_df['Model'] == 'XGBoost (Full Tuned)']

    new_section = f"""

---

## 6. Complete Training and Evaluation on Full AqSolDB Dataset (9,980 Molecules)

We ran the master retraining pipeline across the entire **9,980 compounds** of the AqSolDB dataset (`cleaned_dataset_outlier_free.csv`), using 80% for training (7,984 molecules) and 20% as a blind test set (1,996 molecules).

### Leaderboard (Unseen Full Test Split - 1,996 Molecules)
| Model | Test RMSE | Test MAE | Test $R^2$ Score | Binary Accuracy |
| :--- | :---: | :---: | :---: | :---: |
| **Meta-Ensemble (Stacking Full)** | **{results_meta['RMSE'].values[0]:.4f}** | **{results_meta['MAE'].values[0]:.4f}** | **{results_meta['R2'].values[0]:.4f}** | **{results_meta['Accuracy (%)'].values[0]:.2f}%** |
| **XGBoost (Full Tuned)** | {results_xgb['RMSE'].values[0]:.4f} | {results_xgb['MAE'].values[0]:.4f} | {results_xgb['R2'].values[0]:.4f} | {results_xgb['Accuracy (%)'].values[0]:.2f}% |
| **LightGBM (Full Tuned)** | {results_lgbm['RMSE'].values[0]:.4f} | {results_lgbm['MAE'].values[0]:.4f} | {results_lgbm['R2'].values[0]:.4f} | {results_lgbm['Accuracy (%)'].values[0]:.2f}% |

### Binary Classification (Entire 9,980 Dataset Performance)
* **Overall Classification Accuracy**: **{acc:.2%}**
* **Global Confusion Matrix**:
  * **Low predicted as Low**: {cm[0,0]} | **Low predicted as High**: {cm[0,1]}
  * **High predicted as Low**: {cm[1,0]} | **High predicted as High**: {cm[1,1]}

Below is the confusion matrix heatmap for the entire dataset training:

![Confusion Matrix Heatmap Full](confusion_matrix_full.png)
"""
    with open(report_path, 'w', encoding='utf-8') as f:
        f.write(content + new_section)
    print(f"Updated: {report_path}")

if __name__ == '__main__':
    main()

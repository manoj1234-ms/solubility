import os
import sys
import joblib
import optuna
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import mean_squared_error, r2_score, mean_absolute_error
from sklearn.model_selection import KFold, train_test_split
from xgboost import XGBRegressor

base_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.append(base_dir)

from src.train_solubility_real import get_lgbm_features_with_real

def main():
    print("=" * 70)
    print("   XGBOOST HYPERPARAMETER TUNING & REGULARIZATION (OPTUNA)")
    print("=" * 70)

    # 1. Load Data
    data_path = os.path.join(base_dir, "data", "real_properties_dataset.csv")
    df = pd.read_csv(data_path).dropna(subset=['pubchem_mw']).rename(columns={'Solubility': 'logS'})
    print(f"Loaded {len(df)} molecules with real PubChem features.")
    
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

    print("Calculating 2227 Features...")
    X = np.vstack([get_lgbm_features_with_real(s, real_dict) for s in smiles_list]).astype(np.float64)

    # Train/Test Split (80% / 20%)
    X_train, X_test, y_train, y_test, smiles_train, smiles_test = train_test_split(
        X, y_true, smiles_list, test_size=0.2, random_state=42
    )

    print(f"Train set size: {len(X_train)} | Test set size: {len(X_test)}")

    # 2. Optuna Objective Function
    def objective(trial):
        params = {
            'n_estimators': trial.suggest_int('n_estimators', 50, 300),
            'max_depth': trial.suggest_int('max_depth', 2, 5), # Smaller depth to prevent overfitting
            'learning_rate': trial.suggest_float('learning_rate', 0.01, 0.1),
            'subsample': trial.suggest_float('subsample', 0.5, 0.9),
            'colsample_bytree': trial.suggest_float('colsample_bytree', 0.5, 0.9),
            'reg_alpha': trial.suggest_float('reg_alpha', 1e-3, 10.0, log=True),
            'reg_lambda': trial.suggest_float('reg_lambda', 1e-3, 10.0, log=True),
            'random_state': 42,
            'n_jobs': -1
        }
        
        # 5-Fold Cross Validation on train data
        kf = KFold(n_splits=5, shuffle=True, random_state=42)
        r2_scores = []
        
        for train_idx, val_idx in kf.split(X_train):
            X_tr, X_val = X_train[train_idx], X_train[val_idx]
            y_tr, y_val = y_train[train_idx], y_train[val_idx]
            
            model = XGBRegressor(**params)
            model.fit(X_tr, y_tr)
            
            preds = model.predict(X_val)
            r2_scores.append(r2_score(y_val, preds))
            
        return np.mean(r2_scores)

    # 3. Run Optimization
    print("\nStarting Optuna Study (30 Trials)...")
    optuna.logging.set_verbosity(optuna.logging.WARNING)
    study = optuna.create_study(direction="maximize")
    study.optimize(objective, n_trials=30)

    print("\nBest Parameters Found:")
    for k, v in study.best_params.items():
        print(f"  {k}: {v}")
    print(f"Best CV R2 Score: {study.best_value:.4f}")

    # 4. Train Final Model with Best Parameters
    best_params = study.best_params
    best_params['random_state'] = 42
    best_params['n_jobs'] = -1
    
    tuned_xgb = XGBRegressor(**best_params)
    tuned_xgb.fit(X_train, y_train)

    # Evaluate on Test Set
    preds_test = tuned_xgb.predict(X_test)
    preds_train = tuned_xgb.predict(X_train)

    train_rmse = np.sqrt(mean_squared_error(y_train, preds_train))
    train_r2 = r2_score(y_train, preds_train)
    test_rmse = np.sqrt(mean_squared_error(y_test, preds_test))
    test_r2 = r2_score(y_test, preds_test)
    test_mae = mean_absolute_error(y_test, preds_test)

    print("\n" + "=" * 60)
    print("   TUNED XGBOOST RESULTS VS DEFAULT")
    print("=" * 60)
    print(f"   Train RMSE     : {train_rmse:.4f}")
    print(f"   Train R2       : {train_r2:.4f}")
    print(f"   Test RMSE      : {test_rmse:.4f} (Default was 1.2032)")
    print(f"   Test R2        : {test_r2:.4f}  (Default was 0.4057)")
    print(f"   Test MAE       : {test_mae:.4f}  (Default was 0.7891)")
    print("=" * 60)

    # Save Best Model
    model_path = os.path.join(base_dir, "models", "xgboost_real_tuned.pkl")
    joblib.dump(tuned_xgb, model_path)
    print(f"\nTuned XGBoost model saved to: {model_path}")

    # Generate Actual vs Predicted Plot for Tuned Model
    plt.figure(figsize=(10, 8))
    sns.set_theme(style="whitegrid")
    
    comparison_df = pd.DataFrame({
        "Actual": y_test,
        "Predicted": preds_test,
        "AbsError": np.abs(y_test - preds_test)
    })
    
    sns.scatterplot(
        data=comparison_df, x="Actual", y="Predicted", 
        hue="AbsError", palette="viridis", size="AbsError", 
        sizes=(20, 200), alpha=0.8
    )
    
    mn, mx = min(y_test.min(), preds_test.min()) - 0.5, max(y_test.max(), preds_test.max()) + 0.5
    plt.plot([mn, mx], [mn, mx], color='red', linestyle='--', linewidth=2, label="Ideal (y=x)")
    
    m, b = np.polyfit(y_test, preds_test, 1)
    plt.plot(y_test, m*y_test + b, color='blue', linestyle='-', linewidth=1.5, label=f"Fit Line (R2={test_r2:.3f})")

    plt.title("Actual vs. Predicted Aqueous Solubility (Tuned XGBoost on Unseen Real Data)", fontsize=14, fontweight='bold', pad=15)
    plt.xlabel("Actual experimental logS (mol/L)", fontsize=12)
    plt.ylabel("Predicted logS (mol/L)", fontsize=12)
    plt.legend(loc="upper left")
    plt.xlim(mn, mx)
    plt.ylim(mn, mx)
    
    artifacts_dir = r"C:\Users\admin\.gemini\antigravity-ide\brain\9d483ad2-8d99-4ee1-91e2-8df28f965b5b"
    plot_path = os.path.join(artifacts_dir, "actual_vs_predicted_tuned_xgb.png")
    plt.tight_layout()
    plt.savefig(plot_path, dpi=300)
    plt.close()
    
    print(f"Tuned model scatter plot saved to: {plot_path}")

if __name__ == '__main__':
    main()

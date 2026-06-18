# Extracted from LightBGM.ipynb
# Auto-generated, contains only code cells


# --- Cell 1 ---
import pandas as pd
import numpy as np
import mlflow
import optuna
import shap
import matplotlib.pyplot as plt
from sklearn.ensemble import RandomForestRegressor
from lightgbm import LGBMRegressor
from sklearn.model_selection import StratifiedKFold, train_test_split
from sklearn.metrics import mean_squared_error
from scipy.stats import wilcoxon
import sys
import os

# Point directly to your Shared_Resources folder
shared_dir = "."
sys.path.append(shared_dir)

# Now Python knows exactly where to find these
from smiles_cleaner import clean_smiles
from descriptor_engine import compute_descriptors

print("Modules imported successfully!")

# --- Cell 2 ---
import warnings
import logging
import optuna

# 1. Silence standard Python warnings (FutureWarning, UserWarning, etc.)
warnings.filterwarnings('ignore')

# 2. Silence MLflow internal warnings (like the Git executable error)
logging.getLogger("mlflow").setLevel(logging.ERROR)

# 3. Silence Optuna's trial-by-trial spam (only show warnings/errors)
optuna.logging.set_verbosity(optuna.logging.WARNING)

# 4. Optional: If RDKit is still spitting out C++ warnings, silence them too
from rdkit import RDLogger
RDLogger.DisableLog('rdApp.*')

# --- Cell 3 ---
# Load and clean the data just like Week 1 to get our splits
aqsol_path = r"curated-solubility-(AqSolDB dataset).csv"
df = pd.read_csv(aqsol_path)[['SMILES', 'Solubility']].rename(columns={'Solubility': 'logS'})

df['Cleaned_SMILES'] = df['SMILES'].apply(clean_smiles)
df.dropna(subset=['Cleaned_SMILES'], inplace=True)

# Compute descriptors
features_df = pd.DataFrame(df['Cleaned_SMILES'].apply(compute_descriptors).tolist())
full_df = pd.concat([df[['Cleaned_SMILES', 'logS']].reset_index(drop=True), 
                     features_df.reset_index(drop=True)], axis=1).dropna()

# Stratified random split (70/15/15) for baseline models.
# Scaffold splitting (e.g., DeepChem ScaffoldSplitter) is more rigorous
# for out-of-distribution evaluation but reduces training set size.
full_df['logS_decile'] = pd.qcut(full_df['logS'], q=10, labels=False)
X = full_df.drop(columns=['logS', 'logS_decile'])
y = full_df['logS']
strat_labels = full_df['logS_decile']

X_train, X_temp, y_train, y_temp, strat_train, strat_temp = train_test_split(
    X, y, strat_labels, test_size=0.30, stratify=strat_labels, random_state=42
)
X_val, X_test, y_val, y_test = train_test_split(
    X_temp, y_temp, test_size=0.50, stratify=strat_temp, random_state=42
)

# Drop SMILES string for modeling
X_train_model = X_train.drop(columns=['Cleaned_SMILES'])
X_val_model = X_val.drop(columns=['Cleaned_SMILES'])

# --- Cell 4 ---
def calculate_esol(df):
    """
    ESOL Equation: logS = 0.16 - 0.63*logP - 0.0062*MW + 0.066*RotBonds - 0.74*AromaticProportion
    """
    df_copy = df.copy()
    df_copy['esol_pred'] = 0.16 - 0.63 * df_copy['logP'] - 0.0062 * df_copy['MW'] + 0.066 * df_copy['RotBonds'] - 0.74 * df_copy['AromaticProportion']
    return df_copy['esol_pred']

def run_experiment_1(X_train, y_train, X_val, y_val):
    mlflow.set_experiment("M1_logS_Prediction")
    
    from sklearn.metrics import r2_score, mean_absolute_error
    
    # 1. ESOL Baseline
    print("Starting Step 1: ESOL Baseline...")
    with mlflow.start_run(run_name="Exp1_Step1_ESOL"):
        y_pred_esol = calculate_esol(X_val)
        esol_rmse = np.sqrt(mean_squared_error(y_val, y_pred_esol))
        esol_r2 = r2_score(y_val, y_pred_esol)
        esol_mae = mean_absolute_error(y_val, y_pred_esol)
        mlflow.log_metric("esol_rmse", esol_rmse)
        mlflow.log_metric("esol_r2", esol_r2)
        mlflow.log_metric("esol_mae", esol_mae)
        print(f"ESOL RMSE: {esol_rmse:.4f} | R2: {esol_r2:.4f} | MAE: {esol_mae:.4f}\n")

    # 2. Random Forest
    print("Starting Step 2: Random Forest...")
    with mlflow.start_run(run_name="Exp1_Step2_RandomForest"):
        rf = RandomForestRegressor(n_estimators=300, random_state=42, n_jobs=-1)
        rf.fit(X_train, y_train)
        y_pred_rf = rf.predict(X_val)
        rf_rmse = np.sqrt(mean_squared_error(y_val, y_pred_rf))
        rf_r2 = r2_score(y_val, y_pred_rf)
        rf_mae = mean_absolute_error(y_val, y_pred_rf)
        
        mlflow.log_param("n_estimators", 300)
        mlflow.log_metric("rf_rmse", rf_rmse)
        mlflow.log_metric("rf_r2", rf_r2)
        mlflow.log_metric("rf_mae", rf_mae)
        mlflow.sklearn.log_model(rf, "rf_model")
        
        stat, p_value = wilcoxon(y_pred_rf, y_pred_esol)
        mlflow.log_metric("wilcoxon_p_value", p_value)
        
        # SHAP
        explainer = shap.TreeExplainer(rf)
        shap_values = explainer.shap_values(X_val)
        plt.figure()
        shap.summary_plot(shap_values, X_val, show=False)
        plt.savefig("shap_beeswarm_rf.png", bbox_inches='tight')
        mlflow.log_artifact("shap_beeswarm_rf.png")
        plt.close()
        
        # Compute S (molar solubility) metrics
        y_val_S = 10**y_val
        y_pred_rf_S = 10**y_pred_rf
        rf_rmse_S = np.sqrt(mean_squared_error(y_val_S, y_pred_rf_S))
        
        print(f"RF RMSE: {rf_rmse:.4f} | R2: {rf_r2:.4f} | MAE: {rf_mae:.4f}")
        print(f"RF S-space RMSE: {rf_rmse_S:.4f} mol/L, Wilcoxon p-value: {p_value:.4e}\n")

    # 3. LightGBM + Optuna
    print("Starting Step 3: LightGBM Optuna Optimization (50 trials)...")
    with mlflow.start_run(run_name="Exp1_Step3_LightGBM_Optuna"):
        def objective(trial):
            params = {
                'n_estimators': trial.suggest_int('n_estimators', 100, 1000),
                'learning_rate': trial.suggest_float('learning_rate', 1e-3, 0.1, log=True),
                'num_leaves': trial.suggest_int('num_leaves', 20, 150),
                'random_state': 42,
                'verbose': -1
            }
            lgbm = LGBMRegressor(**params)
            lgbm.fit(X_train, y_train)
            preds = lgbm.predict(X_val)
            return np.sqrt(mean_squared_error(y_val, preds))
        
        # Define a quick custom callback
        def print_progress(study, trial):
            print(f"Completed Trial {trial.number + 1}/50 | Best RMSE so far: {study.best_value:.4f}")

        study = optuna.create_study(direction='minimize')
        # Run with the callback instead of the visual bar
        study.optimize(objective, n_trials=50, callbacks=[print_progress])
        
        mlflow.log_params(study.best_params)
        mlflow.log_metric("lgbm_best_rmse", study.best_value)
        print(f"\nBest LightGBM RMSE: {study.best_value:.4f}")

# --- Cell 5 ---
# Run the experiment suite
run_experiment_1(X_train_model, y_train, X_val_model, y_val)

# --- Cell 6 ---
import shap
import matplotlib.pyplot as plt

print("--- ANALYZING IN-MEMORY EXP 1 CHAMPIONS ---")

# Define our feature names for the plot
basic_features = ["Molecular Weight", "LogP", "TPSA", "H-Donors", "H-Acceptors"]

# ==========================================
# 1. RANDOM FOREST SHAP
# ==========================================
print("Calculating SHAP values for Random Forest...")
try:
    # IF YOUR VARIABLE IS NAMED SOMETHING ELSE, CHANGE 'rf' BELOW
    explainer_rf = shap.TreeExplainer(rf) 
    shap_values_rf = explainer_rf.shap_values(X_test_basic)

    plt.figure(figsize=(10, 6))
    plt.title("Experiment 1: Random Forest Decision Drivers (SHAP)", fontsize=14, pad=20)
    shap.summary_plot(
        shap_values_rf, 
        X_test_basic, 
        feature_names=basic_features,
        show=False
    )
    plt.tight_layout()
    plt.savefig("exp1_rf_shap.png", dpi=300, bbox_inches='tight')
    plt.show()
except NameError:
    print(" Random Forest variable not found. Did you name it something other than 'rf'?")


# ==========================================
# 2. LIGHTGBM SHAP
# ==========================================
print("\nCalculating SHAP values for LightGBM...")
try:
    # IF YOUR VARIABLE IS NAMED SOMETHING ELSE, CHANGE 'final_lgbm' BELOW
    explainer_lgbm = shap.TreeExplainer(final_lgbm) 
    shap_values_lgbm = explainer_lgbm.shap_values(X_test_basic)

    plt.figure(figsize=(10, 6))
    plt.title("Experiment 1: LightGBM Decision Drivers (SHAP)", fontsize=14, pad=20)
    shap.summary_plot(
        shap_values_lgbm, 
        X_test_basic, 
        feature_names=basic_features,
        show=False
    )
    plt.tight_layout()
    plt.savefig("exp1_lgbm_shap.png", dpi=300, bbox_inches='tight')
    plt.show()
except NameError:
    print(" LightGBM variable not found. Did you name it something other than 'final_lgbm'?")

# --- Cell 7 ---
import optuna
import mlflow
import mlflow.sklearn
import mlflow.lightgbm
import shap
import matplotlib.pyplot as plt
import numpy as np
from sklearn.ensemble import RandomForestRegressor
from lightgbm import LGBMRegressor
from sklearn.metrics import mean_squared_error
from scipy.stats import wilcoxon

# --- 1. THE ESOL HELPER FUNCTION ---
def calculate_esol(df):
    """
    ESOL Equation: logS = 0.16 - 0.63*logP - 0.0062*MW + 0.066*RotBonds - 0.74*AromaticProportion
    """
    df_copy = df.copy()
    df_copy['esol_pred'] = 0.16 - 0.63 * df_copy['logP'] - 0.0062 * df_copy['MW'] + 0.066 * df_copy['RotBonds'] - 0.74 * df_copy['AromaticProportion']
    return df_copy['esol_pred']

# --- 2. THE MAIN EXPERIMENT FUNCTION ---
def run_experiment_1(X_train, y_train, X_val, y_val):
    from sklearn.metrics import r2_score, mean_absolute_error
    mlflow.set_experiment("M1_logS_Prediction")
    
    # 1. ESOL Baseline
    print("Starting Step 1: ESOL Baseline...")
    with mlflow.start_run(run_name="Exp1_Step1_ESOL"):
        y_pred_esol = calculate_esol(X_val)
        esol_rmse = np.sqrt(mean_squared_error(y_val, y_pred_esol))
        esol_r2 = r2_score(y_val, y_pred_esol)
        esol_mae = mean_absolute_error(y_val, y_pred_esol)
        mlflow.log_metric("esol_rmse", esol_rmse)
        mlflow.log_metric("esol_r2", esol_r2)
        mlflow.log_metric("esol_mae", esol_mae)
        print(f"ESOL RMSE: {esol_rmse:.4f} | R2: {esol_r2:.4f} | MAE: {esol_mae:.4f}\n")

    # 2. Random Forest
    print("Starting Step 2: Random Forest...")
    with mlflow.start_run(run_name="Exp1_Step2_RandomForest"):
        rf = RandomForestRegressor(n_estimators=300, random_state=42, n_jobs=-1)
        rf.fit(X_train, y_train)
        y_pred_rf = rf.predict(X_val)
        rf_rmse = np.sqrt(mean_squared_error(y_val, y_pred_rf))
        rf_r2 = r2_score(y_val, y_pred_rf)
        rf_mae = mean_absolute_error(y_val, y_pred_rf)
        
        mlflow.log_param("n_estimators", 300)
        mlflow.log_metric("rf_rmse", rf_rmse)
        mlflow.log_metric("rf_r2", rf_r2)
        mlflow.log_metric("rf_mae", rf_mae)
        mlflow.sklearn.log_model(rf, "rf_model")
        
        y_val_S = 10**y_val
        y_pred_rf_S = 10**y_pred_rf
        rf_rmse_S = np.sqrt(mean_squared_error(y_val_S, y_pred_rf_S))
        
        print(f"RF RMSE: {rf_rmse:.4f} | R2: {rf_r2:.4f} | MAE: {rf_mae:.4f}")
        print(f"RF S-space RMSE: {rf_rmse_S:.4f} mol/L\n")

    # 3. LightGBM + Optuna
    print("Starting Step 3: LightGBM Optuna Optimization (50 trials)...")
    with mlflow.start_run(run_name="Exp1_Step3_LightGBM_Optuna"):
        def objective(trial):
            params = {
                'n_estimators': trial.suggest_int('n_estimators', 100, 1000),
                'learning_rate': trial.suggest_float('learning_rate', 1e-3, 0.1, log=True),
                'num_leaves': trial.suggest_int('num_leaves', 20, 150),
                'random_state': 42,
                'verbose': -1
            }
            lgbm = LGBMRegressor(**params)
            lgbm.fit(X_train, y_train)
            preds = lgbm.predict(X_val)
            return np.sqrt(mean_squared_error(y_val, preds))
        
        def print_progress(study, trial):
            print(f"Completed Trial {trial.number + 1}/50 | Best RMSE so far: {study.best_value:.4f}")

        study = optuna.create_study(direction='minimize')
        study.optimize(objective, n_trials=50, callbacks=[print_progress])
        
        print(f"\nBest LightGBM RMSE: {study.best_value:.4f}")

        # --- TRAIN THE FINAL OPTIMIZED LIGHTGBM ---
        print("Training final champion LightGBM model with best parameters...")
        best_params = study.best_params
        best_params['random_state'] = 42
        best_params['verbose'] = -1
        
        final_lgbm = LGBMRegressor(**best_params)
        final_lgbm.fit(X_train, y_train)
        
        # Evaluate final model with full metrics
        y_pred_lgbm = final_lgbm.predict(X_val)
        lgbm_r2 = r2_score(y_val, y_pred_lgbm)
        lgbm_mae = mean_absolute_error(y_val, y_pred_lgbm)
        y_pred_lgbm_S = 10**y_pred_lgbm
        lgbm_rmse_S = np.sqrt(mean_squared_error(y_val_S, y_pred_lgbm_S))
        print(f"LightGBM R2: {lgbm_r2:.4f} | MAE: {lgbm_mae:.4f} | S-space RMSE: {lgbm_rmse_S:.4f} mol/L")
        
        mlflow.lightgbm.log_model(final_lgbm, "lgbm_optuna_model")
        
        # --- RETURN THE MODELS TO GLOBAL MEMORY ---
        return rf, final_lgbm

# --- Cell 8 ---
from rdkit import Chem
from rdkit.Chem import Descriptors, Crippen
import pandas as pd

print("--- TRANSLATING SMILES TO MATHEMATICAL DESCRIPTORS ---")

def prepare_features(df, smiles_column='Cleaned_SMILES'):
    """
    Translates raw SMILES strings into the exact features needed for 
    the ESOL equation and classical ML models.
    """
    feature_list = []
    
    for smiles in df[smiles_column]:
        mol = Chem.MolFromSmiles(smiles)
        
        # Failsafe for broken SMILES strings
        if mol is None:
            feature_list.append([0.0, 0.0, 0.0, 0.0, 0.0])
            continue
            
        # 1. Calculate ESOL Requirements
        mw = Descriptors.MolWt(mol)
        logp = Crippen.MolLogP(mol)
        rot_bonds = Descriptors.NumRotatableBonds(mol)
        
        # Aromatic Proportion = (Aromatic Atoms) / (Total Heavy Atoms)
        aromatic_atoms = sum(1 for atom in mol.GetAtoms() if atom.GetIsAromatic())
        heavy_atoms = Descriptors.HeavyAtomCount(mol)
        aromatic_prop = aromatic_atoms / heavy_atoms if heavy_atoms > 0 else 0.0
        
        # 2. Add one extra feature (TPSA) just to give the Random Forest more context
        tpsa = Descriptors.TPSA(mol)
        
        feature_list.append([logp, mw, rot_bonds, aromatic_prop, tpsa])
        
    # Create a pure-math DataFrame and keep the original index so y_train aligns!
    math_df = pd.DataFrame(feature_list, columns=['logP', 'MW', 'RotBonds', 'AromaticProportion', 'TPSA'])
    math_df.index = df.index 
    
    return math_df

# Overwrite X_train and X_val with our pure-math DataFrames
X_train_math = prepare_features(X_train)
X_val_math = prepare_features(X_val)

print(" Translation Complete! Data is now 100% floats.")

# --- Cell 9 ---
# Pass the math-only dataframes into the experiment
my_rf, my_lgbm = run_experiment_1(X_train_math, y_train, X_val_math, y_val)
print(" Models successfully extracted to global memory!")

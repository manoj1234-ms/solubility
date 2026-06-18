# Extracted from Finetune_Experiments.ipynb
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

# 70/15/15 Stratified Split. Scaffold splitting (DeepChem ScaffoldSplitter)
# partitions by Bemis-Murcko scaffolds for more rigorous evaluation.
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
import optuna
import lightgbm as lgb
import numpy as np
from sklearn.metrics import mean_squared_error
import joblib
import os

print("1. Initializing Optuna Hyperparameter Search...")

# Define the "Arena" - the parameters Optuna is allowed to tweak
def objective(trial):
    params = {
        'objective': 'regression',
        'metric': 'rmse',
        'verbosity': -1,
        'random_state': 42,
        # Optuna will guess numbers within these ranges:
        'n_estimators': trial.suggest_int('n_estimators', 100, 1000),
        'learning_rate': trial.suggest_float('learning_rate', 0.01, 0.2, log=True),
        'num_leaves': trial.suggest_int('num_leaves', 20, 150),
        'max_depth': trial.suggest_int('max_depth', 3, 15),
        'min_child_samples': trial.suggest_int('min_child_samples', 10, 100),
        'subsample': trial.suggest_float('subsample', 0.5, 1.0),
        'colsample_bytree': trial.suggest_float('colsample_bytree', 0.5, 1.0)
    }

    # Train a temporary model with these specific settings
    model = lgb.LGBMRegressor(**params)
    model.fit(X_train_model, y_train) # Using the RDKit numeric data
    
    # Evaluate it
    preds = model.predict(X_val_model)
    rmse = np.sqrt(mean_squared_error(y_val, preds))
    return rmse

# Run 50 trials to find the best combination
study = optuna.create_study(direction='minimize')
study.optimize(objective, n_trials=50)

print("\n=============================================")
print(f" OPTIMIZATION COMPLETE - Best Val RMSE: {study.best_value:.4f}")
print("=============================================")
print("Best Parameters Discovered:")
for key, value in study.best_params.items():
    print(f"  {key}: {value}")

print("\n2. Training and Saving the Ultimate Champion Model...")
# Train one final model using the newly discovered perfect settings
ultimate_champion = lgb.LGBMRegressor(**study.best_params, random_state=42)
ultimate_champion.fit(X_train_model, y_train)

# Save the champion model
joblib.dump(ultimate_champion, "ultimate_champion_lgbm.pkl")
print(" Ultimate Champion safely secured to ultimate_champion_lgbm.pkl")

# --- Cell 5 ---
import shap
import matplotlib.pyplot as plt

print("1. Initializing SHAP Tree Explainer...")
# We pass our perfectly tuned champion model into the explainer
explainer = shap.TreeExplainer(ultimate_champion)

print("2. Calculating SHAP values for the validation set (this may take a few seconds)...")
# We use X_val_model so it only sees the numbers, not the SMILES strings
shap_values = explainer.shap_values(X_val_model)

print("3. Generating the Summary Plot...")
# Set up a nice, large figure for your presentation
plt.figure(figsize=(12, 10))
plt.title("What drives Chemical Solubility (logS)? - SHAP Summary", fontsize=16, fontweight='bold')

# Create the summary dot plot
shap.summary_plot(shap_values, X_val_model, show=False)

# Save it in ultra-high resolution (300 dpi) for your slide deck
plt.tight_layout()
plt.savefig("Ultimate_Champion_SHAP_Summary.png", dpi=300, bbox_inches='tight')
print(" High-Resolution SHAP plot saved to: Ultimate_Champion_SHAP_Summary.png")

# Display it in the notebook
plt.show()

# --- Cell 6 ---
import joblib

print("--- INTERROGATING THE CHAMPION MODEL ---")

# 1. Load the model
optuna_champion = joblib.load("./models/ultimate_champion_lgbm.pkl")

# 2. Ask the model for the exact column names it memorized
expected_features = optuna_champion.feature_name_

print(f"The model expects exactly {len(expected_features)} features.")
print("Here is the list:")
for i, feature in enumerate(expected_features):
    print(f"{i+1}. {feature}")

# --- Cell 7 ---
import numpy as np
import pandas as pd
from sklearn.metrics import mean_squared_error
import joblib
from rdkit import Chem
from rdkit.Chem import Descriptors, Crippen, rdMolDescriptors

print("=============================================")
print(" EXP 5: ULTIMATE CHAMPION LIGHTGBM - TEST")
print("=============================================")

# --- 1. THE 11-FEATURE TRANSLATOR ---
def prepare_11_features(df, smiles_column='Cleaned_SMILES'):
    """
    Translates raw SMILES into the exact 11 features expected by the Exp 5 model.
    """
    feature_list = []
    
    # SMARTS patterns for common ionizable groups (Acids and basic Amines)
    acid_smarts = Chem.MolFromSmarts('[CX3](=O)[OX1H0-,OX2H1]')
    base_smarts = Chem.MolFromSmarts('[NX3;H2,H1;!$(NC=O)]')
    
    for smiles in df[smiles_column]:
        mol = Chem.MolFromSmiles(smiles)
        
        # Failsafe for broken SMILES
        if mol is None:
            feature_list.append([0.0] * 11)
            continue
            
        # Standard Descriptors
        mw = Descriptors.MolWt(mol)
        logp = Crippen.MolLogP(mol)
        tpsa = Descriptors.TPSA(mol)
        hbd = Descriptors.NumHDonors(mol)
        hba = Descriptors.NumHAcceptors(mol)
        rot_bonds = Descriptors.NumRotatableBonds(mol)
        frac_csp3 = Descriptors.FractionCSP3(mol)
        arom_rings = Descriptors.NumAromaticRings(mol)
        tot_rings = Descriptors.RingCount(mol)
        
        # Aromatic Proportion
        aromatic_atoms = sum(1 for atom in mol.GetAtoms() if atom.GetIsAromatic())
        heavy_atoms = Descriptors.HeavyAtomCount(mol)
        arom_prop = aromatic_atoms / heavy_atoms if heavy_atoms > 0 else 0.0
        
        # Ionizable Group Count
        ion_count = len(mol.GetSubstructMatches(acid_smarts)) + len(mol.GetSubstructMatches(base_smarts))
        
        # APPEND IN THE EXACT ORDER THE MODEL EXPECTS
        feature_list.append([
            mw, logp, tpsa, hbd, hba, rot_bonds, 
            frac_csp3, arom_rings, tot_rings, arom_prop, ion_count
        ])
        
    # Create the DataFrame with the exact column names
    col_names = ['MW', 'logP', 'TPSA', 'HBD', 'HBA', 'RotBonds', 
                 'FractionCSP3', 'ArRings', 'Rings', 
                 'AromaticProportion', 'NumBasicGroups']
                 
    math_df = pd.DataFrame(feature_list, columns=col_names)
    math_df.index = df.index 
    return math_df

from sklearn.metrics import r2_score, mean_absolute_error
try:
    # 2. Translate the Test Set
    print("Translating Test Set SMILES to 11-dimensional matrix...")
    X_test_11 = prepare_11_features(X_test)

    # 3. Load the model
    print("Loading Ultimate Champion model...")
    optuna_champion = joblib.load("ultimate_champion_lgbm.pkl")
    
    # 4. Predict and Evaluate
    print("Running Test Set Predictions...")
    y_pred_optuna = optuna_champion.predict(X_test_11)
    rmse_5_test = np.sqrt(mean_squared_error(y_test, y_pred_optuna))
    r2_5_test = r2_score(y_test, y_pred_optuna)
    mae_5_test = mean_absolute_error(y_test, y_pred_optuna)
    
    y_test_S = 10**y_test
    y_pred_S = 10**y_pred_optuna
    rmse_5_S = np.sqrt(mean_squared_error(y_test_S, y_pred_S))
    
    print(f"\nExp 5 (Optuna Champion) Test RMSE: {rmse_5_test:.4f} | R2: {r2_5_test:.4f} | MAE: {mae_5_test:.4f}")
    print(f"Exp 5 (Optuna Champion) Test S-space RMSE: {rmse_5_S:.4f} mol/L")
    print("=============================================")
    
except Exception as e:
    print(f"\n Error: {e}")

# --- Cell 8 ---
import numpy as np
import pandas as pd
from rdkit import Chem
from rdkit.Chem import Descriptors, AllChem, Crippen, rdMolDescriptors
import lightgbm as lgb
from sklearn.metrics import mean_squared_error
from tqdm import tqdm

print("1. Defining the Ultimate Featurizer...")

def featurize(smiles):
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        # Return a zero-array of the correct length (12 + 2048 + 167 = 2227) if RDKit fails
        return np.zeros(2227)
    
    try:
        # 1. Extended RDKit Descriptors (The guide's 12 features)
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
            Descriptors.HeavyAtomCount(mol),
        ]
        
        # 2. Morgan Fingerprints (Radius 2, 2048 bits - maps local chemical environments)
        fp = AllChem.GetMorganFingerprintAsBitVect(mol, radius=2, nBits=2048)
        fp_array = np.array(fp)
        
        # 3. MACCS Keys (167 bits - maps presence of specific pharmacophores/substructures)
        maccs = rdMolDescriptors.GetMACCSKeysFingerprint(mol)
        maccs_array = np.array(maccs)
        
        return np.concatenate([desc, fp_array, maccs_array])
    except:
        return np.zeros(2227)

print("2. Extracting 2,227 Features for Training Set...")
# Using tqdm to show a progress bar because this will take a minute
tqdm.pandas()
X_train_exp6 = np.vstack(X_train['Cleaned_SMILES'].progress_apply(featurize).values)

print("3. Extracting 2,227 Features for Validation Set...")
X_val_exp6 = np.vstack(X_val['Cleaned_SMILES'].progress_apply(featurize).values)

print("\n4. Training LightGBM on Extended Feature Matrix...")
# We will start with standard parameters first to see the baseline jump
exp6_model = lgb.LGBMRegressor(
    random_state=42, 
    n_estimators=500, 
    learning_rate=0.05,
    n_jobs=-1 # Use all CPU cores
)

exp6_model.fit(X_train_exp6, y_train)

# Predict and Evaluate
from sklearn.metrics import r2_score, mean_absolute_error
preds_exp6 = exp6_model.predict(X_val_exp6)
rmse_exp6 = np.sqrt(mean_squared_error(y_val, preds_exp6))
r2_exp6 = r2_score(y_val, preds_exp6)
mae_exp6 = mean_absolute_error(y_val, preds_exp6)

y_val_S = 10**y_val
preds_exp6_S = 10**preds_exp6
rmse_exp6_S = np.sqrt(mean_squared_error(y_val_S, preds_exp6_S))

print("\n=============================================")
print(f"EXPERIMENT 6 (LGBM + Extended Features) RMSE: {rmse_exp6:.4f} | R2: {r2_exp6:.4f} | MAE: {mae_exp6:.4f}")
print(f"EXPERIMENT 6 S-space RMSE: {rmse_exp6_S:.4f} mol/L")
print("=============================================")

# --- Cell 9 ---
import optuna
import lightgbm as lgb
import numpy as np
from sklearn.metrics import mean_squared_error
import joblib
import os

print("1. Initializing High-Dimensional Optuna Search for Exp 6...")

def objective(trial):
    params = {
        'objective': 'regression',
        'metric': 'rmse',
        'verbosity': -1,
        'random_state': 42,
        'n_jobs': -1,
        
        # We allow more trees because the feature space is massive
        'n_estimators': trial.suggest_int('n_estimators', 300, 1500),
        'learning_rate': trial.suggest_float('learning_rate', 0.005, 0.1, log=True),
        
        # Deeper trees needed to capture complex substructure combinations
        'max_depth': trial.suggest_int('max_depth', 5, 20),
        'num_leaves': trial.suggest_int('num_leaves', 30, 200),
        
        # CRITICAL FOR MORGAN FINGERPRINTS:
        # We force it to only look at a small fraction of the 2,227 features per tree 
        # to prevent it from overfitting on sparse zeros.
        'colsample_bytree': trial.suggest_float('colsample_bytree', 0.1, 0.6),
        'subsample': trial.suggest_float('subsample', 0.6, 1.0),
        'min_child_samples': trial.suggest_int('min_child_samples', 10, 100)
    }

    # Train temporary model
    model = lgb.LGBMRegressor(**params)
    model.fit(X_train_exp6, y_train) 
    
    # Evaluate
    preds = model.predict(X_val_exp6)
    rmse = np.sqrt(mean_squared_error(y_val, preds))
    return rmse

# The guide suggested 100 trials, which is perfect for this many features!
print("2. Running 100 Trials... (This may take 10-15 minutes, let it cook!)")
study = optuna.create_study(direction='minimize')
study.optimize(objective, n_trials=100)

print("\n=============================================")
print(f" EXP 6 OPTIMIZATION COMPLETE - Best Val RMSE: {study.best_value:.4f}")
print("=============================================")
print("Best Parameters Discovered:")
for key, value in study.best_params.items():
    print(f"  {key}: {value}")

print("\n3. Training and Saving the New Ultimate Champion...")
exp6_champion = lgb.LGBMRegressor(**study.best_params, random_state=42, n_jobs=-1)
exp6_champion.fit(X_train_exp6, y_train)

joblib.dump(exp6_champion, "exp6_champion_lgbm.pkl")
print(" Exp 6 Champion safely secured to exp6_champion_lgbm.pkl")

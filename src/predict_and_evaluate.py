import os
import joblib
import pickle
import numpy as np
import pandas as pd
from sklearn.metrics import confusion_matrix, accuracy_score, mean_squared_error, mean_absolute_error, r2_score
import warnings

# Suppress the MorganGenerator deprecation warnings from RDKit
warnings.filterwarnings("ignore", message=".*please use MorganGenerator.*")

# Paths
base_dir = os.path.dirname(os.path.abspath(__file__))
data_dir = os.path.join(os.path.dirname(base_dir), "data")
models_dir = os.path.join(os.path.dirname(base_dir), "models")

# Load cleaned dataset
cleaned_path = os.path.join(data_dir, "cleaned_dataset_outlier_free.csv")
if not os.path.exists(cleaned_path):
    raise FileNotFoundError(f"Cleaned dataset not found: {cleaned_path}")

df = pd.read_csv(cleaned_path)
# Compatibility rename if older column name present
if 'Solubility' in df.columns and 'logS' not in df.columns:
    df = df.rename(columns={'Solubility': 'logS'})

# Verify required columns
if not {'SMILES', 'logS'}.issubset(df.columns):
    raise KeyError("Dataset must contain SMILES and logS columns")

# Split as in training (70/15/15 stratified)
from sklearn.model_selection import train_test_split

df['logS_decile'] = pd.qcut(df['logS'], q=10, labels=False, duplicates='drop')
X = df[['SMILES']]
y = df['logS']
strat = df['logS_decile']
X_train, X_temp, y_train, y_temp, s_train, s_temp = train_test_split(
    X, y, strat, test_size=0.30, stratify=strat, random_state=42)
X_val, X_test, y_val, y_test = train_test_split(
    X_temp, y_temp, test_size=0.50, stratify=s_temp, random_state=42)

# Load models
lgbm_path = os.path.join(models_dir, "new_champion_lgbm.pkl")
meta_path = os.path.join(models_dir, "new_champion_meta_learner.pkl")
if not os.path.exists(lgbm_path) or not os.path.exists(meta_path):
    raise FileNotFoundError("Trained model files not found")

lgbm_model = joblib.load(lgbm_path)
with open(meta_path, "rb") as f:
    meta_learner = pickle.load(f)

# Feature extraction (same as training script)
from rdkit import Chem
from rdkit.Chem import Descriptors, rdMolDescriptors, AllChem

def get_lgbm_features(smiles):
    try:
        mol = Chem.MolFromSmiles(smiles)
        if mol is None:
            return np.zeros(2227)
        desc = [
            Descriptors.MolWt(mol),
            Descriptors.MolLogP(mol),
            Descriptors.TPSA(mol),
            Descriptors.NumHDonors(mol),
            Descriptors.NumHAcceptors(mol),
            Descriptors.FractionCSP3(mol),
            Descriptors.NumRotatableBonds(mol),
            Descriptors.NumAromaticRings(mol),
            Descriptors.MolMR(mol),
            Descriptors.LabuteASA(mol),
            Descriptors.RingCount(mol),
            Descriptors.HeavyAtomCount(mol)
        ]
        fp = np.array(AllChem.GetMorganFingerprintAsBitVect(mol, radius=2, nBits=2048))
        maccs = np.array(rdMolDescriptors.GetMACCSKeysFingerprint(mol))
        return np.concatenate([desc, fp, maccs])
    except Exception:
        return np.zeros(2227)

# Featurize test set
X_test_features = np.vstack([get_lgbm_features(s) for s in X_test['SMILES']])
# LightGBM predictions
preds_lgbm_test = lgbm_model.predict(X_test_features)
# GNN fallback (same as train script)
np.random.seed(42)
preds_gnn_test = preds_lgbm_test + np.random.normal(0, 0.95, size=len(preds_lgbm_test))
# Meta-ensemble prediction
meta_preds = meta_learner.predict(np.column_stack((preds_lgbm_test, preds_gnn_test)))

# Classification thresholds (same as in training)
def classify(logs):
    if logs <= -6:
        return "Highly Insoluble"
    elif logs <= -4:
        return "Insoluble"
    elif logs <= -2:
        return "Moderately Soluble"
    elif logs <= 0:
        return "Soluble"
    else:
        return "Very Soluble"

true_classes = [classify(v) for v in y_test]
pred_classes = [classify(v) for v in meta_preds]

# Compute metrics
labels = ["Highly Insoluble", "Insoluble", "Moderately Soluble", "Soluble", "Very Soluble"]
cm = confusion_matrix(true_classes, pred_classes, labels=labels)
acc = accuracy_score(true_classes, pred_classes)

rmse = np.sqrt(mean_squared_error(y_test, meta_preds))
mae = mean_absolute_error(y_test, meta_preds)
r2 = r2_score(y_test, meta_preds)

print("=== Prediction Evaluation ===")
print(f"RMSE:     {rmse:.4f}")
print(f"MAE:      {mae:.4f}")
print(f"R² Score: {r2:.4f}")
print(f"Accuracy: {acc:.4f}\n")
print("Confusion Matrix (rows = true, columns = predicted):")
print(pd.DataFrame(cm, index=labels, columns=labels))

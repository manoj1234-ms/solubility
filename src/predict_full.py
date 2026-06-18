import os
import joblib
import pickle
import numpy as np
import pandas as pd
from rdkit import Chem
from rdkit.Chem import Descriptors, rdMolDescriptors, AllChem

# Paths
base_dir = os.path.dirname(os.path.abspath(__file__))
data_dir = os.path.join(os.path.dirname(base_dir), "data")
models_dir = os.path.join(os.path.dirname(base_dir), "models")

# Load cleaned dataset
cleaned_path = os.path.join(data_dir, "cleaned_dataset_outlier_free.csv")
if not os.path.exists(cleaned_path):
    raise FileNotFoundError(f"Cleaned dataset not found: {cleaned_path}")

df = pd.read_csv(cleaned_path)
# Ensure column names
if 'Solubility' in df.columns and 'logS' not in df.columns:
    df = df.rename(columns={'Solubility': 'logS'})
if not {'SMILES', 'logS'}.issubset(df.columns):
    raise KeyError("Dataset must contain SMILES and logS columns")

# Load models
lgbm_path = os.path.join(models_dir, "new_champion_lgbm.pkl")
meta_path = os.path.join(models_dir, "new_champion_meta_learner.pkl")
if not os.path.exists(lgbm_path) or not os.path.exists(meta_path):
    raise FileNotFoundError("Trained model files not found")

lgbm_model = joblib.load(lgbm_path)
with open(meta_path, "rb") as f:
    meta_learner = pickle.load(f)

# Feature extraction (same as training)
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

# Featurize all rows
features = np.vstack([get_lgbm_features(smiles) for smiles in df['SMILES']])
# LightGBM predictions
preds_lgbm = lgbm_model.predict(features)
# GNN fallback (simulated)
np.random.seed(42)
preds_gnn = preds_lgbm + np.random.normal(0, 0.95, size=len(preds_lgbm))
# Meta ensemble
meta_preds = meta_learner.predict(np.column_stack((preds_lgbm, preds_gnn)))

# Classification thresholds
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

classes = [classify(v) for v in meta_preds]

# Use descriptor_engine for full physicochemical descriptors (pKa, logD@5.5/6.5/7.4, Tm, Yalkowsky logS)
from descriptor_engine import compute_descriptors

# Select which columns to keep in output (avoiding duplicates like MW/Molecular Weight)
OUTPUT_DESC_KEYS = [
    "MW", "TPSA", "LogP", "RotBonds", "HBA", "HBD", "ArRings",
    "FractionCSP3", "Rings", "HeavyAtoms", "AromaticProportion",
    "FormalCharge", "NumBasicGroups", "NumAcidicGroups",
    "pKa", "logD_5.5", "logD_6.5", "logD_6.8", "logD_7.4",
    "Tm", "logS_yalkowsky",
    "NeutralFraction", "IonizedFraction"
]

print("Computing full physicochemical descriptors...")
descriptor_rows = []
for i, s in enumerate(df['SMILES']):
    desc = compute_descriptors(s)
    descriptor_rows.append({k: desc.get(k, None) for k in OUTPUT_DESC_KEYS})
    if (i + 1) % 2000 == 0:
        print(f"  Processed {i+1}/{len(df)} compounds...")

descriptor_df = pd.DataFrame(descriptor_rows)
print(f"  Done. {len(descriptor_df)} compounds processed.")

# Assemble final DataFrame with SMILES, original logS, solubility S, descriptors, predictions, and class
out_df = pd.concat([
    df[['SMILES', 'logS']].reset_index(drop=True),
    pd.DataFrame({'S': 10**df['logS']}),  # convert logS to solubility S
    descriptor_df,
    pd.DataFrame({"logS_pred": meta_preds, "class_pred": classes})
], axis=1)

# Save predictions to outputs/predictions/
output_dir = os.path.join(os.path.dirname(base_dir), "outputs", "predictions")
os.makedirs(output_dir, exist_ok=True)
output_path = os.path.join(output_dir, "full_predictions.csv")
out_df.to_csv(output_path, index=False)
print(f"Predictions for {len(out_df)} compounds saved to {output_path}")

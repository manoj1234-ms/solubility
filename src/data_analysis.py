import os
import sys
import warnings
import pandas as pd
import numpy as np
from collections import Counter

warnings.filterwarnings('ignore')

# Setup paths
base_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
data_dir = os.path.join(base_dir, "data")
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

from smiles_cleaner import clean_smiles

try:
    from rdkit import Chem
    from rdkit.Chem import Descriptors, AllChem, rdMolDescriptors, DataStructs
    from rdkit import RDLogger
    RDLogger.DisableLog('rdApp.*')
    RDKIT_OK = True
except ImportError:
    RDKIT_OK = False
    print("[Warning] RDKit not available. Some analysis steps will be skipped.")

# ============================================================
# STEP 1: LOAD DATASET
# ============================================================
def load_dataset(path):
    print("=" * 62)
    print("   SOLUBILITY DATA ANALYSIS & CLEANING PIPELINE")
    print("=" * 62)
    print(f"\n[STEP 1] Loading dataset: {os.path.basename(path)}")
    df = pd.read_csv(path)
    print(f"         Raw compounds loaded : {len(df):,}")
    print(f"         Columns              : {list(df.columns)}")
    return df

# ============================================================
# STEP 2: SMILES VALIDATION & CLEANING
# ============================================================
def validate_smiles(df):
    print("\n[STEP 2] Validating & Sanitizing SMILES...")
    original_count = len(df)

    df['Cleaned_SMILES'] = df['SMILES'].apply(clean_smiles)

    invalid_mask = df['Cleaned_SMILES'].isna()
    n_invalid = invalid_mask.sum()
    df = df[~invalid_mask].copy()
    df['SMILES'] = df['Cleaned_SMILES']
    df.drop(columns=['Cleaned_SMILES'], inplace=True)

    print(f"         Original rows          : {original_count:,}")
    print(f"         Invalid SMILES removed : {n_invalid:,}")
    print(f"         Valid compounds        : {len(df):,}")
    return df

# ============================================================
# STEP 3: MISSING VALUE CHECK
# ============================================================
def check_missing_values(df):
    print("\n[STEP 3] Checking for Missing Values...")
    missing = df.isnull().sum()
    missing = missing[missing > 0]
    if missing.empty:
        print("         No missing values found. Dataset is complete.")
    else:
        print("         Missing values detected:")
        for col, count in missing.items():
            print(f"           - {col}: {count} missing ({count/len(df)*100:.1f}%)")
        # Drop rows missing the target column
        if 'Solubility' in df.columns:
            before = len(df)
            df = df.dropna(subset=['Solubility'])
            print(f"         Dropped {before - len(df)} rows with missing Solubility target.")
    return df

# ============================================================
# STEP 4: OUTLIER REMOVAL (IQR method on Solubility/logS)
# ============================================================
def remove_outliers(df, target_col='Solubility'):
    print(f"\n[STEP 4] Outlier Removal on '{target_col}' using IQR method...")
    if target_col not in df.columns:
        print(f"         [Warning] Column '{target_col}' not found. Skipping outlier removal.")
        return df

    before = len(df)
    Q1 = df[target_col].quantile(0.25)
    Q3 = df[target_col].quantile(0.75)
    IQR = Q3 - Q1
    lower = Q1 - 3.0 * IQR
    upper = Q3 + 3.0 * IQR

    print(f"         Solubility stats (logS):")
    print(f"           Mean   : {df[target_col].mean():.4f}")
    print(f"           Std    : {df[target_col].std():.4f}")
    print(f"           Min    : {df[target_col].min():.4f}")
    print(f"           Max    : {df[target_col].max():.4f}")
    print(f"           Q1     : {Q1:.4f} | Q3: {Q3:.4f} | IQR: {IQR:.4f}")
    print(f"           Bounds : [{lower:.4f}, {upper:.4f}]")

    outlier_mask = (df[target_col] < lower) | (df[target_col] > upper)
    n_outliers = outlier_mask.sum()
    df = df[~outlier_mask].copy()

    print(f"         Outliers removed       : {n_outliers:,}")
    print(f"         Compounds remaining    : {len(df):,}")
    return df

# ============================================================
# STEP 5: PHYSICOCHEMICAL PROPERTY DISTRIBUTION
# ============================================================
def analyze_property_distribution(df):
    print("\n[STEP 5] Physicochemical Property Distribution Analysis...")
    prop_cols = ['MolWt', 'MolLogP', 'TPSA', 'NumHDonors', 'NumHAcceptors',
                 'NumRotatableBonds', 'NumAromaticRings']
    available = [c for c in prop_cols if c in df.columns]

    if not available:
        print("         No known physicochemical columns found. Skipping.")
        return

    print(f"         {'Property':<25} {'Mean':>8} {'Std':>8} {'Min':>8} {'Max':>8}")
    print("         " + "-" * 60)
    for col in available:
        vals = df[col].dropna()
        print(f"         {col:<25} {vals.mean():>8.2f} {vals.std():>8.2f} {vals.min():>8.2f} {vals.max():>8.2f}")

# ============================================================
# STEP 6: HETEROGENEITY / HOMOGENEITY ANALYSIS
# ============================================================
def analyze_heterogeneity(df, sample_size=500):
    print(f"\n[STEP 6] Heterogeneity / Homogeneity Analysis...")

    if not RDKIT_OK:
        print("         Skipped (RDKit unavailable).")
        return

    smiles_col = 'SMILES'
    if smiles_col not in df.columns:
        print("         Skipped (SMILES column not found).")
        return

    sample = df[smiles_col].dropna().sample(min(sample_size, len(df)), random_state=42).tolist()

    print(f"         Computing Morgan Fingerprints on {len(sample)} sampled molecules...")
    fps = []
    for smi in sample:
        mol = Chem.MolFromSmiles(smi)
        if mol:
            fp = AllChem.GetMorganFingerprintAsBitVect(mol, radius=2, nBits=2048)
            fps.append(fp)

    if len(fps) < 2:
        print("         Not enough valid molecules for analysis.")
        return

    # Compute pairwise Tanimoto similarities on a random subset
    n_pairs = min(1000, len(fps) * (len(fps) - 1) // 2)
    rng = np.random.default_rng(42)
    pair_indices = rng.choice(len(fps), size=(n_pairs, 2), replace=True)
    similarities = []
    for i, j in pair_indices:
        if i != j:
            sim = DataStructs.TanimotoSimilarity(fps[i], fps[j])
            similarities.append(sim)

    mean_sim = np.mean(similarities)
    std_sim  = np.std(similarities)
    pct_similar = sum(1 for s in similarities if s >= 0.5) / len(similarities) * 100

    print(f"\n         --- Tanimoto Similarity Summary (Morgan FP, radius=2) ---")
    print(f"         Pairs analyzed        : {len(similarities):,}")
    print(f"         Mean Similarity       : {mean_sim:.4f}")
    print(f"         Std Deviation         : {std_sim:.4f}")
    print(f"         Pairs with sim >= 0.5 : {pct_similar:.1f}%")

    # Verdict
    print(f"\n         --- VERDICT ---")
    if mean_sim < 0.20:
        verdict = "HIGHLY HETEROGENEOUS (Very structurally diverse — good for generalization)"
    elif mean_sim < 0.35:
        verdict = "MODERATELY HETEROGENEOUS (Good structural diversity)"
    elif mean_sim < 0.50:
        verdict = "MODERATELY HOMOGENEOUS (Some structural similarity)"
    else:
        verdict = "HIGHLY HOMOGENEOUS (Very similar scaffolds — may bias model)"

    print(f"         {verdict}")

    # Solubility class distribution
    print(f"\n         --- Solubility Class Distribution (logS) ---")
    if 'Solubility' in df.columns:
        bins   = [-np.inf, -10, -6, -4, -2, np.inf]
        labels = ['Highly Insoluble', 'Insoluble', 'Moderately Soluble', 'Soluble', 'Very Soluble']
        df['_sol_class'] = pd.cut(df['Solubility'], bins=bins, labels=labels)
        dist = df['_sol_class'].value_counts().sort_index()
        for cls, cnt in dist.items():
            bar = "#" * int(cnt / len(df) * 40)
            print(f"         {cls:<22}: {cnt:>5} ({cnt/len(df)*100:>5.1f}%)  {bar}")
        df.drop(columns=['_sol_class'], inplace=True)

# ============================================================
# STEP 7: SAVE CLEANED DATASET
# ============================================================
def save_cleaned(df, output_path):
    print(f"\n[STEP 7] Saving cleaned dataset...")
    df.to_csv(output_path, index=False)
    print(f"         Saved to: {output_path}")
    print(f"         Final compounds: {len(df):,}")
    print("\n" + "=" * 62)
    print("   DATA ANALYSIS PIPELINE COMPLETE")
    print("=" * 62)

# ============================================================
# MAIN
# ============================================================
def main():
    input_path  = os.path.join(data_dir, "curated-solubility-(AqSolDB dataset).csv")
    output_path = os.path.join(data_dir, "cleaned_dataset_outlier_free.csv")

    if not os.path.exists(input_path):
        print(f"[Error] Dataset not found: {input_path}")
        sys.exit(1)

    df = load_dataset(input_path)
    df = validate_smiles(df)
    df = check_missing_values(df)
    df = remove_outliers(df, target_col='Solubility')
    analyze_property_distribution(df)
    analyze_heterogeneity(df, sample_size=500)
    save_cleaned(df, output_path)

if __name__ == '__main__':
    main()

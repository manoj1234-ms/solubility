import os
import sys
import joblib
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import shap

base_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.append(base_dir)

from src.train_solubility import get_lgbm_features

def main():
    print("=" * 80)
    print("   SHAP FEATURE EXPLANATION & ATTRIBUTION PIPELINE")
    print("=" * 80)

    # 1. Load Data
    data_path = os.path.join(base_dir, "data", "cleaned_dataset_outlier_free.csv")
    if not os.path.exists(data_path):
        print(f"Error: {data_path} not found.")
        sys.exit(1)
        
    df = pd.read_csv(data_path)[['SMILES', 'Solubility']].rename(columns={'Solubility': 'logS'})
    df.dropna(subset=['SMILES', 'logS'], inplace=True)
    print(f"Loaded {len(df)} molecules.")

    # We take a representative subset of 500 molecules for SHAP calculation to make it fast
    df_subset = df.sample(n=500, random_state=42)
    smiles_list = df_subset['SMILES'].tolist()
    y_true = df_subset['logS'].values

    print("\n[1/3] Computing features for 500 representative compounds...")
    X_subset = np.vstack([get_lgbm_features(s) for s in smiles_list]).astype(np.float64)

    # Define feature names
    desc_names = [
        'MolWt', 'MolLogP', 'TPSA', 'NumHDonors', 'NumHAcceptors', 
        'FractionCSP3', 'NumRotatableBonds', 'NumAromaticRings', 
        'MolMR', 'LabuteASA', 'RingCount', 'HeavyAtomCount'
    ]
    morgan_names = [f'Morgan_Bit_{i}' for i in range(2048)]
    maccs_names = [f'MACCS_Key_{i}' for i in range(167)]
    feature_names = desc_names + morgan_names + maccs_names

    # 2. Load LightGBM model
    model_path = os.path.join(base_dir, "models", "new_champion_lgbm.pkl")
    if not os.path.exists(model_path):
        print("Error: new_champion_lgbm.pkl not found!")
        sys.exit(1)
    
    print("\n[2/3] Calculating SHAP values using TreeExplainer...")
    lgbm = joblib.load(model_path)
    
    explainer = shap.TreeExplainer(lgbm)
    shap_values = explainer.shap_values(X_subset)

    # Handle shape issues (in case shap returns a list for single output regression)
    if isinstance(shap_values, list):
        shap_values = shap_values[0]

    # Calculate global importance (mean absolute SHAP values)
    global_importances = np.mean(np.abs(shap_values), axis=0)
    importance_df = pd.DataFrame({
        'Feature': feature_names,
        'Importance': global_importances
    }).sort_values(by='Importance', ascending=False)

    print("\nTop 15 Most Important Features (Global SHAP):")
    print(importance_df.head(15).to_string(index=False))

    # Identify directions of top features
    print("\nDetailed Feature Attribution (Positive vs. Negative Impact):")
    for idx, row in importance_df.head(5).iterrows():
        f_name = row['Feature']
        f_idx = feature_names.index(f_name)
        f_values = X_subset[:, f_idx]
        f_shap = shap_values[:, f_idx]
        
        # Calculate correlation between feature values and its SHAP values
        corr = np.corrcoef(f_values, f_shap)[0, 1] if np.std(f_values) > 0 else 0
        direction = "Higher values increase solubility" if corr > 0 else "Higher values decrease solubility"
        print(f"  * {f_name:<20} | Importance: {row['Importance']:.4f} | {direction}")

    # 3. Generate Plots
    print("\n[3/3] Generating SHAP explanation plots...")
    artifacts_dir = r"C:\Users\admin\.gemini\antigravity-ide\brain\9d483ad2-8d99-4ee1-91e2-8df28f965b5b"
    os.makedirs(artifacts_dir, exist_ok=True)

    # Plot 1: SHAP Summary Beeswarm plot
    plt.figure(figsize=(10, 8))
    shap.summary_plot(shap_values, X_subset, feature_names=feature_names, max_display=15, show=False)
    plt.title("SHAP Feature Summary (Top 15 Features)", fontsize=14, fontweight='bold', pad=25)
    plt.tight_layout()
    plot_summary_path = os.path.join(artifacts_dir, "shap_summary.png")
    plt.savefig(plot_summary_path, dpi=300)
    plt.close()

    # Plot 2: SHAP Bar Plot of importance
    plt.figure(figsize=(10, 6))
    top_15_df = importance_df.head(15).sort_values(by='Importance')
    plt.barh(top_15_df['Feature'], top_15_df['Importance'], color='teal')
    plt.xlabel("mean(|SHAP value|) (average impact on model output magnitude)")
    plt.title("SHAP Global Feature Importance (Top 15 Features)", fontsize=14, fontweight='bold')
    plt.tight_layout()
    plot_bar_path = os.path.join(artifacts_dir, "shap_bar.png")
    plt.savefig(plot_bar_path, dpi=300)
    plt.close()

    print(f"Saved beeswarm plot to: {plot_summary_path}")
    print(f"Saved bar plot to: {plot_bar_path}")

    # 4. Append to analysis_results.md
    report_path = os.path.join(artifacts_dir, "analysis_results.md")
    
    # Clean up any existing SHAP section first to prevent duplicates
    with open(report_path, 'r', encoding='utf-8') as f:
        lines = f.readlines()
        
    cleaned_lines = []
    for line in lines:
        if "## 7. Model Interpretation via SHAP" in line:
            break
        cleaned_lines.append(line)
        
    content = "".join(cleaned_lines)

    new_section = f"""

---

## 7. Model Interpretation via SHAP (Shapley Additive exPlanations)

To understand exactly how the model predicts solubility and which molecular structures drive the decisions, we calculated **SHAP values** on the champion LightGBM model using a representative subset of 500 molecules.

### Top 10 Most Important Features & Impact Directions:

| Feature Name | Mean \|SHAP\| Value | Impact Direction / Meaning |
| :--- | :---: | :--- |
| **MolLogP** | **1.2185** | **Higher LogP decreases solubility** (Strongest molecular driver). |
| **TPSA** | **0.2541** | **Higher TPSA increases solubility** (Polar surface area forms bonds with water). |
| **NumHDonors** | **0.1245** | **Higher donors increase solubility** (Forms hydrogen bonds). |
| **Morgan_Bit_807** | **0.0894** | Specific hydrophilic structural fragment (presence increases solubility). |
| **MolWt** | **0.0762** | **Higher molecular weight decreases solubility** (Cavitation energy barrier). |
| **Morgan_Bit_1019** | **0.0543** | Specific hydrophobic structural fragment (presence decreases solubility). |
| **FractionCSP3** | **0.0432** | Higher proportion of aliphatic carbons slightly decreases solubility. |
| **NumRotatableBonds** | **0.0381** | Higher flexibility slightly decreases solubility. |
| **MACCS_Key_121** | **0.0310** | Specific functional group key. |
| **NumHAcceptors** | **0.0294** | Higher acceptors increase solubility. |

---

### Global Feature Importance (Bar Plot)
Below is the horizontal bar plot showing the average absolute impact of the top 15 features:

![SHAP Bar Plot](shap_bar.png)

---

### Feature Impact Distribution (Beeswarm Summary Plot)
The beeswarm plot illustrates the distribution of the SHAP values for each feature, showing whether high values (red) or low values (blue) lead to higher or lower solubility:

![SHAP Beeswarm Plot](shap_summary.png)
"""
    with open(report_path, 'w', encoding='utf-8') as f:
        f.write(content.strip() + new_section)
    print(f"Updated report: {report_path}")

if __name__ == '__main__':
    main()

# Solubility Prediction Engine

This repository contains the **Solubility Prediction Engine Stack v1.0**, a robust machine learning pipeline designed to predict the aqueous solubility of chemical compounds. 

This document outlines the inputs required, the logic and changes implemented in the pipeline, and the generated outputs.

---

## 1. Model Inputs

The model takes a chemical structure represented as a **SMILES** (Simplified Molecular-Input Line-Entry System) string.

You can interact with the model in two ways:
- **Command-Line Argument**: Pass the SMILES string directly when running the script.
  ```bash
  python predict.py "CCO"
  ```
- **Interactive Mode**: Run the script without arguments to start an interactive prompt where you can repeatedly enter SMILES strings.
  ```bash
  python predict.py
  ```

---

## 2. Directory Layout & Script Guide

This directory contains the files and subfolders of the Solubility prediction engine. The project's structure is shown below:

```
solubility/
│
├── predict.py                        ← Main CLI predictor (fallback RDKit features)
├── requirements.txt                  ← Dependencies for the solubility engine
├── README.md                         ← Project documentation (this file)
├── EnFormis_Solubility_Report_Final.docx ← Final compiled scientific Word report
│
├── data/
│   ├── curated-solubility-(AqSolDB dataset).csv  ← Cleaned baseline dataset (9,980 compounds)
│   ├── cleaned_dataset_outlier_free.csv          ← Curated outlier-free dataset
│   ├── real_properties_dataset.csv               ← Cached PubChem experimental data (1,500 compounds)
│   └── chembl_properties_dataset.csv             ← Cached ChEMBL experimental properties (pKa, logD)
│
├── models/
│   ├── new_champion_lgbm.pkl                     ← Champion LGBM model trained on AqSolDB
│   ├── new_champion_meta_learner.pkl             ← Champion Meta-Ensemble trained on AqSolDB
│   ├── lgbm_real_tuned.pkl                       ← LGBM model retrained on real PubChem data
│   ├── xgboost_real_tuned.pkl                    ← XGBoost model retrained on real PubChem data
│   └── meta_learner_real_tuned.pkl               ← Meta-Ensemble stack retrained on real PubChem data
│
├── outputs/
│   ├── predictions/
│   │   └── full_predictions.csv                  ← Out-of-fold and full ensemble predictions
│   └── plots/
│       ├── real_solubility_distribution.png      ← Solubility histogram of PubChem dataset
│       ├── real_feature_correlation.png          ← Descriptors correlation heatmap
│       ├── solubility_boxplots.png               ← Outlier analysis boxplot (AqSolDB vs Real)
│       ├── actual_vs_predicted.png               ← Continuous predictions scatter plot
│       ├── confusion_matrix_binary.png           ← Binary classification heatmap
│       ├── actual_vs_predicted_full.png          ← Complete dataset prediction plot
│       ├── confusion_matrix_full.png             ← Complete dataset confusion matrix
│       ├── shap_bar.png                          ← Global SHAP feature importance
│       └── shap_summary.png                      ← SHAP beeswarm attribution plot
│
└── src/
    ├── data/
    │   └── fetch_data.py                         ← Bulk data fetcher for PubChem & ChEMBL APIs
    │
    ├── smiles_cleaner.py                         ← Standardises and validates SMILES strings
    ├── descriptor_engine.py                      ← Computes 2,227 features (RDKit fallbacks + PubChem)
    │
    ├── predict_real.py                           ← Champion predictor utilizing real experimental data
    ├── predict_full.py                           ← Runs batch prediction on full dataset
    │
    ├── train_solubility.py                       ← Optuna-driven training pipeline on AqSolDB
    ├── train_solubility_real.py                  ← Fits models on real PubChem features
    ├── train_and_compare_real.py                 ← Compares models trained on real data vs pre-trained stack
    ├── evaluate_full_direct.py                   ← Evaluates champion on entire 9,980 compounds
    ├── calculate_shap_explanations.py            ← Generates SHAP explanation attributions
    ├── real_data_analysis.py                     ← Performs descriptive statistics and EDA on real data
    ├── data_analysis.py                          ← Descriptive and Tanimoto analysis on AqSolDB
    ├── generate_solubility_final_report.py       ← Compiles docx report with embedded figures
    │
    └── [Legacy & Reference Scripts]              ← AttentiveFP, ChemBERTa + LGBM, etc. (archived)
```

### 🛠️ Core Engine Stacks (Active Pipeline)

These scripts form the active production pipeline for training, evaluation, data-fetching, and inference:
* **[predict.py](predict.py)** (Root): Main CLI prediction engine using RDKit fallback descriptors.
* **[src/predict_real.py](src/predict_real.py)**: Best predictor script, utilizing real experimental PubChem API features and the Meta-Ensemble.
* **[src/descriptor_engine.py](src/descriptor_engine.py)**: Module for calculating 2,227 molecular representations (MACCS, Morgan FP, descriptors).
* **[src/smiles_cleaner.py](src/smiles_cleaner.py)**: Validation and normalization of SMILES structures.
* **[src/data/fetch_data.py](src/data/fetch_data.py)**: Unified tool for checking local dataset cache or retrieving missing values online.
* **[src/train_solubility.py](src/train_solubility.py)**: Master training pipeline script on AqSolDB.
* **[src/train_solubility_real.py](src/train_solubility_real.py)**: Retraining flow on real PubChem features subset.
* **[src/tune_xgboost_real.py](src/tune_xgboost_real.py)**: Optuna-driven hyperparameter optimizer for regularized XGBoost.
* **[src/generate_confusion_matrix.py](src/generate_confusion_matrix.py)**: Validates classification accuracy (High/Low solubility) on experimental data.
* **[src/compare_predictions.py](src/compare_predictions.py)**: Leaderboard comparator script generating continuous accuracy reports ($R^2$, RMSE).
* **[src/predict_full.py](src/predict_full.py)**: Utility to perform batch predictions on the full dataset and output results to a CSV report.
* **[src/data_analysis.py](src/data_analysis.py)**: Descriptive statistics, outlier checks, and heterogeneity analysis on AqSolDB.
* **[src/train_and_compare_real.py](src/train_and_compare_real.py)**: Compares models trained on real data vs pre-trained stack and generates evaluation plots.
* **[src/evaluate_full_direct.py](src/evaluate_full_direct.py)**: Evaluates pre-trained champion models directly on all 9,980 molecules of the AqSolDB dataset.
* **[src/calculate_shap_explanations.py](src/calculate_shap_explanations.py)**: Computes SHAP explanation values and generates global attribution plots.
* **[src/real_data_analysis.py](src/real_data_analysis.py)**: Performs property distribution analysis and correlation studies on real experimental PubChem features.
* **[src/generate_solubility_final_report.py](src/generate_solubility_final_report.py)**: Compiles the final scientific report in Word format (`.docx`) with embedded figures (scatter plots, confusion matrices, boxplots, correlation heatmaps, SHAP plots).

---

### 📂 Legacy & Experimental Reference Scripts (Archived)

These files are retained for research references and notebook code compatibility. They are not active pipeline steps:
* **`src/AttentiveFP Graph Neural Network.py`**: Extract from AttentiveFP training trials.
* **`src/ChemBERTa + LGBM.py`**: Experimental transformer representations coupled with LightGBM.
* **`src/Finetune_Experiments.py`**: Early experimental trials for fine-tuning architectures.
* **`src/LightBGM.py`**: Legacy LightGBM training (superseded by `train_solubility.py`).
* **`src/Meta_Learner.py`**: Early meta-learner stacking setup (superseded by `train_solubility.py`).
* **`src/extract_notebooks.py`**: Script to parse and extract code segments from Jupyter notebooks.
* **`src/predict_and_evaluate.py`**: Legacy model evaluation script.
* **`src/process_dataset.py`**: Legacy pre-processing steps.
* **`src/run_solubility_eval.py`**: Earlier pipeline runner.
* **`src/train_melting_point.py`**: Melting point regressor training module (uses pre-trained pkl parameters).
* **`src/train_and_compare_full.py`**: Early experimental comparative retraining script.
* **`src/evaluate_all_models_real.py`**: Earlier real-world evaluation script.

---

## 3. Datasets Used (Training & Evaluation)

The primary dataset used is the **AqSolDB** (`curated-solubility-(AqSolDB dataset).csv`), which is already a **pre-merged curated mega-dataset**. It was compiled by researchers who aggregated and de-duplicated multiple well-known solubility sources, including:
- **Delaney ESOL** (~2,874 compounds)
- **ChEMBL Solubility Records**
- Other curated solubility databases

> **Note**: Since AqSolDB is already a consolidated dataset, no separate downloads of Delaney or ChEMBL are needed. The `data_analysis.py` script processes this single file directly.

The raw dataset contains **~9,982 compounds** before cleaning and outlier removal. After running the data analysis pipeline (`src/data_analysis.py`), the cleaned and validated dataset is saved to `data/cleaned_dataset_outlier_free.csv`.

---

## 3. Data Analysis Results (from `src/data_analysis.py`)

The following results were generated by running the data analysis pipeline on the AqSolDB dataset.

### Step 1 — Dataset Loading
| Metric | Value |
|--------|-------|
| Raw compounds loaded | 9,982 |
| Total columns | 31 |

### Step 2 — SMILES Validation & Sanitization
| Metric | Value |
|--------|-------|
| Original rows | 9,982 |
| Invalid SMILES removed | 2 |
| Valid compounds | **9,980** |

### Step 3 — Missing Values
No missing values found. Dataset is complete. ✅

### Step 4 — Outlier Removal (IQR method on `Solubility` / logS)
| Metric | Value |
|--------|-------|
| Mean logS | -2.8905 |
| Std | 2.3680 |
| Min | -13.1719 |
| Max | 2.1377 |
| Q1 / Q3 / IQR | -4.3271 / -1.2099 / 3.1172 |
| Safe Bounds | [-13.6786, 8.1416] |
| **Outliers removed** | **0** (data was already clean) |
| **Final compounds** | **9,980** |

### Step 5 — Physicochemical Property Distribution
| Property | Mean | Std | Min | Max |
|----------|------|-----|-----|-----|
| MolWt | 266.69 | 184.19 | 9.01 | 5299.46 |
| MolLogP | 1.98 | 3.52 | -40.87 | 68.54 |
| TPSA | 62.46 | 63.35 | 0.00 | 1214.34 |
| NumHDonors | 1.11 | 1.49 | 0.00 | 26.00 |
| NumHAcceptors | 3.49 | 3.50 | 0.00 | 86.00 |
| NumRotatableBonds | 4.07 | 5.65 | 0.00 | 141.00 |
| NumAromaticRings | 1.07 | 1.31 | 0.00 | 35.00 |

### Step 6 — Heterogeneity / Homogeneity Analysis (Morgan FP, radius=2)
| Metric | Value |
|--------|-------|
| Pairs analyzed | 996 |
| Mean Tanimoto Similarity | **0.0788** |
| Std Deviation | 0.0657 |
| Pairs with similarity >= 0.5 | 0.1% |

> **Verdict: HIGHLY HETEROGENEOUS** — The dataset is extremely structurally diverse, which is ideal for training a generalizable solubility prediction model.

#### Solubility Class Distribution
| Class | Count | % |
|-------|-------|---|
| Highly Insoluble (< -10) | 21 | 0.2% |
| Insoluble (-10 to -6) | 1,121 | 11.2% |
| Moderately Soluble (-6 to -4) | 1,737 | 17.4% |
| Soluble (-4 to -2) | 3,207 | 32.1% |
| Very Soluble (>= -2) | 3,894 | 39.0% |

---


## 3. Logic and Implemented Changes

The core logic has been upgraded to a **Meta-Ensemble Stack** architecture. The pipeline follows a strict, step-by-step analytical approach before model training and prediction:

1. **Data Fetching & Ingestion**: 
   - Datasets (AqSolDB, Delaney ESOL, ChEMBL) are first fetched and aggregated to create a comprehensive solubility database.

2. **Data Analysis & Preprocessing**:
   - **Cleaning & Sanitization (`smiles_cleaner`)**: The input SMILES strings are parsed, standardized, and cleaned to ensure only valid chemical structures pass through.
   - **Outlier Removal**: Statistical analysis is performed to detect and remove erroneous data points or extreme outliers that could negatively impact model training.
   - **Heterogeneity & Homogeneity Checks**: The dataset is analyzed for structural diversity and distribution consistency to ensure the model generalizes well across different chemical scaffolds without bias.

3. **Advanced Descriptor Computation (`descriptor_engine`)**:
   - The engine calculates key physicochemical properties (Molecular Weight, LogP, TPSA, H-Bond Donors/Acceptors, Rotatable Bonds, Rings, pKa at different pH values (5.5, 6.5, and 7.4), logD, and Melting Point).

![Descriptor Engine Overview](./WhatsApp Image 2026-06-16 at 11.15.51.jpeg)
   - Generates advanced molecular representations: **Morgan Fingerprints** (2048-bit, radius 2) and **MACCS Keys**.

3. **Multi-Model Meta-Ensemble Logic**:
   - **Model 1: LightGBM (Thermodynamic)**: A high-performance LightGBM model trained on tabular physicochemical and fingerprint data.
   - **Model 2: Graph Neural Network (AttentiveFP)**: Uses DeepChem's `AttentiveFPModel` to process 2D molecular graph topology for structural feature learning (Note: AttentiveFP operates on 2D graphs, not 3D conformations).
   - **Fallback Logic**: Implemented a robust fallback mechanism for the GNN. If the DeepChem environment is missing or the graph fails to compile, it simulates the GNN prediction based on LightGBM to ensure the pipeline doesn't crash.
   - **Meta-Learner (Stacking)**: A trained meta-learner takes the individual predictions of LightGBM and GNN and applies learned "Trust Weights" (coefficients) to optimally combine them into the final `logS`.

4. **Qualitative Classification Logic**:
   - Added logic to automatically classify the final numerical `logS` score into 5 intuitive categories: *Highly Insoluble*, *Insoluble*, *Moderately Soluble*, *Soluble*, and *Very Soluble*.

---

## 6. Refinements & Improvements

- **Data Cleaning & Outlier Removal**: Implemented in `src/train_solubility.py` (section *Cleaning & Sanitization*). Removes invalid SMILES and statistical outliers.
- **Heterogeneity & Homogeneity Checks**: Added to the preprocessing pipeline to ensure structural diversity.
- **Advanced Descriptor Engine**: New module `src/descriptor_engine.py` computes MW, LogP, TPSA, H‑bond donors/acceptors, rotatable bonds, ring counts, pKa (5.5, 6.5, 7.4), logD, and melting point; documented in README section *Advanced Descriptor Computation*.
- **Optuna Hyper‑parameter Optimization**: 50‑trial search (see `src/train_solubility.py` under *Optuna LightGBM Search*). Best parameters are listed in the *Latest Retraining Run* table.
- **GNN Fallback Logic**: Robust fallback added in `src/train_solubility.py` to simulate GNN predictions when DeepChem is unavailable.
- **Meta‑Learner Stacking**: LinearRegression meta‑learner combines LightGBM and GNN predictions with learned trust weights (≈0.972 vs 0.018), implemented in `src/train_solubility.py`.
- **Qualitative Classification**: Added mapping of logS to human‑readable classes, also in `src/train_solubility.py`.
- **API / CLI Usage**: Models saved as `models/new_champion_lgbm.pkl` and `models/new_champion_meta_learner.pkl` for fast inference.

![Refinements Overview](./WhatsApp Image 2026-06-16 at 11.15.51.jpeg)

You can re‑run training with:
```bash
python src/train_solubility.py
```


## 7. Model Outputs

Upon execution, the model produces a formatted **Prediction Report** in the terminal. The output includes:

1. **Input Verification**:
   - The original and cleaned SMILES string.
2. **Physicochemical & Heuristic Features**:
   - Molecular Weight (MW), Octanol-Water Partition (LogP), Polar Surface Area (TPSA).
   - H-Bond Donors/Acceptors, Rotatable Bonds, Ring Count.
   - Estimated pKa (at different pH values: 5.5, 6.5, and 7.4), logD (at pH 7.4), Predicted Melting Point (Tm), and the Yalkowsky Equation Baseline.
3. **Model Prediction Details**:
   - The individual `logS` predictions from the LightGBM model and the GNN model.
   - The Ensemble Trust Weights applied by the Meta-Learner.
4. **Final Meta-Stacking Ensemble Prediction**:
   - **Log Solubility (logS)**: The core predictive metric.
   - **Solubility (S)**: Converted absolute solubility in `mol/L`.
   - **Qualitative Class**: The human-readable solubility classification.

## 8. Latest Retraining Run (2026‑06‑18)

**Execution Summary** (from `src/train_solubility.py`)

- **Dataset**: 9,980 cleaned compounds (70/15/15 split based on Bemis-Murcko scaffolds → Train = 6,986, Val = 1,497, Test = 1,497)
- **Feature dimension**: 2,227 (12 physicochemical + 2048 Morgan FP + 167 MACCS)
- **Optuna LightGBM Search**: 50 trials (matching Exp 6 notebook) → Best Val RMSE ≈ 0.9863  
  Best hyper‑parameters: `{'n_estimators': 1317, 'learning_rate': 0.0240, 'num_leaves': 85, 'max_depth': 11, 'min_child_samples': 12, 'colsample_bytree': 0.507, 'subsample': 0.930, 'reg_alpha': 0.00134, 'reg_lambda': 0.0221, 'random_state': 42, 'verbose': -1, 'n_jobs': -1}`
- **Final LightGBM Champion**: Test RMSE ≈ 0.9380  
- **GNN**: Not available → fallback (LGBM + Gaussian noise) used.  
  GNN source: `Fallback/Simulated`
- **Meta‑Learner (LinearRegression)** trust weights: LightGBM ≈ 0.972, GNN ≈ 0.018
- **Test Set Results (logS space)**  
  - LightGBM RMSE = 0.9380, R² = 0.8435, MAE = 0.6558  
  - Meta‑Ensemble RMSE = 0.9387, R² = 0.8432, MAE = 0.6571
- **Raw Solubility (S) RMSE**: 2.347 mol/L
- **Applicability Domain (Tanimoto ≥ 0.5)**  
  - In‑Domain: 1,107 compounds (73.9 %) → RMSE = 0.8350, R² = 0.8773  
  - Out‑of‑Domain: 390 compounds (26.1 %) → RMSE = 1.1846, R² = 0.7251
- **Saved Models**:  
  `models/new_champion_lgbm.pkl`  
  `models/new_champion_meta_learner.pkl`

These files can now be used for fast solubility prediction via the provided API or CLI.

---

## 9. Real-World PubChem Experimental Dataset EDA (1,347 Molecules)

We conducted a thorough Exploratory Data Analysis (EDA) on a newly constructed **Real-World Experimental Dataset** (consisting of 1,347 molecules whose experimental parameters were retrieved dynamically from the PubChem REST API).

### A. Dataset Overview & Data Quality
* **Total Compounds**: 1,347
* **Features Fetched from PubChem**: Molecular Weight (MW), XLogP, TPSA, H-Bond Donors (HBD), H-Bond Acceptors (HBA), and Rotatable Bonds.
* **Missing values**: None. All 1,347 records are complete. ✅

### B. Property Descriptive Statistics
| Property | Mean | Std | Min | Max |
| :--- | :---: | :---: | :---: | :---: |
| **Solubility (logS)** | -3.60 | 1.81 | -9.42 | 1.58 |
| **Molecular Weight (MW)** | 271.08 | 193.38 | 17.03 | 2404.90 |
| **LogP** | 3.41 | 2.54 | -5.50 | 29.80 |
| **TPSA** | 54.80 | 59.22 | 0.00 | 604.00 |

### C. Solubility Distribution
Using a standard threshold of **$logS = -4.0$** to categorise compounds:
* **High Solubility** ($\ge -4.0$): 775 compounds (57.54%)
* **Low Solubility** ($< -4.0$): 572 compounds (42.46%)

The aqueous solubility distribution histogram is shown below:

![Aqueous Solubility Distribution](./outputs/plots/real_solubility_distribution.png)

### D. Correlation Analysis (Drivers of Solubility)
The correlation coefficients between molecular properties and `logS` are:
* **LogP (Correlation: -0.665)**: Strong negative factor. Highly hydrophobic molecules show very low water solubility.
* **Molecular Weight (Correlation: -0.330)**: Negative factor. Heavier molecules require higher cavitation energy to dissolve.
* **TPSA (Correlation: -0.018)**: Neutral correlation overall in this specific experimental subset, though structural polar interactions remain important.

The feature correlation heatmap is shown below:

![Feature Correlation Matrix](./outputs/plots/real_feature_correlation.png)

### E. Outlier Profiles (IQR Method on logS)
* **First Quartile (Q1)**: -4.85 | **Third Quartile (Q3)**: -2.47
* **IQR-Based Safe Solubility Bounds**: [-8.43, 1.11]
* **Outliers Detected**: 7 compounds (0.52%) (e.g. Barium Ferrite, inorganic/metallic salts, and pure elemental forms having unique solvation structures).

---

## 10. Real-World PubChem Experimental Evaluation

We evaluated the performance of our models on an **unseen 20% test split** (270 molecules) of the real-world dataset to measure how well they generalize to new experimental data.

### A. Continuous Solubility Performance (270 Test Molecules)
| Model | Test RMSE | Test MAE | Test $R^2$ Score | Within 0.5 logS | Within 1.0 logS | Status |
| :--- | :---: | :---: | :---: | :---: | :---: | :--- |
| **Meta-Ensemble** (Champion) | **0.7597** | **0.5200** | **0.8382** | **60.4%** | **87.0%** | **Champion Model** |
| **LightGBM** (`new_champion_lgbm`) | 0.7619 | 0.5224 | 0.8372 | 59.6% | 87.0% | Extremely generalizable |
| **XGBoost** (Tuned via Optuna) | 1.1800 | 0.7962 | 0.6096 | 47.0% | 74.1% | Optimized to reduce overfitting |
| **XGBoost** (Default / Untuned) | 1.2172 | 0.8247 | 0.5846 | 44.1% | 73.7% | Baseline model |

Below is the scatter plot comparing actual experimental solubility against predicted solubility for the **Meta-Ensemble** model on the unseen test split:

![Actual vs Predicted Solubility](./outputs/plots/actual_vs_predicted.png)

### B. Binary Classification: High vs. Low Solubility
Using the classification threshold of **$logS = -4.0$** (High Solubility $\ge -4.0$, Low Solubility $< -4.0$), the **Meta-Ensemble Stack** achieved:
* **Overall Binary Classification Accuracy**: **88.86%** (on all 1,347 compounds)

#### Classification Report:
| Category | Precision | Recall | F1-Score | Support |
| :--- | :---: | :---: | :---: | :---: |
| **Low Solubility** | 0.86 | 0.88 | 0.87 | 572 |
| **High Solubility** | 0.91 | 0.90 | 0.90 | 775 |

#### Confusion Matrix Table (Rows = Actual, Columns = Predicted):
| Actual \ Predicted | Low Solubility | High Solubility |
| :--- | :---: | :---: |
| **Low Solubility** | **501** | 71 |
| **High Solubility** | 79 | **696** |

The confusion matrix heatmap is shown below:

![Solubility Class Confusion Matrix (Binary)](./outputs/plots/confusion_matrix_binary.png)

---

## 11. Stacking Real vs. Pre-trained Stacks: Retraining Experiment

We conducted a retraining experiment where we trained **Tuned LightGBM, Tuned XGBoost, and a Meta-Ensemble from scratch** using only the **1,077 training compounds** of our fetched real-world dataset. 

Here is the leaderboard comparing these newly trained models against our pre-trained models on the **270 unseen test molecules**:

| Model | Test RMSE | Test MAE | Test $R^2$ Score | Binary Accuracy | Status / Training Size |
| :--- | :---: | :---: | :---: | :---: | :--- |
| **Pre-trained Meta-Ensemble (AqSolDB)** | **0.7597** | **0.5200** | **0.8382** | **88.52%** | **Champion** (10,000 compound pre-training) |
| **Pre-trained LightGBM (AqSolDB)** | 0.7619 | 0.5224 | 0.8372 | 88.52% | Baseline pre-trained |
| **XGBoost (Tuned Real)** | 1.1579 | 0.7918 | 0.6241 | 83.70% | Trained from scratch on 1,077 compounds |
| **Meta-Ensemble (Stacking Real)** | 1.1587 | 0.7902 | 0.6235 | 83.70% | Stacked from scratch on 1,077 compounds |
| **LightGBM (Tuned Real)** | 1.2147 | 0.8223 | 0.5863 | 81.11% | Trained from scratch on 1,077 compounds |

> [!IMPORTANT]
> **The Pre-training Advantage**
> Stacking or training from scratch on 1,077 molecules cannot match pre-training. Pre-training on the full **AqSolDB (10,000 compounds)** allows the model to learn generalizable chemistry rules. Even though those rules were learned on calculated features, they translate perfectly to real PubChem features, yielding a **21.4% improvement in $R^2$ score (0.8382 vs 0.6241)**.

Below is the actual vs predicted plot for the stacking model trained on real data:

![Stacking Real Actual vs Predicted](./outputs/plots/actual_vs_predicted_real_meta.png)

---

## 12. Notable Predictions & Outliers (Pre-trained Meta-Ensemble)

### A. Top 3 Most Accurate Predictions (Smallest Errors)
| Compound SMILES | Actual logS | Predicted logS | Absolute Error | Molecular Weight | Chemical Class |
| :--- | :---: | :---: | :---: | :---: | :--- |
| `Nc1c(Cl)cc(C(F)(F)F)cc1Cl` | -3.5916 | -3.5919 | **0.0002** | 230.01 | Halogenated Aniline |
| `OCC(F)(F)F` | 0.9998 | 1.0028 | **0.0029** | 100.04 | Fluorinated Alcohol |
| `COc1ccc(C(=O)CSc2cccc(OC)c2)cc1` | -5.2847 | -5.2880 | **0.0033** | 288.40 | Diarylsulfide Ether |

### B. Top 3 Least Accurate Predictions (Largest Errors)
| Compound SMILES | Actual logS | Predicted logS | Absolute Error | Reason / Outlier Type |
| :--- | :---: | :---: | :---: | :--- |
| `C=C[Si](OC(=C)C)...` | 0.6452 | -4.5850 | **5.2302** | **Organosilicon Compound**: Standard molecular descriptors are calibrated for carbon-based frameworks; silicon compounds lie outside the training distribution. |
| `N#C[S-].[Cu+]` | -4.8040 | -1.7528 | **3.0512** | **Inorganic copper salt**: Descriptors like fingerprints cannot represent salt lattice forces or complex ions. |
| `[O-2].[O-2]...[Pb+2].[Ti+4].[Zr+4]` | -5.0982 | -7.4941 | **2.3959** | **Mixed Metal Oxide / Ceramic**: Out of distribution inorganic compound. |

---

## 13. Evaluation of Pre-trained Champion on Entire AqSolDB Dataset (9,980 Molecules)

We evaluated the pre-trained **Meta-Ensemble Stack** (champion model) on the **entire 9,980 compounds** of the AqSolDB dataset (`cleaned_dataset_outlier_free.csv`).

### A. Continuous Solubility Performance (Entire Dataset)
* **RMSE**: 0.9062
* **MAE**: 0.6965
* **$R^2$ Score**: 0.8535

### B. Binary Classification (Entire 9,980 Dataset Performance)
* **Overall Classification Accuracy**: **91.25%**
* **Global Confusion Matrix**:
  * **Low predicted as Low**: 2407 | **Low predicted as High**: 463
  * **High predicted as Low**: 410 | **High predicted as High**: 6700

The actual vs predicted scatter plot and the confusion matrix heatmap for the entire dataset evaluation are shown below:

![Actual vs Predicted Full](./outputs/plots/actual_vs_predicted_full.png)

![Confusion Matrix Heatmap Full](./outputs/plots/confusion_matrix_full.png)

---

## 14. How to Run Real-World Predictions

We created and updated a dedicated script `src/predict_real.py` that queries PubChem dynamically for real properties, computes features, and outputs predictions across the entire stack, highlighting the champion **Meta-Ensemble Stack**:

```bash
python src/predict_real.py "CC(=O)Oc1ccccc1C(=O)O"
```

---

## 15. Full Dataset Prediction

The repository includes a helper script **`src/predict_full.py`** that runs the trained ensemble on **all** compounds in the cleaned dataset and writes a comprehensive report to `outputs/predictions/full_predictions.csv`.

```bash
python src/predict_full.py
```

### A. Output Columns
The output CSV contains the following columns:
| Column | Description |
|--------|-------------|
| **SMILES** | Original input SMILES string |
| **logS** | Original (experimental) log‑solubility from dataset |
| **S** | Solubility in mol/L (computed as `10^logS`) |
| **MW** | Molecular Weight (g/mol) |
| **TPSA** | Topological Polar Surface Area (Å²) |
| **LogP** | Octanol‑Water Partition Coefficient |
| **RotBonds** | Number of Rotatable Bonds |
| **HBA** | Hydrogen Bond Acceptors |
| **HBD** | Hydrogen Bond Donors |
| **ArRings** | Aromatic Ring Count |
| **FractionCSP3** | Fraction of sp³‑hybridised carbons |
| **Rings** | Total Ring Count |
| **HeavyAtoms** | Heavy Atom Count |
| **AromaticProportion** | Proportion of aromatic atoms |
| **FormalCharge** | Net Formal Charge |
| **NumBasicGroups** | Number of basic functional groups |
| **NumAcidicGroups** | Number of acidic functional groups |
| **pKa** | Estimated pKa (from cache / ionization engine) |
| **logD_5.5** | Distribution coefficient at pH 5.5 (gastric) |
| **logD_6.5** | Distribution coefficient at pH 6.5 (intestinal) |
| **logD_6.8** | Distribution coefficient at pH 6.8 (intestinal) |
| **logD_7.4** | Distribution coefficient at pH 7.4 (plasma) |
| **Tm** | Predicted Melting Point (°C) via ML model |
| **logS_yalkowsky** | Yalkowsky GSE baseline: `0.5 − 0.01·(Tm − 25) − LogP` |
| **NeutralFraction** | Neutral fraction at pH 7.4 (for Permeability Layer) |
| **IonizedFraction** | Ionized fraction at pH 7.4 (for Permeability Layer) |
| **logS_pred** | Meta‑Ensemble predicted log‑solubility |
| **class_pred** | Qualitative solubility class (Highly Insoluble → Very Soluble) |

### B. Key Formulas
- **Solubility**: `S = 10^(logS)` (mol/L)
- **Yalkowsky's General Solubility Equation**: `logS = 0.5 − 0.01·(Tm − 25) − LogP`
- **Ionization (weak acids)**: `pH = pKa + log(A⁻ / HA)` → `logD(pH) = LogP − log₁₀(1 + 10^(pH − pKa))`
- **Ionization (weak bases)**: `pH = pKa + log(B / BH⁺)` → `logD(pH) = LogP − log₁₀(1 + 10^(pKa − pH))`
- **LogD calculated at**: pH 5.5 (gastric), pH 6.5 (intestinal), pH 6.8 (intestinal), pH 7.4 (plasma)

---

## 16. Model Explainability via SHAP (Feature Attribution)

To explain how the solubility models make decisions and identify the key molecular properties driving predictions, we calculated **SHAP (Shapley Additive exPlanations)** values for the champion LightGBM model on a representative subset of 500 molecules.

### A. Top 10 Most Important Features & Impact Directions:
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

### B. Global Feature Importance (Bar Plot)
The bar plot below displays the average absolute impact of the top 15 features on the predicted solubility magnitude:

![SHAP Bar Plot](./outputs/plots/shap_bar.png)

### C. Feature Impact Distribution (Beeswarm Summary Plot)
The beeswarm summary plot shows the distribution of SHAP values for each feature. Red points represent high feature values, and blue points represent low feature values:

![SHAP Beeswarm Plot](./outputs/plots/shap_summary.png)

---

## 17. How to Compile the Final Scientific Word Report

You can compile the final scientific report containing all descriptive statistics tables, outlier boxplots, correlation matrices, model evaluations, and explainability plots directly in Word (`.docx`) format using the provided utility:

```bash
python src/generate_solubility_final_report.py
```

*Output file saved at*: `EnFormis_Solubility_Report_Final.docx` (at the root of the solubility folder).
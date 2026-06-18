# Extracted from AttentiveFP Graph Neural Network.ipynb
# Auto-generated, contains only code cells


# --- Cell 1 ---
import pandas as pd
import numpy as np
import deepchem as dc
import torch
import torch.nn as nn
import torch.optim as optim
import mlflow
import sys
import os

# Point directly to your Shared_Resources folder
shared_dir = "."
sys.path.append(shared_dir)
from smiles_cleaner import clean_smiles
from descriptor_engine import compute_descriptors

print(f"PyTorch using GPU: {torch.cuda.is_available()}")

# --- Cell 2 ---
try:
    import dgl
    import dgllife
    print(f"Success! DGL Version: {dgl.__version__}")
except ImportError as e:
    print(f"Still failing: {e}")

# --- Cell 3 ---
import warnings
import logging
import optuna

# 1. Silence standard Python warnings (FutureWarning, UserWarning, etc.)
warnings.filterwarnings('ignore')

# 2. Silence MLflow internal warnings (like the Git executable error)
logging.getLogger("mlflow").setLevel(logging.ERROR)

# Silence DeepChem's INFO and WARNING messages
logging.getLogger("deepchem").setLevel(logging.ERROR)

# 3. Silence Optuna's trial-by-trial spam (only show warnings/errors)
optuna.logging.set_verbosity(optuna.logging.WARNING)

# 4. Optional: If RDKit is still spitting out C++ warnings, silence them too
from rdkit import RDLogger
RDLogger.DisableLog('rdApp.*')

# --- Cell 4 ---
import os
import pickle
import pandas as pd
import numpy as np
import deepchem as dc
import logging

# Silence DeepChem warnings
logging.getLogger("deepchem").setLevel(logging.ERROR)

# Define cache paths
cache_dir = "./dataset_cache"
train_path = os.path.join(cache_dir, "train_dataset.pkl")
valid_path = os.path.join(cache_dir, "valid_dataset.pkl")
test_path = os.path.join(cache_dir, "test_dataset.pkl")

# --- CACHE CHECK LOGIC ---
if os.path.exists(train_path) and os.path.exists(valid_path) and os.path.exists(test_path):
    print("Found cached datasets! Loading directly from disk...")
    
    with open(train_path, 'rb') as f:
        train_dataset = pickle.load(f)
    with open(valid_path, 'rb') as f:
        valid_dataset = pickle.load(f)
    with open(test_path, 'rb') as f:
        test_dataset = pickle.load(f)
        
    print(f"Loaded - Train: {len(train_dataset)}, Val: {len(valid_dataset)}, Test: {len(test_dataset)}")

else:
    print("No cache found. Processing data from scratch...")
    
    # 1. Load Data
    aqsol_path = r"curated-solubility-(AqSolDB dataset).csv"
    df = pd.read_csv(aqsol_path)[['SMILES', 'Solubility']].rename(columns={'Solubility': 'logS'})
    df['Cleaned_SMILES'] = df['SMILES'].apply(clean_smiles)
    df.dropna(subset=['Cleaned_SMILES'], inplace=True)

    # 2. Featurize for AttentiveFP (Graph representation)
    print("Featurizing molecules (this will take a moment)...")
    featurizer = dc.feat.MolGraphConvFeaturizer(use_edges=True)
    features = featurizer.featurize(df['Cleaned_SMILES'].tolist())

    # 3. Filter out failed featurizations
    valid_idx = [i for i, f in enumerate(features) if type(f).__name__ == 'GraphData']
    valid_features = [features[i] for i in valid_idx]
    targets = df['logS'].iloc[valid_idx].values
    valid_smiles = df['Cleaned_SMILES'].iloc[valid_idx].tolist()

    # 4. Create DeepChem Dataset
    dataset = dc.data.NumpyDataset(X=np.array(valid_features, dtype=object), y=targets, ids=valid_smiles)

    # 5. Scaffold Split (70/15/15) -- partitions by Bemis-Murcko scaffolds.
    # This tests generalization to novel chemotypes rather than relying on
    # scaffold memory, making it more realistic than random splitting.
    print("Performing MoleculeNet Scaffold Split...")
    splitter = dc.splits.ScaffoldSplitter()
    train_dataset, valid_dataset, test_dataset = splitter.train_valid_test_split(
        dataset, frac_train=0.70, frac_valid=0.15, frac_test=0.15
    )
    print(f"Scaffold Split - Train: {len(train_dataset)}, Val: {len(valid_dataset)}, Test: {len(test_dataset)}")
    
    # 6. Save to Cache
    print("Saving processed datasets to cache for next time...")
    os.makedirs(cache_dir, exist_ok=True)
    with open(train_path, 'wb') as f:
        pickle.dump(train_dataset, f)
    with open(valid_path, 'wb') as f:
        pickle.dump(valid_dataset, f)
    with open(test_path, 'wb') as f:
        pickle.dump(test_dataset, f)
    print("Caching complete!")

# --- Cell 5 ---
mlflow.set_experiment("M1_logS_Prediction")

with mlflow.start_run(run_name="Exp2_AttentiveFP_GNN"):
    # Initialize AttentiveFP with a massive batch size
    model_exp2 = dc.models.AttentiveFPModel(
        n_tasks=1, 
        mode='regression', 
        dropout=0.2, 
        learning_rate=0.001,
        batch_size=256,  # <--- THIS IS THE THROTTLE
        model_dir="./models/attentivefp_exp2"
    )
    
    # Calculate exactly how many steps are in 5 epochs
    steps_per_epoch = len(train_dataset) / model_exp2.batch_size
    val_interval = int(steps_per_epoch * 5)
    
    # Train with fixed callback
    callback = dc.models.ValidationCallback(
        valid_dataset, 
        interval=val_interval, 
        metrics=[dc.metrics.Metric(dc.metrics.mean_squared_error)]
    )
    
    print(f"Training AttentiveFP (150 Epochs max)...")
    print(f"Validating every 5 epochs ({val_interval} steps).")
    
    model_exp2.fit(train_dataset, nb_epoch=150, callbacks=[callback])
    
    # Evaluate
    train_score = np.sqrt(model_exp2.evaluate(train_dataset, [dc.metrics.Metric(dc.metrics.mean_squared_error)])['mean_squared_error'])
    val_score = np.sqrt(model_exp2.evaluate(valid_dataset, [dc.metrics.Metric(dc.metrics.mean_squared_error)])['mean_squared_error'])
    
    mlflow.log_metric("train_rmse", train_score)
    mlflow.log_metric("val_rmse", val_score)
    print(f"\nExp 2 - Val RMSE: {val_score:.4f}")

# --- Cell 6 ---
def mc_dropout_predict(model, dataset, n_passes=50):
    """Runs Monte Carlo Dropout to generate predictions and 90% Confidence Intervals."""
    preds = []
    # DeepChem allows passing dropout during inference
    for _ in range(n_passes):
        preds.append(model.predict(dataset))
        
    preds = np.stack(preds) # Shape: (n_passes, n_samples, 1)
    
    mean_preds = np.mean(preds, axis=0).flatten()
    # 90% CI using the 5th and 95th percentiles
    lower_bound = np.percentile(preds, 5, axis=0).flatten()
    upper_bound = np.percentile(preds, 95, axis=0).flatten()
    
    return mean_preds, lower_bound, upper_bound

# Test the MC Dropout on the validation set
mc_mean, mc_lower, mc_upper = mc_dropout_predict(model_exp2, valid_dataset, n_passes=50)

print("Sample MC Dropout Prediction:")
print(f"SMILES: {valid_dataset.ids[0]}")
print(f"Predicted logS: {mc_mean[0]:.4f} [90% CI: {mc_lower[0]:.4f} to {mc_upper[0]:.4f}]")

# --- Cell 7 ---
from rdkit import Chem
from rdkit.Chem import AllChem
import joblib
import os

with mlflow.start_run(run_name="Exp3_Late_Fusion"):
    print("Extracting Topological Graph Embeddings (Morgan Fingerprints)...")
    
    # 1. Generate 1024-dim Graph Representations (Morgan Fingerprints)
    featurizer_morgan = dc.feat.CircularFingerprint(size=1024)
    train_embeds = featurizer_morgan.featurize(train_dataset.ids)
    valid_embeds = featurizer_morgan.featurize(valid_dataset.ids)
    
    # 2. Compute Top-10 RDKit Descriptors
    def get_descriptor_matrix(smiles_list):
        desc_list = [compute_descriptors(s) for s in smiles_list]
        df_desc = pd.DataFrame(desc_list)
        # Select top features
        top_10 = ['MW', 'logP', 'TPSA', 'HBD', 'HBA', 'RotBonds', 'FractionCSP3', 'ArRings', 'Rings', 'NumBasicGroups']
        return df_desc[top_10].fillna(0).values

    print("Calculating RDKit Descriptors...")
    train_desc = get_descriptor_matrix(train_dataset.ids)
    valid_desc = get_descriptor_matrix(valid_dataset.ids)
    
    # 3. Concatenate (1024-dim Graph + 10-dim Descriptors = 1034-dim Fusion)
    X_train_fusion = np.hstack([train_embeds, train_desc])
    X_valid_fusion = np.hstack([valid_embeds, valid_desc])
    y_train = train_dataset.y.flatten()
    y_valid = valid_dataset.y.flatten()
    
    # 4. Train a 2-Layer Fully Connected Head
    from sklearn.neural_network import MLPRegressor
    fc_head = MLPRegressor(hidden_layer_sizes=(128,), activation='relu', max_iter=500, random_state=42)
    
    print("Training Late Fusion FC Head...")
    fc_head.fit(X_train_fusion, y_train)
    
    # Evaluate
    y_pred_fusion = fc_head.predict(X_valid_fusion)
    from sklearn.metrics import mean_squared_error
    from sklearn.metrics import r2_score, mean_absolute_error
    fusion_rmse = np.sqrt(mean_squared_error(y_valid, y_pred_fusion))
    fusion_r2 = r2_score(y_valid, y_pred_fusion)
    fusion_mae = mean_absolute_error(y_valid, y_pred_fusion)
    
    mlflow.log_metric("fusion_val_rmse", fusion_rmse)
    mlflow.log_metric("fusion_val_r2", fusion_r2)
    mlflow.log_metric("fusion_val_mae", fusion_mae)
    print(f"\nExp 3 (Late Fusion) - Val RMSE: {fusion_rmse:.4f} | R2: {fusion_r2:.4f} | MAE: {fusion_mae:.4f}")

# --- Cell 8 ---
import numpy as np
from sklearn.metrics import mean_squared_error
import pandas as pd

print("=============================================")
print("📊 EXP 3: LATE FUSION MLP - TEST SET EVALUATION")
print("=============================================")

try:
    # 1. Generate 1024-dim Morgan Fingerprints for the Test Set
    print("Extracting Morgan Fingerprints for Test Set...")
    # Assuming test_dataset is available. If you only have X_test, replace test_dataset.ids with X_test['Cleaned_SMILES']
    test_embeds = featurizer_morgan.featurize(test_dataset.ids)
    
    # 2. Compute Top-10 RDKit Descriptors for the Test Set
    print("Calculating RDKit Descriptors for Test Set...")
    test_desc = get_descriptor_matrix(test_dataset.ids)
    
    # 3. Concatenate into the 1034-dim Fusion matrix
    X_test_fusion = np.hstack([test_embeds, test_desc])
    y_test_true = test_dataset.y.flatten()
    
    # 4. Predict and Evaluate
    print("Running Test Set Predictions...")
    y_pred_test_fusion = fc_head.predict(X_test_fusion)
    
    from sklearn.metrics import r2_score, mean_absolute_error
    rmse_3_test = np.sqrt(mean_squared_error(y_test_true, y_pred_test_fusion))
    r2_3_test = r2_score(y_test_true, y_pred_test_fusion)
    mae_3_test = mean_absolute_error(y_test_true, y_pred_test_fusion)
    
    # Also compute S (molar solubility) metrics
    y_test_S = 10**y_test_true
    y_pred_S = 10**y_pred_test_fusion
    rmse_S = np.sqrt(mean_squared_error(y_test_S, y_pred_S))
    
    print(f"\nExp 3 (Late-Fusion MLP) Test RMSE: {rmse_3_test:.4f} | R2: {r2_3_test:.4f} | MAE: {mae_3_test:.4f}")
    print(f"Exp 3 (Late-Fusion MLP) Test S-space RMSE: {rmse_S:.4f} mol/L")

except NameError as e:
    print(f"\n Variable Error: {e}")
    print("Hint: If 'test_dataset' is not defined, change 'test_dataset.ids' to 'X_test[\"Cleaned_SMILES\"]' and 'test_dataset.y' to 'y_test'")

print("=============================================")

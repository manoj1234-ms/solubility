# Extracted from ChemBERTa + LGBM.ipynb
# Auto-generated, contains only code cells


# --- Cell 1 ---
import torch
import os
from huggingface_hub import snapshot_download
from transformers import RobertaTokenizer, RobertaForSequenceClassification
from peft import LoraConfig, get_peft_model, TaskType

model_id = "seyonec/ChemBERTa-zinc-base-v1"
local_dir = "./chemberta_local"

print("1. Force-Downloading model directly to hard drive (Bypassing Transformers Hub)...")
# This physically downloads the repo to a local folder, ignoring broken cloud APIs
snapshot_download(
    repo_id=model_id, 
    local_dir=local_dir, 
    ignore_patterns=["*.msgpack", "*.h5", "*.ot", "*.flax"] # Only get PyTorch files
)

print("2. Loading Tokenizer explicitly from local folder...")
tokenizer = RobertaTokenizer.from_pretrained(local_dir, local_files_only=True)

print("3. Loading Model explicitly from local folder (Offline Mode)...")
# local_files_only=True is the magic flag. It completely shuts off the Hugging Face 
# cloud security checks and forces it to read the .bin file we just downloaded.
base_model = RobertaForSequenceClassification.from_pretrained(
    local_dir,
    num_labels=1, 
    problem_type="regression",
    ignore_mismatched_sizes=True,
    local_files_only=True 
)

print("4. Injecting LoRA Adapters (Rank=8)...")
lora_config = LoraConfig(
    task_type=TaskType.SEQ_CLS,
    r=8,
    lora_alpha=16,
    lora_dropout=0.1,
    bias="none",
    target_modules=["query", "value"] 
)

chemberta_lora = get_peft_model(base_model, lora_config)

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
chemberta_lora = chemberta_lora.to(device)

print("\n--- MODEL ARCHITECTURE SUCCESS ---")
chemberta_lora.print_trainable_parameters()

# --- Cell 2 ---
import pandas as pd
from sklearn.model_selection import train_test_split

print("Reloading your AqSolDB dataset into memory...")

# Load your exact dataset from your hard drive
aqsol_path = r"curated-solubility-(AqSolDB dataset).csv"
df = pd.read_csv(aqsol_path)[['SMILES', 'Solubility']].rename(columns={'Solubility': 'logS', 'SMILES': 'Cleaned_SMILES'})

# Clean any empties
df.dropna(subset=['Cleaned_SMILES', 'logS'], inplace=True)

# 70/15/15 Stratified Split for balanced solubility class distribution.
# Scaffold splitting (DeepChem ScaffoldSplitter) is a more rigorous
# out-of-distribution evaluation strategy but reduces training set size.
df['logS_decile'] = pd.qcut(df['logS'], q=10, labels=False, duplicates='drop')
X = df[['Cleaned_SMILES']]
y = df['logS']
strat_labels = df['logS_decile']

X_train, X_temp, y_train, y_temp, strat_train, strat_temp = train_test_split(
    X, y, strat_labels, test_size=0.30, stratify=strat_labels, random_state=42
)
X_val, X_test, y_val, y_test = train_test_split(
    X_temp, y_temp, test_size=0.50, stratify=strat_temp, random_state=42
)

print(f"Dataset successfully loaded! Training molecules: {len(X_train)}")

# --- Cell 3 ---
import numpy as np
from torch.utils.data import Dataset
from transformers import Trainer, TrainingArguments
from sklearn.metrics import mean_squared_error

print("1. Preparing PyTorch Datasets...")

# Create a custom PyTorch Dataset to handle the SMILES strings
class SMILESDataset(Dataset):
    def __init__(self, smiles_list, labels, tokenizer, max_length=128):
        # This converts the text strings into mathematical token arrays
        self.encodings = tokenizer(
            smiles_list, 
            truncation=True, 
            padding=True, 
            max_length=max_length, 
            return_tensors="pt"
        )
        self.labels = labels

    def __getitem__(self, idx):
        item = {key: val[idx].clone().detach() for key, val in self.encodings.items()}
        item['labels'] = torch.tensor(self.labels[idx], dtype=torch.float)
        return item

    def __len__(self):
        return len(self.labels)

# IMPORTANT: We use X_train and X_val here because they still contain the 'Cleaned_SMILES' column!
train_dataset = SMILESDataset(X_train['Cleaned_SMILES'].tolist(), y_train.tolist(), tokenizer)
val_dataset = SMILESDataset(X_val['Cleaned_SMILES'].tolist(), y_val.tolist(), tokenizer)

print(f"Successfully tokenized {len(train_dataset)} training molecules!")

print("\n2. Configuring Hugging Face Trainer...")
# Define how we calculate our metric (RMSE) during the training loop
def compute_metrics(eval_pred):
    predictions, labels = eval_pred
    rmse = np.sqrt(mean_squared_error(labels, predictions))
    return {"rmse": rmse}

# Set the hyper-parameters for LoRA fine-tuning
training_args = TrainingArguments(
    output_dir="./chemberta_lora_results",
    learning_rate=2e-4,          # LoRA requires a slightly higher learning rate than normal DL
    per_device_train_batch_size=16,
    per_device_eval_batch_size=16,
    num_train_epochs=5,          # 5 Epochs is enough to see if it's learning
    eval_strategy="epoch",       # Evaluate at the end of every epoch
    save_strategy="epoch",
    logging_steps=10,
    load_best_model_at_end=True, # Automatically grab the lowest RMSE model at the end
    report_to="none"             # Turns off external logging like Weights & Biases
)

trainer = Trainer(
    model=chemberta_lora,
    args=training_args,
    train_dataset=train_dataset,
    eval_dataset=val_dataset,
    compute_metrics=compute_metrics
)

print("\n3. Starting LoRA Fine-Tuning Phase! (Watch the RMSE drop...)")
trainer.train()

# --- Cell 4 ---
import torch
import numpy as np
import lightgbm as lgb
from sklearn.metrics import mean_squared_error
from tqdm import tqdm
from torch.utils.data import DataLoader # <--- THE FIX

print("1. Extracting 768-Dimensional Embeddings from ChemBERTa...")

# Make sure model is in evaluation mode
chemberta_lora.eval()

# Helper function to extract embeddings using a proper DataLoader
def get_embeddings(dataset, batch_size=32):
    # The DataLoader automatically handles the messy batching for us
    dataloader = DataLoader(dataset, batch_size=batch_size, shuffle=False)
    embeddings = []
    
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    chemberta_lora.to(device)
    
    with torch.no_grad():
        for batch in tqdm(dataloader):
            # The DataLoader gives us perfectly formed dictionary batches!
            input_ids = batch['input_ids'].to(device)
            attention_mask = batch['attention_mask'].to(device)
            
            # Pass through model, explicitly asking for hidden states
            outputs = chemberta_lora.base_model.model.roberta(
                input_ids=input_ids, 
                attention_mask=attention_mask
            )
            # Grab the [CLS] token representation
            cls_embeddings = outputs.last_hidden_state[:, 0, :]
            embeddings.append(cls_embeddings.cpu().numpy())
            
    return np.vstack(embeddings)

# Extract train and validation features
print("Extracting Training Features...")
X_train_embeddings = get_embeddings(train_dataset)
print("Extracting Validation Features...")
X_val_embeddings = get_embeddings(val_dataset)

print("\n2. Training LightGBM on ChemBERTa Embeddings...")
# Train LightGBM just like in Week 2, but using the Transformer features
lgb_ensemble = lgb.LGBMRegressor(random_state=42, n_estimators=500, learning_rate=0.05)
lgb_ensemble.fit(X_train_embeddings, y_train)

# Predict and Evaluate
preds = lgb_ensemble.predict(X_val_embeddings)
final_rmse = np.sqrt(mean_squared_error(y_val, preds))

print("\n=============================================")
print(f" EXPERIMENT 4 (ChemBERTa + LGBM) FINAL RMSE: {final_rmse:.4f}")
print("=============================================")

# --- Cell 5 ---
import joblib
import os

print("1. Saving the ChemBERTa LoRA Adapters & Tokenizer...")
# Create a dedicated folder for your foundation model
transformer_dir = "./models/chemberta_finetuned"
os.makedirs(transformer_dir, exist_ok=True)

# Save the tiny LoRA weights (this takes almost zero hard drive space!)
chemberta_lora.save_pretrained(transformer_dir)

# Save the tokenizer so you can process new SMILES exactly the same way tomorrow
tokenizer.save_pretrained(transformer_dir)
print(f" Transformer and Tokenizer safely stored in {transformer_dir}")

print("\n2. Saving the LightGBM Ensemble Head...")
# Save the LightGBM model that learned to read the embeddings
os.makedirs("./models", exist_ok=True)
joblib.dump(lgb_ensemble, "./models/chemberta_lgbm_head.pkl")
print(" LightGBM ensemble head saved to ./models/chemberta_lgbm_head.pkl")

print("\n--- EXPERIMENT 4 FULLY SECURED ---")

# --- Cell 6 ---
import joblib
import numpy as np
import pandas as pd
import torch
from sklearn.metrics import mean_squared_error
from transformers import AutoTokenizer
from datasets import Dataset

print("==================================================")
print(" EXP 4: CHEMBERTA + LIGHTGBM - TEST EVALUATION")
print("==================================================")

try:
    # 1. Load the Tokenizer we saved earlier
    print("Loading saved ChemBERTa Tokenizer...")
    tokenizer = AutoTokenizer.from_pretrained("./models/chemberta_finetuned")

    # 2. Build the Hugging Face Test Dataset
    print("Preparing and Tokenizing the Test Set...")
    # Combine X_test and y_test into a single dataframe
    test_df = pd.DataFrame({
        'smiles': X_test['Cleaned_SMILES'].tolist(),
        'label': y_test.tolist()
    })
    
    # Convert to Hugging Face format
    hf_test_dataset = Dataset.from_pandas(test_df)
    
    # Tokenization function
    def tokenize_function(examples):
        return tokenizer(examples["smiles"], padding="max_length", truncation=True, max_length=128)
    
    # Apply tokenization
    test_dataset_tokenized = hf_test_dataset.map(tokenize_function, batched=True)
    
    # Set PyTorch tensor format for the dataloader
    test_dataset_tokenized.set_format(type='torch', columns=['input_ids', 'attention_mask', 'label'])

    # 3. Extract Embeddings (Assuming 'get_embeddings' and 'chemberta_lora' are still in RAM)
    print("\nExtracting Transformer Embeddings for Test Set...")
    print("(This will take a moment...)")
    X_test_embeddings = get_embeddings(test_dataset_tokenized)

    # 4. Load the LightGBM Head
    print("\nLoading LightGBM Regression Head...")
    chemberta_lgbm = joblib.load("./models/chemberta_lgbm_head.pkl")

    # 5. Predict and Evaluate
    print("Running Test Set Predictions...")
    y_pred_test_exp4 = chemberta_lgbm.predict(X_test_embeddings)

    rmse_4_test = np.sqrt(mean_squared_error(y_test, y_pred_test_exp4))

    print(f"\n✨ Exp 4 (ChemBERTa + LGBM) Test RMSE: {rmse_4_test:.4f}")

except Exception as e:
    print(f"\n Error: {e}")
    print("If it says 'get_embeddings' is not defined, make sure you ran the cell that defines that function!")

print("==================================================")

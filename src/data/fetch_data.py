import os
import sys
import time
import requests
import pandas as pd
import numpy as np
from tqdm import tqdm
from rdkit import Chem
from chembl_webresource_client.new_client import new_client

base_dir = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
INPUT_PATH = os.path.join(base_dir, "data", "cleaned_dataset_outlier_free.csv")
PUBCHEM_OUTPUT = os.path.join(base_dir, "data", "real_properties_dataset.csv")
CHEMBL_OUTPUT = os.path.join(base_dir, "data", "chembl_properties_dataset.csv")

PROPS = [
    "IsomericSMILES",
    "MolecularWeight",
    "XLogP",
    "TPSA",
    "HBondDonorCount",
    "HBondAcceptorCount",
    "RotatableBondCount",
]

def standardize_smiles(smiles):
    try:
        mol = Chem.MolFromSmiles(smiles)
        if mol:
            canon = Chem.MolToSmiles(mol, isomericSmiles=True)
            inchikey = Chem.MolToInchiKey(mol)
            return canon, inchikey
    except Exception:
        pass
    return None, None

def smiles_to_cid(smiles: str) -> int:
    url = f"https://pubchem.ncbi.nlm.nih.gov/rest/pug/compound/smiles/{requests.utils.quote(smiles)}/cids/JSON"
    try:
        r = requests.get(url, timeout=10)
        if r.status_code == 200:
            return r.json()["IdentifierList"]["CID"][0]
    except Exception:
        pass
    return None

def fetch_props_for_cids(cids: list) -> pd.DataFrame:
    props_str = ",".join(PROPS)
    cid_str = ",".join(map(str, cids))
    url = f"https://pubchem.ncbi.nlm.nih.gov/rest/pug/compound/cid/{cid_str}/property/{props_str}/JSON"
    try:
        r = requests.get(url, timeout=30)
        if r.status_code == 200:
            return pd.DataFrame(r.json()["PropertyTable"]["Properties"])
    except Exception:
        pass
    return pd.DataFrame()

def run_pubchem_fetcher(df):
    print("\n" + "-"*40)
    print("  STARTING PUBCHEM FETCHER")
    print("-" * 40)
    out_df = pd.DataFrame()
    if os.path.exists(PUBCHEM_OUTPUT):
        out_df = pd.read_csv(PUBCHEM_OUTPUT)
        existing_smiles = set(out_df['SMILES'])
        df_to_fetch = df[~df['SMILES'].isin(existing_smiles)]
        print(f"Loaded existing {len(existing_smiles)} records from local PubChem cache.")
    else:
        df_to_fetch = df.copy()
        
    print(f"Remaining molecules to fetch from PubChem: {len(df_to_fetch)}")
    if len(df_to_fetch) == 0:
        print("All PubChem data already fetched!")
        return
        
    smiles_list = df_to_fetch['SMILES'].dropna().unique().tolist()
    chunk_size = 500
    
    for chunk_idx in range(0, len(smiles_list), chunk_size):
        chunk_smiles = smiles_list[chunk_idx:chunk_idx + chunk_size]
        print(f"\nProcessing chunk {chunk_idx // chunk_size + 1} ({len(chunk_smiles)} molecules)...")
        
        cid_map = {}
        for smi in tqdm(chunk_smiles, desc="PubChem SMILES->CID"):
            cid = smiles_to_cid(smi)
            if cid:
                cid_map[smi] = cid
            time.sleep(0.2)
            
        all_cids = list(cid_map.values())
        cid_to_smi = {v: k for k, v in cid_map.items()}
        all_props = []
        
        for i in range(0, len(all_cids), 100):
            batch = all_cids[i: i + 100]
            batch_df = fetch_props_for_cids(batch)
            if not batch_df.empty:
                all_props.append(batch_df)
            time.sleep(0.5)
            
        if all_props:
            result = pd.concat(all_props, ignore_index=True)
            result["SMILES"] = result["CID"].map(cid_to_smi)
            result = result.rename(columns={
                "MolecularWeight":       "pubchem_mw",
                "XLogP":                 "pubchem_xlogp",
                "TPSA":                  "pubchem_tpsa",
                "HBondDonorCount":       "pubchem_hbd",
                "HBondAcceptorCount":    "pubchem_hba",
                "RotatableBondCount":    "pubchem_rotbonds",
                "IsomericSMILES":        "pubchem_smiles",
            })
            chunk_result = df[df['SMILES'].isin(chunk_smiles)].merge(result, on='SMILES', how='left')
            out_df = pd.concat([out_df, chunk_result], ignore_index=True)
            out_df.to_csv(PUBCHEM_OUTPUT, index=False)
            print(f"  Saved intermediate PubChem progress. Total rows: {len(out_df)}")

def run_chembl_fetcher(df):
    print("\n" + "-"*40)
    print("  STARTING CHEMBL FETCHER")
    print("-" * 40)
    out_df = pd.DataFrame()
    if os.path.exists(CHEMBL_OUTPUT):
        out_df = pd.read_csv(CHEMBL_OUTPUT)
        existing_smiles = set(out_df['SMILES'])
        df_to_fetch = df[~df['SMILES'].isin(existing_smiles)]
        print(f"Loaded existing {len(existing_smiles)} records from local ChEMBL cache.")
    else:
        df_to_fetch = df.copy()
        
    print(f"Remaining molecules to fetch from ChEMBL: {len(df_to_fetch)}")
    if len(df_to_fetch) == 0:
        print("All ChEMBL data already fetched!")
        return
        
    smiles_list = df_to_fetch['SMILES'].dropna().unique().tolist()
    chunk_size = 100
    
    for chunk_idx in range(0, len(smiles_list), chunk_size):
        chunk_smiles = smiles_list[chunk_idx:chunk_idx + chunk_size]
        print(f"\nProcessing chunk {chunk_idx // chunk_size + 1} ({len(chunk_smiles)} molecules)...")
        
        results = []
        for smi in tqdm(chunk_smiles, desc="ChEMBL pKa/LogD"):
            canon, inchikey = standardize_smiles(smi)
            pka_val = None
            logd_val = None
            
            if inchikey:
                try:
                    mol_query = new_client.molecule.filter(molecule_structures__standard_inchi_key=inchikey).only(['molecule_chembl_id'])
                    mol_list = list(mol_query)
                    if mol_list:
                        chembl_id = mol_list[0]['molecule_chembl_id']
                        
                        # pKa
                        act_query = new_client.activity.filter(molecule_chembl_id=chembl_id, standard_type='pKa')
                        acts = list(act_query[:10])
                        vals = [float(a['standard_value']) for a in acts if a.get('standard_value') is not None]
                        if vals:
                            pka_val = float(np.median(vals))
                            
                        # LogD
                        act_query = new_client.activity.filter(molecule_chembl_id=chembl_id, standard_type='LogD')
                        acts = list(act_query[:10])
                        vals = [float(a['standard_value']) for a in acts if a.get('standard_value') is not None]
                        if vals:
                            logd_val = float(np.median(vals))
                except Exception:
                    pass
            
            results.append({"SMILES": smi, "chembl_pKa": pka_val, "chembl_LogD": logd_val})
            time.sleep(0.2)
            
        res_df = pd.DataFrame(results)
        chunk_result = df[df['SMILES'].isin(chunk_smiles)].merge(res_df, on='SMILES', how='left')
        out_df = pd.concat([out_df, chunk_result], ignore_index=True)
        out_df.to_csv(CHEMBL_OUTPUT, index=False)
        print(f"  Saved intermediate ChEMBL progress. Total rows: {len(out_df)}")


def main():
    print("=" * 60)
    print("   UNIVERSAL DATA FETCHER (Solubility)")
    print("=" * 60)
    
    if not os.path.exists(INPUT_PATH):
        print(f"Error: Base dataset not found at {INPUT_PATH}")
        sys.exit(1)
        
    df = pd.read_csv(INPUT_PATH)
    total_mols = len(df)
    
    has_local_pubchem = os.path.exists(PUBCHEM_OUTPUT)
    has_local_chembl = os.path.exists(CHEMBL_OUTPUT)
    
    print(f"Detected {total_mols} total molecules in dataset.")
    if has_local_pubchem:
        print(f" [OK] Local PubChem cache detected: {PUBCHEM_OUTPUT}")
    if has_local_chembl:
        print(f" [OK] Local ChEMBL cache detected: {CHEMBL_OUTPUT}")
        
    print("\nOptions:")
    print("  1) Load data LOCALLY (Do nothing and use whatever is cached)")
    print("  2) Fetch ALL missing data ONLINE from PubChem and ChEMBL (Warning: Takes hours)")
    print("  3) Fetch missing data ONLINE from PubChem ONLY")
    print("  4) Fetch missing data ONLINE from ChEMBL ONLY")
    
    try:
        choice = input("\nEnter your choice (1-4): ").strip()
    except EOFError:
        print("Non-interactive mode detected. Defaulting to local (1).")
        choice = '1'
        
    if choice == '1':
        print("\nLoading local data. No online APIs will be called.")
        sys.exit(0)
    elif choice == '2':
        run_pubchem_fetcher(df)
        run_chembl_fetcher(df)
    elif choice == '3':
        run_pubchem_fetcher(df)
    elif choice == '4':
        run_chembl_fetcher(df)
    else:
        print("Invalid choice. Exiting.")
        sys.exit(1)
        
    print("\n[OK] Fetching script completed successfully.")

if __name__ == "__main__":
    main()

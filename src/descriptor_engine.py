import os
import pickle
import numpy as np
import warnings
from rdkit import Chem
from rdkit.Chem import Descriptors, rdMolDescriptors

# Suppress warnings
warnings.filterwarnings('ignore')

# Load melting point predictor
mp_model_path = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'models', 'mp_predictor.pkl')
if not os.path.exists(mp_model_path):
    mp_model_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'mp_predictor.pkl')

mp_model = None
if os.path.exists(mp_model_path):
    try:
        with open(mp_model_path, 'rb') as f:
            mp_model = pickle.load(f)
    except Exception as e:
        print(f"Warning: Failed to load mp_predictor.pkl: {e}")

# Load properties cache
properties_cache = {}
try:
    base_dir = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    desc_path = os.path.join(base_dir, "permeability", "data", "processed", "descriptive_properties.csv")
    if os.path.exists(desc_path):
        import pandas as pd
        cache_df = pd.read_csv(desc_path)
        for _, row in cache_df.iterrows():
            smi = str(row['smiles'])
            properties_cache[smi] = {
                'pKa': float(row['pKa']) if not pd.isna(row['pKa']) else 7.0,
                'logP': float(row['logP']) if not pd.isna(row['logP']) else None,
                'logD_7.4': float(row['logD_7.4']) if not pd.isna(row['logD_7.4']) else 0.0,
                'logD_5.5': float(row['logD_5.5']) if 'logD_5.5' in row.index and not pd.isna(row['logD_5.5']) else (float(row['logD_7.4']) if not pd.isna(row['logD_7.4']) else 0.0),
                'logD_6.5': float(row['logD_6.5']) if 'logD_6.5' in row.index and not pd.isna(row['logD_6.5']) else (float(row['logD_7.4']) if not pd.isna(row['logD_7.4']) else 0.0),
            }
        print(f"Loaded {len(properties_cache)} properties from cache in descriptor_engine.py")
except Exception as e:
    print(f"Warning: Could not load descriptive properties cache in descriptor_engine.py: {e}")

def compute_descriptors(smiles):
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        # Return empty dictionary or zeros for safe fallback
        return {k: 0.0 for k in [
            "MW", "Molecular Weight", "TPSA", "LogP", "logP", "RotBonds", "Rotatable Bonds", 
            "HBA", "H-Acceptors", "HBD", "H-Donors", "ArRings", "Aromatic Rings", 
            "FractionCSP3", "Rings", "HeavyAtoms", "AromaticProportion", "Aromatic Proportion",
            "FormalCharge", "NumBasicGroups", "NumAcidicGroups", "pKa", "logD", "LogD74_est",
            "Tm", "MeltingPoint", "logS_yalkowsky"
        ]}
        
    try:
        # 1. Base Descriptors
        mw = Descriptors.MolWt(mol)
        tpsa = Descriptors.TPSA(mol)
        logp = Descriptors.MolLogP(mol)
        rot_bonds = rdMolDescriptors.CalcNumRotatableBonds(mol)
        hba = rdMolDescriptors.CalcNumHBA(mol)
        hbd = rdMolDescriptors.CalcNumHBD(mol)
        ar_rings = rdMolDescriptors.CalcNumAromaticRings(mol)
        fcsp3 = rdMolDescriptors.CalcFractionCSP3(mol)
        rings = rdMolDescriptors.CalcNumRings(mol)
        heavy_atoms = mol.GetNumHeavyAtoms()
        
        # 2. Ionization Approximations
        formal_charge = sum(a.GetFormalCharge() for a in mol.GetAtoms())
        num_basic = sum(1 for a in mol.GetAtoms() if a.GetAtomicNum() == 7 and a.GetTotalNumHs() > 0)
        num_acidic = sum(1 for a in mol.GetAtoms() if a.GetAtomicNum() == 8 and a.GetTotalNumHs() > 0)
        
        # Check cache
        if smiles in properties_cache:
            pka_est = properties_cache[smiles]['pKa']
            logd_est = properties_cache[smiles]['logD_7.4']
            logd_55_est = properties_cache[smiles].get('logD_5.5', logd_est)
            logd_65_est = properties_cache[smiles].get('logD_6.5', logd_est)
            logd_68_est = properties_cache[smiles].get('logD_6.8', logd_est)
            if properties_cache[smiles]['logP'] is not None:
                logp = properties_cache[smiles]['logP']
        else:
            try:
                import sys
                base_dir = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
                perm_dir = os.path.join(base_dir, "permeability")
                if base_dir not in sys.path:
                    sys.path.insert(0, base_dir)
                if perm_dir not in sys.path:
                    sys.path.insert(0, perm_dir)
                from src.features.ionization_engine import compute_all_ionization_properties
                props = compute_all_ionization_properties(smiles, custom_logp=logp)
                pka_est = props.get("pKa", 7.0)
                logd_est = props.get("logD_7.4", logp)
                logd_55_est = props.get("logD_5.5", logp)
                logd_65_est = props.get("logD_6.5", logp)
                logd_68_est = props.get("logD_6.8", logp)
            except Exception:
                pka_est = 7.0
                # Compute logD from pKa and logP using Henderson-Hasselbalch
                # Determine if molecule is acidic or basic
                is_acid = num_acidic > num_basic
                def _logd(ph, pka, logp_val, acidic):
                    if acidic:
                        return logp_val - np.log10(1 + 10**(ph - pka))
                    else:
                        return logp_val - np.log10(1 + 10**(pka - ph))
                logd_55_est = _logd(5.5, pka_est, logp, is_acid)
                logd_65_est = _logd(6.5, pka_est, logp, is_acid)
                logd_68_est = _logd(6.8, pka_est, logp, is_acid)
                logd_est    = _logd(7.4, pka_est, logp, is_acid)
            
        # 3. Predict Melting Point (Tm)
        tm_pred = 25.0 # default baseline room temp in Celsius
        if mp_model is not None:
            try:
                feats = np.array([[mw, tpsa, logp, rot_bonds, hba, hbd, ar_rings, fcsp3, rings, heavy_atoms]])
                tm_pred = float(mp_model.predict(feats)[0])
            except Exception as e:
                pass
                
        # Yalkowsky equation predicted logS
        logS_yalkowsky = 0.5 - 0.01 * (tm_pred - 25.0) - logp
        
        # Aromatic proportion
        aromatic_atoms = sum(1 for atom in mol.GetAtoms() if atom.GetIsAromatic())
        aromatic_prop = aromatic_atoms / heavy_atoms if heavy_atoms > 0 else 0.0
        
        # 5. Neutral & Ionized Fractions at pH 7.4 (for Permeability Layer)
        ph_ref = 7.4
        is_acid = num_acidic > num_basic
        if is_acid:
            ionized_frac = 1 / (1 + 10**(pka_est - ph_ref))
        else:
            ionized_frac = 1 / (1 + 10**(ph_ref - pka_est))
        neutral_frac = 1.0 - ionized_frac
        
        return {
            "MW": mw,
            "Molecular Weight": mw,
            "TPSA": tpsa,
            "LogP": logp,
            "logP": logp,
            "RotBonds": rot_bonds,
            "Rotatable Bonds": rot_bonds,
            "HBA": hba,
            "H-Acceptors": hba,
            "HBD": hbd,
            "H-Donors": hbd,
            "ArRings": ar_rings,
            "Aromatic Rings": ar_rings,
            "FractionCSP3": fcsp3,
            "Rings": rings,
            "HeavyAtoms": heavy_atoms,
            "AromaticProportion": aromatic_prop,
            "Aromatic Proportion": aromatic_prop,
            
            # New Physicochemical Features
            "FormalCharge": formal_charge,
            "NumBasicGroups": num_basic,
            "NumAcidicGroups": num_acidic,
            "pKa": pka_est,
            "logD": logd_est,
            "logD_5.5": logd_55_est,
            "logD_6.5": logd_65_est,
            "logD_6.8": logd_68_est,
            "logD_7.4": logd_est,
            "LogD74_est": logd_est,
            
            # Melting Point Features
            "Tm": tm_pred,
            "MeltingPoint": tm_pred,
            "logS_yalkowsky": logS_yalkowsky,
            
            # Ionization Fractions (at pH 7.4, for Permeability Layer)
            "NeutralFraction": neutral_frac,
            "IonizedFraction": ionized_frac
        }
    except Exception as e:
        return {k: 0.0 for k in [
            "MW", "Molecular Weight", "TPSA", "LogP", "logP", "RotBonds", "Rotatable Bonds", 
            "HBA", "H-Acceptors", "HBD", "H-Donors", "ArRings", "Aromatic Rings", 
            "FractionCSP3", "Rings", "HeavyAtoms", "AromaticProportion", "Aromatic Proportion",
            "FormalCharge", "NumBasicGroups", "NumAcidicGroups", "pKa", "logD", "LogD74_est",
            "Tm", "MeltingPoint", "logS_yalkowsky"
        ]}

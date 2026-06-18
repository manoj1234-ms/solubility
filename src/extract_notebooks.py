import json
import os
import re

notebooks = [
    "LightBGM.ipynb",
    "ChemBERTa + LGBM.ipynb",
    "AttentiveFP Graph Neural Network.ipynb",
    "Finetune_Experiments.ipynb",
    "Meta_Learner.ipynb"
]

for nb_name in notebooks:
    print(f"Processing {nb_name}...")
    with open(nb_name, 'r', encoding='utf-8') as f:
        nb = json.load(f)

    code_cells = []
    for cell in nb['cells']:
        if cell['cell_type'] == 'code':
            src = ''.join(cell['source'])
            if src.strip():
                code_cells.append(src)

    py_name = nb_name.replace('.ipynb', '.py')
    
    # Remove output cells and execution counts, clean up
    # Just write the source code cells
    with open(py_name, 'w', encoding='utf-8') as f:
        f.write(f"# Extracted from {nb_name}\n")
        f.write("# Auto-generated, contains only code cells\n\n")
        for i, cell in enumerate(code_cells):
            f.write(f"\n# --- Cell {i+1} ---\n")
            f.write(cell)
            if not cell.endswith('\n'):
                f.write('\n')

    print(f"  -> Wrote {py_name} ({len(code_cells)} code cells)")

print("\nDone extracting all notebooks.")

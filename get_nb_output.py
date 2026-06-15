import json
with open('/Users/qv/Develop/Heart_Failure_Prediction/Heart_Disease_Project_v2.ipynb', 'r') as f:
    nb = json.load(f)
for cell in nb['cells']:
    if cell['cell_type'] == 'code':
        source = "".join(cell['source'])
        if "程式自動尋找之最佳學習率為" in source:
            for out in cell.get('outputs', []):
                if 'text' in out:
                    print("".join(out['text']))

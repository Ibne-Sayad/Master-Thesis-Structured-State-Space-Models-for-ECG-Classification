import sys,json
from pathlib import Path
sys.path.insert(0,str(Path.cwd()))
from src.datasets.ecg_3_datasets import ECG3Datasets
from torch.utils.data import DataLoader
rows=[]
for name in ['ptbxl','cpsc2018','chapman_shaoxing']:
 for split in ['train','val','test']:
  d=ECG3Datasets('data/processed/ecg_3_datasets/manifest.csv',dataset=name,split=split)
  b=next(iter(DataLoader(d,batch_size=2,shuffle=False)))
  rows.append({'dataset':name,'split':split,'records':len(d),'signal_shape':list(b['signal'].shape),'target_shape':list(b['target'].shape),'dtype':str(b['signal'].dtype),'fs':b['fs'].tolist(),'record_ids':b['record_id']});d.close()
Path('docs/chapter4_audit/loader_audit.json').write_text(json.dumps(rows,indent=2));print(json.dumps(rows,indent=2))

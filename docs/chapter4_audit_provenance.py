import json,pandas as pd,hashlib
from pathlib import Path
m=pd.read_csv('data/processed/ecg_3_datasets/manifest.csv',dtype={'patient_id':str,'record_id':str}); counts=m.groupby(['dataset','split']).size(); reports=[]; mismatches=[]; subset_checks=[]
for p in Path('runs').rglob('submission_metadata.json'):
 x=json.loads(p.read_text());d=x.get('target_dataset'); row={'path':p.as_posix(),'dataset':d}
 for f,s in [('available_training_count','train'),('validation_count','val'),('test_count','test')]:
  row[f]=x.get(f)
  if x.get(f)!=int(counts[d,s]):mismatches.append([str(p),f,x.get(f),int(counts[d,s])])
 reports.append(row)
for p in Path('runs').rglob('selected_target_train_samples.csv'):
 x=pd.read_csv(p,dtype={'patient_id':str,'record_id':str}); bad=set(x.record_id)-set(m[m.split=='train'].record_id)
 subset_checks.append({'path':p.as_posix(),'rows':len(x),'duplicates':int(x.record_id.duplicated().sum()),'outside_train':len(bad)})
r={'submission_count_checks':reports,'count_mismatches':mismatches,'selected_samples_checks':subset_checks}
Path('docs/chapter4_audit/provenance_checks.json').write_text(json.dumps(r,indent=2));print('submissions',len(reports),'mismatches',mismatches,'selected csv',len(subset_checks));print([x for x in subset_checks if x['duplicates'] or x['outside_train']])


import json,yaml,hashlib
from pathlib import Path
from collections import Counter
r={'configs':[],'submission_metadata':[],'phase4_metrics':[],'errors':[]}
for base in ['runs','results']:
 for p in Path(base).rglob('config_used.yaml'):
  try:
   x=yaml.safe_load(p.read_text()); d=x.get('data',{});r['configs'].append({'path':p.as_posix(),'data':d})
  except Exception as e:r['errors'].append([str(p),str(e)])
 for p in Path(base).rglob('submission_metadata.json'):
  x=json.loads(p.read_text());r['submission_metadata'].append({'path':p.as_posix(),'manifest_sha256':x.get('manifest_sha256')})
 for p in Path(base).rglob('test_metrics.json'):
  x=json.loads(p.read_text());
  if 'available_target_train_samples' in x:r['phase4_metrics'].append({'path':p.as_posix(),**{k:x.get(k) for k in ['target_dataset','target_fraction','selected_train_samples','available_target_train_samples']}})
r['config_data_variants']=[{'data':json.loads(k),'count':v} for k,v in Counter(json.dumps(v['data'],sort_keys=True) for v in r['configs']).items()]
r['manifest_hash_counts']=dict(Counter(str(x['manifest_sha256']) for x in r['submission_metadata']))
Path('docs/chapter4_audit/artifact_audit.json').write_text(json.dumps(r,indent=2),encoding='utf-8')
print('CONFIG VARIANTS',json.dumps(r['config_data_variants'],indent=2));print('MANIFEST HASHES',r['manifest_hash_counts']);print('PHASE4 COUNT',len(r['phase4_metrics']));print('TRAIN SIZE VARIANTS',set((x['target_dataset'],x['available_target_train_samples']) for x in r['phase4_metrics']));print('ERRORS',r['errors'])

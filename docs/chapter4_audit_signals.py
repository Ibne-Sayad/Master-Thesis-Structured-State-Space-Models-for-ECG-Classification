import tarfile,io,json,numpy as np,pandas as pd
from pathlib import Path
from collections import Counter
m=pd.read_csv('data/processed/ecg_3_datasets/manifest.csv'); expected=set(m.tar_member); seen=Counter(); stats={}; extra=[]
with tarfile.open('data/signals.tar','r|') as ar:
 for member in ar:
  if not member.isfile():continue
  seen[member.name]+=1
  if member.name not in expected:extra.append(member.name)
  if not member.name.endswith('.npz'):continue
  dataset=member.name.split('/')[-1].split('__')[0]; s=stats.setdefault(dataset,{'records':0,'shapes':Counter(),'fs':Counter(),'keys':Counter(),'dtypes':Counter(),'nonfinite_records':0,'nan_values':0,'inf_values':0,'constant_lead_records':0,'errors':[]})
  try:
   with np.load(io.BytesIO(ar.extractfile(member).read())) as z:
    x=z['signal']; s['records']+=1;s['shapes'][str(x.shape)]+=1;s['fs'][str(z['fs'].item())]+=1;s['keys'][','.join(z.files)]+=1;s['dtypes'][str(x.dtype)]+=1
    nn=int(np.isnan(x).sum());ni=int(np.isinf(x).sum());s['nan_values']+=nn;s['inf_values']+=ni;s['nonfinite_records']+=int(nn+ni>0);s['constant_lead_records']+=int(np.any(np.std(x,axis=0)==0))
  except Exception as e:s['errors'].append([member.name,str(e)])
  if sum(v['records'] for v in stats.values())%10000==0: print('Scanned',sum(v['records'] for v in stats.values()),flush=True)
r={'file_members':sum(seen.values()),'unique_file_members':len(seen),'duplicate_members':{k:v for k,v in seen.items() if v>1},'missing_manifest_members':sorted(expected-set(seen)),'unreferenced_members':extra,'datasets':stats}
Path('docs/chapter4_audit/signal_audit.json').write_text(json.dumps(r,indent=2),encoding='utf-8');print(json.dumps(r,indent=2))

# Compact length summary, derived from the exhaustive shape histogram.
import ast
summary={}
for dataset, s in stats.items():
 sizes={ast.literal_eval(k)[0]:v for k,v in s['shapes'].items()}
 summary[dataset]={'records':s['records'],'min_samples':min(sizes),'max_samples':max(sizes),'crop_records':sum(v for k,v in sizes.items() if k>1000),'pad_records':sum(v for k,v in sizes.items() if k<1000),'unchanged_records':sizes.get(1000,0),'over_60_seconds':sum(v for k,v in sizes.items() if k>6000),'constant_lead_records':s['constant_lead_records']}
Path('docs/chapter4_audit/signal_summary.json').write_text(json.dumps(summary,indent=2),encoding='utf-8')

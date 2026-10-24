import pandas as pd, json, hashlib, tarfile, io, numpy as np
from pathlib import Path
from collections import Counter
root=Path.cwd(); out=root/'docs'/'chapter4_audit'; out.mkdir(exist_ok=True)
paths=['data/metadata.csv','data/split_manifest.csv','data/processed/ecg_3_datasets/manifest.csv']
a,b,m=[pd.read_csv(p,dtype={'record_id':str,'patient_id':str},low_memory=False) for p in paths]
labels=['diagnostic_superclass__'+s for s in ['NORM','MI','STTC','CD','HYP','OTHER']]
r={'commit':'8b91b70166f996635671054bb16243bb394d3f39','files':{p:{'rows':len(x),'sha256':hashlib.sha256(Path(p).read_bytes()).hexdigest(),'columns':list(x.columns),'duplicate_record_ids':int(x.record_id.duplicated().sum())} for p,x in zip(paths,[a,b,m])},'groups':{}}
for name,g in list(m.groupby('dataset'))+[('COMBINED',m)]:
    ids={s:set(v.patient_id.dropna()) for s,v in g.groupby('split')}
    ages=pd.to_numeric(g.age,errors='coerce')
    r['groups'][name]={'records':len(g),'patients_unique_stored_ids':g.patient_id.nunique(),'missing_patient_ids':int(g.patient_id.isna().sum()),'splits':g.split.value_counts().to_dict(),'patients_per_split':g.groupby('split').patient_id.nunique().to_dict(),'overlap_patient_ids':{s+'_'+t:len(ids[s]&ids[t]) for s,t in [('train','val'),('train','test'),('val','test')]},'labels':g[labels].sum().astype(int).to_dict(),'label_values':{c:sorted(g[c].unique().tolist()) for c in labels},'label_cardinality':g[labels].sum(axis=1).value_counts().sort_index().to_dict(),'gender':g.gender.fillna('<MISSING>').value_counts().to_dict(),'age':{'nonmissing':int(ages.notna().sum()),'missing':int(ages.isna().sum()),'mean':float(ages.mean()),'median':float(ages.median()),'min':float(ages.min()),'max':float(ages.max()),'negative':int((ages<0).sum()),'over_100':int((ages>100).sum())},'source_csv_lines':{'first':int(g.index.min()+2),'last':int(g.index.max()+2)},'record_id_prefixes':g.record_id.str.extract(r'__id-([^_]+)__')[0].str.replace(r'\d','',regex=True).value_counts().to_dict(),'patient_id_equals_record_stem':int((g.patient_id==g.record_id.str.extract(r'__id-([^_]+)__')[0]).sum())}
r['combined_dataset_scoped_patients']=len(m[['dataset','patient_id']].drop_duplicates())
r['metadata_not_in_manifest']=len(set(a.record_id)-set(m.record_id));r['manifest_not_in_metadata']=len(set(m.record_id)-set(a.record_id));r['split_not_in_manifest']=len(set(b.record_id)-set(m.record_id))
joined=m.merge(a,on='record_id',suffixes=('_manifest','_metadata'),validate='one_to_one')
r['metadata_field_mismatches']={c:int((joined[c+'_manifest'].fillna('<NA>').astype(str)!=joined[c+'_metadata'].fillna('<NA>').astype(str)).sum()) for c in a.columns if c!='record_id'}
j=m.merge(b,on='record_id',suffixes=('_manifest','_split'),validate='one_to_one');r['split_field_mismatches']={c:int((j[c+'_manifest'].astype(str)!=j[c+'_split'].astype(str)).sum()) for c in ['dataset','patient_id','split']}
(out/'manifest_audit.json').write_text(json.dumps(r,indent=2),encoding='utf-8');print(json.dumps(r,indent=2))

examples=[]
for name,g in m.groupby('dataset'):
 zero=g[g[labels].sum(axis=1)==0].head(1)
 if len(zero):
  examples.append({'dataset':name,'case':'zero_label','manifest_line':int(zero.index[0]+2),'record_id':zero.record_id.iloc[0],'patient_id':zero.patient_id.iloc[0],'labels':zero[labels].iloc[0].tolist()})
(out/'label_examples.json').write_text(json.dumps(examples,indent=2),encoding='utf-8')

"""한 번 생성한 patient manifest에서 Dpub와 모든 client를 배정."""
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split,StratifiedKFold
from .io import save_frame,write_json,hash_frame,keys_hash

def partition(frame,config,seed,out):
    groups=frame.groupby('patient_id',sort=True).agg(outcome=('in_hospital_mortality','max'),
                                                  hospital_id=('hospital_id','first')).reset_index()
    train,hold=train_test_split(groups,test_size=config['split']['validation']+config['split']['test'],
                                stratify=groups.outcome,random_state=seed)
    val,test=train_test_split(hold,test_size=config['split']['test']/(config['split']['test']+config['split']['validation']),
                              stratify=hold.outcome,random_state=seed+1)
    private,pub=train_test_split(train,test_size=config['split']['dpub_fraction_of_train_patients'],
                                stratify=train.outcome,random_state=seed+2)
    m=frame[['dataset','observation_id','patient_id','admission_id','stay_id','hospital_id','in_hospital_mortality']].copy()
    m['partition']='';m['client_id']=''
    for name,g in [('private',private),('dpub',pub),('validation',val),('test',test)]:
        m.loc[m.patient_id.isin(g.patient_id),'partition']=name
    if frame.dataset.iloc[0]=='eicu':
        hospital_ids=sorted(frame.hospital_id.unique())
        for hid in hospital_ids:m.loc[m.partition.eq('private')&m.hospital_id.eq(hid),'client_id']=str(hid)
    else:
        splitter=StratifiedKFold(n_splits=config['training']['client_count'],shuffle=True,random_state=seed+3)
        private=private.sort_values('patient_id').reset_index(drop=True)
        for i,(_,idx) in enumerate(splitter.split(private,private.outcome)):
            m.loc[m.partition.eq('private')&m.patient_id.isin(private.iloc[idx].patient_id),'client_id']=f'IID_{i+1}'
    audit=validate(m)
    counts=[]
    for (part,client),g in m.groupby(['partition','client_id'],dropna=False):
        counts.append({'partition':part,'client_id':client,'patients':g.patient_id.nunique(),
                       'admissions':g.admission_id.nunique(),'stays':len(g),'events':int(g.in_hospital_mortality.sum()),
                       'prevalence':float(g.in_hospital_mortality.mean())})
    pcount={'development_patients':len(train),'dpub_patients':len(pub),'private_patients':len(private),
            'selection_ratio_requested':config['split']['dpub_fraction_of_train_patients'],
            'selection_ratio_realized':len(pub)/len(train),
            'integer_rule':'sklearn train_test_split ceil(n_development_patients * fraction)',
            'selection_unit':'patient','selection_labels_used':'patient max outcome for stratification only',
            'seed':seed+2,'source':config['split']['dpub_source'],
            'dpub_hospitals':sorted(m.loc[m.partition.eq('dpub'),'hospital_id'].unique()),
            'dpub_stays':int(m.partition.eq('dpub').sum()),'split_seed':seed,
            'manifest_hash':hash_frame(m),'intersections':audit}
    save_frame(out/'split_manifest.csv',m);save_frame(out/'partition_counts.csv',pd.DataFrame(counts))
    write_json(out/'dpub_provenance.json',pcount)
    return m

def validate(m):
    for name in ['patient_id','observation_id','admission_id','stay_id']:
        if m[name].isna().any() or m[name].astype(str).str.strip().eq('').any():raise ValueError(f'Missing manifest {name}')
    if m.observation_id.duplicated().any():raise ValueError('Duplicate observation in manifest')
    if not m.partition.isin(['private','dpub','validation','test']).all():raise ValueError('Unassigned partition')
    if (m.groupby('patient_id').partition.nunique()>1).any():raise ValueError('Patient partition overlap')
    prv=m[m.partition.eq('private')]
    if prv.client_id.eq('').any():raise ValueError('Unassigned private client')
    if (prv.groupby('patient_id').client_id.nunique()>1).any():raise ValueError('Patient client overlap')
    audits={}
    parts=['private','dpub','validation','test']
    for i,a in enumerate(parts):
        for b in parts[i+1:]:
            for col in ['patient_id','observation_id']:
                n=len(set(m.loc[m.partition.eq(a),col])&set(m.loc[m.partition.eq(b),col]));audits[f'{a}/{b}/{col}']=n
                if n:raise ValueError(f'Overlap {a} {b} {col}')
    for client,g in prv.groupby('client_id'):
        if g.in_hospital_mortality.nunique()!=2:raise ValueError(f'Single-class client {client}; revise cohort/split, no silent fallback')
    return audits

def skew_clients(m,alpha,seed):
    """Dirichlet label skew; entire patient groups remain within one real partition."""
    if alpha<=0:raise ValueError('alpha must be positive')
    result=m.copy();private=result[result.partition.eq('private')]
    groups=private.groupby('patient_id').in_hospital_mortality.max()
    clients=sorted(private.client_id.unique());rng=np.random.default_rng(seed)
    for label in sorted(groups.unique()):
        ids=groups[groups.eq(label)].index.to_numpy();rng.shuffle(ids)
        probabilities=rng.dirichlet(np.repeat(alpha,len(clients)));cuts=np.cumsum(rng.multinomial(len(ids),probabilities))[:-1]
        for client,chunk in zip(clients,np.split(ids,cuts)):
            result.loc[result.partition.eq('private')&result.patient_id.isin(chunk),'client_id']=client
    if set(result.loc[result.partition.eq('private'),'client_id'])!=set(clients):raise ValueError('Dirichlet assignment produced empty client; no silent removal')
    validate(result);return result


"""Synthetic pipeline fixtures, never eligible for official research export."""
import numpy as np
import pandas as pd
from .features import names

def make(dataset,n=640,seed=601,repeated=True):
    rng=np.random.default_rng(seed);rows=[]
    for i in range(n):
        y=int((i//4)%4==0)
        record={f:float(rng.normal(0.3*y,1)) for f in names()}
        record.update(patient_id=f'p{i}',admission_id=f'a{i}',stay_id=f's{i}',
         hospital_id=str(100+i%4) if dataset=='eicu' else 'single_center',icu_data_source='unpartitioned',
         gender='F' if i%2 else 'M',gender_female=float(i%2),admission_age=40+i%50,
         in_hospital_mortality=y,intime=pd.Timestamp('2020-01-01')+pd.Timedelta(days=i),
         icu_out_minutes=3000,hospital_out_minutes=5000,death_minutes=5000 if y else np.nan,
         feature_latest_minutes=1400,feature_latest_available_minutes=1410,
         feature_availability_proxy_events=2,late_events_rejected=1,invalid_events_rejected=1,vital_count=4)
        for f in names()[5::11]:
            if i%7==0:record[f]=np.nan
        rows.append(record)
        if repeated and i%13==0:
            second=dict(record);second['stay_id']=record['stay_id']+'_repeat';second['admission_id']+= '_repeat';rows.append(second)
    return pd.DataFrame(rows)


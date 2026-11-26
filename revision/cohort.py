"""관측치 선택은 명시적 임상 정책; source 중복 제거의 대체물이 아님."""
import numpy as np
import pandas as pd
from .features import assert_schema,dictionary
from .io import save_frame,write_json,hash_frame

def prepare(raw,dataset,config,out):
    frame=raw.copy();frame['dataset']=dataset
    for col in ['patient_id','admission_id','stay_id','hospital_id']:
        if frame[col].isna().any() or frame[col].astype(str).str.strip().eq('').any():
            raise ValueError(f'{dataset}: missing {col}')
        frame[col]=frame[col].astype(str)
    if frame.stay_id.duplicated().any():raise ValueError('Source/join duplicate stay; repair upstream.')
    required=['admission_age','in_hospital_mortality','icu_out_minutes','hospital_out_minutes','death_minutes']
    frame[required]=frame[required].apply(pd.to_numeric,errors='raise')
    if not frame.in_hospital_mortality.isin([0,1]).all():raise ValueError('Unknown outcome must not become alive')
    lm=config['cohort']['landmark_minutes'];age=config['cohort']['minimum_age']
    if not ((frame.admission_age>=age)&(frame.icu_out_minutes>lm)&(frame.hospital_out_minutes>lm)).all():
        raise ValueError('Cohort violates landmark risk-set/age rule')
    if frame.admission_age.gt(90).any():raise ValueError('Unharmonized deidentified/older age; repair extraction mapping, not downstream clipping')
    deaths=frame.death_minutes.notna()
    if (frame.loc[deaths,'death_minutes']<=lm).any():raise ValueError('Early death in landmark cohort')
    if (frame.in_hospital_mortality.eq(1)&~deaths).any():raise ValueError('Uncertain death time requires exclusion')
    for col in ['feature_latest_minutes','feature_latest_available_minutes']:
        if col not in frame:raise ValueError(f'Missing timestamp audit: {col}')
        if (pd.to_numeric(frame[col],errors='raise').dropna()>=lm).any():raise ValueError('Post-landmark predictor')
    if 'vital_count' not in frame:raise ValueError('Missing vital availability audit')
    flow=[{'stage':'SQL_landmark_sample','rows':len(frame),'patients':frame.patient_id.nunique()}]
    frame=frame.loc[frame.vital_count.fillna(0)>0].copy()
    flow.append({'stage':'has_valid_heart_rate','rows':len(frame),'patients':frame.patient_id.nunique()})
    # A patient observed in several hospitals is excluded, preserving real hospital clients.
    multi=frame.groupby('patient_id').hospital_id.nunique();excluded=set(multi[multi>1].index)
    cross=frame[frame.patient_id.isin(excluded)]
    save_frame(out/'cross_hospital_exclusions.csv',cross[['patient_id','admission_id','stay_id','hospital_id']])
    frame=frame[~frame.patient_id.isin(excluded)].copy()
    flow.append({'stage':'cross_hospital_patient_exclusion','rows':len(frame),'patients':frame.patient_id.nunique(),
                 'excluded_patients':len(excluded),'excluded_stays':len(cross)})
    if config['cohort']['stay_policy']=='first_eligible':
        if dataset=='eicu':raise ValueError('eICU absolute first-admission chronology is unavailable; use all_eligible group policy.')
        frame['intime']=pd.to_datetime(frame['intime'],errors='raise')
        frame=frame.sort_values(['patient_id','intime','stay_id']).groupby('patient_id',sort=False).head(1).copy()
    flow.append({'stage':'stay_policy','rows':len(frame),'patients':frame.patient_id.nunique()})
    hospitals=[]
    if dataset=='eicu':
        count=frame.groupby('hospital_id').size().rename('eligible_stays').reset_index()
        count=count.sort_values(['eligible_stays','hospital_id'],ascending=[False,True])
        n=config['cohort']['hospital_count']
        hospitals=count.hospital_id.tolist() if n is None else count.hospital_id.head(n).tolist()
        save_frame(out/'hospital_selection_all.csv',count.assign(selected=count.hospital_id.isin(hospitals)))
        frame=frame[frame.hospital_id.isin(hospitals)].copy()
        if n is not None and len(hospitals)!=n:raise ValueError('Insufficient eligible hospitals')
    frame['observation_id']=dataset+':'+frame.stay_id
    frame=frame.sort_values('observation_id').reset_index(drop=True)
    if len(frame)==0:raise ValueError('Empty eligible cohort')
    x=assert_schema(frame)
    flow.append({'stage':'stay_policy_and_hospital_selection','rows':len(frame),'patients':frame.patient_id.nunique(),
                 'admissions':frame.admission_id.nunique(),'events':int(frame.in_hospital_mortality.sum())})
    write_json(out/'cohort_audit.json',{'flow':flow,'cross_hospital_patients_excluded':len(excluded),
                'selected_hospitals':hospitals,'source_frame_hash':hash_frame(raw),'cohort_hash':hash_frame(frame),
                'age_population':f'age >= {age}; not automatically designated an adult-only cohort',
                'stay_policy':config['cohort']['stay_policy'],
                'availability_proxy_event_count':int(frame.feature_availability_proxy_events.fillna(0).sum()),
                'availability_limitation':'No proof of actual availability where source lacks entry/store timestamps.',
                'late_events_rejected':int(frame.late_events_rejected.fillna(0).sum()),
                'invalid_events_rejected':int(frame.invalid_events_rejected.fillna(0).sum()),
                'data_purpose':config['purpose'],'sample_limit':config['cohort']['sample_limit']})
    save_frame(out/'feature_dictionary.csv',pd.DataFrame(dictionary(dataset)))
    save_frame(out/'cohort.csv',frame)
    return frame


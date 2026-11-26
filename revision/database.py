"""PostgreSQL SELECT only. Unknown source/version status is explicit."""
import os
import io,re,subprocess,json,time
from pathlib import Path
import pandas as pd
from .io import ROOT,write_json,save_frame,hash_obj,hash_frame
from .sql_builder import extraction_sql,cohort_flow_sql,exclusion_flow_sql
from .features import VITALS,LABS

DB_NAMES={'mimiciii':'mimic','mimiciv':'mimiciv','eicu':'eicu'}
# Per SQL statement: one hour. Allow five extra minutes for WSL startup/output transfer.
STATEMENT_TIMEOUT_MS=3600000
TRANSPORT_TIMEOUT_SECONDS=3900

class WslConnection:
    """Local Windows research host → existing WSL PostgreSQL, always read-only."""
    def __init__(self,dataset):self.db=DB_NAMES[dataset]
    def __enter__(self):return self
    def __exit__(self,*args):return False
    def query(self,sql,params=None):
        def substitute(match):
            v=params[match.group(1)]
            if v is None:return 'NULL'
            if isinstance(v,(int,float)):return str(v)
            raise ValueError('Only numeric/NULL SQL extraction parameters allowed')
        if params:sql=re.sub(r'%\((\w+)\)s',substitute,sql)
        sql=sql.replace('%%','%').strip().rstrip(';')
        command=['wsl.exe','-u','postgres','-e','env',f'PGOPTIONS=-c default_transaction_read_only=on -c statement_timeout={STATEMENT_TIMEOUT_MS}',
          'psql','-X','-v','ON_ERROR_STOP=1','-d',self.db,'-c',f'COPY ({sql}) TO STDOUT WITH (FORMAT CSV,HEADER TRUE)']
        result=subprocess.run(command,capture_output=True,timeout=TRANSPORT_TIMEOUT_SECONDS)
        if result.returncode:raise RuntimeError(result.stderr.decode('utf-8',errors='replace')[:3000])
        return pd.read_csv(io.BytesIO(result.stdout),dtype={k:str for k in ['patient_id','admission_id','stay_id','hospital_id']})

def connect(dataset):
    if os.name=='nt' and os.environ.get('REVISION_DB_TRANSPORT','wsl_psql')=='wsl_psql':return WslConnection(dataset)
    import psycopg
    from dotenv import dotenv_values
    env=dotenv_values(ROOT/'.env')
    return psycopg.connect(host=env.get('DB_HOST','localhost'),port=env.get('DB_PORT','5432'),
           user=env.get('DB_USER','postgres'),password=env.get('DB_PASSWORD'),
           dbname=env.get('DB_EICU',DB_NAMES[dataset]) if dataset=='eicu' else DB_NAMES[dataset],
           connect_timeout=15,options=f'-c default_transaction_read_only=on -c statement_timeout={STATEMENT_TIMEOUT_MS}')

def query(conn,sql,params=None):
    if isinstance(conn,WslConnection):return conn.query(sql,params)
    with conn.cursor() as cur:
        cur.execute(sql,params)
        frame=pd.DataFrame(cur.fetchall(),columns=[x.name for x in cur.description])
        for name in frame:
            if frame[name].map(lambda v:isinstance(v,(dict,list))).any():
                frame[name]=frame[name].map(lambda v:json.dumps(v,sort_keys=True) if isinstance(v,(dict,list)) else v)
        return frame

def audit(dataset,config,out):
    args={'min_age':config['cohort']['minimum_age'],'landmark':config['cohort']['landmark_minutes']}
    with connect(dataset) as conn:
        flow=query(conn,cohort_flow_sql(dataset),args)
        sequential_flow=query(conn,exclusion_flow_sql(dataset),args)
        if int(sequential_flow.stays.sum())!=int(flow.source_rows.iloc[0]):raise ValueError('Source exclusion counts do not reconcile')
        save_frame(out/'source_exclusion_flow.csv',sequential_flow)
        if flow.duplicate_stay_rows.iloc[0]!=0:raise ValueError('Duplicate source/join stay; upstream repair required')
        tables={'mimiciv':[('mimiciv_derived',x,'stay_id') for x in ['icustay_detail','first_day_vitalsign','first_day_lab','first_day_bg','first_day_gcs','first_day_urine_output']]+[('mimiciv_hosp','patients','subject_id')],
                'mimiciii':[('mimiciii','icustays','icustay_id'),('mimiciii','icustay_detail','icustay_id'),('mimiciii','admissions','hadm_id')],
                'eicu':[('eicu_crd','patient','patientunitstayid')]}[dataset]
        stats=[]
        for schema,table,key in tables:
            row=query(conn,f'SELECT count(*) rows,count(DISTINCT {key}) unique_stays,count(*)-count(DISTINCT {key}) duplicate_stay_rows FROM {schema}.{table}').iloc[0].to_dict()
            row['table']=schema+'.'+table;row['key_field']=key;stats.append(row)
            if row['duplicate_stay_rows']:raise ValueError(f'Source duplication: {schema}.{table}')
        if dataset=='mimiciv':
            row=query(conn,'SELECT count(*) rows,count(DISTINCT hadm_id) unique_stays,count(*)-count(DISTINCT hadm_id) duplicate_stay_rows FROM mimiciv_hosp.admissions').iloc[0].to_dict()
            row['table']='mimiciv_hosp.admissions';stats.append(row)
            if row['duplicate_stay_rows']:raise ValueError('Source admission key duplication')
            patient_join=query(conn,'''SELECT count(*) source_stays,count(p.subject_id) matched_patients,
              count(*) FILTER(WHERE p.subject_id IS NULL) orphan_patient_rows FROM mimiciv_derived.icustay_detail i
              LEFT JOIN mimiciv_hosp.patients p USING(subject_id)''')
            if patient_join.orphan_patient_rows.iloc[0]:raise ValueError('Unmatched patient in age-source join')
            save_frame(out/'source_patient_join.csv',patient_join)
        if dataset!='eicu':
            dschema='mimiciv_derived' if dataset=='mimiciv' else 'mimiciii';hschema='mimiciv_hosp' if dataset=='mimiciv' else 'mimiciii'
            joins=query(conn,f'''SELECT count(*) left_source_rows,count(a.hadm_id) matched_admission_rows,
                count(*) FILTER(WHERE a.hadm_id IS NULL) orphan_admission_rows
                FROM {dschema}.icustay_detail i LEFT JOIN {hschema}.admissions a USING(hadm_id,subject_id)''')
            if joins.orphan_admission_rows.iloc[0]:raise ValueError('Orphan stay/admission join requires upstream investigation')
        else:
            joins=query(conn,'''SELECT count(*) left_source_rows,count(DISTINCT patientunitstayid) matched_admission_rows,
                count(*) FILTER(WHERE patienthealthsystemstayid IS NULL OR uniquepid IS NULL) orphan_admission_rows FROM eicu_crd.patient''')
        save_frame(out/'source_join_cardinality.csv',joins)
        if dataset=='eicu':
            category=query(conn,"SELECT age,hospitaldischargestatus,unitdischargestatus,count(*) rows FROM eicu_crd.patient GROUP BY 1,2,3")
            save_frame(out/'source_age_outcome_categories.csv',category)
        schemas=query(conn,"SELECT table_schema,table_name,column_name,data_type FROM information_schema.columns WHERE table_schema IN ('mimiciii','mimiciv_icu','mimiciv_hosp','mimiciv_derived','eicu_crd') ORDER BY 1,2,ordinal_position")
        indexes=query(conn,"SELECT schemaname,tablename,indexname,indexdef FROM pg_indexes WHERE schemaname IN ('mimiciii','mimiciv_icu','mimiciv_hosp','mimiciv_derived','eicu_crd')")
        if dataset=='mimiciv':
            legacy=query(conn,'''SELECT count(*) rows,count(DISTINCT idx.stay_id) unique_stays,
              count(*)-count(DISTINCT idx.stay_id) duplicate_stay_rows
              FROM mimiciv_derived.icustay_detail idx
              JOIN mimiciv_derived.first_day_vitalsign v USING(stay_id)
              LEFT JOIN mimiciv_derived.first_day_lab l USING(stay_id)
              LEFT JOIN mimiciv_derived.first_day_bg bg USING(stay_id)
              LEFT JOIN mimiciv_derived.first_day_gcs g USING(stay_id)
              LEFT JOIN mimiciv_derived.first_day_urine_output u USING(stay_id)
              WHERE idx.admission_age>=16 AND idx.icustay_seq=1''')
            if legacy.duplicate_stay_rows.iloc[0]:raise ValueError('Historical MIMIC-IV join duplication has recurred')
            save_frame(out/'historical_mimiciv_join_audit.csv',legacy)
        if dataset!='eicu':
            hs='mimiciv_hosp' if dataset=='mimiciv' else 'mimiciii'
            vs='mimiciv_icu' if dataset=='mimiciv' else 'mimiciii'
            ids=sorted({i for _,items,_,_ in VITALS.values() for i in items if dataset!='mimiciv' or i>=200000})
            labids=sorted(v[0] for v in LABS.values())
            itemdict=query(conn,f'SELECT itemid,label FROM {vs}.d_items WHERE itemid IN ({",".join(map(str,ids))})')
            labdict=query(conn,f'SELECT itemid,label,fluid FROM {hs}.d_labitems WHERE itemid IN ({",".join(map(str,labids))})')
            save_frame(out/'source_vital_item_dictionary.csv',itemdict);save_frame(out/'source_lab_item_dictionary.csv',labdict)
            missing=set(labids)-set(labdict.itemid)
            if missing:raise ValueError(f'Unresolved source lab item mappings: {sorted(missing)}')
        constraints=query(conn,"""SELECT n.nspname schema_name,c.relname table_name,k.conname constraint_name,
          pg_get_constraintdef(k.oid) definition FROM pg_constraint k JOIN pg_class c ON c.oid=k.conrelid
          JOIN pg_namespace n ON n.oid=c.relnamespace WHERE k.contype IN ('p','u')
          AND n.nspname IN ('mimiciii','mimiciv_icu','mimiciv_hosp','eicu_crd')""")
    out.mkdir(parents=True,exist_ok=True)
    save_frame(out/'source_duplicate_audit.csv',pd.DataFrame(stats));save_frame(out/'source_cohort_flow.csv',flow)
    save_frame(out/'source_schema.csv',schemas);save_frame(out/'source_indexes.csv',indexes)
    save_frame(out/'source_unique_constraints.csv',constraints)
    write_json(out/'audit_manifest.json',{'dataset':dataset,'database':DB_NAMES[dataset],
      'flow_query_hash':hash_obj(cohort_flow_sql(dataset)),'status':'passed','scope':'stay-level duplication and schema; event availability audited in extraction',
      'version':config['database_versions'].get(dataset),'version_status':'not independently verified' if not config['database_versions'].get(dataset) else 'user/config specified'})
    return flow

def render_extraction_sql(dataset):
    sql=extraction_sql(dataset)
    # Cast the small cohort key, not the indexed source key.
    sql=sql.replace('ce.stay_id::text=c.stay_id','ce.stay_id=c.stay_id::integer')
    sql=sql.replace('ce.icustay_id::text=c.stay_id','ce.icustay_id=c.stay_id::integer')
    sql=sql.replace('oe.stay_id::text=c.stay_id','oe.stay_id=c.stay_id::integer')
    sql=sql.replace('oe.icustay_id::text=c.stay_id','oe.icustay_id=c.stay_id::integer')
    sql=sql.replace('le.hadm_id::text=c.admission_id','le.hadm_id=c.admission_id::integer').replace('le.subject_id::text=c.patient_id','le.subject_id=c.patient_id::integer')
    for alias in ['vp','va','le','n','o']:sql=sql.replace(f'{alias}.patientunitstayid::text=c.stay_id',f'{alias}.patientunitstayid=c.stay_id::integer')
    return sql

def extract(dataset,config,out):
    flow=audit(dataset,config,out/'source_audit')
    if config['cohort']['sample_limit'] is not None:
        raise ValueError('Database extraction cannot truncate the clinical risk set, including validation runs')
    sql=render_extraction_sql(dataset)
    args={'min_age':config['cohort']['minimum_age'],'landmark':config['cohort']['landmark_minutes'],'limit':config['cohort']['sample_limit'],'hospital_count':config['cohort']['hospital_count']}
    # Save the SQL and parameters before execution, including failed queries.
    (out/'executed_query.sql').write_text(sql,encoding='utf-8')
    write_json(out/'extraction_request.json',{'dataset':dataset,'query_hash':hash_obj(sql),'parameters':args,
      'expected_landmark_rows':int(flow.landmark_rows.iloc[0]),'sql_statement_timeout_ms':STATEMENT_TIMEOUT_MS,
      'transport_timeout_seconds':TRANSPORT_TIMEOUT_SECONDS,'scope':'full eligible risk set; no SQL sampling'})
    started=time.perf_counter()
    print('SQL START',dataset,'expected_stays',int(flow.landmark_rows.iloc[0]),'untruncated',flush=True)
    with connect(dataset) as conn:frame=query(conn,sql,args)
    elapsed=time.perf_counter()-started
    print('SQL COMPLETE',dataset,'rows',len(frame),'seconds',round(elapsed,2),flush=True)
    if len(frame)!=int(flow.landmark_rows.iloc[0]):raise ValueError('Full extraction cardinality differs from independent source eligibility audit')
    if frame.stay_id.duplicated().any():raise ValueError('Final extraction duplicate stay')
    (out/'executed_query.sql').write_text(sql,encoding='utf-8')
    write_json(out/'extraction_manifest.json',{'dataset':dataset,'source':'database','query_hash':hash_obj(sql),'parameters':args,
       'source_frame_hash':hash_frame(frame),'frame_dtypes':{k:str(v) for k,v in frame.dtypes.items()},'rows':len(frame),'unique_stays':frame.stay_id.nunique(),'unique_patients':frame.patient_id.nunique(),
       'sql_elapsed_seconds':elapsed,'untruncated':True,'expected_landmark_rows':int(flow.landmark_rows.iloc[0]),
       'purpose':config['purpose'],'late_events_rejected':int(frame.late_events_rejected.sum()),
       'invalid_events_rejected':int(frame.invalid_events_rejected.sum()),
       'age_topcoded_rows':int(frame.age_topcoded.map(lambda v:str(v).lower() in ['t','true']).sum()),
       'age_representation':'values at/above 90 and MIMIC-IV deidentified anchor_age=91 represented as 90+ category, not exact age'})
    per_concept=[]
    for row in frame.itertuples():
        value=row.feature_event_audit
        value=json.loads(value) if isinstance(value,str) else value
        if isinstance(value,dict):
            for concept,counts in value.items():per_concept.append({'stay_id':row.stay_id,'concept':concept,**counts})
    if per_concept:
        details=pd.DataFrame(per_concept);save_frame(out/'feature_event_audit.csv',details)
        countcols=['source_events','accepted_events','late_events','invalid_events','availability_unknown_events','identical_event_candidates']
        save_frame(out/'feature_event_summary.csv',details.groupby('concept')[countcols].sum().reset_index())
        write_json(out/'event_audit_semantics.json',{'scope':'mapped source events from first 25h; accepted events strictly before 24h',
           'invalid_and_late_counts':'overlapping diagnostics; not mutually exclusive flow exclusions',
           'identical_event_candidates':'equal mapped value/time entries are audit candidates, not proven duplicated source rows; no automatic deduplication',
           'missing_unit':'source item/concept unit convention is used when unit absent; absence does not establish verified unit',
           'gcs_limitation':'complete time-matched MIMIC components with recorded ETT excluded; sedation/medication causality is not inferred; eICU recorded total only'})
    save_frame(out/'extracted.csv',frame);return frame

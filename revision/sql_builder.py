"""원천 이벤트에서 24시간 이전 관측치만 집계. 기존 first_day 테이블 재사용 금지."""
from .features import VITALS,LABS,LAB_LIMITS

def values(rows):
    def literal(v):
        if v is None:return 'NULL'
        if isinstance(v,str):return "'"+v.replace("'","''")+"'"
        return str(v)
    return ',\n'.join('('+','.join(literal(v) for v in row)+')' for row in rows)

def _mimic_cohort(ds):
    if ds=='mimiciv':
        return '''SELECT i.subject_id::text patient_id,i.hadm_id::text admission_id,i.stay_id::text stay_id,
          'single_center'::text hospital_id,NULL::text icu_data_source,i.gender,
          CASE WHEN p.anchor_age=91 OR i.admission_age>=90 THEN 90 ELSE i.admission_age END admission_age,
          i.admission_age source_admission_age,(p.anchor_age=91 OR i.admission_age>=90) age_topcoded,
          a.hospital_expire_flag::integer in_hospital_mortality,i.icu_intime intime,i.icu_outtime outtime,
          a.dischtime hospital_dischtime,a.deathtime,i.icu_intime+interval '24 hours' landmark_time,
          EXTRACT(EPOCH FROM (i.icu_outtime-i.icu_intime))/60 icu_out_minutes,
          EXTRACT(EPOCH FROM (a.dischtime-i.icu_intime))/60 hospital_out_minutes,
          EXTRACT(EPOCH FROM (a.deathtime-i.icu_intime))/60 death_minutes
          FROM mimiciv_derived.icustay_detail i JOIN LATERAL
          (SELECT * FROM mimiciv_hosp.admissions a0 WHERE a0.hadm_id=i.hadm_id AND a0.subject_id=i.subject_id OFFSET 0) a ON true
          JOIN mimiciv_hosp.patients p ON p.subject_id=i.subject_id'''
    return '''SELECT i.subject_id::text patient_id,i.hadm_id::text admission_id,i.icustay_id::text stay_id,
          'single_center'::text hospital_id,s.dbsource::text icu_data_source,i.gender,
          CASE WHEN i.admission_age>=90 THEN 90 ELSE i.admission_age END admission_age,
          i.admission_age source_admission_age,(i.admission_age>=90) age_topcoded,
          a.hospital_expire_flag::integer in_hospital_mortality,i.intime,i.outtime,
          a.dischtime hospital_dischtime,a.deathtime,i.intime+interval '24 hours' landmark_time,
          EXTRACT(EPOCH FROM (i.outtime-i.intime))/60 icu_out_minutes,
          EXTRACT(EPOCH FROM (a.dischtime-i.intime))/60 hospital_out_minutes,
          EXTRACT(EPOCH FROM (a.deathtime-i.intime))/60 death_minutes
          FROM mimiciii.icustay_detail i JOIN mimiciii.icustays s USING(icustay_id)
          JOIN LATERAL (SELECT * FROM mimiciii.admissions a0 WHERE a0.hadm_id=i.hadm_id AND a0.subject_id=i.subject_id OFFSET 0) a ON true'''

def _eicu_cohort():
    return '''SELECT NULLIF(trim(p.uniquepid),'') patient_id,p.patienthealthsystemstayid::text admission_id,
      p.patientunitstayid::text stay_id,p.hospitalid::text hospital_id,NULL::text icu_data_source,p.gender,
      CASE WHEN replace(trim(p.age),' ','')='>89' THEN 90 WHEN trim(p.age) ~ '^[0-9]+$' THEN least(trim(p.age)::numeric,90) END admission_age,
      p.age source_admission_age,(replace(trim(p.age),' ','')='>89' OR CASE WHEN trim(p.age) ~ '^[0-9]+$' THEN trim(p.age)::numeric>=90 ELSE false END) age_topcoded,
      CASE WHEN lower(p.hospitaldischargestatus)='expired' THEN 1
           WHEN lower(p.hospitaldischargestatus)='alive' THEN 0 END in_hospital_mortality,
      NULL::timestamp intime,NULL::timestamp outtime,NULL::timestamp hospital_dischtime,
      NULL::timestamp deathtime,NULL::timestamp landmark_time,
      p.unitdischargeoffset::numeric icu_out_minutes,p.hospitaldischargeoffset::numeric hospital_out_minutes,
      CASE WHEN lower(p.unitdischargestatus)='expired' THEN p.unitdischargeoffset
           WHEN lower(p.hospitaldischargestatus)='expired' THEN p.hospitaldischargeoffset END::numeric death_minutes
      FROM eicu_crd.patient p'''

ELIGIBLE='''patient_id IS NOT NULL AND admission_age >= %(min_age)s AND in_hospital_mortality IN (0,1)
  AND icu_out_minutes > %(landmark)s AND hospital_out_minutes > %(landmark)s
  AND (death_minutes IS NULL OR death_minutes > %(landmark)s)
  AND NOT (in_hospital_mortality=1 AND death_minutes IS NULL)'''

def cohort_flow_sql(ds):
    sql=_eicu_cohort() if ds=='eicu' else _mimic_cohort(ds)
    return f'''WITH raw AS ({sql}) SELECT count(*) source_rows,count(DISTINCT stay_id) unique_stays,
       count(DISTINCT patient_id) unique_patients,count(*)-count(DISTINCT stay_id) duplicate_stay_rows,
       count(*) FILTER(WHERE patient_id IS NULL) missing_patient,
       count(*) FILTER(WHERE admission_age IS NULL OR admission_age < %(min_age)s) age_excluded,
       count(*) FILTER(WHERE in_hospital_mortality IS NULL) unknown_outcome,
       count(*) FILTER(WHERE icu_out_minutes<=%(landmark)s) early_icu_exit,
       count(*) FILTER(WHERE death_minutes<=%(landmark)s) early_death,
       count(*) FILTER(WHERE in_hospital_mortality=1 AND death_minutes IS NULL) uncertain_death_time,
       count(*) FILTER(WHERE {ELIGIBLE}) landmark_rows FROM raw'''

def exclusion_flow_sql(ds):
    raw=_eicu_cohort() if ds=='eicu' else _mimic_cohort(ds)
    return f'''WITH raw AS ({raw}), classified AS (SELECT *,CASE
      WHEN patient_id IS NULL THEN '01_missing_patient'
      WHEN admission_age IS NULL OR admission_age<%(min_age)s THEN '02_age'
      WHEN in_hospital_mortality IS NULL THEN '03_unknown_outcome'
      WHEN death_minutes<=%(landmark)s THEN '04_early_death'
      WHEN in_hospital_mortality=1 AND death_minutes IS NULL THEN '05_unknown_death_time'
      WHEN icu_out_minutes IS NULL OR hospital_out_minutes IS NULL THEN '06_unknown_exit_time'
      WHEN icu_out_minutes<=%(landmark)s THEN '07_early_icu_exit'
      WHEN hospital_out_minutes<=%(landmark)s THEN '08_early_hospital_exit'
      ELSE '09_landmark_eligible' END reason FROM raw)
      SELECT reason,count(*) stays,count(DISTINCT patient_id) patients,count(DISTINCT admission_id) admissions,
       count(*) FILTER(WHERE in_hospital_mortality=1) deaths FROM classified GROUP BY reason ORDER BY reason'''

def extraction_sql(ds):
    cohort=_eicu_cohort() if ds=='eicu' else _mimic_cohort(ds)
    # All profiles extract the full eligible risk set. Hospital selection follows
    # feature availability and patient exclusions in cohort.prepare, identically.
    prefix=f'''-- Generated from revision/sql_builder.py. Read-only SELECT. No outcome predictors.
WITH raw AS MATERIALIZED ({cohort}), eligible AS
 (SELECT * FROM raw WHERE CASE WHEN {ELIGIBLE} THEN true ELSE false END),
c AS MATERIALIZED (SELECT * FROM eligible),
'''
    events=_eicu_events() if ds=='eicu' else _mimic_events(ds)
    columns=[]
    for name in VITALS:
        for agg in ['min','max','mean']:
            fun='AVG' if agg=='mean' else agg.upper()
            columns.append(f"{fun}(value) FILTER(WHERE concept='{name}') AS {name}_{agg}")
    for name in LABS:
        for agg in ['min','max']+(['mean'] if name=='glucose' else []):
            fun='AVG' if agg=='mean' else agg.upper()
            columns.append(f"{fun}(value) FILTER(WHERE concept='{name}') AS {name}_{agg}")
    columns+= ["MIN(value) FILTER(WHERE concept='gcs') glasgow_coma_scale_min",
               "CASE WHEN SUM(value) FILTER(WHERE concept='urine')>=0 THEN SUM(value) FILTER(WHERE concept='urine') END urine_output_24h",
               "count(*) FILTER(WHERE concept='heart_rate') vital_count",
               'max(event_minutes) feature_latest_minutes','max(available_minutes) feature_latest_available_minutes',
               'count(*) FILTER(WHERE available_minutes IS NULL) feature_availability_proxy_events']
    pivot=',\n'.join(columns)
    return prefix+events+f''',accepted AS (SELECT * FROM events WHERE event_minutes>=0 AND event_minutes<%(landmark)s
      AND (available_minutes IS NULL OR available_minutes<%(landmark)s) AND value IS NOT NULL),
agg AS (SELECT stay_id,{pivot} FROM accepted GROUP BY stay_id),
concept_audit AS (SELECT stay_id,concept,count(*) source_events,
 count(*) FILTER(WHERE value IS NULL) invalid_events,
 count(*) FILTER(WHERE event_minutes>=%(landmark)s OR available_minutes>=%(landmark)s) late_events,
 count(*) FILTER(WHERE value IS NOT NULL AND event_minutes>=0 AND event_minutes<%(landmark)s
   AND (available_minutes IS NULL OR available_minutes<%(landmark)s)) accepted_events,
 count(*) FILTER(WHERE available_minutes IS NULL) availability_unknown_events,
 min(event_minutes) earliest_event_minutes,max(event_minutes) latest_event_minutes,
 max(available_minutes) latest_available_minutes,
 count(*)-count(DISTINCT (value,event_minutes,available_minutes)) identical_event_candidates
 FROM events GROUP BY stay_id,concept),
event_audit AS (SELECT stay_id,sum(late_events) late_events_rejected,sum(invalid_events) invalid_events_rejected,
 jsonb_object_agg(concept,jsonb_build_object('source_events',source_events,'invalid_events',invalid_events,
 'late_events',late_events,'accepted_events',accepted_events,'availability_unknown_events',availability_unknown_events,
 'earliest_event_minutes',earliest_event_minutes,'latest_event_minutes',latest_event_minutes,
 'latest_available_minutes',latest_available_minutes,'identical_event_candidates',identical_event_candidates)) feature_event_audit
 FROM concept_audit GROUP BY stay_id)
SELECT c.*,CASE WHEN lower(trim(gender)) IN ('f','female') THEN 1.0
 WHEN lower(trim(gender)) IN ('m','male') THEN 0.0 END gender_female,
 {','.join('a.'+x.split(' AS ')[-1] if ' AS ' in x else 'a.'+x.split()[-1] for x in columns)},
 coalesce(e.late_events_rejected,0) late_events_rejected,
 coalesce(e.invalid_events_rejected,0) invalid_events_rejected,e.feature_event_audit
 FROM c LEFT JOIN agg a USING(stay_id) LEFT JOIN event_audit e USING(stay_id)
 ORDER BY c.hospital_id,c.patient_id,c.stay_id;'''

def _lab_mapping():return values([(v[0],k,v[2],LAB_LIMITS.get(k)) for k,v in LABS.items()])

def _unit_valid(unit_col):
    return f'''(NULLIF({unit_col},'') IS NULL OR
      (m.unit='mmol/L' AND lower(replace({unit_col},' ','')) IN ('mmol/l','meq/l')) OR
      (m.unit='mg/dL' AND lower(replace({unit_col},' ',''))='mg/dl') OR
      (m.unit='g/dL' AND lower(replace({unit_col},' ','')) IN ('g/dl','gm/dl')) OR
      (m.unit='K/uL' AND lower(replace({unit_col},' ','')) IN ('k/ul','k/mcl','k/mm3','10^3/ul','10*3/ul')) OR
      (m.unit='%' AND {unit_col}='%%') OR
      (m.unit='sec' AND lower({unit_col}) IN ('sec','s','seconds')) OR
      (m.unit='mmHg' AND lower(replace({unit_col},' ',''))='mmhg') OR
      (m.unit='pH' AND lower({unit_col}) IN ('ph','units','unit')) OR
      (m.unit='ratio' AND lower({unit_col}) IN ('ratio','units','unit','inr')))'''

def _mimic_events(ds):
    iv=ds=='mimiciv';schema='mimiciv_icu' if iv else 'mimiciii';hosp='mimiciv_hosp' if iv else 'mimiciii'
    stay='stay_id' if iv else 'icustay_id';rows=[]
    for concept,(unit,ids,lo,hi) in VITALS.items():
        for item in ids:
            if iv and item<200000:continue
            rows.append((item,concept,lo,hi,item in [678,223761]))
    mapvals=values(rows)
    labavailable='EXTRACT(EPOCH FROM (le.storetime-c.intime))/60' if iv else 'NULL::numeric'
    labsid='labevent_id' if iv else 'row_id'
    error='' if iv else 'AND coalesce(ce.error,0)=0'
    urine_ids=[226559,226560,226561,226584,226563,226564,226565,226567,226557,226558,227488,227489]
    if not iv:urine_ids+= [40055,43175,40069,40094,40715,40473,40085,40057,40056,40405,40428,40086,40096,40651]
    return f'''vm(itemid,concept,lo,hi,fahrenheit) AS (VALUES {mapvals}),
lm(itemid,concept,unit,upper_bound) AS (VALUES {_lab_mapping()}),
chart_values AS (SELECT c.stay_id,c.intime,ce.charttime,ce.storetime,vm.concept,
 CASE WHEN vm.fahrenheit THEN (ce.valuenum-32)/1.8 ELSE ce.valuenum END value,vm.lo,vm.hi
 FROM c JOIN {schema}.chartevents ce ON ce.{stay}::text=c.stay_id
 JOIN vm ON ce.itemid=vm.itemid WHERE ce.charttime>=c.intime AND ce.charttime<c.intime+interval '25 hours' {error}),
gcs_raw AS (SELECT c.stay_id,c.intime,ce.charttime,max(ce.storetime) storetime,
 max(ce.valuenum) FILTER(WHERE ce.itemid IN (184,220739) AND ce.valuenum BETWEEN 1 AND 4) eyes,
 max(ce.valuenum) FILTER(WHERE ce.itemid IN (454,223901) AND ce.valuenum BETWEEN 1 AND 6) motor,
 max(ce.valuenum) FILTER(WHERE ce.itemid IN (723,223900) AND ce.valuenum BETWEEN 1 AND 5
 AND position('ett' in lower(coalesce(ce.value,'')))=0) verbal
 FROM c JOIN {schema}.chartevents ce ON ce.{stay}::text=c.stay_id
 WHERE ce.itemid IN (184,220739,454,223901,723,223900) AND ce.charttime>=c.intime
 AND ce.charttime<c.intime+interval '25 hours' {error}
 GROUP BY c.stay_id,c.intime,ce.charttime),
events AS (
 SELECT cv.stay_id,cv.concept,
 CASE WHEN cv.value>cv.lo AND cv.value<cv.hi THEN cv.value END::double precision value,
 EXTRACT(EPOCH FROM(cv.charttime-cv.intime))/60 event_minutes,
 EXTRACT(EPOCH FROM(cv.storetime-cv.intime))/60 available_minutes
 FROM chart_values cv
 UNION ALL SELECT c.stay_id,m.concept,
 CASE WHEN {_unit_valid('le.valueuom')} AND le.valuenum>0
 AND (m.upper_bound IS NULL OR le.valuenum<=m.upper_bound)
 AND (m.concept<>'blood_ph' OR le.valuenum BETWEEN 6 AND 9) THEN le.valuenum END::double precision,
 EXTRACT(EPOCH FROM(le.charttime-c.intime))/60,{labavailable}
 FROM c JOIN {hosp}.labevents le ON le.hadm_id::text=c.admission_id AND le.subject_id::text=c.patient_id
 JOIN lm m ON le.itemid=m.itemid
 WHERE le.charttime>=c.intime AND le.charttime<c.intime+interval '25 hours'
 UNION ALL SELECT stay_id,'gcs',(eyes+motor+verbal)::double precision,
 EXTRACT(EPOCH FROM(charttime-intime))/60,EXTRACT(EPOCH FROM(storetime-intime))/60 FROM gcs_raw
 UNION ALL SELECT c.stay_id,'urine',CASE WHEN oe.value>=0 AND oe.value<10000
 AND (oe.valueuom IS NULL OR lower(oe.valueuom)='ml')
 THEN CASE WHEN oe.itemid=227488 THEN -oe.value ELSE oe.value END END::double precision,
 EXTRACT(EPOCH FROM(oe.charttime-c.intime))/60,EXTRACT(EPOCH FROM(oe.storetime-c.intime))/60
 FROM c JOIN {schema}.outputevents oe ON oe.{stay}::text=c.stay_id
 WHERE oe.itemid IN ({','.join(map(str,urine_ids))}) AND oe.charttime>=c.intime
 AND oe.charttime<c.intime+interval '25 hours')'''

def _eicu_events():
    vitalcols={'heart_rate':('vp','heartrate'),'respiratory_rate':('vp','respiration'),
     'temperature_celsius':('vp','temperature'),'oxygen_saturation':('vp','sao2'),
     'systolic_blood_pressure':('va','noninvasivesystolic'),
     'diastolic_blood_pressure':('va','noninvasivediastolic'),
     'mean_arterial_pressure':('va','noninvasivemean')}
    parts=[]
    # One source-table scan per vital table, preserving every concept including
    # NULL/invalid readings. Separate SELECT branches previously scanned 4+3 times.
    for alias,table in [('vp','vitalperiodic'),('va','vitalaperiodic')]:
        entries=[]
        for name,(source,col) in vitalcols.items():
            if source!=alias:continue
            lo,hi=VITALS[name][2:]
            entries.append(f"('{name}',{alias}.{col}::double precision,{lo}::double precision,{hi}::double precision)")
        parts.append(f'''SELECT c.stay_id,v.concept,
          CASE WHEN v.reading>v.lo AND v.reading<v.hi THEN v.reading END::double precision value,
          {alias}.observationoffset::numeric event_minutes,NULL::numeric available_minutes
          FROM c JOIN eicu_crd.{table} {alias} ON {alias}.patientunitstayid::text=c.stay_id
          CROSS JOIN LATERAL (VALUES {','.join(entries)}) v(concept,reading,lo,hi)
          WHERE {alias}.observationoffset>=0 AND {alias}.observationoffset<1500''')
    mapvals=values([(v[1],k,v[2],LAB_LIMITS.get(k)) for k,v in LABS.items()])
    units="coalesce(nullif(le.labmeasurenamesystem,''),le.labmeasurenameinterface)"
    parts.append(f'''SELECT c.stay_id,m.concept,
      CASE WHEN {_unit_valid(units)} AND le.labresult>0
      AND (m.upper_bound IS NULL OR le.labresult<=m.upper_bound)
      AND (m.concept<>'blood_ph' OR le.labresult BETWEEN 6 AND 9) THEN le.labresult END::double precision,
      le.labresultoffset::numeric,le.labresultrevisedoffset::numeric
      FROM c JOIN eicu_crd.lab le ON le.patientunitstayid::text=c.stay_id
      JOIN lm m ON lower(trim(le.labname))=m.labname
      WHERE le.labresultoffset>=0 AND le.labresultoffset<1500''')
    parts.append('''SELECT c.stay_id,'gcs',CASE WHEN trim(n.nursingchartvalue) ~ '^[0-9]{1,2}([.]0+)?$'
      THEN CASE WHEN trim(n.nursingchartvalue)::numeric BETWEEN 3 AND 15 THEN trim(n.nursingchartvalue)::double precision END END,
      n.nursingchartoffset::numeric,n.nursingchartentryoffset::numeric
      FROM c JOIN eicu_crd.nursecharting n ON n.patientunitstayid::text=c.stay_id
      WHERE n.nursingchartoffset>=0 AND n.nursingchartoffset<1500
      AND ((n.nursingchartcelltypevallabel='Glasgow coma score' AND n.nursingchartcelltypevalname='GCS Total')
       OR (n.nursingchartcelltypevallabel='Score (Glasgow Coma Scale)' AND n.nursingchartcelltypevalname='Value'))''')
    parts.append('''SELECT c.stay_id,'urine',CASE WHEN o.cellvaluenumeric>=0 AND o.cellvaluenumeric<10000
      THEN o.cellvaluenumeric::double precision END,o.intakeoutputoffset::numeric,o.intakeoutputentryoffset::numeric
      FROM c JOIN eicu_crd.intakeoutput o ON o.patientunitstayid::text=c.stay_id
      WHERE o.intakeoutputoffset>=0 AND o.intakeoutputoffset<1500
      AND position('Output (ml)' in o.cellpath)>0
      AND lower(trim(o.celllabel)) IN ('urine','sn urine output(ml)','suprapubic urine output','urine catheter',
      'urine output (ml)-urethral catheter','urine output-foley','urine output-nephrostomy',
      'urine output-urine output','urine, l neph:','urine, void:')''')
    return f'lm(labname,concept,unit,upper_bound) AS (VALUES {mapvals}),events AS ('+'\nUNION ALL\n'.join(parts)+')'

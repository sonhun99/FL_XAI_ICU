-- Generated from revision/sql_builder.py. Read-only SELECT. No outcome predictors.
WITH raw AS MATERIALIZED (SELECT NULLIF(trim(p.uniquepid),'') patient_id,p.patienthealthsystemstayid::text admission_id,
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
      FROM eicu_crd.patient p), eligible AS
 (SELECT * FROM raw WHERE CASE WHEN patient_id IS NOT NULL AND admission_age >= %(min_age)s AND in_hospital_mortality IN (0,1)
  AND icu_out_minutes > %(landmark)s AND hospital_out_minutes > %(landmark)s
  AND (death_minutes IS NULL OR death_minutes > %(landmark)s)
  AND NOT (in_hospital_mortality=1 AND death_minutes IS NULL) THEN true ELSE false END),
c AS MATERIALIZED (SELECT * FROM eligible),
lm(labname,concept,unit,upper_bound) AS (VALUES ('anion gap','anion_gap','mmol/L',10000),
('albumin','albumin','g/dL',10),
('total bilirubin','total_bilirubin','mg/dL',150),
('bicarbonate','bicarbonate','mmol/L',10000),
('chloride','chloride','mmol/L',10000),
('creatinine','creatinine','mg/dL',150),
('glucose','glucose','mg/dL',10000),
('hct','hematocrit','%',100),
('hgb','hemoglobin','g/dL',50),
('sodium','sodium','mmol/L',200),
('potassium','potassium','mmol/L',30),
('bun','blood_urea_nitrogen','mg/dL',300),
('platelets x 1000','platelet_count','K/uL',10000),
('wbc x 1000','white_blood_cell_count','K/uL',1000),
('pt - inr','international_normalized_ratio','ratio',50),
('pt','prothrombin_time','sec',150),
('ptt','partial_thromboplastin_time','sec',150),
('lactate','lactate','mmol/L',50),
('ph','blood_ph','pH',NULL),
('pao2','blood_po2','mmHg',NULL),
('paco2','blood_pco2','mmHg',NULL)),events AS (SELECT c.stay_id,v.concept,
          CASE WHEN v.reading>v.lo AND v.reading<v.hi THEN v.reading END::double precision value,
          vp.observationoffset::numeric event_minutes,NULL::numeric available_minutes
          FROM c JOIN eicu_crd.vitalperiodic vp ON vp.patientunitstayid::text=c.stay_id
          CROSS JOIN LATERAL (VALUES ('heart_rate',vp.heartrate::double precision,0::double precision,300::double precision),('respiratory_rate',vp.respiration::double precision,0::double precision,70::double precision),('temperature_celsius',vp.temperature::double precision,10::double precision,50::double precision),('oxygen_saturation',vp.sao2::double precision,0::double precision,100.00001::double precision)) v(concept,reading,lo,hi)
          WHERE vp.observationoffset>=0 AND vp.observationoffset<1500
UNION ALL
SELECT c.stay_id,v.concept,
          CASE WHEN v.reading>v.lo AND v.reading<v.hi THEN v.reading END::double precision value,
          va.observationoffset::numeric event_minutes,NULL::numeric available_minutes
          FROM c JOIN eicu_crd.vitalaperiodic va ON va.patientunitstayid::text=c.stay_id
          CROSS JOIN LATERAL (VALUES ('systolic_blood_pressure',va.noninvasivesystolic::double precision,0::double precision,400::double precision),('diastolic_blood_pressure',va.noninvasivediastolic::double precision,0::double precision,300::double precision),('mean_arterial_pressure',va.noninvasivemean::double precision,0::double precision,300::double precision)) v(concept,reading,lo,hi)
          WHERE va.observationoffset>=0 AND va.observationoffset<1500
UNION ALL
SELECT c.stay_id,m.concept,
      CASE WHEN (NULLIF(coalesce(nullif(le.labmeasurenamesystem,''),le.labmeasurenameinterface),'') IS NULL OR
      (m.unit='mmol/L' AND lower(replace(coalesce(nullif(le.labmeasurenamesystem,''),le.labmeasurenameinterface),' ','')) IN ('mmol/l','meq/l')) OR
      (m.unit='mg/dL' AND lower(replace(coalesce(nullif(le.labmeasurenamesystem,''),le.labmeasurenameinterface),' ',''))='mg/dl') OR
      (m.unit='g/dL' AND lower(replace(coalesce(nullif(le.labmeasurenamesystem,''),le.labmeasurenameinterface),' ','')) IN ('g/dl','gm/dl')) OR
      (m.unit='K/uL' AND lower(replace(coalesce(nullif(le.labmeasurenamesystem,''),le.labmeasurenameinterface),' ','')) IN ('k/ul','k/mcl','k/mm3','10^3/ul','10*3/ul')) OR
      (m.unit='%' AND coalesce(nullif(le.labmeasurenamesystem,''),le.labmeasurenameinterface)='%%') OR
      (m.unit='sec' AND lower(coalesce(nullif(le.labmeasurenamesystem,''),le.labmeasurenameinterface)) IN ('sec','s','seconds')) OR
      (m.unit='mmHg' AND lower(replace(coalesce(nullif(le.labmeasurenamesystem,''),le.labmeasurenameinterface),' ',''))='mmhg') OR
      (m.unit='pH' AND lower(coalesce(nullif(le.labmeasurenamesystem,''),le.labmeasurenameinterface)) IN ('ph','units','unit')) OR
      (m.unit='ratio' AND lower(coalesce(nullif(le.labmeasurenamesystem,''),le.labmeasurenameinterface)) IN ('ratio','units','unit','inr'))) AND le.labresult>0
      AND (m.upper_bound IS NULL OR le.labresult<=m.upper_bound)
      AND (m.concept<>'blood_ph' OR le.labresult BETWEEN 6 AND 9) THEN le.labresult END::double precision,
      le.labresultoffset::numeric,le.labresultrevisedoffset::numeric
      FROM c JOIN eicu_crd.lab le ON le.patientunitstayid::text=c.stay_id
      JOIN lm m ON lower(trim(le.labname))=m.labname
      WHERE le.labresultoffset>=0 AND le.labresultoffset<1500
UNION ALL
SELECT c.stay_id,'gcs',CASE WHEN trim(n.nursingchartvalue) ~ '^[0-9]{1,2}([.]0+)?$'
      THEN CASE WHEN trim(n.nursingchartvalue)::numeric BETWEEN 3 AND 15 THEN trim(n.nursingchartvalue)::double precision END END,
      n.nursingchartoffset::numeric,n.nursingchartentryoffset::numeric
      FROM c JOIN eicu_crd.nursecharting n ON n.patientunitstayid::text=c.stay_id
      WHERE n.nursingchartoffset>=0 AND n.nursingchartoffset<1500
      AND ((n.nursingchartcelltypevallabel='Glasgow coma score' AND n.nursingchartcelltypevalname='GCS Total')
       OR (n.nursingchartcelltypevallabel='Score (Glasgow Coma Scale)' AND n.nursingchartcelltypevalname='Value'))
UNION ALL
SELECT c.stay_id,'urine',CASE WHEN o.cellvaluenumeric>=0 AND o.cellvaluenumeric<10000
      THEN o.cellvaluenumeric::double precision END,o.intakeoutputoffset::numeric,o.intakeoutputentryoffset::numeric
      FROM c JOIN eicu_crd.intakeoutput o ON o.patientunitstayid::text=c.stay_id
      WHERE o.intakeoutputoffset>=0 AND o.intakeoutputoffset<1500
      AND position('Output (ml)' in o.cellpath)>0
      AND lower(trim(o.celllabel)) IN ('urine','sn urine output(ml)','suprapubic urine output','urine catheter',
      'urine output (ml)-urethral catheter','urine output-foley','urine output-nephrostomy',
      'urine output-urine output','urine, l neph:','urine, void:')),accepted AS (SELECT * FROM events WHERE event_minutes>=0 AND event_minutes<%(landmark)s
      AND (available_minutes IS NULL OR available_minutes<%(landmark)s) AND value IS NOT NULL),
agg AS (SELECT stay_id,MIN(value) FILTER(WHERE concept='heart_rate') AS heart_rate_min,
MAX(value) FILTER(WHERE concept='heart_rate') AS heart_rate_max,
AVG(value) FILTER(WHERE concept='heart_rate') AS heart_rate_mean,
MIN(value) FILTER(WHERE concept='systolic_blood_pressure') AS systolic_blood_pressure_min,
MAX(value) FILTER(WHERE concept='systolic_blood_pressure') AS systolic_blood_pressure_max,
AVG(value) FILTER(WHERE concept='systolic_blood_pressure') AS systolic_blood_pressure_mean,
MIN(value) FILTER(WHERE concept='diastolic_blood_pressure') AS diastolic_blood_pressure_min,
MAX(value) FILTER(WHERE concept='diastolic_blood_pressure') AS diastolic_blood_pressure_max,
AVG(value) FILTER(WHERE concept='diastolic_blood_pressure') AS diastolic_blood_pressure_mean,
MIN(value) FILTER(WHERE concept='mean_arterial_pressure') AS mean_arterial_pressure_min,
MAX(value) FILTER(WHERE concept='mean_arterial_pressure') AS mean_arterial_pressure_max,
AVG(value) FILTER(WHERE concept='mean_arterial_pressure') AS mean_arterial_pressure_mean,
MIN(value) FILTER(WHERE concept='respiratory_rate') AS respiratory_rate_min,
MAX(value) FILTER(WHERE concept='respiratory_rate') AS respiratory_rate_max,
AVG(value) FILTER(WHERE concept='respiratory_rate') AS respiratory_rate_mean,
MIN(value) FILTER(WHERE concept='temperature_celsius') AS temperature_celsius_min,
MAX(value) FILTER(WHERE concept='temperature_celsius') AS temperature_celsius_max,
AVG(value) FILTER(WHERE concept='temperature_celsius') AS temperature_celsius_mean,
MIN(value) FILTER(WHERE concept='oxygen_saturation') AS oxygen_saturation_min,
MAX(value) FILTER(WHERE concept='oxygen_saturation') AS oxygen_saturation_max,
AVG(value) FILTER(WHERE concept='oxygen_saturation') AS oxygen_saturation_mean,
MIN(value) FILTER(WHERE concept='anion_gap') AS anion_gap_min,
MAX(value) FILTER(WHERE concept='anion_gap') AS anion_gap_max,
MIN(value) FILTER(WHERE concept='albumin') AS albumin_min,
MAX(value) FILTER(WHERE concept='albumin') AS albumin_max,
MIN(value) FILTER(WHERE concept='total_bilirubin') AS total_bilirubin_min,
MAX(value) FILTER(WHERE concept='total_bilirubin') AS total_bilirubin_max,
MIN(value) FILTER(WHERE concept='bicarbonate') AS bicarbonate_min,
MAX(value) FILTER(WHERE concept='bicarbonate') AS bicarbonate_max,
MIN(value) FILTER(WHERE concept='chloride') AS chloride_min,
MAX(value) FILTER(WHERE concept='chloride') AS chloride_max,
MIN(value) FILTER(WHERE concept='creatinine') AS creatinine_min,
MAX(value) FILTER(WHERE concept='creatinine') AS creatinine_max,
MIN(value) FILTER(WHERE concept='glucose') AS glucose_min,
MAX(value) FILTER(WHERE concept='glucose') AS glucose_max,
AVG(value) FILTER(WHERE concept='glucose') AS glucose_mean,
MIN(value) FILTER(WHERE concept='hematocrit') AS hematocrit_min,
MAX(value) FILTER(WHERE concept='hematocrit') AS hematocrit_max,
MIN(value) FILTER(WHERE concept='hemoglobin') AS hemoglobin_min,
MAX(value) FILTER(WHERE concept='hemoglobin') AS hemoglobin_max,
MIN(value) FILTER(WHERE concept='sodium') AS sodium_min,
MAX(value) FILTER(WHERE concept='sodium') AS sodium_max,
MIN(value) FILTER(WHERE concept='potassium') AS potassium_min,
MAX(value) FILTER(WHERE concept='potassium') AS potassium_max,
MIN(value) FILTER(WHERE concept='blood_urea_nitrogen') AS blood_urea_nitrogen_min,
MAX(value) FILTER(WHERE concept='blood_urea_nitrogen') AS blood_urea_nitrogen_max,
MIN(value) FILTER(WHERE concept='platelet_count') AS platelet_count_min,
MAX(value) FILTER(WHERE concept='platelet_count') AS platelet_count_max,
MIN(value) FILTER(WHERE concept='white_blood_cell_count') AS white_blood_cell_count_min,
MAX(value) FILTER(WHERE concept='white_blood_cell_count') AS white_blood_cell_count_max,
MIN(value) FILTER(WHERE concept='international_normalized_ratio') AS international_normalized_ratio_min,
MAX(value) FILTER(WHERE concept='international_normalized_ratio') AS international_normalized_ratio_max,
MIN(value) FILTER(WHERE concept='prothrombin_time') AS prothrombin_time_min,
MAX(value) FILTER(WHERE concept='prothrombin_time') AS prothrombin_time_max,
MIN(value) FILTER(WHERE concept='partial_thromboplastin_time') AS partial_thromboplastin_time_min,
MAX(value) FILTER(WHERE concept='partial_thromboplastin_time') AS partial_thromboplastin_time_max,
MIN(value) FILTER(WHERE concept='lactate') AS lactate_min,
MAX(value) FILTER(WHERE concept='lactate') AS lactate_max,
MIN(value) FILTER(WHERE concept='blood_ph') AS blood_ph_min,
MAX(value) FILTER(WHERE concept='blood_ph') AS blood_ph_max,
MIN(value) FILTER(WHERE concept='blood_po2') AS blood_po2_min,
MAX(value) FILTER(WHERE concept='blood_po2') AS blood_po2_max,
MIN(value) FILTER(WHERE concept='blood_pco2') AS blood_pco2_min,
MAX(value) FILTER(WHERE concept='blood_pco2') AS blood_pco2_max,
MIN(value) FILTER(WHERE concept='gcs') glasgow_coma_scale_min,
CASE WHEN SUM(value) FILTER(WHERE concept='urine')>=0 THEN SUM(value) FILTER(WHERE concept='urine') END urine_output_24h,
count(*) FILTER(WHERE concept='heart_rate') vital_count,
max(event_minutes) feature_latest_minutes,
max(available_minutes) feature_latest_available_minutes,
count(*) FILTER(WHERE available_minutes IS NULL) feature_availability_proxy_events FROM accepted GROUP BY stay_id),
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
 a.heart_rate_min,a.heart_rate_max,a.heart_rate_mean,a.systolic_blood_pressure_min,a.systolic_blood_pressure_max,a.systolic_blood_pressure_mean,a.diastolic_blood_pressure_min,a.diastolic_blood_pressure_max,a.diastolic_blood_pressure_mean,a.mean_arterial_pressure_min,a.mean_arterial_pressure_max,a.mean_arterial_pressure_mean,a.respiratory_rate_min,a.respiratory_rate_max,a.respiratory_rate_mean,a.temperature_celsius_min,a.temperature_celsius_max,a.temperature_celsius_mean,a.oxygen_saturation_min,a.oxygen_saturation_max,a.oxygen_saturation_mean,a.anion_gap_min,a.anion_gap_max,a.albumin_min,a.albumin_max,a.total_bilirubin_min,a.total_bilirubin_max,a.bicarbonate_min,a.bicarbonate_max,a.chloride_min,a.chloride_max,a.creatinine_min,a.creatinine_max,a.glucose_min,a.glucose_max,a.glucose_mean,a.hematocrit_min,a.hematocrit_max,a.hemoglobin_min,a.hemoglobin_max,a.sodium_min,a.sodium_max,a.potassium_min,a.potassium_max,a.blood_urea_nitrogen_min,a.blood_urea_nitrogen_max,a.platelet_count_min,a.platelet_count_max,a.white_blood_cell_count_min,a.white_blood_cell_count_max,a.international_normalized_ratio_min,a.international_normalized_ratio_max,a.prothrombin_time_min,a.prothrombin_time_max,a.partial_thromboplastin_time_min,a.partial_thromboplastin_time_max,a.lactate_min,a.lactate_max,a.blood_ph_min,a.blood_ph_max,a.blood_po2_min,a.blood_po2_max,a.blood_pco2_min,a.blood_pco2_max,a.glasgow_coma_scale_min,a.urine_output_24h,a.vital_count,a.feature_latest_minutes,a.feature_latest_available_minutes,a.feature_availability_proxy_events,
 coalesce(e.late_events_rejected,0) late_events_rejected,
 coalesce(e.invalid_events_rejected,0) invalid_events_rejected,e.feature_event_audit
 FROM c LEFT JOIN agg a USING(stay_id) LEFT JOIN event_audit e USING(stay_id)
 ORDER BY c.hospital_id,c.patient_id,c.stay_id;
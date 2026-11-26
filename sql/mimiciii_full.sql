-- Generated from revision/sql_builder.py. Read-only SELECT. No outcome predictors.
WITH raw AS MATERIALIZED (SELECT i.subject_id::text patient_id,i.hadm_id::text admission_id,i.icustay_id::text stay_id,
          'single_center'::text hospital_id,s.dbsource::text icu_data_source,i.gender,
          CASE WHEN i.admission_age>=90 THEN 90 ELSE i.admission_age END admission_age,
          i.admission_age source_admission_age,(i.admission_age>=90) age_topcoded,
          a.hospital_expire_flag::integer in_hospital_mortality,i.intime,i.outtime,
          a.dischtime hospital_dischtime,a.deathtime,i.intime+interval '24 hours' landmark_time,
          EXTRACT(EPOCH FROM (i.outtime-i.intime))/60 icu_out_minutes,
          EXTRACT(EPOCH FROM (a.dischtime-i.intime))/60 hospital_out_minutes,
          EXTRACT(EPOCH FROM (a.deathtime-i.intime))/60 death_minutes
          FROM mimiciii.icustay_detail i JOIN mimiciii.icustays s USING(icustay_id)
          JOIN LATERAL (SELECT * FROM mimiciii.admissions a0 WHERE a0.hadm_id=i.hadm_id AND a0.subject_id=i.subject_id OFFSET 0) a ON true), eligible AS
 (SELECT * FROM raw WHERE CASE WHEN patient_id IS NOT NULL AND admission_age >= %(min_age)s AND in_hospital_mortality IN (0,1)
  AND icu_out_minutes > %(landmark)s AND hospital_out_minutes > %(landmark)s
  AND (death_minutes IS NULL OR death_minutes > %(landmark)s)
  AND NOT (in_hospital_mortality=1 AND death_minutes IS NULL) THEN true ELSE false END),
c AS MATERIALIZED (SELECT * FROM eligible),
vm(itemid,concept,lo,hi,fahrenheit) AS (VALUES (211,'heart_rate',0,300,False),
(220045,'heart_rate',0,300,False),
(51,'systolic_blood_pressure',0,400,False),
(442,'systolic_blood_pressure',0,400,False),
(455,'systolic_blood_pressure',0,400,False),
(6701,'systolic_blood_pressure',0,400,False),
(220179,'systolic_blood_pressure',0,400,False),
(220050,'systolic_blood_pressure',0,400,False),
(225309,'systolic_blood_pressure',0,400,False),
(8368,'diastolic_blood_pressure',0,300,False),
(8440,'diastolic_blood_pressure',0,300,False),
(8441,'diastolic_blood_pressure',0,300,False),
(8555,'diastolic_blood_pressure',0,300,False),
(220180,'diastolic_blood_pressure',0,300,False),
(220051,'diastolic_blood_pressure',0,300,False),
(225310,'diastolic_blood_pressure',0,300,False),
(52,'mean_arterial_pressure',0,300,False),
(443,'mean_arterial_pressure',0,300,False),
(456,'mean_arterial_pressure',0,300,False),
(6702,'mean_arterial_pressure',0,300,False),
(220052,'mean_arterial_pressure',0,300,False),
(220181,'mean_arterial_pressure',0,300,False),
(225312,'mean_arterial_pressure',0,300,False),
(615,'respiratory_rate',0,70,False),
(618,'respiratory_rate',0,70,False),
(220210,'respiratory_rate',0,70,False),
(224690,'respiratory_rate',0,70,False),
(676,'temperature_celsius',10,50,False),
(678,'temperature_celsius',10,50,True),
(223761,'temperature_celsius',10,50,True),
(223762,'temperature_celsius',10,50,False),
(646,'oxygen_saturation',0,100.00001,False),
(220277,'oxygen_saturation',0,100.00001,False)),
lm(itemid,concept,unit,upper_bound) AS (VALUES (50868,'anion_gap','mmol/L',10000),
(50862,'albumin','g/dL',10),
(50885,'total_bilirubin','mg/dL',150),
(50882,'bicarbonate','mmol/L',10000),
(50902,'chloride','mmol/L',10000),
(50912,'creatinine','mg/dL',150),
(50931,'glucose','mg/dL',10000),
(51221,'hematocrit','%',100),
(51222,'hemoglobin','g/dL',50),
(50983,'sodium','mmol/L',200),
(50971,'potassium','mmol/L',30),
(51006,'blood_urea_nitrogen','mg/dL',300),
(51265,'platelet_count','K/uL',10000),
(51301,'white_blood_cell_count','K/uL',1000),
(51237,'international_normalized_ratio','ratio',50),
(51274,'prothrombin_time','sec',150),
(51275,'partial_thromboplastin_time','sec',150),
(50813,'lactate','mmol/L',50),
(50820,'blood_ph','pH',NULL),
(50821,'blood_po2','mmHg',NULL),
(50818,'blood_pco2','mmHg',NULL)),
chart_values AS (SELECT c.stay_id,c.intime,ce.charttime,ce.storetime,vm.concept,
 CASE WHEN vm.fahrenheit THEN (ce.valuenum-32)/1.8 ELSE ce.valuenum END value,vm.lo,vm.hi
 FROM c JOIN mimiciii.chartevents ce ON ce.icustay_id::text=c.stay_id
 JOIN vm ON ce.itemid=vm.itemid WHERE ce.charttime>=c.intime AND ce.charttime<c.intime+interval '25 hours' AND coalesce(ce.error,0)=0),
gcs_raw AS (SELECT c.stay_id,c.intime,ce.charttime,max(ce.storetime) storetime,
 max(ce.valuenum) FILTER(WHERE ce.itemid IN (184,220739) AND ce.valuenum BETWEEN 1 AND 4) eyes,
 max(ce.valuenum) FILTER(WHERE ce.itemid IN (454,223901) AND ce.valuenum BETWEEN 1 AND 6) motor,
 max(ce.valuenum) FILTER(WHERE ce.itemid IN (723,223900) AND ce.valuenum BETWEEN 1 AND 5
 AND position('ett' in lower(coalesce(ce.value,'')))=0) verbal
 FROM c JOIN mimiciii.chartevents ce ON ce.icustay_id::text=c.stay_id
 WHERE ce.itemid IN (184,220739,454,223901,723,223900) AND ce.charttime>=c.intime
 AND ce.charttime<c.intime+interval '25 hours' AND coalesce(ce.error,0)=0
 GROUP BY c.stay_id,c.intime,ce.charttime),
events AS (
 SELECT cv.stay_id,cv.concept,
 CASE WHEN cv.value>cv.lo AND cv.value<cv.hi THEN cv.value END::double precision value,
 EXTRACT(EPOCH FROM(cv.charttime-cv.intime))/60 event_minutes,
 EXTRACT(EPOCH FROM(cv.storetime-cv.intime))/60 available_minutes
 FROM chart_values cv
 UNION ALL SELECT c.stay_id,m.concept,
 CASE WHEN (NULLIF(le.valueuom,'') IS NULL OR
      (m.unit='mmol/L' AND lower(replace(le.valueuom,' ','')) IN ('mmol/l','meq/l')) OR
      (m.unit='mg/dL' AND lower(replace(le.valueuom,' ',''))='mg/dl') OR
      (m.unit='g/dL' AND lower(replace(le.valueuom,' ','')) IN ('g/dl','gm/dl')) OR
      (m.unit='K/uL' AND lower(replace(le.valueuom,' ','')) IN ('k/ul','k/mcl','k/mm3','10^3/ul','10*3/ul')) OR
      (m.unit='%' AND le.valueuom='%%') OR
      (m.unit='sec' AND lower(le.valueuom) IN ('sec','s','seconds')) OR
      (m.unit='mmHg' AND lower(replace(le.valueuom,' ',''))='mmhg') OR
      (m.unit='pH' AND lower(le.valueuom) IN ('ph','units','unit')) OR
      (m.unit='ratio' AND lower(le.valueuom) IN ('ratio','units','unit','inr'))) AND le.valuenum>0
 AND (m.upper_bound IS NULL OR le.valuenum<=m.upper_bound)
 AND (m.concept<>'blood_ph' OR le.valuenum BETWEEN 6 AND 9) THEN le.valuenum END::double precision,
 EXTRACT(EPOCH FROM(le.charttime-c.intime))/60,NULL::numeric
 FROM c JOIN mimiciii.labevents le ON le.hadm_id::text=c.admission_id AND le.subject_id::text=c.patient_id
 JOIN lm m ON le.itemid=m.itemid
 WHERE le.charttime>=c.intime AND le.charttime<c.intime+interval '25 hours'
 UNION ALL SELECT stay_id,'gcs',(eyes+motor+verbal)::double precision,
 EXTRACT(EPOCH FROM(charttime-intime))/60,EXTRACT(EPOCH FROM(storetime-intime))/60 FROM gcs_raw
 UNION ALL SELECT c.stay_id,'urine',CASE WHEN oe.value>=0 AND oe.value<10000
 AND (oe.valueuom IS NULL OR lower(oe.valueuom)='ml')
 THEN CASE WHEN oe.itemid=227488 THEN -oe.value ELSE oe.value END END::double precision,
 EXTRACT(EPOCH FROM(oe.charttime-c.intime))/60,EXTRACT(EPOCH FROM(oe.storetime-c.intime))/60
 FROM c JOIN mimiciii.outputevents oe ON oe.icustay_id::text=c.stay_id
 WHERE oe.itemid IN (226559,226560,226561,226584,226563,226564,226565,226567,226557,226558,227488,227489,40055,43175,40069,40094,40715,40473,40085,40057,40056,40405,40428,40086,40096,40651) AND oe.charttime>=c.intime
 AND oe.charttime<c.intime+interval '25 hours'),accepted AS (SELECT * FROM events WHERE event_minutes>=0 AND event_minutes<%(landmark)s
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
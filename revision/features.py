"""명시적 predictor allowlist 및 원천 mapping. SQL과 같은 명세 사용."""
VITALS={
 'heart_rate':('beats/min',[211,220045],0,300),
 'systolic_blood_pressure':('mmHg',[51,442,455,6701,220179,220050,225309],0,400),
 'diastolic_blood_pressure':('mmHg',[8368,8440,8441,8555,220180,220051,225310],0,300),
 'mean_arterial_pressure':('mmHg',[52,443,456,6702,220052,220181,225312],0,300),
 'respiratory_rate':('breaths/min',[615,618,220210,224690],0,70),
 'temperature_celsius':('degC',[676,678,223761,223762],10,50),
 'oxygen_saturation':('%',[646,220277],0,100.00001)
}
# No unverified APACHE summary is used. GCS and urine use time-stamped nursing/output events.
LABS={
 'anion_gap':(50868,'anion gap','mmol/L'), 'albumin':(50862,'albumin','g/dL'),
 'total_bilirubin':(50885,'total bilirubin','mg/dL'), 'bicarbonate':(50882,'bicarbonate','mmol/L'),
 'chloride':(50902,'chloride','mmol/L'), 'creatinine':(50912,'creatinine','mg/dL'),
 'glucose':(50931,'glucose','mg/dL'), 'hematocrit':(51221,'hct','%'),
 'hemoglobin':(51222,'hgb','g/dL'), 'sodium':(50983,'sodium','mmol/L'),
 'potassium':(50971,'potassium','mmol/L'), 'blood_urea_nitrogen':(51006,'bun','mg/dL'),
 'platelet_count':(51265,'platelets x 1000','K/uL'), 'white_blood_cell_count':(51301,'wbc x 1000','K/uL'),
 'international_normalized_ratio':(51237,'pt - inr','ratio'),
 'prothrombin_time':(51274,'pt','sec'), 'partial_thromboplastin_time':(51275,'ptt','sec'),
 'lactate':(50813,'lactate','mmol/L'), 'blood_ph':(50820,'ph','pH'),
 'blood_po2':(50821,'pao2','mmHg'), 'blood_pco2':(50818,'paco2','mmHg')
}
# Conservative sanity bounds from MIT-LCP MIMIC-III labs_first_day.
# Missing upper bounds remain explicitly unbounded rather than invented clinical cutoffs.
LAB_LIMITS={'albumin':10,'anion_gap':10000,'bicarbonate':10000,'total_bilirubin':150,
 'chloride':10000,'creatinine':150,'glucose':10000,'hematocrit':100,'hemoglobin':50,
 'lactate':50,'platelet_count':10000,'potassium':30,'partial_thromboplastin_time':150,
 'international_normalized_ratio':50,'prothrombin_time':150,'sodium':200,
 'blood_urea_nitrogen':300,'white_blood_cell_count':1000}
def dictionary(dataset):
    rows=[{'feature_id':'admission_age','concept':'age at hospital admission','unit':'years','aggregation':'single',
            'source':'icustay_detail / patients anchor_age' if dataset=='mimiciv' else ('icustay_detail' if dataset=='mimiciii' else 'patient'),
            'mapping':'age >=90 -> 90+ category; MIMIC-IV anchor_age=91 and eICU >89 also ->90; deidentified age is not exact age',
            'time_window':'admission','availability':'demographic'},
          {'feature_id':'gender_female','concept':'recorded female indicator','unit':'binary','aggregation':'single',
            'source':'icustay_detail' if dataset!='eicu' else 'patient','mapping':'female/F=1 male/M=0 other=missing',
            'time_window':'admission','availability':'demographic'}]
    for name,(unit,ids,lo,hi) in VITALS.items():
        for agg in ['min','max','mean']:
            rows.append({'feature_id':name+'_'+agg,'concept':name,'unit':unit,'aggregation':agg,
                         'source':'chartevents' if dataset!='eicu' else 'vitalperiodic/vitalaperiodic',
                         'mapping':str(ids) if dataset!='eicu' else name,
                         'valid_range':f'{lo}<value<{hi}','time_window':'0 <= elapsed minutes <1440',
                         'availability':'storetime required when present' if dataset!='eicu' else 'observationoffset proxy; entry time absent'})
    for name,(item,label,unit) in LABS.items():
        for agg in ['min','max']+(['mean'] if name=='glucose' else []):
            rows.append({'feature_id':name+'_'+agg,'concept':name,'unit':unit,'aggregation':agg,
                         'source':'labevents' if dataset!='eicu' else 'lab',
                         'mapping':str(item) if dataset!='eicu' else label,
                         'valid_range':f"0 < value <= {LAB_LIMITS[name]}" if name in LAB_LIMITS else ('6 <= value <= 9' if name=='blood_ph' else 'value > 0; upper bound not imposed'),
                         'time_window':'0 <= elapsed minutes <1440',
                         'availability':'charttime proxy; source has no storetime' if dataset=='mimiciii' else 'storetime / labresultrevisedoffset; missing uses disclosed proxy',
                         'specimen_limitation':'blood gas specimen not uniformly specified across datasets; no arterial-only claim' if name in ['blood_ph','blood_po2','blood_pco2'] else ''})
    for name,unit,agg,source in [('glasgow_coma_scale_min','score','min','chartevents components' if dataset!='eicu' else 'nursecharting total'),('urine_output_24h','mL','sum','outputevents' if dataset!='eicu' else 'intakeoutput selected volume labels')]:
        rows.append({'feature_id':name,'concept':name,'unit':unit,'aggregation':agg,'source':source,
                     'mapping':'explicit item/label mapping in SQL','time_window':'0 <= elapsed minutes <1440',
                     'availability':'entry/storetime required when present; no APACHE summary'})
    return rows

def names():return [r['feature_id'] for r in dictionary('mimiciv')]
def assert_schema(frame):
    missing=set(names())-set(frame.columns)
    if missing:raise ValueError(f'Missing canonical predictors: {sorted(missing)}')
    x=frame[names()].apply(__import__('pandas').to_numeric,errors='raise')
    if __import__('numpy').isinf(x.to_numpy()).any():raise ValueError('Infinite predictor values')
    return x

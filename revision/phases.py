"""같은 코드/hash로 생성한 선행 실행의 artifact만 새 단계에서 사용."""
import json
import pandas as pd
from .io import ROOT,new_run,status,write_json,hash_obj,code_files,hash_file,freeze_outputs
from .models import restore
from .evaluation import evaluate
from .shap_runner import run_grid
from .orders import run as run_orders
from .release import package

def reuse(source,c,stage):
    source=source.resolve()
    if not source.is_relative_to((ROOT/'runs').resolve()):raise ValueError('Only owned revision run artifacts may be loaded')
    previous=json.loads((source/'manifest.json').read_text(encoding='utf-8'))
    state=json.loads((source/'status.json').read_text(encoding='utf-8'))
    if state['state']!='passed':raise ValueError('Preceding run failed or is incomplete')
    if previous['code_hash']!=hash_obj(code_files()):raise ValueError('Code changed; new training run required')
    outputs=json.loads((source/'output_hashes.json').read_text(encoding='utf-8'))
    for name,digest in outputs.items():
        if not (source/name).is_file() or hash_file(source/name)!=digest:raise ValueError(f'Prior run artifact changed: {name}')
    for name in ['cohort','split','training','teacher_backend','source','datasets','cohort_variants']:
        if previous['config'][name]!=c[name]:raise ValueError(f'Incompatible prior artifact configuration: {name}')
    root=new_run(c,stage);write_json(root/'input_provenance.json',{'source_run':str(source),'source_config_hash':previous['config_hash'],'source_code_hash':previous['code_hash']})
    try:
        if stage=='report':
            package(source,root/'release',validation=c['purpose']!='research')
        else:
            for ds in c['datasets']:
                for variant in c['cohort_variants'][ds]:
                    cohort=source/ds/variant/'selected_cohort.csv'
                    frame=pd.read_csv(cohort,dtype={k:str for k in ['observation_id','patient_id','admission_id','stay_id','hospital_id']},float_precision='round_trip')
                    for seed in c['training']['seeds']:
                        old=source/ds/variant/f's{seed}';out=root/ds/variant/f's{seed}';out.mkdir(parents=True)
                        m=pd.read_csv(old/'split_manifest.csv',dtype=str,keep_default_na=False)
                        m['in_hospital_mortality']=m.in_hospital_mortality.astype(int)
                        from .splits import validate
                        validate(m)
                        models,prep=restore(old/'models',c,seed)
                        aligned=frame.set_index('observation_id',drop=False).loc[m.observation_id].copy();aligned.index=m.index
                        aligned['partition']=m.partition.to_numpy();aligned['client_id']=m.client_id.to_numpy();xt=prep.transform(aligned)
                        if stage in ['predict','evaluate']:evaluate(models,xt,aligned,c,out/'evaluation')
                        elif stage=='explain':run_grid(models,xt,aligned,c,out/'explanations',seed)
                        elif stage=='order':run_orders(models,xt,aligned,c,seed,out/'orders')
                        else:raise ValueError(f'Unsupported artifact phase: {stage}')
        status(root,'passed',stage=stage,source_run=str(source));freeze_outputs(root);print('PASSED',root,flush=True);return root
    except Exception as exc:status(root,'failed',error_type=type(exc).__name__,message=str(exc));raise

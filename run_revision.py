"""보존된 원본과 분리된 리비전 실행 진입점. 기본값은 축소 검증 실행."""
import argparse,traceback,time
from copy import deepcopy
from pathlib import Path
import pandas as pd
from revision.config import load
from revision.io import new_run,status,write_json,save_frame,hash_frame,freeze_outputs
from revision.features import names
from revision.database import extract
from revision.fixture import make
from revision.cohort import prepare
from revision.splits import partition
from revision.models import train
from revision.evaluation import evaluate,distributions
from revision.shap_runner import run_grid
from revision.orders import run as run_orders
from revision.sensitivity import run as run_sensitivity
from revision.context_sensitivity import run as run_context_sensitivity
from revision.consistency import check
from revision.reporting import tables
from revision.resources import plan,snapshot
from revision.analysis_design import scope,anchor

def execute(c,stage='all',output=None):
    from revision.config import validate
    validate(c)
    root=new_run(c,stage,output=output);print('RUN',root,flush=True);performance=[];explanation=[];completed=[]
    started=time.perf_counter();ledger=[];write_json(root/'workload_plan.json',plan(c))
    try:
        prepared={};raw_inputs={}
        # All full SQL/CSV inputs must be ready before any training begins.
        for ds in c['datasets']:
            out=root/ds;out.mkdir()
            print('STAGE extraction',ds,flush=True)
            if stage=='audit':
                if c['source']!='database':raise ValueError('Source audit requires a database')
                from revision.database import audit
                audit(ds,c,out/'source_audit');completed.append(ds);continue
            if c['source']=='database': raw=extract(ds,c,out)
            elif c['source']=='csv':
                from revision.csv_input import load_csv
                raw=load_csv(ds,c,out)
            elif c['source']=='fixture': raw=make(ds,c['fixture_patients'])
            else: raise ValueError('Unknown input source')
            if c['source']=='fixture':
                save_frame(out/'fixture.csv',raw);write_json(out/'fixture_warning.json',{'research_prohibited':True})
            raw_inputs[ds]=raw
        write_json(root/'inputs_extracted.json',{'state':'passed','datasets':list(raw_inputs),'stage':stage,
          'policy':'all requested SQL extractions/CSV reads finish before cohort preparation'})
        for ds in c['datasets']:
            if stage=='audit':continue
            out=root/ds;raw=raw_inputs.pop(ds)
            frame=prepare(raw,ds,c,out)
            if c['source']=='csv':
                from revision.csv_input import verify_cohort
                verify_cohort(ds,frame,out)
            sensitivity_frame=frame
            if ds=='eicu' and (c['sensitivity']['hospital_counts'] or c['sensitivity']['random_hospital_combinations']):
                if c['cohort']['sample_limit'] is not None:raise ValueError('Hospital sensitivity requires untruncated eligible source, not a Top-4 smoke sample')
                cc=deepcopy(c);cc['cohort']['hospital_count']=None
                sensitivity_frame=prepare(raw,ds,cc,out/'all_hospitals')
            prepared[ds]=(frame,sensitivity_frame)
            del raw
        write_json(root/'inputs_ready.json',{'state':'passed','datasets':list(prepared),'stage':stage,
          'policy':'all requested untruncated inputs prepared before split/training'})
        for ds in c['datasets']:
            if stage in ('extract','audit'):
                if ds not in completed:completed.append(ds)
                continue
            out=root/ds;frame,sensitivity_frame=prepared[ds]
            for variant in c['cohort_variants'][ds]:
                selected=frame  # Complete dataset cohort only; no source-system subset dispatch.
                if selected.empty:raise ValueError(f'Empty required cohort {ds}/{variant}')
                vout=out/variant;vout.mkdir();save_frame(vout/'selected_cohort.csv',selected)
                for seed in c['training']['seeds']:
                    seedout=vout/f's{seed}';seedout.mkdir()
                    print('STAGE split/train',ds,variant,seed,flush=True)
                    seed_started=time.perf_counter()
                    manifest=partition(selected,c,seed,seedout)
                    distributions(selected,manifest,names(),seedout)
                    if stage=='split':
                        write_json(seedout/'completion.json',{'state':'complete','stage':stage,'cohort_hash':hash_frame(selected),'manifest_hash':hash_frame(manifest)})
                        continue
                    models,prep,xt,aligned=train(selected,manifest,c,seed,seedout/'models')
                    perf=evaluate(models,xt,aligned,c,seedout/'evaluation');perf['dataset']=ds;perf['cohort_variant']=variant;perf['training_seed']=seed
                    performance.append(perf)
                    if stage=='all':
                        write_json(seedout/'analysis_scope.json',scope(c,seed))
                        print('STAGE SHAP grid',ds,variant,seed,flush=True)
                        exp=run_grid(models,xt,aligned,c,seedout/'explanations',seed);exp['dataset']=ds;exp['cohort_variant']=variant;exp['training_seed']=seed
                        explanation.append(exp)
                        if c['order']['enabled'] and anchor(c,seed):
                            print('STAGE client order',ds,variant,seed,flush=True)
                            run_orders(models,xt,aligned,c,seed,seedout/'orders')
                        run_sensitivity(sensitivity_frame if ds=='eicu' else selected,manifest,c,seed,seedout/'conditional')
                        print('STAGE context sensitivity',ds,variant,seed,flush=True)
                        run_context_sensitivity(selected,manifest,c,seed,seedout/'context')
                    write_json(seedout/'completion.json',{'state':'complete','stage':stage,'cohort_hash':hash_frame(selected),
                        'manifest_hash':hash_frame(manifest),'models':sorted(models),'feature_count':len(prep.keep)})
                    ledger.append({'dataset':ds,'cohort_variant':variant,'training_seed':seed,**snapshot(seed_started)})
            completed.append(ds)
        return complete_outputs(root,c,stage,performance,explanation,ledger,started,completed)
    except BaseException as exc:
        (root/'traceback.txt').write_text(traceback.format_exc(),encoding='utf-8')
        status(root,'failed',stage=stage,completed_datasets=completed,error_type=type(exc).__name__,message=str(exc));raise

def complete_outputs(root,c,stage,performance,explanation,ledger,started,completed,final_state='passed'):
    if performance:
        p=pd.concat(performance,ignore_index=True);save_frame(root/'all_performance_seeds.csv',p)
        seed_summary(p,root/'performance_seed_summary.csv',['dataset','cohort_variant','model','probability'])
    if explanation:
        e=pd.concat(explanation,ignore_index=True);save_frame(root/'all_explanation_seeds.csv',e)
        seed_summary(e,root/'explanation_seed_summary.csv',['dataset','cohort_variant','cl','fl','comparison','background_patients','explained_patients','explanation_seed'])
    write_json(root/'conditional_scope.json',{'enabled':c['sensitivity'],'scope':'Conditional additions require the configured input provenance; absent branches are not reported as completed experiments.'})
    write_json(root/'release_gate.json',{'eligible_for_submission':False,
       'reasons':['Validation runs do not establish scientific results'] if c['purpose']!='research' else
         ['Author verification of database release/checkpoint/protocol and independent manuscript numeric audit required'],
       'private_artifacts':'patient IDs, raw clinical input, models/contexts, split/background manifests excluded from public release',
       'claims_excluded':['causal decision logic','shortcut mitigation','clinical safety','privacy guarantee','clinical utility']})
    check(root,c,stage)
    tables(root,c)
    write_json(root/'resource_ledger.json',{'runs':ledger,'total':snapshot(started),'purpose':c['purpose']})
    status(root,final_state,stage=stage,completed_datasets=completed,purpose=c['purpose']);freeze_outputs(root);print(final_state.upper(),root,flush=True)
    return root

def seed_summary(frame,path,groups):
    # Descriptive between-run variation is separate from fixed-model bootstrap CI.
    numeric=[n for n in frame.select_dtypes('number').columns if n not in groups+['training_seed','explanation_seed']]
    rows=[]
    for key,g in frame.groupby(groups,dropna=False):
        key=key if isinstance(key,tuple) else (key,)
        for metric in numeric:
            rows.append({**dict(zip(groups,key)),'metric':metric,'mean':g[metric].mean(),
              'std':g[metric].std(),'minimum':g[metric].min(),'maximum':g[metric].max(),
              'valid_runs':g[metric].notna().sum(),'training_seed_count':g.training_seed.nunique(),
              'interpretation':'descriptive variation; not paired patient bootstrap CI'})
    save_frame(path,pd.DataFrame(rows))

def main():
    p=argparse.ArgumentParser();p.add_argument('--config');p.add_argument('--profile',choices=['smoke','full'],default='smoke');p.add_argument('--input-run',type=Path)
    p.add_argument('--source',choices=['auto','database','fixture','csv']);p.add_argument('--csv-bundle',type=Path);p.add_argument('--reuse-run',type=Path,action='append',default=[]);p.add_argument('--gpu-ids');p.add_argument('--cpu-workers',type=int,default=1);p.add_argument('--internal-worker',action='store_true',help=argparse.SUPPRESS);p.add_argument('--output-run',type=Path,help=argparse.SUPPRESS);p.add_argument('--fixture-teacher',action='store_true')
    p.add_argument('--datasets',nargs='+',choices=['mimiciii','mimiciv','eicu']);p.add_argument('--stage',choices=['audit','extract','split','train','predict','explain','evaluate','order','report','all'],default='all')
    a=p.parse_args()
    if a.input_run and not a.config:
        import json
        c=json.loads((a.input_run/'manifest.json').read_text(encoding='utf-8'))['config']
    else:c=load(a.config,a.profile)
    if a.source and a.source!='auto' and (a.source!='csv' or a.csv_bundle):c['source']=a.source
    if a.csv_bundle:c['csv_bundle']=str(a.csv_bundle.resolve())
    if a.fixture_teacher:c['teacher_backend']='fixture_logistic'
    if a.datasets:c['datasets']=a.datasets
    from revision.config import validate
    validate(c)
    if a.stage in ['predict','explain','evaluate','order','report']:
        if not a.input_run:p.error('--input-run required for artifact phase')
        from revision.phases import reuse
        reuse(a.input_run,c,a.stage)
    elif a.stage=='audit' and a.source=='csv':p.error('CSV-only mode forbids database audit; use --source database explicitly')
    elif a.internal_worker or c['source']=='fixture' or a.stage=='audit':execute(c,a.stage,output=a.output_run)
    else:
        from revision.coordinator import run
        run(c,a.stage,bundle=a.csv_bundle,reuse_runs=a.reuse_run,
            allow_database=(a.source=='database' or (a.source!='csv' and c['source']!='csv' and __import__('os').name=='nt')),
            gpu_ids=a.gpu_ids,cpu_workers=a.cpu_workers)

if __name__=='__main__':main()

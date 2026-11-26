"""사용자 진입점: python run_experiment.py. 기본은 본실험, 검증은 --profile smoke."""
import argparse,json,os
from pathlib import Path

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--budget-correct-from',type=Path,help='Central cap 10000/local cap 2500 with verified selective reuse')
    p.add_argument('--extend-from',type=Path,help='Run approved additional experiments with certified source reuse')
    p.add_argument('--correct-from',type=Path,help='Validate and import completed FP32 run; recompute affected SHAP/statistics only')
    p.add_argument('--profile',choices=['full','smoke'],default='full');p.add_argument('--config',type=Path)
    p.add_argument('--precision',choices=['float32','autocast'],help='TabPFN prediction precision; recorded in configuration and checkpoints')
    p.add_argument('--stage',choices=['inputs','base','all'],default='all');p.add_argument('--side',choices=['seed','order','context','background','patients','shap_seed'],action='append')
    p.add_argument('--plan',action='store_true');p.add_argument('--new-run',action='store_true');p.add_argument('--resume');p.add_argument('--csv-bundle',type=Path)
    p.add_argument('--fixture',action='store_true');p.add_argument('--cpu-workers',type=int);p.add_argument('--no-sql',action='store_true')
    p.add_argument('--worker',help=argparse.SUPPRESS);p.add_argument('--run-path',type=Path,help=argparse.SUPPRESS)
    args=p.parse_args()
    budget=Path(__file__).resolve().parent/'active_budget_correction.json'
    budget_default=budget.exists() and not any([args.worker,args.extend_from,args.correct_from,args.plan,args.config,args.fixture,args.new_run,args.resume,args.csv_bundle,args.side,args.stage!='all',args.profile!='full',args.precision])
    if args.budget_correct_from or budget_default:
        if any([args.worker,args.extend_from,args.correct_from,args.plan,args.config,args.fixture,args.new_run,args.resume,args.csv_bundle,args.side,args.stage!='all',args.profile!='full',args.precision]):
            p.error('Budget correction inherits audited full FP32 inputs and fixed protocol; incompatible overrides')
        from revision.budget_correction import execute
        execute(args.budget_correct_from or Path(json.loads(budget.read_text(encoding='utf-8'))['source_run']),args.cpu_workers or 2)
        return
    extension=Path(__file__).resolve().parent/'active_additional.json'
    if not args.worker and (args.extend_from or (extension.exists() and not any([args.correct_from,args.plan,args.config,args.fixture,args.new_run,args.resume,args.csv_bundle,args.side,args.stage!='all',args.profile!='full',args.precision]))):
        if any([args.correct_from,args.plan,args.config,args.fixture,args.new_run,args.resume,args.csv_bundle,args.side,args.stage!='all',args.profile!='full',args.precision]):p.error('Additional protocol uses fixed FP32 source configuration; incompatible overrides')
        from revision.additional_run import execute
        execute(args.extend_from or Path(json.loads(extension.read_text(encoding='utf-8'))['source_run']),args.cpu_workers or 2);return
    active=Path(__file__).resolve().parent/'active_correction.json'
    if not args.correct_from and active.exists() and not any([args.plan,args.config,args.fixture,args.new_run,args.resume,args.csv_bundle,args.side,args.stage!='all',args.profile!='full',args.precision=='autocast']):
        args.correct_from=Path(json.loads(active.read_text(encoding='utf-8'))['source_run'])
    if args.correct_from:
        if args.plan or args.config or args.fixture or args.new_run or args.resume or args.csv_bundle or args.side or args.stage!='all' or (args.precision and args.precision!='float32'):
            p.error('--correct-from uses the source scientific configuration and FP32; incompatible overrides forbidden')
        from revision.correction import correct
        correct(args.correct_from,cpu_workers=args.cpu_workers or 2);return
    from revision.io import ROOT,code_files,hash_obj,hash_file
    from revision.experiment_runner import worker,resolve_run,run
    from revision.experiment_plan import configuration,plan
    from revision.task_store import atomic_json
    if args.worker:
        if not args.run_path:p.error('--run-path required')
        worker(args.run_path,args.worker);return
    if args.config:c=json.loads(args.config.read_text(encoding='utf-8'))
    else:c=configuration(args.profile,args.fixture)
    if args.precision:c['training']['teacher_precision']=args.precision
    if args.csv_bundle:c['csv_bundle']=str(args.csv_bundle.resolve())
    if args.cpu_workers:c['execution']['cpu_workers']=args.cpu_workers
    from revision.config import validate
    validate(c)
    if args.plan:
        g=plan(c,hash_obj(code_files()),'INPUT_PENDING',args.side)
        print(json.dumps({'mode':'plan_only_no_SQL_no_training','nodes':list(g['nodes'].values()),'scenarios':g['scenarios'],'limitations':g['limitations']},ensure_ascii=False,indent=2));return
    if c['source']=='fixture':input_hash=hash_obj({'fixture':c['fixture_patients'],'cohort':c['cohort']})
    else:
        from revision.inputs import ensure
        # DB fallback is platform-independent and occurs only for absent, not damaged, input.
        try:bundle=ensure(c,explicit=c.get('csv_bundle'),allow_database=not args.no_sql)
        except Exception as exc:raise RuntimeError(f'CSV 입력 준비 실패: {exc}. 필요한 CSV를 제공하거나 DB 접속을 확인하십시오.') from exc
        c.update(source='csv',csv_bundle=str(bundle));input_hash=hash_file(bundle/'bundle_manifest.json')
    if args.stage=='inputs':print('INPUTS READY',c.get('csv_bundle','fixture'));return
    root=resolve_run(c,input_hash,new=args.new_run,resume=args.resume)
    g=plan(c,hash_obj(code_files()),input_hash)
    path=root/'plan.json'
    if path.exists():
        saved=json.loads(path.read_text(encoding='utf-8'))
        if saved!=g:raise ValueError('기존 실행의 사이드 범위와 다릅니다. --new-run 또는 원래 범위로 재개하십시오.')
    else:atomic_json(path,g)
    m=json.loads((root/'manifest.json').read_text(encoding='utf-8'))
    if m['state']=='completed':
        from revision.finalize import finalize
        finalize(root);print('ALREADY COMPLETED',root,'--new-run으로만 새 실행 생성');return
    print('EXPERIMENT',root,flush=True)
    run(root,g,args.stage,cpu_workers=c['execution']['cpu_workers'],selected_sides=args.side)
    if json.loads((root/'manifest.json').read_text(encoding='utf-8'))['state']=='completed':
        from revision.finalize import finalize
        finalize(root)

if __name__=='__main__':main()

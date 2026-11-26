"""공개 가능 코드/집계의 명시적 allowlist. 임상 입력 및 개인 ID 복사 금지."""
from pathlib import Path
import shutil,json
from .io import ROOT,hash_file,write_json

AGGREGATES={'all_performance_seeds.csv','performance_seed_summary.csv','all_explanation_seeds.csv','explanation_seed_summary.csv'}
AGGREGATES.update({'all_primary_feature_rankings.csv','all_partition_counts.csv','all_teacher_context_budgets.csv','all_uncertainty.csv'})
AGGREGATES.update({'all_context_sensitivity.csv','all_client_order_results.csv','conditional_analysis_decisions.csv',
 'all_feature_rankings.csv','all_performance_seeds_display.csv','all_explanation_seeds_display.csv','all_uncertainty_display.csv'})

def package(run,out,validation=False):
    manifest=json.loads((run/'manifest.json').read_text(encoding='utf-8'))
    if manifest.get('state')!='passed':raise ValueError('Failed/incomplete runs cannot be packaged')
    if (run/'consistency_report.json').exists() and json.loads((run/'consistency_report.json').read_text(encoding='utf-8'))['state']!='passed':raise ValueError('Consistency failed; release blocked')
    if manifest['purpose']!='research' and not validation:raise ValueError('Smoke outputs cannot be submitted as scientific results')
    out.mkdir(parents=True,exist_ok=False)
    files=[]
    code=list((ROOT/'revision').glob('*.py'))+list((ROOT/'sql').glob('*.sql'))+list((ROOT/'configs').glob('*.json'))
    code += [p for p in [ROOT/'run_revision.py',ROOT/'setup_environment.ps1',ROOT/'requirements_revision.txt',ROOT/'README_REVISION.md'] if p.exists()]
    for src in code:
        relative=src.relative_to(ROOT);dest=out/relative;dest.parent.mkdir(parents=True,exist_ok=True);shutil.copyfile(src,dest)
        files.append({'file':str(relative),'sha256':hash_file(dest),'kind':'code/config'})
    for name in sorted(AGGREGATES):
        src=run/name
        if src.exists():
            dest=out/name;shutil.copyfile(src,dest);files.append({'file':name,'sha256':hash_file(dest),'kind':'aggregate'})
    versions={k:v for k,v in manifest['runtime']['packages'].items() if k!='xgboost_loaded_from'}
    write_json(out/'public_manifest.json',{'run_id':manifest['run_id'],'purpose':manifest['purpose'],
       'config':manifest['config'],'config_hash':manifest['config_hash'],'code_hash':manifest['code_hash'],
       'versions':versions,'hardware':manifest['runtime']['hardware'],'files':files,
       'excluded':'credentials, raw records, extracted/cohort CSV, patient/admission/stay IDs, contexts, SHAP matrices/inputs, model pickle, checkpoints',
       'submission_eligible':False,'verification_only':validation})
    for p in out.rglob('*'):
        if p.is_file() and (p.suffix in ['.pkl','.npz','.ckpt'] or p.name=='.env'):raise AssertionError('Private artifact in release')
    return files

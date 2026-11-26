"""모든 전체 SQL 입력 확보 → 검증된 불변 CSV 묶음 확정. 학습 실행 없음."""
from copy import deepcopy
from datetime import datetime
from pathlib import Path
import json
import shutil
from .io import ROOT, hash_obj, hash_file, write_json
from .database import render_extraction_sql
from .csv_input import load_csv

def stamp(): return datetime.now().astimezone().strftime('%Y-%m-%d_%H_%M_%S_%f_')

def eligible_run(run, dataset, config):
    run = Path(run).resolve()
    meta = json.loads((run/'manifest.json').read_text(encoding='utf-8'))
    if meta['source'] != 'database': return False
    if meta['config']['cohort'] != config['cohort'] or meta['config']['split'] != config['split']:
        return False
    ext = json.loads((run/dataset/'extraction_manifest.json').read_text(encoding='utf-8'))
    return (ext['query_hash'] == hash_obj(render_extraction_sql(dataset))
            and ext.get('untruncated') is True and ext['parameters']['limit'] is None)

def validate_bundle(bundle, config, dataset):
    local = deepcopy(config); local.update(source='csv',csv_bundle=str(bundle))
    load_csv(dataset, local, None)

def ensure(config, explicit=None, reuse_runs=(), allow_database=False):
    datasets = config['datasets']
    candidates = []
    if explicit:
        p = Path(explicit).expanduser()
        candidates.append(p.resolve() if p.is_absolute() else (ROOT/p).resolve())
    else:
        # Owned data cache only; historical folders require explicit --reuse-run.
        candidates = sorted({p.parent.resolve() for p in (ROOT/'inputs').rglob('bundle_manifest.json')},
                            key=lambda p:p.stat().st_mtime,reverse=True)
    selected = {}; rejected = []
    damaged = []
    for bundle in candidates:
        for dataset in datasets:
            if dataset in selected: continue
            try: validate_bundle(bundle,config,dataset)
            except (OSError,ValueError,KeyError,TypeError) as exc:
                rejected.append({'dataset':dataset,'candidate':str(bundle),'reason':str(exc)})
                try:
                    entry_present=dataset in json.loads((bundle/'bundle_manifest.json').read_text(encoding='utf-8'))['datasets']
                except (OSError,ValueError,KeyError,TypeError):
                    entry_present=True
                if entry_present:damaged.append({'dataset':dataset,'candidate':str(bundle),'reason':str(exc)})
                if explicit and dataset in json.loads((bundle/'bundle_manifest.json').read_text(encoding='utf-8'))['datasets']:
                    # Never silently replace a damaged explicitly selected input.
                    raise ValueError(f'Explicit CSV input invalid: {dataset}: {exc}') from exc
            else:
                selected[dataset] = bundle
                print('INPUT REUSE CSV',dataset,bundle,flush=True)
    runs = [Path(p).resolve() for p in reuse_runs]
    runs += sorted((ROOT/'runs').glob('*'),key=lambda p:p.stat().st_mtime,reverse=True)
    from export_csv_bundle import export
    for dataset in datasets:
        if dataset in selected: continue
        for run in runs:
            try:
                if not eligible_run(run,dataset,config): continue
                output = ROOT/'inputs'/(stamp()+dataset+'_SQL검증입력')
                export(run,output,[dataset])
                validate_bundle(output,config,dataset)
            except (OSError,ValueError,KeyError,TypeError) as exc:
                rejected.append({'dataset':dataset,'candidate':str(run),'reason':str(exc)})
                continue
            selected[dataset] = output
            print('INPUT REUSE SQL CSV',dataset,run,flush=True)
            break
    missing = [d for d in datasets if d not in selected]
    invalid=[x for x in damaged if x['dataset'] in missing]
    if invalid:
        raise ValueError(f'Existing CSV invalid; preserved without automatic SQL replacement: {invalid}')
    if missing:
        if not allow_database:
            raise ValueError(f'Missing verified CSV inputs: {missing}. SQL extraction must complete on the database host before training.')
        from run_revision import execute
        sql_config = deepcopy(config);sql_config.update(source='database',datasets=missing)
        sql_config.pop('csv_bundle',None)
        print('STAGE ALL SQL FIRST',missing,flush=True)
        # Full eligible SQL is never reduced for smoke validation.
        sql_run = execute(sql_config,'extract')
        output = ROOT/'inputs'/(stamp()+'새SQL검증입력')
        export(sql_run,output,missing)
        for dataset in missing:
            validate_bundle(output,config,dataset);selected[dataset]=output
    if len({str(p) for p in selected.values()}) == 1:
        bundle = next(iter(selected.values()))
        print('ALL INPUTS READY',datasets,bundle,flush=True)
        return bundle
    output = ROOT/'inputs'/(stamp()+'전체CSV입력')
    output.mkdir(parents=True,exist_ok=False)
    entries = {}; origins = {}
    for dataset, bundle in selected.items():
        meta = json.loads((bundle/'bundle_manifest.json').read_text(encoding='utf-8'))
        entry = meta['datasets'][dataset];entries[dataset]=entry
        origins[dataset]={'bundle':str(bundle),'bundle_manifest_hash':hash_file(bundle/'bundle_manifest.json'),
                          'source_run_id':meta['source_run_id'],'source_runtime':meta.get('source_runtime')}
        for name,digest in entry['files'].items():
            dest = output/dataset/name;dest.parent.mkdir(parents=True,exist_ok=True)
            shutil.copy2(bundle/dataset/name,dest)
            if hash_file(dest)!=digest:raise ValueError('Input changed during assembly')
    write_json(output/'bundle_manifest.json',{'format_version':1,'source_run_id':'assembled_verified_sql_inputs',
        'cohort_config':config['cohort'],'split_config_hash':hash_obj(config['split']),
        'checkpoint_sha256':hash_file(ROOT/'checkpoints/tabpfn-v2-classifier.ckpt'),
        'datasets':entries,'origins':origins,'assembly_config':config,'rejected_candidates':rejected})
    csv_config=deepcopy(config);csv_config.update(source='csv',csv_bundle=str(output))
    write_json(output/'full_csv.json',csv_config)
    print('ALL INPUTS READY',datasets,output,flush=True)
    return output

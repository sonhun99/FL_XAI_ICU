"""완료된 SQL 추출 파일만 새 전송 폴더로 복사. 진행 중인 원본 실험은 수정하지 않음."""
import argparse
import itertools
import json
import shutil
from pathlib import Path
from datetime import datetime
from copy import deepcopy
import pandas as pd
from revision.io import hash_file, hash_frame, hash_obj, write_json
from revision.csv_input import read_frame, IDS

def recover_frame(source, audit, extraction):
    dtypes = extraction.get('frame_dtypes')
    if dtypes:
        frame = read_frame(source / 'extracted.csv', dtypes)
    else:
        frame = read_frame(source / 'extracted.csv', {k: str for k in IDS})
        # Legacy CSV writes integral float columns without a decimal separator.
        # Recover only a representation that matches the recorded original hash.
        target = audit['source_frame_hash']
        if hash_frame(frame) != target:
            columns = list(frame.select_dtypes('int64').columns)
            if len(columns) > 12: raise ValueError('Legacy dtype recovery too large; explicit schema required')
            for bits in itertools.product([False, True], repeat=len(columns)):
                candidate = frame.copy()
                for col, change in zip(columns, bits):
                    if change: candidate[col] = candidate[col].astype('float64')
                if hash_frame(candidate) == target:
                    frame = candidate
                    break
            else: raise ValueError('Cannot reconstruct original SQL dataframe exactly')
    if hash_frame(frame) != audit['source_frame_hash']: raise ValueError('Original dataframe hash mismatch')
    return frame

def export(input_run, output, datasets):
    run = json.loads((input_run / 'manifest.json').read_text(encoding='utf-8'))
    c = run['config']
    if c['source'] != 'database': raise ValueError('Only original database extractions can be exported')
    entries = {}; missing_references = {}
    required = ['extracted.csv', 'extraction_manifest.json', 'extraction_request.json',
                'executed_query.sql', 'feature_event_audit.csv', 'feature_event_summary.csv',
                'event_audit_semantics.json']
    # Preflight all requested datasets before creating a destination.
    for ds in datasets:
        src = input_run / ds
        for name in required + ['source_audit/audit_manifest.json']:
            if not (src / name).is_file(): raise ValueError(f'SQL extraction not complete: {ds}/{name}')
        ext = json.loads((src / 'extraction_manifest.json').read_text(encoding='utf-8'))
        if (src/'cohort_audit.json').is_file():
            audit = json.loads((src/'cohort_audit.json').read_text(encoding='utf-8'))
        else:
            # An interruption after this dataset's completed SQL must not force
            # its SQL to run again merely because a later dataset failed.
            audit = {'source_frame_hash':ext['source_frame_hash']}
            missing_references[ds] = (src, audit, ext)
        source_audit = json.loads((src / 'source_audit/audit_manifest.json').read_text(encoding='utf-8'))
        if not ext['untruncated'] or ext['parameters']['limit'] is not None or source_audit['status'] != 'passed':
            raise ValueError('Untruncated audited extraction required')
        frame = recover_frame(src, audit, ext)
        if len(frame) != ext['rows'] or frame.stay_id.duplicated().any(): raise ValueError('Invalid extraction count')
        files = required + [p.relative_to(src).as_posix() for p in (src/'source_audit').rglob('*') if p.is_file()]
        entries[ds] = {'files': {name: hash_file(src / name) for name in files},
            'dtypes': {k: str(v) for k,v in frame.dtypes.items()}, 'columns': list(frame.columns),
            'source_frame_hash': audit['source_frame_hash'], 'cohort_hash': audit.get('cohort_hash')}
    output.mkdir(parents=True, exist_ok=False)
    for ds, entry in entries.items():
        for name, digest in entry['files'].items():
            dest = output / ds / name
            dest.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(input_run / ds / name, dest)
            if hash_file(dest) != digest: raise ValueError('Source changed during export')
    for ds,(src,audit,ext) in missing_references.items():
        from revision.cohort import prepare
        frame=recover_frame(src,audit,ext)
        reference=output/ds/'cohort_reference';reference.mkdir()
        cohort=prepare(frame,ds,c,reference)
        entries[ds]['cohort_hash']=hash_frame(cohort)
        entries[ds]['cohort_reference_origin']='Reconstructed from exact completed SQL CSV after source phase interruption; original run preserved'
        for p in reference.rglob('*'):
            if p.is_file():entries[ds]['files'][p.relative_to(output/ds).as_posix()]=hash_file(p)
    write_json(output / 'bundle_manifest.json', {'format_version': 1, 'source_run_id': run['run_id'],
        'source_code_hash': run['code_hash'], 'source_config_hash': run['config_hash'],
        'source_config': c,
        'checkpoint_sha256': hash_file(input_run.parent.parent / 'checkpoints' / 'tabpfn-v2-classifier.ckpt'),
        'cohort_config': c['cohort'], 'split_config_hash': hash_obj(c['split']),
        'datasets': entries, 'source_runtime': run['runtime']})
    config = deepcopy(c)
    config['cohort_variants'] = {ds:['all'] for ds in ['mimiciii','mimiciv','eicu']}
    config.update(source='csv', csv_bundle=str(output.resolve()), datasets=datasets)
    write_json(output / 'full_csv.json', config)
    print('EXPORTED', output, flush=True)
    return output

if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--input-run', type=Path, required=True)
    parser.add_argument('--datasets', nargs='+', choices=['mimiciii','mimiciv','eicu'], required=True)
    parser.add_argument('--output', type=Path)
    args = parser.parse_args()
    output = args.output or Path(__file__).parent / 'transfer' / (datetime.now().strftime('%Y-%m-%d_%H_%M_%S_')+'CSV입력')
    export(args.input_run.resolve(), output.resolve(), args.datasets)

"""검증된 전체 SQL 추출물을 재사용하는 플랫폼 독립 입력 경로."""
import json
import shutil
from pathlib import Path
import pandas as pd
from .io import ROOT, hash_file, hash_frame, hash_obj, write_json

IDS = ['patient_id', 'admission_id', 'stay_id', 'hospital_id']

def read_frame(path, dtypes):
    date_types = {k:v for k,v in dtypes.items() if str(v).startswith('datetime64')}
    ordinary_types = {k:v for k,v in dtypes.items() if k not in date_types}
    frame = pd.read_csv(path, dtype=ordinary_types, float_precision='round_trip')
    for column, dtype in date_types.items():
        frame[column] = pd.to_datetime(frame[column], errors='raise').astype(dtype)
    return frame

def load_csv(dataset, config, out):
    bundle = Path(config['csv_bundle']).expanduser()
    if not bundle.is_absolute(): bundle = ROOT / bundle
    bundle = bundle.resolve()
    meta = json.loads((bundle / 'bundle_manifest.json').read_text(encoding='utf-8'))
    if meta.get('format_version') != 1: raise ValueError('Unsupported CSV bundle format')
    if config['purpose'] == 'research':
        if hash_file(ROOT / 'checkpoints' / 'tabpfn-v2-classifier.ckpt') != meta['checkpoint_sha256']:
            raise ValueError('TabPFN checkpoint differs from frozen study bundle')
    if config['cohort'] != meta['cohort_config']:
        raise ValueError('CSV extraction/cohort protocol differs from current configuration')
    if hash_obj(config['split']) != meta['split_config_hash']:
        raise ValueError('Patient split protocol differs from source experiment')
    entry = meta['datasets'][dataset]
    for name, digest in entry['files'].items():
        path = (bundle / dataset / name).resolve()
        if not path.is_relative_to(bundle / dataset): raise ValueError('Invalid bundle path')
        if not path.is_file() or hash_file(path) != digest:
            raise ValueError(f'CSV bundle damaged or changed: {dataset}/{name}')
    src = bundle / dataset
    extraction = json.loads((src / 'extraction_manifest.json').read_text(encoding='utf-8'))
    audit = json.loads((src / 'source_audit' / 'audit_manifest.json').read_text(encoding='utf-8'))
    from .database import render_extraction_sql
    if extraction['query_hash'] != hash_obj(render_extraction_sql(dataset)):
        raise ValueError('CSV SQL definition differs from current extraction code')
    if extraction['query_hash'] != hash_obj((src/'executed_query.sql').read_text(encoding='utf-8')):
        raise ValueError('CSV executed SQL provenance mismatch')
    if not extraction.get('untruncated') or extraction['source'] != 'database' or audit['status'] != 'passed':
        raise ValueError('Full audited SQL provenance is required')
    frame = read_frame(src / 'extracted.csv', entry['dtypes'])
    if list(frame.columns) != entry['columns'] or len(frame) != extraction['rows']:
        raise ValueError('CSV schema/cardinality mismatch')
    if frame.stay_id.duplicated().any() or frame.stay_id.nunique() != extraction['unique_stays']:
        raise ValueError('CSV duplicate stay: repair upstream')
    if hash_frame(frame) != entry['source_frame_hash']:
        raise ValueError('CSV values, row order or dtypes differ from SQL input')
    if frame.patient_id.nunique() != extraction['unique_patients']:
        raise ValueError('CSV patient count differs from extraction audit')
    if out is not None:
        for name in entry['files']:
            destination = out / name
            destination.parent.mkdir(parents=True, exist_ok=True)
            if destination.exists(): raise FileExistsError(destination)
            shutil.copy2(src / name, destination)
        write_json(out / 'csv_input_provenance.json', {
            'bundle_path': str(bundle), 'bundle_manifest_hash': hash_file(bundle / 'bundle_manifest.json'),
            'source_run_id': meta['source_run_id'], 'source_frame_hash': hash_frame(frame),
            'expected_cohort_hash': entry['cohort_hash'], 'database_access_performed': False,
            'source_extraction': extraction})
    return frame

def verify_cohort(dataset, frame, out):
    entry = json.loads((out / 'csv_input_provenance.json').read_text(encoding='utf-8'))
    if hash_frame(frame) != entry['expected_cohort_hash']:
        raise ValueError(f'{dataset}: rebuilt cohort differs from source experiment')

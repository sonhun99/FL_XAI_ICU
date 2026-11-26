"""새 실행 경로, hash, manifest 및 상태 관리. credentials는 기록하지 않음."""
from pathlib import Path
from datetime import datetime
import hashlib,json,platform,sys,importlib.metadata,subprocess,os
import numpy as np
import pandas as pd
from contextlib import contextmanager
import traceback

ROOT=Path(__file__).resolve().parents[1]

def serial(o):
    if isinstance(o,(np.integer,np.floating)):return o.item()
    if isinstance(o,np.ndarray):return o.tolist()
    if isinstance(o,Path):return str(o)
    if isinstance(o,(pd.Timestamp,datetime)):return o.isoformat()
    if isinstance(o,set):return sorted(o)
    raise TypeError(type(o).__name__)

def write_json(path,obj):
    p=Path(path);p.parent.mkdir(parents=True,exist_ok=True)
    # Convert NaN/Inf to null; undefined statistics remain accompanied by status/reason.
    def clean(x):
        if isinstance(x,dict):return {str(k):clean(v) for k,v in x.items()}
        if isinstance(x,np.ndarray):return clean(x.tolist())
        if isinstance(x,(list,tuple)):return [clean(v) for v in x]
        if isinstance(x,(float,np.floating)) and not np.isfinite(x):return None
        return x
    p.write_text(json.dumps(clean(obj),ensure_ascii=False,indent=2,default=serial,allow_nan=False),encoding='utf-8')

def hash_file(path):
    digest=hashlib.sha256()
    with Path(path).open('rb') as stream:
        for chunk in iter(lambda:stream.read(8*1024*1024),b''):digest.update(chunk)
    return digest.hexdigest()
def hash_obj(x):return hashlib.sha256(json.dumps(x,sort_keys=True,default=serial).encode()).hexdigest()
def hash_frame(frame):return hashlib.sha256(pd.util.hash_pandas_object(frame,index=True).values.tobytes()).hexdigest()
def keys_hash(keys):return hash_obj(sorted(str(x) for x in keys))

def runtime():
    versions={}
    for p in ['numpy','pandas','scipy','scikit-learn','xgboost','lightgbm','shap','torch','tabpfn','psycopg','python-dotenv','matplotlib']:
        try:versions[p]=importlib.metadata.version(p)
        except importlib.metadata.PackageNotFoundError:versions[p]=None
    import xgboost
    versions['xgboost']=xgboost.__version__
    versions['xgboost_loaded_from']=xgboost.__file__
    hardware={'platform':platform.platform(),'processor':platform.processor()}
    try:
        r=subprocess.run(['nvidia-smi','--query-gpu=name,memory.total,driver_version','--format=csv,noheader'],capture_output=True,text=True,timeout=10)
        if r.returncode==0:hardware['gpu']=r.stdout.strip()
    except (OSError,subprocess.TimeoutExpired):pass
    all_packages=sorted([{'name':d.metadata.get('Name'),'version':d.version} for d in importlib.metadata.distributions()],key=lambda x:(x['name'] or '').lower())
    return {'python':sys.version,'executable':sys.executable,'packages':versions,'all_installed_packages':all_packages,
            'hardware':hardware,'command_arguments':sys.argv,'cuda_visible_devices':os.environ.get('CUDA_VISIBLE_DEVICES'),'local_timezone':str(datetime.now().astimezone().tzinfo)}

def new_run(config,label='run',output=None):
    timestamp=datetime.now().astimezone().strftime('%Y-%m-%d_%H_%M_%S_%f')
    p=Path(output).resolve() if output else ROOT/'runs'/f'{timestamp}_{config["profile"]}_{label}'
    if not p.is_relative_to((ROOT/'runs').resolve()):raise ValueError('Output run must remain inside owned runs folder')
    p.mkdir(parents=True,exist_ok=False)
    code=code_files()
    write_json(p/'manifest.json',{'run_id':p.name,'purpose':config['purpose'],'config':config,
               'config_hash':hash_obj(config),'code_hash':hash_obj(code),'code_files':code,
               'runtime':runtime(),'baseline_manifest_hash':hash_file(ROOT/'baseline_manifest.json'),
               'source':config['source'],'input_paths':[str(config['csv_bundle'])] if config['source']=='csv' else [],'output_path':str(p),'state':'running'})
    return p

def code_files():
    paths=list((ROOT/'revision').glob('*.py'))+list((ROOT/'sql').glob('*.sql'))+[ROOT/'run_experiment.py',ROOT/'run_revision.py',ROOT/'compare_with_FL_fixed_baseline.py',ROOT/'requirements_revision.txt',ROOT/'setup_environment.ps1',ROOT/'export_csv_bundle.py',ROOT/'build_ubuntu_package.py',ROOT/'independent_verify.py',ROOT/'ubuntu_preflight.py',ROOT/'requirements_ubuntu.txt',ROOT/'benchmark_shap.py']
    paths.append(ROOT/'benchmark_mixed_precision.py')
    return {x.relative_to(ROOT).as_posix():hash_file(x) for x in paths if x.exists()}

def status(path,state,**extra):
    p=Path(path)/'status.json';write_json(p,{'state':state,**extra})
    m=Path(path)/'manifest.json'
    if m.exists():
        value=json.loads(m.read_text(encoding='utf-8'));value['state']=state
        value['updated_at']=datetime.now().astimezone().isoformat();write_json(m,value)

def freeze_outputs(path):
    path=Path(path)
    hashes={p.relative_to(path).as_posix():hash_file(p) for p in path.rglob('*') if p.is_file() and p.name!='output_hashes.json'}
    write_json(path/'output_hashes.json',hashes);return hashes

def save_frame(path,frame):
    p=Path(path);p.parent.mkdir(parents=True,exist_ok=True)
    if p.exists():raise FileExistsError(f'Refusing overwrite: {p}')
    frame.to_csv(p,index=False,float_format='%.17g',encoding='utf-8-sig')

@contextmanager
def job(path,name):
    write_json(path,{'job':name,'state':'running'})
    try:
        yield
        write_json(path,{'job':name,'state':'succeeded'})
    except BaseException as exc:
        write_json(path,{'job':name,'state':'failed','error_type':type(exc).__name__,'message':str(exc),'traceback':traceback.format_exc()})
        states=path.parent/'model_states.json'
        if states.is_file():
            values=json.loads(states.read_text(encoding='utf-8'))
            write_json(states,{k:('failed' if v=='running' else v) for k,v in values.items()})
        raise


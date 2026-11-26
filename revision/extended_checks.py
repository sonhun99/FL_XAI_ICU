"""Context/data/model budgets and reuse of a certified identical prior GPU restoration."""
from pathlib import Path
from datetime import datetime
import json
import numpy as np
from .io import ROOT,hash_file,hash_obj,keys_hash,write_json
from .task_store import Store
from .dag_verify import artifact_directory,close

def owner(store,key):
    path=store.directory(key)/'reference.json'
    if not path.exists():return store,key
    r=json.loads(path.read_text(encoding='utf-8'));return owner(Store(r['source_store']),r['source_key'])

def previous_restoration(manifest):
    correction=manifest.get('correction',{});source=Path(correction.get('source_run',''))
    if not correction or not (source/'finalization.json').is_file():return None
    m=json.loads((source/'manifest.json').read_text(encoding='utf-8'));certificate=json.loads((source/'finalization.json').read_text(encoding='utf-8'))
    if certificate['state']!='passed' or certificate['code_hash']!=m['code_hash'] or certificate['run_identity']!=m['identity']:raise ValueError('Prior verification certificate invalid')
    for name,digest in certificate['outputs'].items():
        p=(source/name).resolve()
        if not p.is_relative_to(source.resolve()) or hash_file(p)!=digest:raise ValueError('Prior verification/export changed')
    # These functions determine the restored probability interface and numerical precision.
    for name in ['revision/models.py','revision/teacher_cache.py','revision/sdpa_adapter.py','revision/features.py']:
        if hash_file(ROOT/name)!=m['code_files'][name]:return None
    if m['environment_signature']!=manifest['environment_signature'] or m['input_hash']!=manifest['input_hash']:return None
    reports=[p for p in certificate['outputs'] if Path(p).name.startswith('independent_verification_')]
    if not reports:return None
    path=source/reports[-1];v=json.loads(path.read_text(encoding='utf-8'))
    if v['state']!='passed' or v['code_hash']!=m['code_hash']:raise ValueError('Prior independent report invalid')
    names=[n for n in v['restored_full_test_prediction_tasks'] if n.endswith('/base/teacher/0')]
    return {'source_report':str(path),'sha256':hash_file(path),'restored_tasks':names,
            'scope':'Reuse verified identical central TabPFN first-batch restoration; source graph/input/context/model-function/environment certificates rechecked. No new GPU fit.'}

def verify_extended(root):
    root=Path(root);m=json.loads((root/'manifest.json').read_text(encoding='utf-8'));g=json.loads((root/'plan.json').read_text(encoding='utf-8'));c=m['config'];store=Store(root/'checkpoints')
    from .experiment_plan import plan
    if plan(c,m['code_hash'],m['input_hash'])!=g:raise ValueError('Config/graph mismatch')
    from .models import context,trees
    checked={'contexts':[],'trees':[],'students':[],'dpub':[]}
    for name,node in g['nodes'].items():
        kind=node['kind'];p=node['params']
        if kind=='prepare':
            pr=store.load(node['key']);a=pr['aligned'];private=a[a.partition.eq('private')];pub=a[a.partition.eq('dpub')]
            expected=int(np.ceil((private.patient_id.nunique()+pub.patient_id.nunique())*c['split']['dpub_fraction_of_train_patients']))
            if pub.patient_id.nunique()!=expected:raise ValueError('Dpub patient formula mismatch')
            checked['dpub'].append({'task':name,'expected_patients':expected,'actual_patients':int(pub.patient_id.nunique())})
        if kind not in ['teacher','tree','student']:continue
        r=store.load(node['key']);pr=store.load(g['nodes'][node['deps'][0]]['key']);a=pr['aligned'];xt=pr['xt'];private=a[a.partition.eq('private')]
        ids=sorted(private.client_id.unique())
        if len(ids)!=4:raise ValueError('Client count mismatch')
        if kind=='teacher':
            i=p['index'];frame=private if i==0 else private[private.client_id.eq(ids[i-1])];selection=p['seed']+10 if i==0 else p['seed']+19+i
            xx,yy,ctx=context(frame,xt,p['cap'],selection);info=r['teacher'];md=r['metadata']
            close(xx.to_numpy(),info['x'],'Teacher context inputs',0);close(yy,info['y'],'Teacher context labels',0)
            if info['features']!=pr['preprocessor'].keep or info['init_seed']!=(p['seed'] if i==0 else p['seed']+i):raise ValueError('Teacher feature/initialization mismatch')
            if md['context_rows']!=len(ctx) or md['context_patients']!=ctx.patient_id.nunique() or md['context_hash']!=keys_hash(ctx.observation_id):raise ValueError('Teacher realized context metadata mismatch')
            if len(ctx)>p['cap'] or len(r['soft'])!=sum(a.partition.eq('dpub')):raise ValueError('Teacher cap/Dpub output mismatch')
            checked['contexts'].append({'task':name,'rows':len(ctx),'patients':int(ctx.patient_id.nunique()),'cap':p['cap'],'selection_seed':selection})
        if kind=='tree':
            algorithm=p['model_id'].split('_')[0];requested=4*c['training']['rounds']*c['training']['trees_per_update'];actual=trees(algorithm,r['predictor'].model)
            if r['metadata']['requested_trees']!=requested or r['metadata']['actual_trees']!=actual or actual>requested:raise ValueError('Tree budget mismatch')
            if c['purpose']=='research' and actual!=requested:raise ValueError('Unexplained full-study tree shortfall')
            schedule=[ids[int(i)-1] for i in p['order']]
            if r['metadata']['order']!=schedule:raise ValueError('Client order/hospital mapping mismatch')
            checked['trees'].append({'task':name,'requested':requested,'actual':actual,'actual_client_order':[str(i) for i in schedule]})
        if kind=='student':
            teachers=[store.load(g['nodes'][n]['key']) for n in node['deps'][1:]];soft=np.column_stack([t['soft'] for t in teachers]);weights=np.asarray(r['metadata']['weights']);pub=a[a.partition.eq('dpub')]
            expected=np.ones(len(teachers))/len(teachers)
            if c['training']['aggregation']=='sample_weighted' and len(teachers)>1:
                expected=np.asarray([sum(private.client_id.eq(i)) for i in ids],float);expected/=expected.sum()
            close(weights,expected,'Distillation weights',0)
            import pandas as pd
            target=pd.read_csv(artifact_directory(store,node['key'])/'soft_targets.csv',dtype={'observation_id':str},float_precision='round_trip')
            if target.observation_id.tolist()!=pub.observation_id.astype(str).tolist():raise ValueError('Student Dpub IDs/order mismatch')
            close(target.target.to_numpy(),soft@weights,'Saved soft targets',1e-12)
            params=r['metadata']['params'];t=c['training']
            if params['objective']!=t['distillation_objective'] or params['n_estimators']!=t['student_trees'] or params['random_state']!=p['seed']:raise ValueError('Student configuration mismatch')
            checked['students'].append({'task':name,'objective':params['objective'],'trees':params['n_estimators'],'teacher_count':len(teachers),'dpub_rows':len(pub)})
    out=root/('extended_verification_'+datetime.now().strftime('%Y-%m-%d_%H_%M_%S_%f')+'.json')
    write_json(out,{'state':'passed','config_graph_equal':True,**checked});print('EXTENDED VERIFY PASSED',out,flush=True);return out

"""Reuse immutable completed jobs from the explicitly stopped additional run."""
from pathlib import Path
import json
from .io import ROOT,hash_file,hash_obj
from .task_store import Store,atomic_json,alive
from .correction import reference,normalized
from .extended_checks import owner

def audit(source):
    source=Path(source).resolve()
    frozen=json.loads((ROOT/'partial_source.json').read_text())
    if str(source)!=frozen['source_run']:raise ValueError('Unexpected partial source')
    for name in ['manifest.json','plan.json']:
        if hash_file(source/name)!=frozen[name]:raise ValueError('Partial source changed: '+name)
    m=json.loads((source/'manifest.json').read_text());g=json.loads((source/'plan.json').read_text())
    if m['state']!='stopped' or m['code_hash']!='638dbd89918fb8332373bfdbdd7edce88f6b8f61eb65967073fe974d6ec0e178':raise ValueError('Unexpected partial version/state')
    if hash_obj(m['code_files'])!=m['code_hash']:raise ValueError('Partial code certificate')
    for name,digest in m['code_files'].items():
        p=(source.parent.parent/name).resolve()
        if not p.is_relative_to(source.parent.parent) or hash_file(p)!=digest:raise ValueError('Partial code changed')
        if name not in ['revision/additional_run.py','revision/additional_verification.py'] and hash_file(ROOT/name)!=digest:raise ValueError('Computational implementation changed: '+name)
    from .additional_run import PROTOCOL
    expected=dict(m['config']['additional_experiments']);expected['kernel_budgets']=[]
    if expected!=PROTOCOL:raise ValueError('Non-kernel protocol changed')
    ss=Store(source/'checkpoints')
    for name,node in g['nodes'].items():
        if hash_obj(node['spec'])!=node['key']:raise ValueError('Partial graph certificate')
        if ss.valid(node['key']):
            physical,key=owner(ss,node['key']);cert=json.loads((physical.directory(key)/'complete.json').read_text())
            if key==node['key'] and cert['spec']!=node['spec']:raise ValueError('Partial checkpoint specification')
    return m,g,ss

def import_partial(root,g):
    source=Path(json.loads((ROOT/'partial_source.json').read_text())['source_run']);m,old,ss=audit(source)
    target=json.loads((root/'manifest.json').read_text());store=Store(root/'checkpoints')
    if target['input_hash']!=m['input_hash'] or target['environment_signature']!=m['environment_signature']:raise ValueError('Partial environment/input mismatch')
    reused=[]
    for name,node in g['nodes'].items():
        original=old['nodes'].get(name)
        if original is None or node['kind']!=original['kind'] or normalized(node['params'])!=normalized(original['params']) or node['deps']!=original['deps']:raise ValueError('Partial scientific conditions changed: '+name)
        if store.valid(node['key']) or not ss.valid(original['key']):continue
        if not all(store.valid(g['nodes'][d]['key']) for d in node['deps']):raise ValueError('Partial completed dependency missing')
        reference(store,node['key'],ss,original['key']);reused.append(name)
        result=ss.load(original['key'])
        if isinstance(result,dict):
            physical,key=owner(ss,original['key'])
            for rowkey in result.get('row_keys',[]):
                if not store.valid(rowkey):reference(store,rowkey,physical,rowkey)
    info={'source_run':str(source),'source_manifest_hash':hash_file(source/'manifest.json'),'source_plan_hash':hash_file(source/'plan.json'),'imported':reused,'excluded_conditions':['kernel_budget_400','kernel_budget_800'],'policy':'Retain old outputs; reuse only certified identical completed scientific jobs; no new 400/800 computations.'}
    prior=target.get('partial_reuse')
    if prior:
        # On resume referenced checkpoints already exist, so retain the immutable initial import list.
        for name in prior['imported']:
            if not store.valid(g['nodes'][name]['key']):raise ValueError('Previously reused checkpoint damaged')
        info=prior
    target['partial_reuse']=info;atomic_json(root/'manifest.json',target);atomic_json(root/'partial_reuse_audit.json',info)
    print('PARTIAL COMPLETED JOBS REUSED',len(info['imported']),flush=True)
    return info

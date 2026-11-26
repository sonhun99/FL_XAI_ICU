"""Idempotent verification and publication export with integrity certificates."""
from pathlib import Path
import json
from .task_store import lock,atomic_json,Store
from .io import hash_file,hash_obj,code_files

def finalize(root):
    from .dag_verify import verify
    from .publication import export
    root=Path(root);certificate=root/'finalization.json';current=hash_obj(code_files())
    with lock(root/'finalization.lock.json'):
        if certificate.exists():
            z=json.loads(certificate.read_text(encoding='utf-8'))
            if z['code_hash']!=current:raise ValueError('Finalization code differs')
            for path,digest in z['outputs'].items():
                target=(root/path).resolve()
                if not target.is_relative_to(root.resolve()) or hash_file(target)!=digest:raise ValueError('Finalized output changed: '+path)
            print('FINALIZATION ALREADY VERIFIED',root,flush=True);return z
        m=json.loads((root/'manifest.json').read_text(encoding='utf-8'))
        if m['state']!='completed' or m['code_hash']!=current:raise ValueError('Finalization requires completed matching code')
        v=verify(root)
        if v['state']!='passed':raise ValueError('Independent verification failed')
        from .extended_checks import verify_extended
        from .extended_publication import extend_export
        verify_extended(root)
        if m.get('budget_correction'):
            from .budget_correction import verify_budget
            verify_budget(root)
        publication=export(root)
        extend_export(root,publication)
        if m['config'].get('additional_experiments'):
            from .additional_verification import verify_additional,extend_additional_export
            verify_additional(root);extend_additional_export(root,publication)
        outputs={p.relative_to(root).as_posix():hash_file(p) for p in publication.iterdir() if p.is_file()}
        for pattern in ['independent_verification_*.json','extended_verification_*.json']:
            for p in root.glob(pattern):outputs[p.relative_to(root).as_posix()]=hash_file(p)
        if (root/'additional_verification.json').is_file():outputs['additional_verification.json']=hash_file(root/'additional_verification.json')
        if (root/'budget_verification.json').is_file():outputs['budget_verification.json']=hash_file(root/'budget_verification.json')
        z={'state':'passed','code_hash':current,'outputs':outputs,'publication':str(publication),'run_identity':m['identity']}
        atomic_json(certificate,z);return z

"""예정된 cohort × seed × model × setting과 실제 출력의 대조."""
import json
from itertools import product
from .io import write_json
from .models import PAIRS

def legacy_file_presence_check(root,c,stage):
    errors=[];expected=[];undefined=[]
    for ds in c['datasets']:
        if stage in ['audit','extract']:continue
        for variant,seed in product(c['cohort_variants'][ds],c['training']['seeds']):
            base=root/ds/variant/f's{seed}'
            expected.append({'dataset':ds,'variant':variant,'training_seed':seed})
            required=['split_manifest.csv','partition_counts.csv','dpub_provenance.json','completion.json']
            if stage!='split':required+=['models/artifact_hashes.json','evaluation/performance_points.csv']
            for name in required:
                if not (base/name).is_file():errors.append(f'{ds}/{variant}/s{seed}/{name}')
            if stage!='all':continue
            e=c['explanation']
            for bg,n,shap_seed in product(e['background_sizes'],e['patient_sizes'],e['seeds']):
                p=base/'explanations'/f'bg{bg}_n{n}_s{shap_seed}'
                for pair_index in range(1,len(PAIRS)+1):
                    f=p/f'pair{pair_index}_statistics.json'
                    if not f.is_file():errors.append(str(f.relative_to(root)));continue
                    r=json.loads(f.read_text(encoding='utf-8'))
                    undefined.extend([{'artifact':str(f.relative_to(root)),'metric':metric,'reason':v['reason']}
                      for metric,v in r['bootstrap']['metrics'].items() if v['status']=='undefined'])
            if c['order']['enabled'] and not (base/'orders'/'order_status.json').is_file():errors.append(f'{ds}/{variant}/s{seed}/orders')
    write_json(root/'consistency_report.json',{'state':'passed' if not errors else 'failed','expected_cohort_seed_runs':expected,
       'missing_artifacts':errors,'undefined_statistics':undefined,
       'undefined_policy':'Recorded separately; no fabricated zero/p<0.001. Constant/single-class results do not become positive evidence.',
       'scope':'code-produced artifacts; manuscript and response numeric matching remains after full research execution'})
    if errors:raise ValueError(f'Missing {len(errors)} mandatory artifacts; report/release blocked')
    return expected

# The old file-presence check is retained for traceability; all callers use the content validator.
from .integrity_checks import check

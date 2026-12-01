"""Validate the numerical evidence used in the IEEE report without training."""
import csv
from collections import defaultdict
import hashlib
import json
import math
from pathlib import Path
import statistics

ROOT=Path(__file__).resolve().parents[1]
BASE=ROOT/'results/architecture_study'
METRICS=('IoU','F1','AP','Precision','Recall','AUROC')


def read(name):
    with (BASE/name).open() as handle:
        return list(csv.DictReader(handle))


def close(a,b):
    assert math.isclose(float(a),float(b),rel_tol=1e-9,abs_tol=1e-10),(a,b)


def main():
    runs=read('global_runs.csv');regional=read('regional_runs.csv')
    summary=read('accuracy_cost_comparison.csv');checkpoints=read('checkpoints.csv')
    outcomes=read('training_outcomes.csv')
    assert len(runs)==83 and len(summary)==28 and len(outcomes)==84
    assert sum(r['status']=='FAILED' for r in outcomes)==1
    failure=next(r for r in outcomes if r['status']=='FAILED')
    assert (failure['study'],failure['variant'],failure['seed'])==('full_confirm_20261111','ltae_heads8','777')
    assert sum(int(r['seed_count'])==3 for r in summary)==27
    assert len({r['variant'] for r in runs if r['study']=='full_confirm_20261111'})==26
    groups=defaultdict(list);by_region=defaultdict(list)
    lookup={}
    for r in runs:
        key=(r['study'],r['variant'],r['seed'])
        assert key not in lookup;lookup[key]=r
        groups[key[:2]].append(r)
        assert int(r['patches'])==998 and int(r['positive_pixels'])==604208
        tp,fp,fn,tn=(int(r[k]) for k in ('TP','FP','FN','TN'))
        assert tp+fp+fn+tn==int(r['pixels'])==16351232
        close(r['IoU'],tp/(tp+fp+fn));close(r['F1'],2*tp/(2*tp+fp+fn))
        close(r['Precision'],tp/(tp+fp));close(r['Recall'],tp/(tp+fn))
    for r in regional:by_region[(r['study'],r['variant'],r['seed'])].append(r)
    for key,r in lookup.items():
        assert len(by_region[key])==13
        for field in ('TP','FP','FN','TN','patches','pixels','positive_pixels'):
            assert sum(int(v[field]) for v in by_region[key])==int(r[field])
    for r in summary:
        values=groups[(r['study'],r['variant'])]
        assert len(values)==int(r['seed_count'])
        for metric in METRICS:
            close(r[metric+'_mean'],statistics.mean(float(v[metric]) for v in values))
            close(r[metric+'_sample_sd'],statistics.stdev(float(v[metric]) for v in values))
    for r in read('paired_runs.csv'):
        candidate=lookup[(r['study'],r['variant'],r['seed'])]
        baseline=lookup[('full_confirm_20261111','control',r['seed'])]
        for metric in METRICS:
            close(r[metric+'_baseline'],baseline[metric]);close(r[metric+'_candidate'],candidate[metric])
            close(r[metric+'_delta_pp'],100*(float(candidate[metric])-float(baseline[metric])))
    assert {(r['study'],r['variant'],r['seed']) for r in checkpoints}==set(lookup)
    for r in checkpoints:
        assert len(r['checkpoint_sha256'])==64 and len(r['config_sha256'])==64
        assert 0<=int(r['checkpoint_epoch_zero_based'])<75
    for r in read('regional_macro_runs.csv'):
        values=by_region[(r['study'],r['variant'],r['seed'])]
        for metric in METRICS:close(r[metric],statistics.mean(float(v[metric]) for v in values))
    assert len(list((ROOT/'results/validation_curves').rglob('*.csv')))==12
    selected=json.loads((ROOT/'results/qualitative_examples/selection.json').read_text())
    assert len(selected)==3
    for r in selected:
        packet=json.loads((ROOT/'results/qualitative_examples'/(r['patch_id']+'.json')).read_text())
        assert packet['patch_index']==r['patch_index'] and r['seed']==42 and r['frame_one_based']==8
    source_manifest=ROOT/'results/metadata/source_manifest.json'
    if source_manifest.exists():
        for record in json.loads(source_manifest.read_text()):
            assert hashlib.sha256((ROOT/record['source']).read_bytes()).hexdigest()==record['sha256']
    result={'status':'PASS','configurations':28,'original_new_variants':25,
        'supplemental_stabilized_configurations':2,'planned_trials':84,'evaluated_checkpoints':83,
        'retained_failures':1,'regional_records':len(regional),'aggregate_metrics_checked':28*6,
        'all_confusion_and_support_totals_reconcile':True,'paired_differences_verified':True,
        'checkpoint_hash_records_verified':len(checkpoints),'validation_curve_files':12,
        'qualitative_examples':3}
    print(json.dumps(result,indent=2))


if __name__=='__main__':
    main()

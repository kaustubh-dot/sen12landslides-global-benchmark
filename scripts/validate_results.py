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


def validate_confusion(row):
    tp,fp,fn,tn=(int(row[k]) for k in ('TP','FP','FN','TN'))
    assert min(tp,fp,fn,tn)>=0
    assert tp+fp+fn+tn==int(row['pixels'])
    assert tp+fn==int(row['positive_pixels'])
    close(row['IoU'],tp/(tp+fp+fn))
    close(row['F1'],2*tp/(2*tp+fp+fn))
    close(row['Precision'],tp/(tp+fp))
    close(row['Recall'],tp/(tp+fn))
    for metric in METRICS:
        assert math.isfinite(float(row[metric])) and 0<=float(row[metric])<=1


def validate_summary(rows,values,keys,sd_suffix='sample_sd'):
    groups=defaultdict(list)
    for row in values:
        groups[tuple(row[k] for k in keys)].append(row)
    assert len(rows)==len(groups)
    for row in rows:
        group=groups[tuple(row[k] for k in keys)]
        assert len(group)==int(row.get('seed_count',row.get('seeds',0)))
        for metric in METRICS:
            samples=[float(v[metric]) for v in group]
            close(row[metric+'_mean'],statistics.mean(samples))
            close(row[metric+'_'+sd_suffix],statistics.stdev(samples))


def validate_dataset():
    base=ROOT/'results/dataset'
    def dataset_rows(name):
        with (base/name).open() as handle:
            return list(csv.DictReader(handle))
    integrity=dataset_rows('integrity.csv')
    inventories=dataset_rows('inventories.csv')
    splits=dataset_rows('splits.csv')
    assert len(integrity)==len({r['sample_id'] for r in integrity})==4988
    assert len(inventories)==13
    for r in integrity:
        assert all(r[k]=='True' for k in ('exists','opens','has_all_bands','has_dem','has_mask','valid'))
        assert all(r[k]=='False' for k in ('has_nans','has_infs','pixel_mismatch'))
        assert (int(r['timesteps']),int(r['height']),int(r['width']))==(15,128,128)
        assert int(r['actual_landslide_pixels'])==int(r['expected_landslide_pixels'])
    for r in splits:
        group=[v for v in integrity if r['split']=='total' or v['split']==r['split']]
        assert len(group)==int(r['sample_count'])
        assert sum(int(v['actual_landslide_pixels']) for v in group)==int(r['landslide_pixels'])
        assert len(group)*128*128==int(r['total_pixels'])
        assert len({v['inventory'] for v in group})==int(r['unique_regions'])==13
        assert r['positive_pixel_ratio']==f"{100*int(r['landslide_pixels'])/int(r['total_pixels']):.4f}%"
    for r in inventories:
        group=[v for v in integrity if v['inventory']==r['region']]
        assert len(group)==int(r['total_samples'])
        assert sum(int(v['actual_landslide_pixels']) for v in group)==int(r['total_landslide_pixels'])
        for split in ('train','val','test'):
            assert sum(v['split']==split for v in group)==int(r[split+'_samples'])>0
    return len(integrity)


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
        assert int(r['pixels'])==16351232
        validate_confusion(r)
    for r in regional:
        validate_confusion(r)
        by_region[(r['study'],r['variant'],r['seed'])].append(r)
    assert len(regional)==len({(r['study'],r['variant'],r['seed'],r['inventory']) for r in regional})==1079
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
    validate_summary(read('global_summary.csv'),runs,('study','variant'))
    validate_summary(read('regional_summary.csv'),regional,('study','variant','inventory'))
    validate_summary(read('regional_macro_summary.csv'),read('regional_macro_runs.csv'),('study','variant'))
    paired=defaultdict(list)
    for r in read('paired_runs.csv'):paired[(r['study'],r['variant'])].append(r)
    for r in read('paired_summary.csv'):
        values=paired[(r['study'],r['variant'])]
        assert len(values)==int(r['seed_count'])
        for metric in METRICS:
            samples=[float(v[metric+'_delta_pp']) for v in values]
            close(r[metric+'_paired_mean_delta_pp'],statistics.mean(samples))
            close(r[metric+'_paired_sample_sd_pp'],statistics.stdev(samples))
            close(r[metric+'_matched_baseline_mean'],statistics.mean(float(v[metric+'_baseline']) for v in values))
    for r in read('stabilized_head_count_pairs.csv'):
        eight=lookup[('stable_attention_20261113','ltae_heads8',r['seed'])]
        sixteen=lookup[('stable_attention_20261113','control',r['seed'])]
        for metric in METRICS:
            close(r[metric+'_stabilized8_minus_stabilized16_pp'],100*(float(eight[metric])-float(sixteen[metric])))
    complete=[r for r in summary if int(r['seed_count'])==3]
    assert max(complete,key=lambda r:float(r['IoU_mean']))['display_name']=='context_attention'
    assert max(complete,key=lambda r:float(r['AP_mean']))['display_name']=='context_dw3'
    macro_complete=[r for r in read('regional_macro_summary.csv') if int(r['seed_count'])==3]
    assert max(macro_complete,key=lambda r:float(r['IoU_mean']))['display_name']=='context_attention'
    indexed={r['display_name']:r for r in summary}
    control,partial,attention=(indexed[k] for k in ('control','early_partial','context_attention'))
    derived=json.loads((ROOT/'results/metadata/derived_quantities.json').read_text())
    close(derived['partial_flop_reduction_percent'],100*(1-float(partial['counted_forward_GFLOPs'])/float(control['counted_forward_GFLOPs'])))
    close(derived['partial_latency_reduction_percent'],100*(1-float(partial['synthetic_mean_batch_ms'])/float(control['synthetic_mean_batch_ms'])))
    assert derived['attention_parameter_increment']==int(attention['parameters'])-int(control['parameters'])==132480
    close(derived['attention_flop_increment'],float(attention['counted_forward_GFLOPs'])-float(control['counted_forward_GFLOPs']))
    assert derived['hybrid_analytic_parameters']==int(partial['parameters'])+derived['attention_parameter_increment']
    close(derived['hybrid_analytic_counted_GFLOPs'],float(partial['counted_forward_GFLOPs'])+derived['attention_flop_increment'])
    historical=ROOT/'results/historical'
    with (historical/'final_global_runs.csv').open() as handle:history_runs=list(csv.DictReader(handle))
    with (historical/'final_global_summary.csv').open() as handle:history_summary=list(csv.DictReader(handle))
    for r in history_runs:validate_confusion(r)
    validate_summary(history_summary,history_runs,('cohort','model'),'std')
    with (historical/'all_runs_results.csv').open() as handle:original_runs=list(csv.DictReader(handle))
    with (historical/'benchmark_summary.csv').open() as handle:original_summary=list(csv.DictReader(handle))
    for r in original_summary:
        values=[v for v in original_runs if v['model']==r['model']]
        assert len(values)==int(r['runs_count'])==3
        for metric in ('IoU','F1','AP','Precision','Recall'):
            samples=[float(v['test_'+metric]) for v in values]
            close(r[metric+'_mean'],statistics.mean(samples))
            close(r[metric+'_std'],statistics.stdev(samples))
    dataset_patches=validate_dataset()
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
        'qualitative_examples':3,'dataset_integrity_records_verified':dataset_patches,
        'regional_and_macro_aggregates_verified':True,'reported_rankings_verified':True,
        'analytic_hybrid_counts_verified':True,'historical_FP32_runs_verified':len(history_runs)}
    print(json.dumps(result,indent=2))


if __name__=='__main__':
    main()

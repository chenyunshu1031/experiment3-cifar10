"""Read saved predictions and logs. Requires NumPy, performs no model inference."""

from itertools import combinations
from pathlib import Path
from hashlib import sha256
import csv
import json

import numpy as np


from src.paths import RESULTS as BASE, ROOT as PROJECT, RUNS
FOLLOWUP = BASE / 'E46_E49_followup_training'
OUTPUT = RUNS / 'scientific_review'
SEEDS = (42, 2026, 3407)
CLASSES = ('airplane', 'automobile', 'bird', 'cat', 'deer', 'dog', 'frog', 'horse', 'ship', 'truck')
METHODS = ('raw_max', 'cal_max', 'cal_entropy', 'cal_margin', 'cal_max_margin')
STATS = []
INTERVALS = []


def load(path):
    return json.loads(path.read_text(encoding='utf-8-sig'))


def evidence(folder):
    return load(BASE / folder / 'evidence.json')


def arrays(path):
    return np.load(path, allow_pickle=False)


def relative(path):
    return path.relative_to(PROJECT).as_posix()


def write(path, rows):
    if not rows:
        raise ValueError(f'No records for {path}')
    with path.open('w', encoding='utf-8-sig', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def logit_correct(logits, labels):
    return logits.argmax(1) == labels


def accuracy(logits, labels):
    return float(logit_correct(logits, labels).mean())


def pp(a, b):
    return round(100 * (a-b), 8)


def paired_summary(exp, contrast, scope, unit, ids, left, right, source):
    values = np.round(np.asarray(left) - np.asarray(right), 8)
    assert len(values) == len(ids) == 3
    STATS.append(dict(experiment=exp, contrast=contrast, evaluation=scope, replicate_unit=unit,
        id_1=ids[0],id_2=ids[1],id_3=ids[2], candidate_1=left[0],candidate_2=left[1],candidate_3=left[2],
        reference_1=right[0],reference_2=right[1],reference_3=right[2], delta_1_pp=values[0],delta_2_pp=values[1],delta_3_pp=values[2],
        mean_delta_pp=round(float(values.mean()),6),sample_sd_delta_pp=round(float(values.std(ddof=1)),6),
        wins=int((values>0).sum()),ties=int((values==0).sum()),losses=int((values<0).sum()),source=source))


def bootstrap(name, key, candidate, baseline, labels, path, seed, count, stratified, reference_path=None):
    correct_a = logit_correct(candidate, labels)
    correct_b = logit_correct(baseline, labels)
    d = correct_a.astype('int8') - correct_b.astype('int8')
    rng = np.random.default_rng(seed)
    groups = [d[labels==i] for i in np.unique(labels)] if stratified else [d]
    draws = np.zeros(count, dtype=np.int32)
    for group in groups:
        for start in range(0, count, 500):
            end = min(count,start+500)
            draws[start:end] += rng.choice(group, (end-start,len(group)), replace=True).sum(1).astype(np.int32)
    lo,hi=np.quantile(100*draws/len(d),[.025,.975])
    row=dict(experiment=name,contrast=key,n=len(d),correct_candidate=int(correct_a.sum()),correct_reference=int(correct_b.sum()),
        corrected=int((d==1).sum()),new_errors=int((d==-1).sum()),delta_pp=100*float(d.mean()),ci_low_pp=float(lo),ci_high_pp=float(hi),
        resampling_unit='paired image with fixed checkpoints',stratified_by_true_label=int(stratified), draws=count, seed=seed,
        interval='linear percentile 2.5%,97.5%', source=relative(path), source_sha256=sha256(path.read_bytes()).hexdigest(),
        reference_source=relative(reference_path or path), reference_source_sha256=sha256((reference_path or path).read_bytes()).hexdigest())
    INTERVALS.append(row)
    return row


def three_replicate_experiments():
    main=BASE/'milestone_E07_E18_E15.json'
    milestone=load(main)
    validation = milestone['E15']['runs']
    vkey, tkey = 'E01_cnn32_seed42','E13_transfer_pretrained_seed42'
    paths = BASE/'E23_official_test/predictions'
    for scope in ('validation AMP','official FP32'):
        counts={}
        for key in (vkey,tkey):
            counts[key]=[]
            for run in validation[key]:
                file = BASE/run/'val_predictions.npz' if scope.startswith('validation') else paths/(run+'.npz')
                with arrays(file) as f: counts[key].append(accuracy(f['logits'],f['labels'])*100)
        paired_summary('E15','E13−E01 (whole schemes)',scope,'training seed',SEEDS,counts[tkey],counts[vkey],relative(main)+' / referenced prediction files')
    blocks=milestone['E10_repeat']['runs']
    for scope in ('validation AMP','official FP32'):
        values={}
        for k,runs in blocks.items():
            for run in runs:
                with arrays(BASE/run/'val_predictions.npz' if scope.startswith('validation') else paths/(run+'.npz')) as f:
                    values.setdefault(k,[]).append(100*accuracy(f['logits'], f['labels']))
        for key,a,b in [('SE | no erase','R10','R00'),('SE | erase','R11','R01'),('erase | no SE','R01','R00'),('erase | SE','R11','R10')]:
            paired_summary('E10',key,scope,'training seed',SEEDS,values[a],values[b],relative(main)+' / referenced prediction files')
        paired_summary('E10','(R11−R10)−(R01−R00)',scope,'training seed',SEEDS,np.array(values['R11'])-values['R10'],np.array(values['R01'])-values['R00'],relative(main)+' / referenced prediction files')
    folder = 'E27_cnn_split_repeats'
    data=evidence(folder)
    ids=tuple(data['splits'])
    v = {k:[100*data['splits'][s]['models'][k]['val_accuracy'] for s in ids] for k in ('baseline','four_stages','wide')}
    for a,b in [('four_stages','baseline'),('four_stages','wide'),('wide','baseline')]:
        paired_summary('E27',f'{a}−{b}','validation AMP','split seed, training seed 42',ids,v[a],v[b],relative(BASE/folder/'evidence.json'))
    for key in ('clean','occlusion','test'):
        a,b=[],[]
        for seed in SEEDS:
            with arrays(BASE/f'E30_cnn_erasing_repeats/{seed}/paired_predictions.npz') as f:
                y=f['test_labels' if key=='test' else 'validation_labels']
                a.append(100*accuracy(f[f'{key}_erase'],y)); b.append(100*accuracy(f[f'{key}_basic'],y))
        paired_summary('E30','erase−basic',key+' FP32','training seed',SEEDS,a,b,relative(BASE/'E30_cnn_erasing_repeats')+'/<seed>/paired_predictions.npz')
    file=BASE/'E33_E34_attention_backbones/resnet_se_ratios.json'
    e=load(file)
    for a,b in [('se8','no_se'),('se16','no_se'),('se8','se16')]:
        vals=lambda arm:[100*e['rows'][str(s)]['runs'][arm]['val_accuracy'] for s in SEEDS]
        paired_summary('E33',f'{a}−{b}','clean validation AMP','training seed',SEEDS,vals(a),vals(b),relative(file))
    for cond in ('clean_0','occlusion_8','occlusion_12'):
        for key in ('ECA','SE8','PSAFM'):
            a,b=[],[]
            for seed in SEEDS:
                file=BASE/f'E43_attention_repeats/seed{seed}_predictions.npz'
                with arrays(file) as f:
                    y=f['labels']; x=f[f'{key}_{cond}']; z=f[f'no_attention_{cond}']
                    a.append(100*accuracy(x,y)); b.append(100*accuracy(z,y))
                    if cond=='clean_0' and key=='ECA':bootstrap('E43',f'ECA−no attention, seed {seed}',x,z,y,file,20261130,10000,True)
            paired_summary('E43',f'{key}−no attention',cond+' FP32','training seed',SEEDS,a,b,relative(BASE/'E43_attention_repeats')+'/seed<seed>_predictions.npz')
    for group in ('E46','E47'):
        file=FOLLOWUP/group/'val_predictions.npz'
        with arrays(file) as f:
            names=[k.removeprefix('42_') for k in f.files if k.startswith('42_')]
            vals={n:np.array([100*accuracy(f[f'{s}_{n}'],f['labels']) for s in SEEDS]) for n in names}
        if group=='E46':
            keys=[('size | random','96_random','32_random'),('size | ImageNet','96_imagenet','32_imagenet'),('init | 32','32_imagenet','32_random'),('init | 96','96_imagenet','96_random')]
            paired_summary(group,'(96 IN−96 random)−(32 IN−32 random)','FP32 validation','training seed',SEEDS,vals['96_imagenet']-vals['96_random'],vals['32_imagenet']-vals['32_random'],relative(file))
        else:
            reference='efficientnet_b0'; others=[n for n in names if n!=reference]
            keys=[(f'{a}−{b}',a,b) for a,b in [*((n,reference) for n in others),*combinations(others,2)]]
        for key,a,b in keys:
            paired_summary(group,key,'FP32 validation','training seed',SEEDS,vals[a],vals[b],relative(file))


def probability(z, temperature=1.0):
    a=np.asarray(z,dtype=np.float64)/temperature
    a-=a.max(1,keepdims=True)
    w=np.exp(a)
    return w/w.sum(1,keepdims=True)


def probability_summary(dataset, model, seed, temp, force_source, y, p, summary, bins, risk):
    pmax=p.max(1); correct=p.argmax(1)==y; wrong=~correct; n=len(y)
    order=np.argsort(-pmax,kind='stable'); cumulative=wrong[order].cumsum()
    ib=np.minimum((pmax*15).astype(int),14)
    components=[]
    for k in range(15):
        take=ib==k; total=int(take.sum()); cf=float(pmax[take].mean()) if total else None; ac=float(correct[take].mean()) if total else None
        components.append(total/n * abs(cf-ac) if total else 0)
        bins.append(dict(dataset=dataset,model=model,seed=seed,temperature=temp,bin=k,left=k/15,right=(k+1)/15,n=total,
                         correct=int((take&correct).sum()),errors=int((take&wrong).sum()),mean_confidence=cf,accuracy=ac,source=force_source))
    summary.append(dict(dataset=dataset,model=model,seed=seed,temperature=temp,n=n,correct=int(correct.sum()),accuracy=float(correct.mean()),
        ece15=float(sum(components)),nll=float(-np.log(np.maximum(p[np.arange(n),y],1e-15)).mean()),brier=float(np.square(p-np.eye(10)[y]).sum(1).mean()),
        mean_confidence=float(pmax.mean()),mean_correct_confidence=float(pmax[correct].mean()),mean_error_confidence=float(pmax[wrong].mean()),
        confidence_p10=float(np.quantile(pmax,.1)),confidence_p50=float(np.quantile(pmax,.5)),confidence_p90=float(np.quantile(pmax,.9)),
        errors_ge90=int((wrong&(pmax>=.90)).sum()),predictions_ge90=int((pmax>=.90).sum()),aurc_discrete=float((cumulative/np.arange(1,n+1)).mean()),source=force_source))
    for c in (.25,.50,.60,.70,.75,.80,.85,.90,.95,.975,.99,1):
        k=round(n*c)
        risk.append(dict(dataset=dataset,model=model,seed=seed,temperature=temp,coverage=k/n,retained=k,errors=int(cumulative[k-1]),
                         risk=float(cumulative[k-1]/k),boundary_confidence=float(pmax[order[k-1]]),source=force_source))


def compare_probabilities():
    summary,bins,risk=[],[],[]
    v={}
    for seed in SEEDS:
        v[seed]={}
        for arm,key in [('CE','cross_entropy'),('LS005','label_smoothing')]+([('Focal2','focal')] if seed==42 else []):
            base=BASE/('E38_transfer_losses' if seed==42 else 'E41_transfer_loss_repeats')
            source=base/(key+('' if seed==42 else f'_seed{seed}')+'_val_predictions.npz')
            with arrays(source) as f:
                probability_summary('val_select FP32',arm,seed,1,relative(source),f['labels'],probability(f['logits']),summary,bins,risk)
            v[seed][arm]=100*summary[-1]['accuracy']
    paired_summary('E41','LS005−CE','clean validation FP32','training seed',SEEDS,[v[s]['LS005'] for s in SEEDS],[v[s]['CE'] for s in SEEDS],relative(BASE/'E41_transfer_loss_repeats/evidence.json')+' / E38 and E41 NPZ')
    baseline=BASE/'E31_transfer_families/official_predictions.npz'; candidate=BASE/'E42_transfer_loss_official_test/official_predictions.npz'
    with arrays(candidate) as f, arrays(baseline) as b:
        y=f['labels']; assert np.array_equal(y,b['labels'])
        row=bootstrap('E42','LS005−CE',f['logits'],b['logits'],y,candidate,42,15000,True,baseline)
        assert row['corrected']==134 and row['new_errors']==117
        for arm,file,path in [('CE',b,baseline),('LS005',f,candidate)]:
            probability_summary('official FP32',arm,42,1,relative(path),y,probability(file['logits']),summary,bins,risk)
    file=BASE/'E44_final_model_gating/predictions.npz'; prot=load(file.with_name('frozen_protocol.json'))
    with arrays(file) as f:
        for artifact,arm in [('efficientnet_b0_smooth','LS005'),('resnet18','E13')]:
            temp=prot['models'][artifact]['temperature']
            for split,ykey in [('validation','validation_labels'),('official','official_labels')]:
                yt=f[ykey]; logits=f[f'{artifact}_{split}_original']
                for t in (1,temp):probability_summary(split+' E44 FP32',arm,42,t,relative(file),yt,probability(logits,t),summary,bins,risk)
    write(OUTPUT/'PROBABILITY_QUALITY.csv',summary)
    write(OUTPUT/'RELIABILITY_BINS.csv',bins)
    write(OUTPUT/'RISK_COVERAGE.csv',risk)


def uncertainty(p, rule):
    if rule=='cal_entropy':return -np.sum(p*np.log(np.maximum(p,1e-15)),axis=1)
    v=np.sort(p,axis=1); a=1-v[:,-1]; margin=1-(v[:,-1]-v[:,-2])
    if rule=='cal_margin':return margin
    if rule=='cal_max_margin':return (a+margin)/2
    return a


def scores_for_gate(p, flip, mask, y):
    before=p.argmax(1)==y; after=np.where(mask,(p+flip).argmax(1),p.argmax(1))==y
    n=len(y); hits=int(after.sum()); extra=int(mask.sum())
    return dict(n=n,extra=extra,extra_fraction=extra/n,total_views=n+extra,correct=hits,accuracy=hits/n,
                corrected=int((after&~before).sum()),new_errors=int((~after&before).sum()))


def e44():
    folder=BASE/'E44_final_model_gating'; file=folder/'predictions.npz'
    prot=load(folder/'frozen_protocol.json'); e=load(folder/'evidence.json')
    gate,curve,wall,trace=[],[],[],[]
    assert sha256(file.read_bytes()).hexdigest()==e['predictions_sha256']
    with arrays(file) as f:
        vy,oy=f['validation_labels'],f['official_labels']
        for key, cfg in prot['models'].items():
            for rule in METHODS:
                t=1 if rule=='raw_max' else cfg['temperature']
                v,vf,o,of=[probability(f[f'{key}_{k}'],t) for k in ('validation_original','validation_flip','official_original','official_flip')]
                val_score,official_score=uncertainty(v,rule),uncertainty(o,rule)
                val_order=np.argsort(-val_score,kind='stable'); off_order=np.argsort(-official_score,kind='stable')
                threshold=cfg['validation'][rule]['threshold']
                vm,om=val_score>=threshold,official_score>=threshold
                vr,re=scores_for_gate(v,vf,vm,vy),scores_for_gate(o,of,om,oy)
                official=e['models'][key]['policies'][rule+'_fixed']; assert np.array_equal(f[f'{key}_{rule}_fixed_mask'],om)
                assert official['correct']==re['correct'] and official['n_extra']==re['extra'] and vr['extra']==400
                for scope,res in [('validation',vr),('official',re)]:
                    metrics=cfg['validation'][rule]['metrics'] if scope=='validation' else official
                    gate.append(dict(model=key,scope=scope,rule=rule,selected=int(rule==cfg['chosen_calibrated_rule']),temperature=t,threshold=threshold,
                                     **res,ece15=metrics['ece_15'],nll=metrics['nll'],brier=metrics['brier'],source=relative(file)))
                for rate in (0,.01,.02,.05,.10,.15,.20,.25,.30,.50,.75,1):
                    count=round(rate*len(vy)); vb=val_score[val_order]
                    cut=(vb[count-1]+vb[count])/2 if 0<count<len(vy) else None
                    for scope,protocol,y,a,b,score,order in [('validation','validation_rank',vy,v,vf,val_score,val_order),
                                                                  ('official','fixed_val_cutoff',oy,o,of,official_score,off_order),
                                                                  ('official','whole_split_rank_exploratory',oy,o,of,official_score,off_order)]:
                        if rate in (0,1):mask=np.full(len(y),rate==1)
                        elif protocol=='fixed_val_cutoff':mask=score>=cut
                        else:
                            mask=np.zeros(len(y),dtype=bool);mask[order[:round(rate*len(y))]]=True
                        curve.append(dict(model=key,rule=rule,scope=scope,protocol=protocol,target_budget=rate,threshold=cut if protocol=='fixed_val_cutoff' else None,
                                          **scores_for_gate(a,b,mask,y),source=relative(file)))
            temp=cfg['temperature']; rule=cfg['chosen_calibrated_rule']; threshold=cfg['validation'][rule]['threshold']
            p,flip=[probability(f[f'{key}_official_{x}'],temp) for x in ('original','flip')]
            mask=uncertainty(p,rule)>=threshold
            fused=p.copy(); fused[mask]=(p[mask]+flip[mask])/2
            bootstrap('E44',key+' selected fixed gate−single',fused,p,oy,file,20261130,10000,True)
            bootstrap('E44',key+' selected fixed gate−all flip',fused,(p+flip)/2,oy,file,20261130,10000,True)
    for key, section in load(folder/'latency.json')['models'].items():
        for batch, rules in section.items():
            for rule,v in rules.items():
                w=np.array(v['wall_time_ms']); count=len(w); extra=sum(v['extra_per_batch'])
                assert np.isclose(1000*int(batch)*count/w.sum(),v['throughput_per_s'])
                wall.append(dict(model=key,batch=batch,rule=rule,n_batches=count,samples=int(batch)*count,extra=extra,total_views=int(batch)*count+extra,
                                 median_batch_ms=float(np.median(w)),mean_batch_ms=float(w.mean()),p90_batch_ms=float(np.quantile(w,.9)),
                                 throughput_samples_per_s=v['throughput_per_s'],peak_allocated_mib=v['peak_allocated_mib'],source=relative(folder/'latency.json')))
                if 'separate_trace' not in v:continue
                items=v['separate_trace']['rows']; slow=sorted(items,key=lambda row:row['elapsed_ms'],reverse=True)[:int(np.ceil(len(items)/10))]
                for stage in items[0]['gpu_ms']:
                    trace.append(dict(model=key,batch=batch,rule=rule,stage=stage,trace_batches=len(items),slow_batches=len(slow),
                       gpu_median_ms=float(np.median([x['gpu_ms'][stage] for x in items])), gpu_p90_ms=float(np.quantile([x['gpu_ms'][stage] for x in items],.9)),
                       host_median_ms=float(np.median([x['host_ms'][stage] for x in items])),host_p90_ms=float(np.quantile([x['host_ms'][stage] for x in items],.9)),
                       slow_gpu_median_ms=float(np.median([x['gpu_ms'][stage] for x in slow])),slow_host_median_ms=float(np.median([x['host_ms'][stage] for x in slow])),
                       slow_extra_views_median=float(np.median([x['add_views'] for x in slow])),source=relative(folder/'latency.json')))
    write(OUTPUT/'E44_FIXED_THRESHOLDS.csv',gate); write(OUTPUT/'E44_BUDGET_CURVE.csv',curve)
    write(OUTPUT/'E44_LATENCY.csv',wall); write(OUTPUT/'E44_STAGE_TIMING.csv',trace)


def e45():
    file=BASE/'E45_frequency_robustness/predictions.npz'; doc=load(file.with_name('evidence.json')); rows=[]
    with arrays(file) as f:
        y=f['labels']
        for e in doc['results']:
            k=e['condition']; b=logit_correct(f[k+'_basic_logits'],y); a=logit_correct(f[k+'_erase_logits'],y)
            for i, name in [(-1,'all'),*enumerate(CLASSES)]:
                mask=y==i if i>=0 else np.ones(len(y),dtype=bool)
                rows.append(dict(condition=k,category=name,n=int(mask.sum()),basic_accuracy=float(b[mask].mean()),erase_accuracy=float(a[mask].mean()),
                                 delta_pp=pp(a[mask].mean(),b[mask].mean()),mean_applied_pixel_rms=e['mean_applied_pixel_rms'],source=relative(file)))
    write(OUTPUT/'E45_CLASS_ROBUSTNESS.csv',rows)


def distillation():
    file=FOLLOWUP/'E49/val_predictions.npz'
    with arrays(file) as f:
        y=f['labels']
        for name in ('four_stage','narrow_three_stage'):
            a,b=f[f'{name}_distilled'],f[f'{name}_supervised']
            bootstrap('E49',name+' KD−CE (unstratified reproduction)',a,b,y,file,20261125,10000,False)
            bootstrap('E49',name+' KD−CE (stratified sensitivity)',a,b,y,file,20261130,10000,True)


def main():
    STATS.clear(); INTERVALS.clear()
    OUTPUT.mkdir(parents=True, exist_ok=False)
    three_replicate_experiments()
    compare_probabilities()
    e44()
    e45()
    distillation()
    write(PROJECT/'STATISTICAL_SUMMARY.csv',STATS)
    write(OUTPUT/'PAIRED_BOOTSTRAP.csv',INTERVALS)
    print(f'{len(STATS)} three-replicate contrasts and {len(INTERVALS)} fixed-weight bootstrap contrasts')


if __name__=='__main__': main()

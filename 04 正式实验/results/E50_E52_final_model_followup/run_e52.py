"""Interleaved, fixed-policy benchmarking on GPU-resident E44 validation inputs."""

from itertools import permutations
from pathlib import Path
import random
from time import perf_counter

import numpy as np
import torch

from common import OUT, RESULTS, FORMAL, read, digest, freeze_new, csv_out, provenance, checkpoints, now, hardware
from inference_studies import model_bundle, prepare
from train import CifarData


DEST=OUT/'E52'; E44=RESULTS/'E44_final_model_gating'
POLICIES=('single','cal_max','all_flip'); BATCH_COUNTS={1:120,16:96,64:48}; REPEATS=3; WARM=12
STAGES=('preprocess_original','forward_original','confidence','mask_select','dynamic_collect','forward_flipped','fusion_writeback')


def infer(bundle,data,ids,policy,t,cutoff,marks=None):
    model,size,mean,std,_=bundle
    host=[]
    def mark(i):
        if marks:
            marks[i].record(); host.append(perf_counter())

    mark(0)
    x=data.images[ids].float().div_(255)
    px=prepare(x,size,mean,std)
    mark(1)
    z=model(px)
    mark(2)
    original=(z/t).softmax(1)
    confidence=1-original.max(1).values if policy=='cal_max' else None
    mark(3)
    needed=torch.where(confidence>=cutoff)[0] if policy=='cal_max' else None
    mark(4)
    if policy=='all_flip':extra=x.flip((-1,))
    elif needed is not None and len(needed):extra=x[needed].flip((-1,))
    else:extra=None
    mark(5)
    flipped=(model(prepare(extra,size,mean,std))/t).softmax(1) if extra is not None else None
    mark(6)
    if flipped is not None:
        if needed is None:original=(original+flipped)/2
        else:original[needed]=(original[needed]+flipped)/2
    original.argmax(1)
    mark(7)
    return 0 if extra is None else len(extra),host


def interleaved_order(count,seed):
    rng=random.Random(seed); schedule=[]
    for _ in range(count//6):
        block=list(permutations(POLICIES)); rng.shuffle(block); schedule.extend(block)
    assert len(schedule)==count
    return schedule


def timed_run(bundle,data,blocks,repeat,batch,temperature,cutoff,trace):
    count=len(blocks); seed=20261130+1000*repeat+batch
    orders=interleaved_order(count,seed)
    marks=[torch.cuda.Event(enable_timing=True) for _ in range(len(STAGES)+1)] if trace else None
    for ids in blocks[:WARM]:
        for p in POLICIES:infer(bundle,data,ids,p,temperature,cutoff)
    torch.cuda.synchronize()
    rows=[]
    for i,(ids,order) in enumerate(zip(blocks,orders)):
        for position,p in enumerate(order):
            torch.cuda.reset_peak_memory_stats()
            start=perf_counter(); extra,host=infer(bundle,data,ids,p,temperature,cutoff,marks); torch.cuda.synchronize()
            elapsed=(perf_counter()-start)*1000
            row=dict(repeat=repeat,batch_size=batch,pass_type='instrumented' if trace else 'wall',batch_index=i,policy=p,
                     slot_in_batch=position,policy_order='/'.join(order),seed=seed,n=len(ids),extra=extra,views=len(ids)+extra,
                     wall_ms=elapsed,peak_allocated_mib=torch.cuda.max_memory_allocated()/2**20)
            if trace:
                for j,name in enumerate(STAGES):
                    row['gpu_'+name]=marks[j].elapsed_time(marks[j+1]);row['host_'+name]=(host[j+1]-host[j])*1000
            rows.append(row)
    return rows


def latency_summary(rows):
    out=[]
    for rep in range(1,REPEATS+1):
        for batch in BATCH_COUNTS:
            for p in POLICIES:
                sub=[r for r in rows if r['repeat']==rep and r['batch_size']==batch and r['policy']==p]
                ms=np.array([r['wall_ms'] for r in sub]); n=sum(r['n'] for r in sub); ex=sum(r['extra'] for r in sub)
                out.append(dict(repeat=rep,batch_size=batch,policy=p,repetitions=len(ms),images=n,extra=ex,extra_fraction=ex/n,total_views=n+ex,
                     median_ms=float(np.median(ms)),mean_ms=float(ms.mean()),p90_ms=float(np.quantile(ms,.90)),p95_ms=float(np.quantile(ms,.95)),
                     throughput=n*1000/ms.sum(),peak_allocated_mib=max(r['peak_allocated_mib'] for r in sub)))
    merged=[]
    metrics=['extra_fraction','median_ms','mean_ms','p90_ms','p95_ms','throughput','peak_allocated_mib']
    for batch in BATCH_COUNTS:
        for p in POLICIES:
            subset=[r for r in out if r['batch_size']==batch and r['policy']==p]
            row=dict(batch_size=batch,policy=p,rounds=len(subset))
            for k in metrics:
                v=[r[k] for r in subset]; row[k]=float(np.median(v)); row[k+'_min']=min(v); row[k+'_max']=max(v)
            merged.append(row)
    return out,merged


def trace_summary(rows):
    result=[]; counts=[]; slow=[]
    for batch in BATCH_COUNTS:
        for p in POLICIES:
            v=[r for r in rows if r['batch_size']==batch and r['policy']==p]
            late=sorted(v,key=lambda r:r['wall_ms'],reverse=True)[:int(np.ceil(.1*len(v)))]
            slow.extend(late)
            for st in STAGES:
                for context in ('gpu','host'):
                    k=context+'_'+st;x=[r[k] for r in v]; z=[r[k] for r in late]
                    result.append(dict(batch_size=batch,policy=p,stage=st,clock=context,n=len(x),slow_n=len(z),
                                       median_ms=float(np.median(x)),p90_ms=float(np.quantile(x,.9)),slow_median_ms=float(np.median(z)),
                                       slow_extra_median=float(np.median([r['extra'] for r in late]))))
            if p=='cal_max':
                for c in sorted({r['extra'] for r in v}):
                    a=[r for r in v if r['extra']==c]; times=[r['wall_ms'] for r in a]
                    counts.append(dict(batch_size=batch,triggered=c,n=len(a),wall_median_ms=float(np.median(times)),
                                       wall_p90_ms=float(np.quantile(times,.9)),flip_gpu_median_ms=float(np.median([r['gpu_forward_flipped'] for r in a]))))
    return result,counts,slow


@torch.inference_mode()
def run():
    torch.set_num_threads(4); assert torch.cuda.is_available()
    m=checkpoints()['LS']; f=read(E44/'frozen_protocol.json'); spec=f['models']['efficientnet_b0_smooth']
    assert m['checkpoint_sha256']==spec['checkpoint_sha256'] and spec['chosen_calibrated_rule']=='cal_max'
    t=spec['temperature']; c=spec['validation']['cal_max']['threshold']
    data=CifarData('cuda'); assert data.split_sha256==f['split_sha256']==m['split_sha256']
    g=torch.Generator().manual_seed(20261125); order=data.val[torch.randperm(len(data.val),generator=g).cuda()]
    bundle=model_bundle(m['run'],'cuda');assert bundle[-1]==m['checkpoint_sha256']
    device=torch.cuda.get_device_properties(0)
    meta=provenance(Path(__file__).resolve(),[FORMAL/'inference_studies.py',FORMAL/'profile_gating_stages.py'],torch,gpu=True)
    meta.update(checkpoint=m,dataset='val_select, GPU-resident uint8 CIFAR-10',split_sha256=data.split_sha256,
                e44_protocol_sha256=digest(E44/'frozen_protocol.json'),e44_latency_sha256=digest(E44/'latency.json'),temperature=t,uncertainty_cutoff=c,
                reference='E44 provides batch 1/64 historical wall and batch64 combined stage trace; E52 adds batch16, 3 repetitions, P95, separate confidence/mask/gather',
                input_order_seed=20261125,input_order=order.tolist(),gpu_device=device.name,cuda=torch.version.cuda,
                tf32_flags={'matmul':torch.backends.cuda.matmul.allow_tf32,'cudnn':torch.backends.cudnn.allow_tf32},
                precision='FP32 inputs, parameters, and probabilities; same E44 benchmark numerical implementation; no AMP',
                per_round_n_batches=BATCH_COUNTS,repeat_count=REPEATS,warmup_each_policy_batches=WARM,
                policy_order='equal frequencies of all six permutations in each group of six batches; independent shuffled block seeds',
                run_order='rounds rotate batch order: 1/16/64,16/64/1,64/1/16; wall and instrumented passes separate; fresh warmup before each',
                timing_boundary='sync after each policy; wall includes input indexing, FP32 preparation, network, score, selection, variant prep/flip and argmax; no disk or host transfer',
                gpu_sampler='nvidia-smi at each batch-size/round block start and end, outside timed region; temperatures C, clocks MHz, memory MiB',
                stages=STAGES,threshold_comparator='>= on 1−max probability',official_metrics='reuse historical E44, no test threshold changes')
    freeze_new(DEST,'E52_FROZEN_PROTOCOL.json',meta)
    walls=[]; trace=[]; status=[]
    sizes=list(BATCH_COUNTS)
    for rep in range(1,REPEATS+1):
        for batch in sizes[rep-1:]+sizes[:rep-1]:
            blocks=order[:batch*BATCH_COUNTS[batch]].split(batch);before=hardware();started=now()
            w=timed_run(bundle,data,blocks,rep,batch,t,c,False)
            tr=timed_run(bundle,data,blocks,rep,batch,t,c,True)
            assert all(a['extra']==b['extra'] for a,b in zip(w,tr))
            walls.extend(w); trace.extend(tr)
            csv_out(DEST/f'round{rep}_batch{batch}_wall.csv',w);csv_out(DEST/f'round{rep}_batch{batch}_trace.csv',tr)
            status.append(dict(round=rep,batch_size=batch,started=started,ended=now(),before=before,after=hardware()))
            print(f'round {rep}, batch {batch}: {len(w)} wall rows and {len(tr)} stage rows',flush=True)
    per,aggregate=latency_summary(walls); stages,by_count,slow=trace_summary(trace)
    csv_out(DEST/'PER_ROUND_LATENCY.csv',per);csv_out(DEST/'STRATEGY_LATENCY.csv',aggregate)
    csv_out(DEST/'STAGE_TIMING.csv',stages);csv_out(DEST/'BY_TRIGGER_COUNT.csv',by_count);csv_out(DEST/'SLOW_BATCHES.csv',slow)
    freeze_new(DEST,'GPU_STATE_AND_VERIFICATION.json',{'ended':now(),'runs':status,'wall_rows':len(walls),'trace_rows':len(trace),
               'trigger_exact_match_between_passes':True,'raw_csv_sha256':{p.name:digest(p) for p in DEST.glob('round*.csv')}})


if __name__=='__main__':run()

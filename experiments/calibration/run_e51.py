"""Fit CE temperature on the shared calibration set and evaluate the 2×2 design."""
from src.paths import ROOT

from pathlib import Path

import numpy as np
import torch

from experiments.followup_shared import RESULTS, read, digest, freeze_new, csv_out, provenance, checkpoints, softmax, now, output_args
from src.evaluation.calibration import fit_temperature
from src.inference.prediction import model_bundle, predict
from src.data.dataset import CifarData
from src.paths import DATA


E44=RESULTS/'E44_final_model_gating'; E38=RESULTS/'E38_transfer_losses'
ARMS=('A_CE_raw','B_CE_cal','C_LS_raw','D_LS_cal')
CONTRASTS={
    'LS_at_raw':[-1,0,1,0], 'LS_at_calibrated':[0,-1,0,1],
    'T_effect_CE':[-1,1,0,0], 'T_effect_LS':[0,0,-1,1],
    'LS_main_avg':[-.5,-.5,.5,.5], 'T_main_avg':[-.5,.5,-.5,.5], 'interaction':[1,-1,-1,1],
}


def reliability(pmax, correct, n_bins):
    assignments=np.minimum((pmax*n_bins).astype(int),n_bins-1)
    rows=[]
    for k in range(n_bins):
        mask=assignments==k; n=int(mask.sum())
        rows.append(dict(bin=k,left=k/n_bins,right=(k+1)/n_bins,n=n,
                         mean_confidence=float(pmax[mask].mean()) if n else None,accuracy=float(correct[mask].mean()) if n else None,
                         signed_contribution=float((pmax[mask]-correct[mask]).sum()/len(pmax))))
    return rows,sum(abs(r['signed_contribution']) for r in rows)


def metrics(y,p):
    confidence=p.max(1); correct=(p.argmax(1)==y); err=~correct
    nll=-np.log(p[np.arange(len(y)),y]); brier=((p-np.eye(10)[y])**2).sum(1)
    above=confidence>=.90; n_hi=int(above.sum()); err_hi=int((above&err).sum())
    order=np.argsort(-confidence,kind='stable'); cum=err[order].cumsum()
    sizes=np.unique(np.concatenate((np.round(np.arange(1,101)/100*len(y)).astype('int'),[1])))
    risk=[dict(coverage=int(k)/len(y),retained=int(k),errors=int(cum[k-1]),risk=float(cum[k-1]/k),confidence_cut=float(confidence[order[k-1]])) for k in sizes]
    ece={}; bins=[]
    for count in (10,15,20,30):
        r,e=reliability(confidence,correct,count); bins.extend(dict(n_bins=count,**v) for v in r); ece[count]=e
    data=dict(n=len(y),correct=int(correct.sum()),accuracy=float(correct.mean()),ece15=ece[15],nll=float(nll.mean()),brier=float(brier.mean()),
              mean_confidence=float(confidence.mean()),mean_correct_confidence=float(confidence[correct].mean()),mean_error_confidence=float(confidence[err].mean()),
              above90=n_hi,above90_errors=err_hi,above90_coverage=n_hi/len(y),above90_error_rate=err_hi/n_hi if n_hi else None,
              aurc=float((cum/np.arange(1,len(y)+1)).mean()),**{f'ece{k}':ece[k] for k in (10,20,30)})
    return data,bins,risk,{'accuracy':correct.astype(float),'nll':nll,'brier':brier,'mean_confidence':confidence,
                           'ece_bins':np.minimum((confidence*15).astype(int),14),'ece_signed_error':confidence-correct}


def paired_intervals(scope,y,values,summary):
    """Condition on fitted temperatures and fixed network weights; strata are labels."""
    rng=np.random.default_rng(20261130); count=5000
    classes=[np.flatnonzero(y==k) for k in range(10)]
    names=['accuracy','nll','brier','mean_confidence','ece15']
    draws=np.empty((count,4,len(names)))
    for j in range(count):
        idx=np.concatenate([rng.choice(ix,len(ix)) for ix in classes])
        for a,v in enumerate(values):
            draws[j,a,:4]=[v[k][idx].mean() for k in names[:4]]
            draws[j,a,4]=np.abs(np.bincount(v['ece_bins'][idx],weights=v['ece_signed_error'][idx],minlength=15)).sum()/len(idx)
    results=[]
    for key,vector in CONTRASTS.items():
        boot=np.einsum('dam,a->dm',draws,vector)
        point=[sum(w*r[k] for w,r in zip(vector,summary)) for k in names]
        for j,k in enumerate(names):
            lo,hi=np.quantile(boot[:,j],[.025,.975]); unit='pp' if k in ('accuracy','mean_confidence','ece15') else 'absolute'
            factor=100 if unit=='pp' else 1
            results.append(dict(split=scope,contrast=key,metric=k,estimate=point[j]*factor,ci_lower=float(lo)*factor,ci_upper=float(hi)*factor,
                                unit=unit,draws=count,seed=20261130,stratified='true class'))
        for k in ('ece10','ece20','ece30','aurc','above90_coverage','above90_error_rate'):
            estimate=sum(w*r[k] for w,r in zip(vector,summary)); unit='pp' if k!='aurc' else 'absolute'
            results.append(dict(split=scope,contrast=key,metric=k,estimate=estimate*(100 if unit=='pp' else 1),ci_lower=None,ci_upper=None,
                                unit=unit,draws=0,seed=None,stratified='descriptive only'))
    return results


def run(DEST):
    torch.set_num_threads(4); assert torch.cuda.is_available()
    models=checkpoints(); old=read(E44/'frozen_protocol.json'); old_e=read(E44/'evidence.json'); p44=E44/'predictions.npz'
    assert digest(p44)==old_e['predictions_sha256']
    ls=old['models']['efficientnet_b0_smooth']; assert ls['checkpoint_sha256']==models['LS']['checkpoint_sha256']
    cal_ids=np.array(read(DATA/'cifar10_split_v1.json')['indices']['val_cal']); data=CifarData('cpu')
    assert len(cal_ids)==1000 and not set(cal_ids).intersection(data.val.tolist()+data.train.tolist())
    assert data.split_sha256==models['CE']['split_sha256']==old['split_sha256']
    pre=provenance(Path(__file__).resolve(),[ROOT/'src/evaluation/calibration.py',ROOT/'src/inference/prediction.py',ROOT/'src/training/train.py'],torch,gpu=True)
    pre.update(models=models,scope='supplemental descriptive evaluation on reused CIFAR-10 official set',split_sha256=data.split_sha256,
        calibration_n=len(cal_ids),calibration_indices=cal_ids.tolist(),fit='NLL on val_cal, 55 log-temperature ternary steps in [-4,4]',
        inference='CE cal only: same E44 GPU FP32 inference with predict chunks of 64; other logits reuse',
        bootstrap='fixed checkpoints and fitted temperatures; paired image, true-class stratified, 5000 draws, PCG64 seed 20261130, percentile 95%; no correction',
        ece='equal-width confidence bins fixed 10,15,20,30; top-1 correctness',
        risk='stable descending confidence, per-image selective error; discrete AURC mean prefix risk over all n; no operating point tuned on official')
    freeze_new(DEST,'calibration_plan.json',pre)
    with np.load(p44,allow_pickle=False) as f:
        assert np.array_equal(cal_ids,f['calibration_indices']) and np.array_equal(data.val.numpy(),f['validation_indices'])
        labels=data.labels[cal_ids].numpy(); assert np.array_equal(labels,f['calibration_labels'])
        cal_ls=f['efficientnet_b0_smooth_calibration']; validation_ls=f['efficientnet_b0_smooth_validation_original']
    ce=model_bundle(models['CE']['run'],'cuda'); assert ce[-1]==models['CE']['checkpoint_sha256']
    ce_cal=predict(ce,(data.images[cal_ids].float()/255).cuda()).cpu().numpy().astype(np.float64)
    tce=fit_temperature(torch.from_numpy(ce_cal),torch.from_numpy(labels)); tls_fit=fit_temperature(torch.from_numpy(cal_ls).double(),torch.from_numpy(labels)); tls=ls['temperature']
    assert abs(tls_fit-tls)<1e-5
    np.savez_compressed(DEST/'calibration_predictions.npz',indices=cal_ids,labels=labels,ce_logits=ce_cal,ls_logits=cal_ls)
    pre.update(frozen_at=now(),temperatures={'CE':tce,'LS':tls,'LS_recomputed':tls_fit},calibration_predictions_sha256=digest(DEST/'calibration_predictions.npz'),
                reuse_E44_predictions_sha256=digest(p44))
    freeze_new(DEST,'E51_FROZEN_PROTOCOL.json',pre)
    print('frozen temperatures',tce,tls,tls_fit,flush=True)
    with np.load(E38/'cross_entropy_val_predictions.npz',allow_pickle=False) as f:
        assert np.array_equal(f['indices'],data.val.numpy()); validation_ce=f['logits']; yval=f['labels']
    assert np.array_equal(yval,data.labels[data.val].numpy())
    with np.load(E38/'label_smoothing_val_predictions.npz',allow_pickle=False) as f:
        assert np.array_equal(f['indices'],data.val.numpy()) and np.array_equal(validation_ls,f['logits'])
    official_files=[RESULTS/s/'official_predictions.npz' for s in ('E31_transfer_families','E42_transfer_loss_official_test')]
    with np.load(official_files[0],allow_pickle=False) as f, np.load(official_files[1],allow_pickle=False) as g, np.load(p44,allow_pickle=False) as h:
        yoff=f['labels']; assert np.array_equal(yoff,g['labels']) and np.array_equal(yoff,h['official_labels'])
        off_ce=f['logits']; off_ls=g['logits']; assert np.array_equal(off_ls,h['efficientnet_b0_smooth_official_original'])
    summaries, all_bins, curves, result, ranks=[],[],[],[],[]
    for scope,y,cz,sz in [('val_select',yval,validation_ce,validation_ls),('official_reused',yoff,off_ce,off_ls)]:
        probs=[softmax(cz),softmax(cz,tce),softmax(sz),softmax(sz,tls)]
        assert np.array_equal(probs[0].argmax(1),probs[1].argmax(1)) and np.array_equal(probs[2].argmax(1),probs[3].argmax(1))
        rows, values=[],[]
        for arm,p in zip(ARMS,probs):
            row,bins,risk,v=metrics(y,p); rows.append(row); values.append(v)
            summaries.append(dict(split=scope,arm=arm,**row)); all_bins.extend(dict(split=scope,arm=arm,**r) for r in bins); curves.extend(dict(split=scope,arm=arm,**r) for r in risk)
        for k,i,j in [('CE',0,1),('LS',2,3)]:
            rank=lambda p: np.argsort(np.argsort(-p.max(1),kind='stable'),kind='stable')
            a,b=rank(probs[i]),rank(probs[j]); cut=int(.90*len(y)); u=a<cut; v=b<cut
            ranks.append(dict(split=scope,model=k,ranking_correlation=float(np.corrcoef(a,b)[0,1]),changed_rank=int((a!=b).sum()),
                              retained_90_replaced=int((u&~v).sum())))
        result.extend(paired_intervals(scope,y,values,rows));print('complete',scope,flush=True)
    csv_out(DEST/'PROBABILITY_COMPARISON.csv',summaries);csv_out(DEST/'RELIABILITY.csv',all_bins);csv_out(DEST/'RISK_COVERAGE.csv',curves)
    csv_out(DEST/'FACTORIAL_PAIRED.csv',result);csv_out(DEST/'CONFIDENCE_RANK_CHANGES.csv',ranks)
    freeze_new(DEST,'verification.json',{'ended_at':now(),'source_sha256':{str(p.relative_to(RESULTS)):digest(p) for p in official_files+[p44,E38/'cross_entropy_val_predictions.npz',E38/'label_smoothing_val_predictions.npz']},
                  'reused_argmax_unchanged':True,'calibration_nll':{'CE_raw':metrics(labels,softmax(ce_cal))[0]['nll'],'CE_cal':metrics(labels,softmax(ce_cal,tce))[0]['nll'],
                  'LS_raw':metrics(labels,softmax(cal_ls))[0]['nll'],'LS_cal':metrics(labels,softmax(cal_ls,tls))[0]['nll']}})


if __name__=='__main__':
    dest, _ = output_args('E51')
    run(dest)

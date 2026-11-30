"""Paired explanation and occlusion on the archived E39/E40 validation cohort."""
from src.paths import ROOT, resolve_archived_path

from collections import Counter
from pathlib import Path

import numpy as np
import torch

from experiments.followup_shared import OUT, RESULTS, read, digest, freeze_new, csv_out, provenance, checkpoints, softmax, percentile_summary, now, output_args
from src.explainability.grad_cam import grad_cam
from experiments.explainability.explain_selected_models import STARTS, SEED, SIZE
from experiments.explainability.explain_robustness import STEPS, TILE, tile_scores
from src.inference.prediction import model_bundle, predict
from src.data.dataset import CifarData


ARCHIVE=OUT/'E50'; HIST39=RESULTS/'E39_selected_model_explanations'; HIST40=RESULTS/'E40_explanation_robustness'
FRAC=STEPS/16; TOP=int(np.ceil(32*32*.20)); EPS=1e-8
GROUP_NAMES=('both_correct','both_wrong','smoothed_corrected','smoothed_new_error')
POSITIONS=[(r,c) for r in STARTS for c in STARTS]


def heatmaps(bundle, images, labels):
    layer=bundle[0].backbone.features[-1]
    done=[grad_cam(bundle,layer,x,y) for x,y in zip(images.split(16),labels.split(16))]
    return torch.cat([a[0] for a in done]),torch.cat([a[1] for a in done]).numpy(),done[0][2]


def metrics(logits, label):
    z=np.asarray(logits,dtype=np.float64)
    other=z.copy(); other[...,label]=-np.inf
    p=softmax(z)
    return {'margin':z[...,label]-other.max(-1),'p_true':p[...,label],'accuracy':(z.argmax(-1)==label).astype(float)}


def selected_views(heat):
    patch=np.array([[float(h[r:r+SIZE,c:c+SIZE].mean()) for r,c in POSITIONS] for h in heat])
    hot=patch.argmax(1)
    valid=(patch.max(1)!=patch.min(1))
    rng=np.random.default_rng(SEED)
    rnd=np.full((len(heat),8),-1,dtype=int)
    for i,idx in enumerate(hot):
        if valid[i]: rnd[i]=rng.choice([k for k in range(25) if k!=idx],size=8,replace=False)
    order=tile_scores(heat).argsort(descending=True,stable=True).numpy()
    return hot,valid,rnd,order


def patch_logits(bundle, images):
    out=[]
    for i,img in enumerate(images):
        v=img.expand(len(POSITIONS),-1,-1,-1).clone()
        for j,(r,c) in enumerate(POSITIONS):v[j,:,r:r+SIZE,c:c+SIZE]=.5
        out.append(predict(bundle,v).numpy())
        if (i+1)%25==0:print('12x12',i+1,flush=True)
    return np.stack(out)


def deletion_logits(bundle, images, orders, history):
    tiles=torch.arange(16).reshape(4,4).repeat_interleave(TILE,0).repeat_interleave(TILE,1)
    steps=torch.from_numpy(STEPS)
    out=[]
    for i,img in enumerate(images):
        ranks=torch.from_numpy(np.vstack((orders[i],history[i])).argsort(axis=1))[:,tiles]
        masks=(ranks[:,None]<steps[None,:,None,None])[:,:,None]
        variants=torch.where(masks,.5,img).reshape(-1,3,32,32)
        out.append(predict(bundle,variants).numpy().reshape(9,len(STEPS),10))
        if (i+1)%25==0:print('deletion',i+1,flush=True)
    return np.stack(out)


def frozen_groups(data, ids):
    stored={}
    for key,name in [('CE','cross_entropy'),('LS','label_smoothing')]:
        src=RESULTS/'E38_transfer_losses'/f'{name}_val_predictions.npz'
        with np.load(src,allow_pickle=False) as f:
            assert np.array_equal(f['indices'],data.val.numpy()) and np.array_equal(f['labels'],data.labels[data.val].numpy())
            stored[key]=f['logits'].argmax(1)==f['labels']
    ce,ls=stored.values()
    codes=np.select([ce&ls,~ce&~ls,~ce&ls,ce&~ls],[0,1,2,3],default=-1)
    all_group={int(i):GROUP_NAMES[int(g)] for i,g in zip(data.val,codes)}
    cases=[int(i) for i in ids]
    for g in GROUP_NAMES:
        extra=next((i for i in sorted(all_group) if all_group[i]==g and i not in cases),None)
        if extra is not None:cases.append(extra)
    return all_group,np.array(cases)


def run(DEST, saved=False):
    torch.set_num_threads(6)
    models=checkpoints()
    old39=read(HIST39/'evidence.json'); old40=read(HIST40/'evidence.json')
    file39=HIST39/'maps_and_occlusion.npz'; file40=HIST40/'attributions_and_deletion.npz'
    assert digest(file39)==old39['arrays_sha256'] and digest(file40)==old40['arrays_sha256']
    assert models['CE']['checkpoint_sha256']==old39['models']['efficientnet_b0']['checkpoint_sha256']==old40['models']['efficientnet_b0']['checkpoint_sha256']
    with np.load(file39,allow_pickle=False) as f39, np.load(file40,allow_pickle=False) as f40:
        idx=f39['audit_indices']; assert np.array_equal(idx,f40['audit_indices'])
        rand=f40['random_orders']; cases39=f39['case_indices']; ref39=f39['efficientnet_b0_occlusion']; ref40=f40['efficientnet_b0_deletion']
    data=CifarData('cpu'); y=data.labels[idx]; assert data.split_sha256==models['CE']['split_sha256']
    assert set(idx).issubset(data.val.tolist()) and y.bincount().tolist()==[10]*10
    imgs=data.images[idx].float()/255
    all_group,case_ids=frozen_groups(data,cases39)
    protocol=provenance(Path(__file__).resolve(),[ROOT/'src/explainability/grad_cam.py',ROOT/'experiments/explainability/explain_robustness.py',ROOT/'src/inference/prediction.py',ROOT/'src/training/train.py'],torch)
    protocol.update(models=models, references={'E25/E02':'retain existing E39/E40 artifacts; no new inference'},device='CPU FP32, no autocast',
                    evaluation_split='val_select', split_sha256=data.split_sha256, cohort=idx.tolist(), cohort_per_class=[10]*10,
                    original_artifacts={str(file39.relative_to(RESULTS)):digest(file39),str(file40.relative_to(RESULTS)):digest(file40)},
                    case_ids=case_ids.tolist(),case_rule='keep all E39 case IDs then add smallest unused E38 GPU FP32 validation index in each correctness stratum',
                    target='true-class logit',layer='backbone.features[-1]',heat='E39 normalized [0,1], bilinear 32x32; Pearson excludes constant maps; IoU top ceil(20%*1024)=205 pixels, descending stable row-major ties; constant pair excluded',
                    patch={'size':SIZE,'coords':POSITIONS,'fill_rgb':.5,'seed':SEED,'random_per_image':8,'exclude_hot':True,
                           'common_control':'independent RNG with same seed, eight positions excluding both model hot locations; both networks scored on both hot masks'},
                    deletion={'tile':TILE,'fractions':FRAC.tolist(),'fill_rgb':.5,'seed':old40['seed'],'random_orders':'exact archived orders'},
                    effects={'margin':'true logit minus strongest alternative','norm_margin':'divide each image model margin by clean centered logit population RMS; exclude denominators <=1e-8',
                             'p_true':'uncalibrated softmax true-class probability','accuracy':'fraction top-1 correct, per-image before averaging',
                             'patch':'random metric minus hot metric (drop difference)','deletion':'random metric minus hot metric, trapezoid integration 0–50% divided by 0.5'},
                    bootstrap='10,000 paired image resamples within true class; seed 20261130; linear percentile 2.5%/97.5%; paired sample SD; no multiplicity correction')
    if saved:
        frozen=read(ARCHIVE/'E50_FROZEN_PROTOCOL.json')
        for model in frozen['models'].values():
            for field in ('checkpoint', 'frozen_protocol'):
                model[field] = str(resolve_archived_path(model[field]).relative_to(ROOT))
        for key in ('models','cohort','case_ids','original_artifacts','heat','patch','deletion','effects','bootstrap'):
            assert frozen[key]==protocol[key] or key=='patch' and frozen[key]==dict(protocol[key],coords=[list(x) for x in POSITIONS])
    freeze_new(DEST,'E50_FROZEN_PROTOCOL.json',dict(protocol, reuses_saved_predictions=saved))
    archives={'audit_indices':idx,'labels':y.numpy(),'images':imgs.permute(0,2,3,1).numpy(),'case_indices':case_ids,'case_labels':data.labels[case_ids].numpy(),
              'case_images':data.images[case_ids].permute(0,2,3,1).numpy(),'random_tile_orders':rand,'class_names':np.array(data.classes)}
    hs={}; raw={}; select={}
    for key,entry in models.items():
        if saved:
            path=ARCHIVE/f'{key}_raw.npz'
            with np.load(path,allow_pickle=False) as f:
                assert f['heat'].shape==(len(idx),32,32) and f['case_heat'].shape == (len(case_ids),32,32)
                hs[key]=f['heat']; raw[key]=tuple(f[n] for n in ('clean_logits','patch_logits','deletion_logits'))
                select[key]=tuple(f[n] for n in ('hot_patch','valid_patch','random_patch','hot_tile_order'))
                archives[key+'_case_heat']=f['case_heat']; archives[key+'_case_logits']=f['case_logits']
            continue
        print('start',key,flush=True)
        bundle=model_bundle(entry['run'],'cpu'); assert bundle[-1]==entry['checkpoint_sha256']
        h,z,grid=heatmaps(bundle,imgs,y); hs[key]=h.numpy(); select[key]=selected_views(h)
        ch,cz,_=heatmaps(bundle,data.images[case_ids].float()/255,data.labels[case_ids])
        patch=patch_logits(bundle,imgs); deletion=deletion_logits(bundle,imgs,select[key][3],rand)
        raw[key]=(z,patch,deletion)
        np.savez_compressed(DEST/f'{key}_raw.npz',heat=h.numpy(),clean_logits=z,patch_logits=patch,deletion_logits=deletion,
                            case_heat=ch.numpy(),case_logits=cz,hot_patch=select[key][0],valid_patch=select[key][1],random_patch=select[key][2],hot_tile_order=select[key][3],cam_grid=np.array(grid))
        archives[key+'_case_heat']=ch.numpy(); archives[key+'_case_logits']=cz
    rng=np.random.default_rng(SEED)
    common=np.stack([rng.choice([j for j in range(25) if j not in (a,b)],8,replace=False) for a,b in zip(select['CE'][0],select['LS'][0])])
    archives['common_random_patch_indices']=common
    rows=[]; curves={}; ce_checks=[]; overlaps=[]; case_rows=[]
    for i,label in enumerate(y.tolist()):
        a,b=[hs[k][i].reshape(-1).astype(float) for k in ('CE','LS')]
        valid=bool(np.ptp(a)>EPS and np.ptp(b)>EPS)
        if valid:
            ta=np.argsort(-a,kind='stable')[:TOP]; tb=np.argsort(-b,kind='stable')[:TOP]
            pearson=float(np.corrcoef(a,b)[0,1]); inter=int(np.intersect1d(ta,tb).size); iou=inter/(2*TOP-inter)
        else:pearson=iou=None
        group=all_group[int(idx[i])]
        row=dict(index=int(idx[i]),truth=data.classes[label],group_e38_fp32=group,heat_pearson=pearson,heat_iou20=iou,
                 ce_flat=int(np.ptp(a)<=EPS),ls_flat=int(np.ptp(b)<=EPS),same_hot_patch=int(select['CE'][0][i]==select['LS'][0][i]))
        overlaps.append(dict(row)); test={}
        for key in ('CE','LS'):
            z,p,d=[x[i] for x in raw[key]]; hm,ok,ri,_=select[key]
            clean,patch,delm=[metrics(array,label) for array in (z,p,d)]
            scale=float(z.astype(float).std()); clean['norm_margin']=clean['margin']/scale if scale>EPS else np.nan
            patch['norm_margin']=patch['margin']/scale if scale>EPS else np.nan
            delm['norm_margin']=delm['margin']/scale if scale>EPS else np.nan
            row[key+'_clean_logit_rms']=scale; row[key+'_clean_pred']=data.classes[int(z.argmax())]
            for name in clean:
                row[f'{key}_{name}_clean']=clean[name]
                row[f'{key}_{name}_hot_drop']=clean[name]-patch[name][hm[i]] if ok[i] else np.nan
                row[f'{key}_{name}_random_drop']=clean[name]-patch[name][ri[i]].mean() if ok[i] else np.nan
                row[f'{key}_{name}_patch_extra']=row[f'{key}_{name}_hot_drop']-row[f'{key}_{name}_random_drop']
                for source in ('CE','LS'):
                    row[f'{key}_{name}_common_{source}_mask_extra']=patch[name][common[i]].mean()-patch[name][select[source][0][i]] if select[source][1][i] else np.nan
                hot_drop=clean[name]-delm[name][0]; rnd_drop=clean[name]-delm[name][1:].mean(0); excess=hot_drop-rnd_drop
                curves.setdefault((key,name),[]).append([hot_drop,rnd_drop,excess])
                upto=FRAC<=.5
                sl=excess[upto]; row[f'{key}_{name}_deletion_auc']=float(((sl[:-1]+sl[1:])*np.diff(FRAC[upto])/2).sum()/.5)
                if key=='CE' and name=='margin':ce_checks.append([i,row[f'{key}_{name}_hot_drop'],row[f'{key}_{name}_random_drop']])
        rows.append(row)
    for j,index in enumerate(case_ids):
        item={'index':int(index),'truth':data.classes[int(archives['case_labels'][j])],'group_e38_fp32':all_group[int(index)],'origin':'E39' if index in cases39 else 'fixed sorted supplemental'}
        for key in ('CE','LS'):
            p=softmax(archives[key+'_case_logits'][j]); item[key+'_prediction']=data.classes[int(p.argmax())];item[key+'_confidence']=float(p.max())
        case_rows.append(item)
    stats=[]; curve_rows=[]
    for name in ('margin','norm_margin','p_true','accuracy'):
        for contrast in ('patch_extra','common_CE_mask_extra','common_LS_mask_extra','deletion_auc'):
            a=np.array([r[f'CE_{name}_{contrast}'] for r in rows]);b=np.array([r[f'LS_{name}_{contrast}'] for r in rows]); valid=np.isfinite(a)&np.isfinite(b)
            for key,v in [('CE',a),('LS',b),('LS−CE',b-a)]:
                res=percentile_summary(v[valid],y.numpy()[valid]); stats.append(dict(metric=name,intervention=contrast,arm=key,**res))
        for key in ('CE','LS'):
            v=np.array(curves[key,name]); archives[f'{key}_{name}_curves']=v
            for j,x in enumerate(FRAC):
                curve_rows.append(dict(arm=key,metric=name,coverage=x,mean_hot=float(v[:,0,j].mean()),mean_random=float(v[:,1,j].mean()),extra=float(v[:,2,j].mean())))
    overlap_summ=[]
    for name in ('heat_pearson','heat_iou20','same_hot_patch'):
        v=np.array([np.nan if r[name] is None else r[name] for r in overlaps],dtype=float)
        if name=='same_hot_patch':v[np.array([bool(r['ce_flat'] or r['ls_flat']) for r in overlaps])]=np.nan
        for group in ('all',*GROUP_NAMES):
            m=np.array([group=='all' or r['group_e38_fp32']==group for r in overlaps]); res=percentile_summary(v[m],y.numpy()[m]);overlap_summ.append(dict(metric=name,stratum=group,**res))
    csv_out(DEST/'PER_IMAGE.csv',rows);csv_out(DEST/'HEAT_OVERLAP.csv',overlap_summ)
    csv_out(DEST/'PAIRED_INTERVENTIONS.csv',stats);csv_out(DEST/'DELETION_CURVES.csv',curve_rows);csv_out(DEST/'CASES.csv',case_rows)
    np.savez_compressed(DEST/'cohort_and_curves.npz',**archives)
    ce_use=np.array(ce_checks); compare=ce_use[:,1:]-ref39[:,1:]
    ce0=raw['CE'][0]; d=raw['CE'][2]
    recalc=np.stack([metrics(z,int(c))['margin']-metrics(v,int(c))['margin'] for z,v,c in zip(ce0,d,y)])
    freeze_new(DEST,'verification.json',{'ended_at':now(),'group_counts_100':dict(Counter(all_group[int(i)] for i in idx)),
                   'group_counts_full_val':dict(Counter(all_group.values())),
                   'E39_CE_replay_max_abs_delta':float(np.nanmax(np.abs(compare))),
                   'E40_CE_replay_max_abs_delta':float(np.max(np.abs(recalc-ref40))),
                   'statistics_provenance':protocol if saved else None,
                   'npz_sha256':{p.name:digest(p) for p in DEST.glob('*.npz')}})


if __name__=='__main__':
    dest, args = output_args('E50', allow_saved=True)
    run(dest, saved=args.summarize_saved)

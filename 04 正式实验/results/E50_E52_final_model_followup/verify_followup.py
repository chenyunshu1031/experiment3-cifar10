"""Check the completed follow-up and inventory its reproducible artifacts."""
import csv
from pathlib import Path
from urllib.parse import unquote
import re

import numpy as np

from common import OUT, PROJECT, RESULTS, csv_out, digest, freeze_new, now, read


def rows(file):
    with file.open(encoding='utf-8-sig',newline='') as f:return list(csv.DictReader(f))


def run():
    a,b,c=[OUT/f'E{i}' for i in (50,51,52)]
    e50=read(a/'verification.json'); e51=read(b/'verification.json'); e52=read(c/'GPU_STATE_AND_VERIFICATION.json')
    assert max(e50[k] for k in ('E39_CE_replay_max_abs_delta','E40_CE_replay_max_abs_delta'))<1e-4
    assert e52['wall_rows']==e52['trace_rows']==2376 and e52['trigger_exact_match_between_passes']
    assert len(rows(c/'PER_ROUND_LATENCY.csv'))==27 and len(rows(b/'PROBABILITY_COMPARISON.csv'))==8
    assert e51['reused_argmax_unchanged']
    threshold=read(c/'E52_FROZEN_PROTOCOL.json'); original=RESULTS/'E44_final_model_gating'/'frozen_protocol.json'
    assert threshold['e44_protocol_sha256']==digest(original)
    fitted=read(original)['models']['efficientnet_b0_smooth']
    assert threshold['uncertainty_cutoff']==fitted['validation']['cal_max']['threshold'] and threshold['temperature']==fitted['temperature']
    for f,h in e50['npz_sha256'].items():assert digest(a/f)==h
    for f,h in e52['raw_csv_sha256'].items():assert digest(c/f)==h
    for f,h in e51['source_sha256'].items():assert digest(RESULTS/f)==h
    for folder,number in zip((a,b,c),(50,51,52)):
        info=read(folder/f'E{number}_FROZEN_PROTOCOL.json')
        for model in info['models'].values() if 'models' in info else [info['checkpoint']]:
            assert digest(PROJECT/model['checkpoint'])==model['checkpoint_sha256']

    after=rows(a/'PER_IMAGE.csv'); assert len(after)==100
    patch=[]
    for arm in ('CE','LS'):
        for metric in ('margin','norm_margin','p_true','accuracy'):
            col=lambda suffix:np.array([float(r[f'{arm}_{metric}_{suffix}']) for r in after])
            hot,random=col('hot_drop'),col('random_drop'); mask=np.isfinite(hot)&np.isfinite(random)
            baseline=col('clean')[mask]; hot=hot[mask]; random=random[mask]
            patch.append(dict(model=arm,metric=metric,n=len(baseline),clean=float(baseline.mean()),
                              hot_retained=float((baseline-hot).mean()),random_retained=float((baseline-random).mean()),
                              hot_drop=float(hot.mean()),random_drop=float(random.mean()),extra_drop=float((hot-random).mean())))
    csv_out(a/'PATCH_COMPARISON.csv',patch)
    docs=[*OUT.rglob('*_ANALYSIS.md'),OUT/'FOLLOWUP_EXPERIMENT_SUMMARY.md']
    for file in docs:
        s=file.read_text(encoding='utf-8'); links=re.findall(r'\]\(([^)]*)\)',s)
        assert all((file.parent/unquote(link)).exists() for link in links),file
        width=None
        for line in s.splitlines():
            if not line.startswith('|'):
                width=None;continue
            n=len(re.findall(r'(?<!\\)\|',line))
            if width is None:width=n
            assert n==width,(file,line)
    active=PROJECT/'05 报告与交付'/'实验三报告_CNN选型更新版.docx'
    baseline_hash='c6874df356367f16ef7341af8822ab125554c34c4e20c35cc9fe3855b739fb5e'
    assert digest(active)==baseline_hash, 'Word differs from reviewed snapshot'
    artifacts=[p for p in sorted(OUT.rglob('*')) if p.is_file() and '__pycache__' not in p.parts and p.name!='MANIFEST.json']
    freeze_new(OUT,'MANIFEST.json',{'verified_at':now(),'word_sha256':baseline_hash,'word_matches_step02':True,
        'artifacts':{p.relative_to(OUT).as_posix():{'sha256':digest(p),'bytes':p.stat().st_size} for p in artifacts},
        'E50_cases_n':len(rows(a/'CASES.csv')),'E51_Factorial_rows':len(rows(b/'FACTORIAL_PAIRED.csv')),
        'E52_wall_rows':e52['wall_rows'],'E52_trace_rows':e52['trace_rows']})
    print(f'Checked {len(artifacts)} result files, all checkpoints and the unchanged report.')


if __name__=='__main__':run()

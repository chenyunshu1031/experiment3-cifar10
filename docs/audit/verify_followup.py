"""Check the completed follow-up and inventory its reproducible artifacts."""
import csv
from pathlib import Path
from urllib.parse import unquote
import re

import numpy as np

from experiments.followup_shared import OUT, RESULTS, csv_out, digest, freeze_new, now, output_args, read
from src.paths import ROOT, resolve_archived_path


def rows(file):
    with file.open(encoding='utf-8-sig',newline='') as f:return list(csv.DictReader(f))


def run(dest):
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
            assert digest(resolve_archived_path(model['checkpoint']))==model['checkpoint_sha256']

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
    csv_out(dest/'PATCH_COMPARISON.csv',patch)
    docs=[*OUT.rglob('*_ANALYSIS.md'),OUT/'FOLLOWUP_EXPERIMENT_SUMMARY.md']
    old_links = {f'../../../{name}': ROOT / 'docs' / 'audit' / name
                 for name in ('AUDIT_REPORT.md', 'SCIENTIFIC_REVIEW.md')}
    for file in docs:
        s=file.read_text(encoding='utf-8'); links=re.findall(r'\]\(([^)]*)\)',s)
        assert all(old_links.get(unquote(link), file.parent/unquote(link)).exists() for link in links),file
        width=None
        for line in s.splitlines():
            if not line.startswith('|'):
                width=None;continue
            n=len(re.findall(r'(?<!\\)\|',line))
            if width is None:width=n
            assert n==width,(file,line)
    artifacts=[p for p in sorted(OUT.rglob('*')) if p.is_file() and '__pycache__' not in p.parts and p.name!='MANIFEST.json']
    freeze_new(dest,'MANIFEST.json',{'verified_at':now(),
        'artifacts':{p.relative_to(OUT).as_posix():{'sha256':digest(p),'bytes':p.stat().st_size} for p in artifacts},
        'E50_cases_n':len(rows(a/'CASES.csv')),'E51_Factorial_rows':len(rows(b/'FACTORIAL_PAIRED.csv')),
        'E52_wall_rows':e52['wall_rows'],'E52_trace_rows':e52['trace_rows']})
    print(f'Checked {len(artifacts)} result files and the referenced checkpoints.')


if __name__=='__main__':
    destination, _ = output_args('E50–E52 archive verification')
    run(destination)

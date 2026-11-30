"""Summarize E52 paired rounds and trace correlations from the archived CSVs."""
from src.paths import FOLLOWUP
from pathlib import Path
import csv

import numpy as np

from experiments.followup_shared import csv_out, output_args


D=FOLLOWUP/'E52'


def read(name):
    with (D/name).open(encoding='utf-8-sig',newline='') as f:return list(csv.DictReader(f))


def run(dest):
    by_key={(int(r['repeat']),int(r['batch_size']),r['policy']):r for r in read('PER_ROUND_LATENCY.csv')}
    contrasts=[]; correlations=[]
    for b in (1,16,64):
        sub=[]
        for r in (1,2,3):
            n,g,a=(by_key[r,b,key] for key in ('single','cal_max','all_flip'))
            fa,fg,fn=(float(x['throughput']) for x in (a,g,n))
            va,vg=int(a['total_views']),int(g['total_views']); ea,eg=int(a['extra']),int(g['extra'])
            contrasts.append(dict(batch=b,round=r,extra_saving=1-eg/ea,total_view_saving=1-vg/va,ideal_throughput_gain_if_cost_proportional=va/vg-1,
                                  gate_vs_full_throughput_gain=fg/fa-1,gate_vs_single_throughput_gain=fg/fn-1,
                                  gate_minus_full_p90_ms=float(g['p90_ms'])-float(a['p90_ms']),
                                  gate_minus_full_p95_ms=float(g['p95_ms'])-float(a['p95_ms'])))
            sub.extend(row for row in read(f'round{r}_batch{b}_trace.csv') if row['policy']=='cal_max')
        xs=np.array([int(x['extra']) for x in sub]); idx=np.argsort(-np.array([float(x['wall_ms']) for x in sub]),kind='stable')[:int(np.ceil(.1*len(xs)))]
        for key in ('wall_ms','gpu_forward_flipped','host_mask_select'):
            v=np.array([float(x[key]) for x in sub]); coeff=float(np.corrcoef(xs,v)[0,1])
            correlations.append(dict(batch=b,clock_metric=key,n=len(xs),pearson=coeff,trigger_min=int(xs.min()),trigger_max=int(xs.max()),
                median_trigger=float(np.median(xs)),slow_n=len(idx),slow_median_trigger=float(np.median(xs[idx])),slow_trigger_counts='/'.join(str(x) for x in xs[idx])))
    csv_out(dest/'PAIRED_ROUND_COMPARISONS.csv',contrasts);csv_out(dest/'TRIGGER_CORRELATIONS.csv',correlations)


if __name__=='__main__':
    dest, _ = output_args('E52 archive summary')
    run(dest)

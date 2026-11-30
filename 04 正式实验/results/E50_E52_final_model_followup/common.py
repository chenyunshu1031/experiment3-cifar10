"""Read frozen comparisons and create independent follow-up output directories."""
import argparse
import csv
from datetime import datetime
from hashlib import sha256
import json
from pathlib import Path
import platform
import re
import subprocess
import sys

import numpy as np


OUT = Path(__file__).resolve().parent
RESULTS = OUT.parent
FORMAL = RESULTS.parent
PROJECT = FORMAL.parent
sys.path.insert(0, str(FORMAL))


def read(path):
    return json.loads(path.read_text(encoding='utf-8-sig'))


def output_args(experiment, *, allow_saved=False):
    parser = argparse.ArgumentParser(description=f'Rerun {experiment} into an independent output directory.')
    parser.add_argument('--name', required=True, help='New folder under reproduction_runs')
    if allow_saved:
        parser.add_argument('--summarize-saved', action='store_true', help='Read the archived raw E50 predictions')
    args = parser.parse_args()
    if not re.fullmatch(r'[\w-]+', args.name):
        parser.error('Use a simple folder name')
    dest = PROJECT / 'reproduction_runs' / args.name
    dest.mkdir(parents=True, exist_ok=False)
    return dest, args


def digest(path):
    with path.open('rb') as stream:
        hasher = sha256()
        for block in iter(lambda: stream.read(1048576), b''):
            hasher.update(block)
    return hasher.hexdigest()


def freeze_new(folder, name, content):
    folder.mkdir(parents=True, exist_ok=True)
    created = folder / name
    with created.open('x', encoding='utf-8') as f:
        json.dump(content, f, ensure_ascii=False, indent=2, allow_nan=False)
    return created


def csv_out(path, rows):
    with path.open('x', encoding='utf-8-sig', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def now():
    return datetime.now().astimezone().isoformat()


def hardware():
    query = ('name,driver_version,utilization.gpu,temperature.gpu,clocks.sm,'
             'clocks.mem,memory.used,memory.total,pstate,power.draw')
    try:
        result = subprocess.run(['nvidia-smi', '--query-gpu='+query, '--format=csv,noheader,nounits'],
                                check=True, capture_output=True, text=True, timeout=8)
        return dict(zip(query.split(','), [v.strip() for v in result.stdout.strip().splitlines()[0].split(',')]))
    except (OSError, subprocess.SubprocessError, IndexError) as e:
        return {'unavailable': str(e)}


def provenance(script, source_files, torch=None, gpu=False):
    base = {'started_at': now(), 'command': [sys.executable, str(script), *sys.argv[1:]],
            'python': sys.version, 'platform': platform.platform(), 'numpy': np.__version__,
            'code_fingerprints': {str(p.relative_to(FORMAL)): digest(p) for p in [script, Path(__file__), *source_files]}}
    if torch is not None:
        base['torch'] = torch.__version__
        base['torch_threads'] = torch.get_num_threads()
    if gpu:
        base['gpu_snapshot_before'] = hardware()
    return base


def checkpoints():
    pairs = {}
    for tag, ref in [('CE','E31_transfer_families'), ('LS','E42_transfer_loss_official_test')]:
        p = RESULTS / ref / 'frozen_protocol.json'
        obj = read(p)
        path = RESULTS / obj['run'] / 'best.pt'
        summary = read(path.with_name('summary.json'))
        assert digest(path) == obj['checkpoint_sha256'] == summary['best_sha256']
        assert summary['config']['seed'] == 42 and summary['config']['transfer_family'] == 'efficientnet_b0'
        assert summary['config']['input_size'] == 96 and summary['best_epoch'] == 12
        pairs[tag] = {'run':obj['run'], 'checkpoint':str(path.relative_to(PROJECT)), 'checkpoint_sha256':digest(path),
                      'frozen_protocol':str(p.relative_to(PROJECT)), 'frozen_protocol_sha256':digest(p),
                      'epoch':summary['best_epoch'], 'normalization':summary['config']['normalization'],
                      'split_sha256':summary['config']['split_sha256'], 'label_smoothing':summary['config'].get('label_smoothing', 0)}
    assert pairs['CE']['split_sha256']==pairs['LS']['split_sha256']
    return pairs


def softmax(z, temperature=1):
    x=np.asarray(z,dtype=np.float64)/temperature
    x-=x.max(axis=-1,keepdims=True)
    x=np.exp(x)
    return x/x.sum(axis=-1,keepdims=True)


def percentile_summary(delta, groups, draws=10000, seed=20261130):
    """Class-stratified paired mean CI on fixed-image rows."""
    row = np.asarray(delta, dtype=np.float64)
    valid=np.isfinite(row); row=row[valid]; groups=np.asarray(groups)[valid]
    if len(row)<2:
        return {'n':len(row),'mean':float(row.mean()) if len(row) else None,'sd':None,'lo':None,'hi':None,
                'positive':int((row>0).sum()),'negative':int((row<0).sum()),'ties':int((row==0).sum())}
    rng=np.random.default_rng(seed); boot=np.zeros(draws)
    for cl in np.unique(groups):
        v=row[groups==cl]
        boot+=rng.choice(v,size=(draws,len(v))).sum(1)
    lo,hi=np.quantile(boot/len(row),[.025,.975])
    return {'n':len(row),'mean':float(row.mean()),'sd':float(row.std(ddof=1)), 'lo':float(lo),'hi':float(hi),
            'positive':int((row>0).sum()),'negative':int((row<0).sum()),'ties':int((row==0).sum())}

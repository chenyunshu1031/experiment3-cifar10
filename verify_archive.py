"""Recalculate key report results from saved arrays and timing CSV files on CPU."""
import argparse
import csv
import json
from hashlib import sha256

import numpy as np


from src.paths import FOLLOWUP, ROOT, RESULTS
from experiments.followup_shared import percentile_summary, softmax


def read(path):
    return json.loads(path.read_text(encoding='utf-8-sig'))


def rows(path):
    with path.open(encoding='utf-8-sig', newline='') as source:
        return list(csv.DictReader(source))


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def verify_official(directory, filename, correct, evidence_file, key=None):
    path = RESULTS / directory
    info = read(path / evidence_file)
    if key:
        info = info['models'][key]
    pred_path = path / filename
    if 'predictions_sha256' in info:
        assert digest(pred_path) == info['predictions_sha256']
    with np.load(pred_path, allow_pickle=False) as saved:
        labels, logits = saved['labels'], saved['logits']
    assert labels.shape == (10000,) and logits.shape == (10000, 10)
    predicted = logits.argmax(1)
    matrix = np.bincount(10 * labels + predicted, minlength=100).reshape(10, 10)
    np.testing.assert_equal(matrix.sum(1), [1000] * 10)
    assert matrix.trace() == correct
    np.testing.assert_equal(matrix, info['confusion'])
    np.testing.assert_allclose(matrix.diagonal() / matrix.sum(1), info['class_accuracy'])
    print(f'{directory}/{filename}: {correct}/10000 = {correct / 100:.2f}%')
    return labels, logits


def verify_gate():
    folder = RESULTS / 'E44_final_model_gating'
    path = folder / 'predictions.npz'
    assert digest(path) == read(folder / 'evidence.json')['predictions_sha256']
    policy = read(folder / 'frozen_protocol.json')['models']['efficientnet_b0_smooth']
    t = policy['temperature']
    threshold = policy['validation']['cal_max']['threshold']
    with np.load(path, allow_pickle=False) as saved:
        prefix = 'efficientnet_b0_smooth_'
        base, flip = (softmax(saved[prefix + 'official_' + v], t) for v in ('original', 'flip'))
        mask = 1 - base.max(1) >= threshold
        expected = base.copy()
        expected[mask] = (base[mask] + flip[mask]) / 2
        np.testing.assert_equal(mask, saved[prefix + 'cal_max_fixed_mask'])
        np.testing.assert_equal(expected.argmax(1), saved[prefix + 'cal_max_fixed_predicted'])
        assert mask.sum() == 1054 and (expected.argmax(1) == saved['official_labels']).sum() == 9596
        np.testing.assert_equal(expected.argmax(1), (base + flip).argmax(1))
    print(f'E44: fixed gate 9596/10000, extra 1054, T={t}, threshold={threshold}')


def verify_e51(official):
    directory = FOLLOWUP / 'E51'
    temps = read(directory / 'E51_FROZEN_PROTOCOL.json')['temperatures']
    validation = []
    for n in ('cross_entropy', 'label_smoothing'):
        with np.load(RESULTS / 'E38_transfer_losses' / f'{n}_val_predictions.npz', allow_pickle=False) as file:
            validation.append((file['labels'], file['logits']))
    lut = {(r['split'], r['arm']): r for r in rows(directory / 'PROBABILITY_COMPARISON.csv')}
    for split, pair in [('val_select', validation), ('official_reused', official)]:
        for (labels, logits), model, letters in zip(pair, ('CE', 'LS'), ('AB', 'CD')):
            for label, t, letter in zip(('raw', 'cal'), (1, temps[model]), letters):
                p = softmax(logits, t)
                confidence = p.max(1)
                hits = p.argmax(1) == labels
                assigned = np.minimum((15 * confidence).astype(int), 14)
                bins = np.bincount(assigned, weights=confidence-hits, minlength=15)
                nll = -np.log(p[np.arange(len(labels)), labels]).mean()
                brier = np.square(p - np.eye(10)[labels]).sum(1).mean()
                order = np.argsort(-confidence, kind='stable')
                aurc = ((~hits[order]).cumsum() / np.arange(1, len(labels)+1)).mean()
                actual = hits.mean(), np.abs(bins).sum()/len(labels), nll, brier, aurc
                row = lut[split, f'{letter}_{model}_{label}']
                np.testing.assert_allclose(actual, [float(row[key]) for key in ('accuracy','ece15','nll','brier','aurc')], atol=1e-12)
    print('E51: reproduced accuracy/ECE/NLL/Brier/AURC for eight rows')


def verify_e50():
    folder = FOLLOWUP / 'E50'
    examples = rows(folder/'PER_IMAGE.csv')
    groups = np.array([x['truth'] for x in examples])
    table = {(x['metric'], x['intervention']): x for x in rows(folder/'PAIRED_INTERVENTIONS.csv') if x['arm'] == 'LS−CE'}
    assert len(examples) == 100
    for key in ('margin','norm_margin'):
        for suffix in ('patch_extra','deletion_auc'):
            delta = [float(x[f'LS_{key}_{suffix}'])-float(x[f'CE_{key}_{suffix}']) for x in examples]
            found = percentile_summary(delta, groups)
            row = table[key, suffix]
            np.testing.assert_allclose([found[k] for k in ('mean','lo','hi')], [float(row[k]) for k in ('mean','lo','hi')], atol=1e-12)
    print('E50: reproduced four paired LS-CE point estimates and bootstrap intervals')


def verify_e52():
    folder = FOLLOWUP / 'E52'
    source = {(int(x['repeat']), int(x['batch_size']), x['policy']): x for x in rows(folder/'PER_ROUND_LATENCY.csv')}
    gains = {(int(x['round']),int(x['batch'])): float(x['gate_vs_full_throughput_gain']) for x in rows(folder/'PAIRED_ROUND_COMPARISONS.csv')}
    all_cases = 0
    for batch in (1,16,64):
        for repeat in (1,2,3):
            wall = rows(folder/f'round{repeat}_batch{batch}_wall.csv')
            all_cases += len(wall)
            rate = {}
            for policy in ('single','cal_max','all_flip'):
                record = [x for x in wall if x['policy'] == policy]
                ms = np.array([float(x['wall_ms']) for x in record])
                rate[policy] = 1000 * sum(int(x['n']) for x in record) / ms.sum()
                summary = source[repeat,batch,policy]
                np.testing.assert_allclose([rate[policy],np.median(ms),np.quantile(ms,.9),np.quantile(ms,.95)],
                                           [float(summary[k]) for k in ('throughput','median_ms','p90_ms','p95_ms')], atol=1e-10)
            np.testing.assert_allclose(rate['cal_max']/rate['all_flip']-1, gains[repeat,batch], atol=1e-12)
    assert all_cases == 2376
    print('E52: recomputed 27 rows from 2376 wall-clock records')


def verify_artifact_bytes():
    """Check the baseline byte count and SHA-256 of every moved historical artifact."""
    manifest = rows(ROOT / 'docs' / 'audit' / 'artifact_sha256.csv')
    for record in manifest:
        path = ROOT / record['new_path']
        if path.stat().st_size != int(record['bytes']) or digest(path) != record['sha256']:
            raise ValueError(f"Historical byte mismatch: {record['new_path']}")
    print(f'{len(manifest)} artifacts match their pre-migration SHA-256')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--check-artifacts', action='store_true', help='Also validate all frozen file bytes')
    args = parser.parse_args()
    for run, correct in (('E01_cnn32_seed42', 8888), ('E13_transfer_pretrained_seed42', 9455)):
        verify_official('E23_official_test', f'predictions/{run}.npz', correct, 'evidence.json', key=run)
    verify_official('E26_selected_cnn_test','predictions.npz',9032,'evidence.json')
    verify_official('E29_erasing_cnn_test','predictions.npz',9050,'evidence.json')
    ce = verify_official('E31_transfer_families','official_predictions.npz',9552,'official_test.json')
    ls = verify_official('E42_transfer_loss_official_test','official_predictions.npz',9569,'official_test.json')
    verify_gate()
    verify_e51((ce, ls))
    verify_e50()
    verify_e52()
    if args.check_artifacts:
        verify_artifact_bytes()


if __name__ == '__main__':
    main()

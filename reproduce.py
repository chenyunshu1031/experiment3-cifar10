"""Run fixed-weight inference and compare gates with the E44 archive."""
import argparse
import csv
import json
from pathlib import Path
import re
import sys

import numpy as np

ROOT = Path(__file__).resolve().parent
FORMAL = ROOT / '04 正式实验'
HISTORY = FORMAL / 'results'
OUTPUT = ROOT / 'reproduction_runs'
sys.path.insert(0, str(FORMAL))

MODELS = {
    'cnn': ('E25_four_stages_seed42', 'E26_selected_cnn_test'),
    'b0-ce': ('E31_efficientnet_b0_seed42', 'E31_transfer_families'),
    'b0-ls': ('E38_smoothing005_seed42', 'E42_transfer_loss_official_test'),
}


def read(path):
    return json.loads(path.read_text(encoding='utf-8-sig'))


def write_csv(path, rows):
    with path.open('x', newline='', encoding='utf-8-sig') as file:
        csv.writer(file).writerows(rows)


def classification_metrics(truth, predicted):
    matrix = np.bincount(10 * truth + predicted, minlength=100).reshape(10, 10)
    return matrix, int(matrix.trace()), float(matrix.trace() / len(truth))


def compare_e44(truth, mask, predicted):
    prefix = 'efficientnet_b0_smooth_cal_max_fixed'
    with np.load(HISTORY / 'E44_final_model_gating' / 'predictions.npz') as archive:
        size = len(truth)
        if not np.array_equal(truth, archive['official_labels'][:size]):
            raise ValueError('Official labels differ from E44')
        mask_diff = np.flatnonzero(mask != archive[prefix + '_mask'][:size])
        prediction_diff = np.flatnonzero(predicted != archive[prefix + '_predicted'][:size])
    return dict(mask_difference_count=len(mask_diff), mask_difference_indices=mask_diff.tolist(),
                prediction_difference_count=len(prediction_diff),
                prediction_difference_indices=prediction_diff.tolist())


def fit_gate(bundle, device):
    from calibration import fit_temperature
    from compare_final_gating import top_mask
    from inference_studies import predict
    from train import CifarData, DATA

    data = CifarData('cpu')
    cal = read(DATA / 'cifar10_split_v1.json')['indices']['val_cal']
    cal_logits = predict(bundle, data.images[cal].float().div(255).to(device)).cpu().double()
    temperature = fit_temperature(cal_logits, data.labels[cal])
    val = data.images[data.val].float().div(255).to(device)
    scores = 1 - predict(bundle, val).cpu().double().div(temperature).softmax(1).max(1).values
    boundary = top_mask(scores, 400)
    lowest_selected, highest_rejected = scores[boundary].min().item(), scores[~boundary].max().item()
    if lowest_selected == highest_rejected:
        raise ValueError('Tied gate scores at the 400-view boundary')
    return temperature, (lowest_selected + highest_rejected) / 2


def evaluate(args, out):
    import torch
    from final_evaluation import official_data
    from inference_studies import predict
    from selective_inference import fuse_flips, gate_mask, infer_batch
    from train import file_digest, model_for

    run, evidence = MODELS[args.model]
    historical = read(HISTORY / evidence / 'frozen_protocol.json')
    folder = HISTORY / run if args.checkpoint == 'archived' else OUTPUT / args.checkpoint
    weight = folder / 'best.pt'
    config = read(folder / 'config.json')
    reference_config = read(HISTORY / run / 'config.json')
    for field in set(config) | set(reference_config):
        if field not in {'torch', 'device'} and config.get(field) != reference_config.get(field):
            raise ValueError(f'Configuration mismatch for {field}')
    fingerprint = file_digest(weight, 'sha256')
    assert fingerprint == read(folder / 'summary.json')['best_sha256']
    if args.checkpoint == 'archived':
        assert fingerprint == historical['checkpoint_sha256']
    state = torch.load(weight, map_location='cpu', weights_only=True)
    assert state['config'] == config
    torch.set_num_threads(4)
    device = args.device
    model = model_for(config, device=device).eval()
    model.load_state_dict(state['model'])
    stats = config['normalization']
    normal = [torch.tensor(stats[k], device=device)[None, :, None, None] for k in ('mean', 'std')]
    bundle = model, config.get('input_size', 32), *normal, fingerprint
    images, labels = official_data(historical)
    size = min(args.limit, len(labels)) if args.limit else len(labels)
    truth = labels[:size].numpy()
    mix = {'labels': truth}
    gate_info = None
    original_count = flipped_count = 0
    if args.gating or args.selective_gating:
        fitted = cutoff = None
        if args.gating or args.checkpoint != 'archived':
            fitted, cutoff = fit_gate(bundle, device)
        if args.checkpoint == 'archived':
            record = read(HISTORY / 'E44_final_model_gating' / 'frozen_protocol.json')['models']['efficientnet_b0_smooth']
            temperature = record['temperature']
            threshold = record['validation']['cal_max']['threshold']
        else:
            temperature, threshold = fitted, cutoff
        if args.selective_gating:
            results = [infer_batch(bundle, batch.to(device), 'cal_max', temperature, threshold, dtype=torch.float64)
                       for batch in images[:size].split(64)]
            logits = torch.cat([result.logits.cpu() for result in results])
            mask = torch.cat([result.mask.cpu() for result in results])
            predicted = torch.cat([result.predicted.cpu() for result in results]).numpy()
            subbatches = [result.flip_logits.cpu() for result in results if result.flip_logits is not None]
            flipped = torch.cat(subbatches) if subbatches else logits[:0]
            mix['flip_indices'] = np.flatnonzero(mask.numpy())
            assert len(flipped) == int(mask.sum())
        else:
            logits = predict(bundle, images[:size].to(device)).cpu()
            flipped = predict(bundle, images[:size].flip((-1,)).to(device)).cpu()
            base = (logits.double() / temperature).softmax(1)
            mask = gate_mask(base, threshold)
            flip = (flipped[mask].double() / temperature).softmax(1)
            predicted = fuse_flips(base, flip, torch.where(mask)[0]).argmax(1).numpy()
        mix.update(flip_logits=flipped.numpy(), gate_mask=mask.numpy())
        original_count, flipped_count = len(logits), len(flipped)
        gate_info = dict(temperature=temperature, threshold=threshold, refit_temperature=fitted,
                         refit_threshold=cutoff, extra=int(mask.sum()),
                         mode='selective' if args.selective_gating else 'prediction_replay')
        if args.checkpoint == 'archived':
            gate_info['e44_comparison'] = compare_e44(truth, mask.numpy(), predicted)
    else:
        logits = predict(bundle, images[:size].to(device)).cpu()
        original_count = len(logits)
        predicted = logits.numpy().argmax(1)
    class_names = historical['class_names']
    matrix, correct, accuracy = classification_metrics(truth, predicted)
    mix.update(logits=logits.numpy(), predicted=predicted)
    np.savez_compressed(out / 'predictions.npz', **mix)
    write_csv(out / 'predictions.csv', [('index', 'true_label', 'predicted_label'), *zip(range(size), truth, predicted)])
    write_csv(out / 'confusion.csv', [('true/pred', *class_names), *zip(class_names, *matrix.T)])
    counts = matrix.sum(1)
    write_csv(out / 'class_accuracy.csv', [('class', 'n', 'correct', 'accuracy'), *(
        (name, int(n), int(hit), hit / n if n else '') for name, n, hit in zip(class_names, counts, matrix.diagonal())
    )])
    info = dict(model=args.model, checkpoint_sha256=fingerprint, official_sample_count=size,
                precision=f'{device} FP32 forward', accuracy=accuracy, correct=correct, gate=gate_info,
                original_forward_views=original_count, flipped_forward_views=flipped_count,
                total_forward_views=original_count + flipped_count)
    (out / 'summary.json').write_text(json.dumps(info, indent=2) + '\n', encoding='utf-8')
    print(json.dumps(info, indent=2))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--model', choices=MODELS, required=True)
    parser.add_argument('--checkpoint', default='archived', help='archived or a run name under reproduction_runs')
    parser.add_argument('--device', choices=('cpu', 'cuda'), default='cuda')
    parser.add_argument('--name', required=True, help='New output folder under reproduction_runs')
    parser.add_argument('--limit', type=int, help='Check only the first N official test images')
    gate = parser.add_mutually_exclusive_group()
    gate.add_argument('--gating', action='store_true', help='Replay predictions using both full views; not a speed test')
    gate.add_argument('--selective-gating', action='store_true', help='Forward flipped subbatches only for triggered inputs')
    args = parser.parse_args()
    for name in (args.checkpoint, args.name):
        if not re.fullmatch(r'[\w-]+', name):
            parser.error('Use a simple folder name')
    if args.limit is not None and args.limit < 1:
        parser.error('--limit must be positive')
    if (args.gating or args.selective_gating) and args.model != 'b0-ls':
        parser.error('Gating requires b0-ls')
    out = OUTPUT / args.name
    out.mkdir(parents=True, exist_ok=False)
    evaluate(args, out)


if __name__ == '__main__':
    main()

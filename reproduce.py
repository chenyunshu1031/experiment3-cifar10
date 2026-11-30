"""Replay core inference without overwriting any historical artifact."""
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


def evaluate(args, out):
    import torch
    from compare_final_gating import probabilities, top_mask, uncertainty
    from calibration import fit_temperature
    from final_evaluation import official_data
    from inference_studies import predict
    from train import CifarData, file_digest, model_for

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
    logits = predict(bundle, images[:size].to(device)).cpu()
    truth = labels[:size].numpy()
    predicted = logits.numpy().argmax(1)
    mix = {'labels': truth, 'logits': logits.numpy()}
    gate_info = None
    if args.gating:
        data = CifarData('cpu')
        from train import DATA
        cal = read(DATA / 'cifar10_split_v1.json')['indices']['val_cal']
        cal_logits = predict(bundle, data.images[cal].float().div(255).to(device)).cpu().double()
        fitted = fit_temperature(cal_logits, data.labels[cal])
        val = data.images[data.val].float().div(255).to(device)
        values = uncertainty(predict(bundle, val).cpu().double().div(fitted).softmax(1), 'cal_max')
        boundary = top_mask(values, 400)
        cutoff = (values[boundary].min().item() + values[~boundary].max().item()) / 2
        if values[boundary].min() == values[~boundary].max():
            raise ValueError('Tied gate scores at the 400-view boundary')
        if args.checkpoint == 'archived':
            record = read(HISTORY / 'E44_final_model_gating' / 'frozen_protocol.json')['models']['efficientnet_b0_smooth']
            temperature = record['temperature']
            threshold = record['validation']['cal_max']['threshold']
        else:
            temperature, threshold = fitted, cutoff
        flipped = predict(bundle, images[:size].flip((-1,)).to(device)).cpu()
        base, flip = probabilities((logits, flipped), temperature)
        mask = uncertainty(base, 'cal_max') >= threshold
        base[mask] = (base[mask] + flip[mask]) / 2
        predicted = base.argmax(1).numpy()
        mix.update(flip_logits=flipped.numpy(), gate_mask=mask.numpy())
        gate_info = dict(temperature=temperature, threshold=threshold, refit_temperature=fitted,
                         refit_threshold=cutoff, extra=int(mask.sum()))
    class_names = historical['class_names']
    matrix = np.bincount(10 * truth + predicted, minlength=100).reshape(10, 10)
    mix.update(predicted=predicted)
    np.savez_compressed(out / 'predictions.npz', **mix)
    write_csv(out / 'predictions.csv', [('index', 'true_label', 'predicted_label'), *zip(range(size), truth, predicted)])
    write_csv(out / 'confusion.csv', [('true/pred', *class_names), *zip(class_names, *matrix.T)])
    counts = matrix.sum(1)
    write_csv(out / 'class_accuracy.csv', [('class', 'n', 'correct', 'accuracy'), *(
        (name, int(n), int(hit), hit / n if n else '') for name, n, hit in zip(class_names, counts, matrix.diagonal())
    )])
    info = dict(model=args.model, checkpoint_sha256=fingerprint, official_sample_count=size,
                precision=f'{device} FP32 forward', accuracy=float(matrix.trace() / size), correct=int(matrix.trace()), gate=gate_info)
    (out / 'summary.json').write_text(json.dumps(info, indent=2) + '\n', encoding='utf-8')
    print(json.dumps(info, indent=2))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--model', choices=MODELS, required=True)
    parser.add_argument('--checkpoint', default='archived', help='archived or a run name under reproduction_runs')
    parser.add_argument('--device', choices=('cpu', 'cuda'), default='cuda')
    parser.add_argument('--name', required=True, help='New output folder under reproduction_runs')
    parser.add_argument('--limit', type=int, help='Check only the first N official test images')
    parser.add_argument('--gating', action='store_true', help='Replay E44 fixed gate or calibrate a newly trained B0 LS')
    args = parser.parse_args()
    for name in (args.checkpoint, args.name):
        if not re.fullmatch(r'[\w-]+', name):
            parser.error('Use a simple folder name')
    if args.limit is not None and args.limit < 1:
        parser.error('--limit must be positive')
    if args.gating and args.model != 'b0-ls':
        parser.error('--gating requires b0-ls')
    out = OUTPUT / args.name
    out.mkdir(parents=True, exist_ok=False)
    evaluate(args, out)


if __name__ == '__main__':
    main()

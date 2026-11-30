import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / '02 环境与数据'))
sys.path.insert(0, str(ROOT / '04 正式实验'))

from benchmark import cnn
from calibration import scores
from prepare_data import make_splits, validate_splits
from reproduce import classification_metrics
from selective_inference import fuse_flips, gate_mask, infer_batch
from train import claim_run_folder, classification_loss, distillation_loss


def setUpModule():
    torch.set_num_threads(2)


class ModelAndDataTests(unittest.TestCase):
    def test_four_stage_cnn(self):
        model = cnn((32, 64, 128, 128)).eval()
        with torch.inference_mode():
            self.assertEqual(tuple(model(torch.zeros(2, 3, 32, 32)).shape), (2, 10))
        self.assertEqual(sum(p.numel() for p in model.parameters()), 584170)

    def test_stratified_partition(self):
        labels = np.repeat(np.arange(10), 5000)
        split = make_splits(labels)
        self.assertEqual({k: len(v) for k, v in split.items()},
                         {'train': 45000, 'val_select': 4000, 'val_cal': 1000})
        self.assertEqual(validate_splits(split, labels),
                         {'train': [4500]*10, 'val_select': [400]*10, 'val_cal': [100]*10})
        sets = [set(ids) for ids in split.values()]
        self.assertEqual(sum(map(len, sets)), len(set.union(*sets)))

    def test_split_validation_rejects_overlap(self):
        labels = np.repeat(np.arange(10), 5000)
        split = make_splits(labels)
        split['val_cal'][0] = split['train'][0]
        with self.assertRaisesRegex(ValueError, 'overlap'):
            validate_splits(split, labels)

    def test_training_refuses_archive_without_last_checkpoint(self):
        with tempfile.TemporaryDirectory() as temp:
            folder = Path(temp)
            for name in ('best.pt', 'config.json', 'summary.json', 'metrics.csv'):
                (folder / name).write_bytes(b'archive')
            for resume in (False, True):
                with self.assertRaises(ValueError):
                    claim_run_folder(folder, resume=resume)
            self.assertEqual({p.name: p.read_bytes() for p in folder.iterdir()},
                             dict.fromkeys(('best.pt', 'config.json', 'summary.json', 'metrics.csv'), b'archive'))

    def test_training_reserves_output_and_accepts_explicit_resume(self):
        with tempfile.TemporaryDirectory() as temp:
            folder = Path(temp) / 'run'
            claim_run_folder(folder, resume=False)
            with self.assertRaisesRegex(ValueError, 'occupied'):
                claim_run_folder(folder, resume=False)
            (folder / 'last.previous.pt').touch()
            claim_run_folder(folder, resume=True)


class LossAndMetricTests(unittest.TestCase):
    def test_cross_entropy(self):
        logits = torch.tensor([[1.0, 2.0, -0.25], [3.0, -1.0, 0.0]])
        labels = torch.tensor([1, 2])
        expected = -logits.log_softmax(1)[[0, 1], labels].mean()
        torch.testing.assert_close(classification_loss(logits, labels, {}, True), expected)

    def test_label_smoothing(self):
        logits = torch.tensor([[3.0, -1.0, 0.0]])
        target = torch.tensor([0])
        epsilon = 0.05
        distribution = torch.full_like(logits, epsilon / 3)
        distribution[0, 0] += 1 - epsilon
        expected = -(distribution * logits.log_softmax(1)).sum()
        torch.testing.assert_close(classification_loss(logits, target, {'label_smoothing': epsilon}, True), expected)
        torch.testing.assert_close(classification_loss(logits, target, {'label_smoothing': epsilon}, False),
                                   -logits.log_softmax(1)[0, 0])

    def test_distillation_matches_kl_and_temperature_squared(self):
        student = torch.tensor([[1.0, 0.1, -1.0]])
        teacher = torch.tensor([[0.0, 2.0, -0.5]])
        temperature = 4.0
        p = (teacher / temperature).softmax(1)
        q = (student / temperature).softmax(1)
        expected = temperature**2 * (p * (p.log() - q.log())).sum()
        torch.testing.assert_close(distillation_loss(student, teacher, temperature), expected)
        self.assertAlmostEqual(distillation_loss(teacher, teacher, temperature).item(), 0.0, places=5)

    def test_positive_temperature_preserves_class_order(self):
        logits = torch.tensor([[3.0, 2.0, 1.0], [-1.0, 3.0, 2.0]])
        for temperature in (0.793, 1.786, 4.0):
            torch.testing.assert_close((logits / temperature).softmax(1).argsort(1), logits.argsort(1))

    def test_confusion_and_accuracy(self):
        matrix, correct, accuracy = classification_metrics(np.array([0, 0, 1, 1]), np.array([0, 1, 1, 2]))
        np.testing.assert_array_equal(matrix[:2, :3], [[1, 1, 0], [0, 1, 1]])
        self.assertEqual(matrix.sum(), 4)
        self.assertEqual((correct, accuracy), (2, 0.5))

    def test_ece_for_two_nonempty_bins(self):
        p = torch.tensor([[0.8] + [0.2/9]*9, [0.6] + [0.4/9]*9], dtype=torch.float64)
        result = scores(p.log(), torch.tensor([0, 1]), temperature=1)
        self.assertAlmostEqual(result['accuracy'], 0.5)
        self.assertAlmostEqual(result['ece_15'], (0.2 + 0.6)/2)
        self.assertEqual(sum(b['count'] for b in result['bins']), 2)


class RecordingModel(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.inputs = []

    def forward(self, images):
        self.inputs.append(images.clone())
        edge = images[:, 0, 0, 0]
        return torch.stack([edge, -edge], dim=1)


class GateTests(unittest.TestCase):
    def test_threshold_is_inclusive(self):
        p = torch.tensor([[0.75, 0.25], [0.875, 0.125], [0.625, 0.375]])
        self.assertEqual(gate_mask(p, 0.25).tolist(), [True, False, True])

    def test_probability_fusion_touches_only_selected_rows(self):
        p = torch.tensor([[0.75, 0.25], [0.625, 0.375], [0.125, 0.875]])
        q = torch.tensor([[0.125, 0.875], [0.875, 0.125]])
        expected = torch.tensor([[0.4375, 0.5625], [0.625, 0.375], [0.5, 0.5]])
        torch.testing.assert_close(fuse_flips(p, q, torch.tensor([0, 2])), expected)

    def check_forward(self, cutoff, selected):
        model = RecordingModel()
        images = torch.zeros(3, 3, 32, 32)
        images[:, 0, 0, 0] = torch.tensor([3.0, 0.1, 0.2])
        images[:, 0, 0, -1] = torch.tensor([-1.0, -3.0, -3.0])
        bundle = model, 32, torch.zeros(1, 3, 1, 1), torch.ones(1, 3, 1, 1), None
        result = infer_batch(bundle, images, 'cal_max', 1.0, cutoff)
        self.assertEqual(result.mask.nonzero().flatten().tolist(), selected)
        expected_calls = [3] + ([len(selected)] if selected else [])
        self.assertEqual([len(x) for x in model.inputs], expected_calls)
        self.assertEqual(len(result.logits), 3)
        self.assertEqual(0 if result.flip_logits is None else len(result.flip_logits), len(selected))
        if selected:
            torch.testing.assert_close(model.inputs[1], images[selected].flip((-1,)))
        return result.predicted.tolist()

    def test_zero_trigger_skips_flip_forward(self):
        self.assertEqual(self.check_forward(1.0, []), [0, 0, 0])

    def test_full_trigger_forwards_one_full_flipped_batch(self):
        self.assertEqual(self.check_forward(0.0, [0, 1, 2]), [0, 1, 1])

    def test_partial_trigger_forwards_only_selected_subbatch(self):
        self.assertEqual(self.check_forward(0.3, [1, 2]), [0, 1, 1])

"""Paired re-training of four-stage CNNs with and without random erasing."""
from datetime import datetime
import msvcrt
import statistics

import numpy as np
import torch

from experiments.cnn_design.compare_cnn_regularization import BASELINE, PERTURBATION_SEED, train_cell
from experiments.evaluation.final_evaluation import PROTOCOL
from src.data.official import official_data
from src.inference.prediction import model_bundle, predict
from experiments.robustness.inference_studies import transform
from experiments.cnn_design.repeat_cnn_splits import checked_best, save_frozen
from experiments.training_optimization.run_training import RESULTS, SEEDS, write_json
from src.data.dataset import CifarData
from src.data.prepare_data import file_digest, load_json

OUT = RESULTS / "E30_cnn_erasing_repeats"
ARMS = {"basic": BASELINE, "erase": "E28_erase_seed42"}


def paired(logits, labels):
    base, candidate = (logits[key].argmax(1) == labels for key in ARMS)
    return {
        "n": len(labels),
        "basic_correct": int(base.sum()),
        "erase_correct": int(candidate.sum()),
        "corrected": int((candidate & ~base).sum()),
        "new_errors": int((~candidate & base).sum()),
        "difference_pp": 100 * (int(candidate.sum()) - int(base.sum())) / len(labels),
    }


def compare():
    cfg = load_json(RESULTS / BASELINE / "config.json")
    data = CifarData("cpu")
    indices, source_labels = data.val.numpy(), data.labels.numpy()
    labels = data.labels[data.val]
    images = data.images[data.val].float() / 255
    rng = torch.Generator().manual_seed(PERTURBATION_SEED)
    noise = torch.randn(images.shape, generator=rng)
    centers = torch.randint(6, 27, (len(images), 2), generator=rng)
    masked = transform(images, "occlusion", 12, noise, centers).to("cuda")
    original = load_json(PROTOCOL)
    report = {"training_seeds": list(SEEDS), "split_sha256": data.split_sha256, "epochs": 60,
              "selection": "Per-run best clean validation checkpoint; same SGD schedule and weight decay",
              "occlusion": {"size": 12, "fill": .5, "seed": PERTURBATION_SEED, "precision": "GPU float32"},
              "results": {}}
    official_images = official_labels = None
    for seed in SEEDS:
        runs = {}
        weights = {}
        for aug, prior in ARMS.items():
            name = prior if seed == SEEDS[0] else f"E30_{aug}_seed{seed}"
            expected = dict(cfg, seed=seed, augment=aug)
            if seed != SEEDS[0]:
                train_cell(name, expected)
            runs[aug] = checked_best(name, indices, source_labels, expected)
            weights[aug] = load_json(RESULTS / name / "summary.json")["best_sha256"]
            print(f"{seed} {aug} clean validation: {runs[aug]['val_accuracy']:.3%}", flush=True)
        folder = OUT / str(seed)
        folder.mkdir(exist_ok=True)
        protocol = {
            "seed": seed, "n": original["n"], "archive_sha256": original["archive_sha256"],
            "original_protocol_sha256": file_digest(PROTOCOL, "sha256"),
            "split_sha256": data.split_sha256, "precision": "GPU float32", "class_names": original["class_names"],
            "selection": report["selection"], "weights": weights,
            "runs": {key: {"name": row["run"], "epoch": row["best_epoch"]} for key, row in runs.items()},
        }
        protocol_path = folder / "frozen_protocol.json"
        if protocol_path.exists():
            assert {k: v for k, v in load_json(protocol_path).items() if k != "frozen_at"} == protocol
        else:
            save_frozen(protocol_path, dict(protocol, frozen_at=datetime.now().astimezone().isoformat(timespec="seconds")))
        val = {}
        occluded = {}
        test = {}
        if official_images is None:
            official_images, official_labels = official_data(protocol)
            official_images = official_images.to("cuda")
        for aug, row in runs.items():
            run = row["run"]
            with np.load(RESULTS / run / "val_predictions.npz") as saved:
                val[aug] = torch.from_numpy(saved["logits"])
            bundle = model_bundle(run, "cuda")
            assert bundle[-1] == weights[aug]
            occluded[aug] = predict(bundle, masked).cpu()
            if seed == SEEDS[0]:
                prior = RESULTS / ("E26_selected_cnn_test" if aug == "basic" else "E29_erasing_cnn_test")
                preds = prior / "predictions.npz"
                rec = load_json(prior / "evidence.json")
                assert file_digest(preds, "sha256") == rec["predictions_sha256"]
                assert load_json(prior / "frozen_protocol.json")["checkpoint_sha256"] == weights[aug]
                with np.load(preds) as saved:
                    assert np.array_equal(saved["labels"], official_labels.numpy())
                    test[aug] = torch.from_numpy(saved["logits"])
            else:
                test[aug] = predict(bundle, official_images).cpu()
        for outputs, truth in ((val, labels), (occluded, labels), (test, official_labels)):
            assert all(x.shape == (len(truth), 10) and torch.isfinite(x).all() for x in outputs.values())
        pred = folder / "paired_predictions.npz"
        np.savez_compressed(pred, validation_indices=indices, validation_labels=labels.numpy(),
                            test_labels=official_labels.numpy(),
                            **{f"{prefix}_{key}": x.numpy()
                               for prefix, values in (("clean", val), ("occlusion", occluded), ("test", test))
                               for key, x in values.items()})
        observations = {key: paired(output, truth) for key, output, truth in
                        (("clean_validation", val, labels), ("occlusion_validation", occluded, labels),
                         ("official_test", test, official_labels))}
        report["results"][str(seed)] = dict(observations, runs=runs, weights=weights,
                                           protocol_sha256=file_digest(protocol_path, "sha256"),
                                           predictions_sha256=file_digest(pred, "sha256"))
        write_json(OUT / "evidence.json", report)
        print(f"{seed} paired gains: " + ", ".join(f"{k} {v['difference_pp']:+.3f} pp" for k, v in observations.items()),
              flush=True)
    report["summary"] = {}
    for key in ("clean_validation", "occlusion_validation", "official_test"):
        differences = [row[key]["difference_pp"] for row in report["results"].values()]
        report["summary"][key] = dict(mean_pp=statistics.mean(differences), sd_pp=statistics.stdev(differences),
                                      wins=sum(x > 0 for x in differences))
    write_json(OUT / "evidence.json", report)


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    with (RESULTS / "training_queue.lock").open("a+b") as lock:
        lock.seek(0)
        msvcrt.locking(lock.fileno(), msvcrt.LK_NBLCK, 1)
        compare()

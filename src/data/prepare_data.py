import argparse
import hashlib
import json
import pickle
import tarfile
from pathlib import Path

import numpy as np


from src.paths import ARCHIVE, DATA
OFFICIAL_MD5 = "c58f30108f718f92721af3b95e74349a"
SPLIT_SEED = 20261124
CLASSES = ["airplane", "automobile", "bird", "cat", "deer", "dog", "frog", "horse", "ship", "truck"]
TRAIN_BATCHES = [f"data_batch_{i}" for i in range(1, 6)]


def load_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def jsonify(payload):
    return json.dumps(payload, ensure_ascii=False, separators=(",", ":")) + "\n"


def write_json(path, payload):
    content = jsonify(payload).encode("utf-8")
    if path.exists() and path.read_bytes() != content:
        raise RuntimeError(f"Existing artifact differs: {path}")
    if not path.exists():
        pending = path.with_suffix(".tmp")
        pending.write_bytes(content)
        pending.replace(path)


def file_digest(path, algorithm):
    digest = hashlib.new(algorithm)
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def read_verified_batches(archive):
    if file_digest(archive, "md5") != OFFICIAL_MD5:
        raise ValueError("CIFAR-10 archive does not match the official MD5")
    wanted = {*TRAIN_BATCHES, "test_batch", "batches.meta"}
    records = {}
    with tarfile.open(archive, "r|gz") as stream:
        for member in stream:
            parent, _, name = member.name.rpartition("/")
            if parent != "cifar-10-batches-py" or name not in wanted or not member.isfile():
                continue
            if name in records:
                raise ValueError(f"Duplicate batch: {name}")
            with stream.extractfile(member) as content:
                records[name] = pickle.load(content, encoding="bytes")
    if set(records) != wanted:
        raise ValueError("CIFAR-10 archive has missing batches")
    if [x.decode("ascii") for x in records["batches.meta"][b"label_names"]] != CLASSES:
        raise ValueError("Unexpected class names or order")
    for name in [*TRAIN_BATCHES, "test_batch"]:
        pixels, labels = records[name][b"data"], records[name][b"labels"]
        if pixels.shape != (10000, 3072) or pixels.dtype != np.uint8 or len(labels) != 10000:
            raise ValueError(f"Unexpected batch structure: {name}")
    images = np.concatenate([records[name][b"data"] for name in TRAIN_BATCHES]).reshape(-1, 3, 32, 32)
    labels = np.concatenate([np.asarray(records[name][b"labels"], dtype=np.int64) for name in TRAIN_BATCHES])
    test_labels = np.asarray(records["test_batch"][b"labels"], dtype=np.int64)
    if np.bincount(labels, minlength=10).tolist() != [5000] * 10:
        raise ValueError("Unexpected official training class counts")
    if np.bincount(test_labels, minlength=10).tolist() != [1000] * 10:
        raise ValueError("Unexpected official test class counts")
    return images, labels


def make_splits(labels, seed=SPLIT_SEED):
    rng = np.random.Generator(np.random.PCG64(seed))
    splits = {name: [] for name in ("train", "val_select", "val_cal")}
    for label in range(10):
        indices = rng.permutation(np.flatnonzero(labels == label))
        splits["train"].extend(indices[:4500].tolist())
        splits["val_select"].extend(indices[4500:4900].tolist())
        splits["val_cal"].extend(indices[4900:].tolist())
    return {name: sorted(indices) for name, indices in splits.items()}


def validate_splits(splits, labels):
    indices = [i for subset in splits.values() for i in subset]
    if len(indices) != 50000 or sorted(indices) != list(range(50000)):
        raise ValueError("Training subsets overlap or do not cover all 50000 indices")
    counts = {}
    for name, per_class in (("train", 4500), ("val_select", 400), ("val_cal", 100)):
        counts[name] = np.bincount(labels[splits[name]], minlength=10).tolist()
        if counts[name] != [per_class] * 10:
            raise ValueError(f"Unexpected class counts: {name}")
    return counts


def training_statistics(images, indices):
    channel_sum = np.zeros(3, dtype=np.int64)
    square_sum = np.zeros(3, dtype=np.int64)
    for start in range(0, len(indices), 512):
        block = images[indices[start:start + 512]].astype(np.int64)
        channel_sum += block.sum(axis=(0, 2, 3))
        square_sum += np.square(block).sum(axis=(0, 2, 3))
    pixels_per_channel = len(indices) * 32 * 32
    mean = channel_sum / pixels_per_channel / 255
    variance = square_sum / pixels_per_channel / 255**2 - np.square(mean)
    return {"mean": mean.round(12).tolist(), "std": np.sqrt(variance).round(12).tolist()}


def main():
    parser = argparse.ArgumentParser(description="Verify and freeze the CIFAR-10 split.")
    parser.add_argument("--archive", type=Path, default=ARCHIVE)
    args = parser.parse_args()
    images, labels = read_verified_batches(args.archive)
    splits = make_splits(labels)
    counts = validate_splits(splits, labels)
    DATA.mkdir(exist_ok=True)
    split_path = DATA / "cifar10_split_v1.json"
    write_json(split_path, {"version": 1, "seed": SPLIT_SEED, "rng": "NumPy PCG64",
                            "index_base": 0, "official_train_order": TRAIN_BATCHES,
                            "classes": CLASSES, "indices": splits,
                            "test": {"source": "test_batch", "size": 10000, "order": "official"}})
    audit = {"archive_md5": OFFICIAL_MD5, "archive_sha256": file_digest(args.archive, "sha256"),
             "split_sha256": file_digest(split_path, "sha256"),
             "counts": {name: sum(values) for name, values in counts.items()} | {"test": 10000},
             "per_class": counts | {"test": [1000] * 10},
             "training_rgb_statistics": training_statistics(images, splits["train"]),
             "usage": {"train": "fit model weights", "val_select": "select settings and checkpoints",
                       "val_cal": "fit probability calibration for frozen models", "test": "final evaluation"}}
    write_json(DATA / "cifar10_audit_v1.json", audit)
    print(jsonify(audit), end="")


if __name__ == "__main__":
    main()

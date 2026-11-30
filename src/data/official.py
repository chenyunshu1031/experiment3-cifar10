"""Read official test images in their frozen row order."""

import pickle
import tarfile

import torch

from src.data.prepare_data import file_digest
from src.paths import ARCHIVE


def official_data(protocol):
    """Verify the frozen archive and return FP32 RGB tensors with integer labels."""
    if file_digest(ARCHIVE, "sha256") != protocol["archive_sha256"]:
        raise ValueError("Official archive digest differs from the frozen protocol")
    with tarfile.open(ARCHIVE, "r:gz") as archive, archive.extractfile("cifar-10-batches-py/test_batch") as batch:
        raw = pickle.load(batch, encoding="bytes")
    labels = torch.tensor(raw[b"labels"], dtype=torch.int64)
    assert labels.shape == (protocol["n"],) and torch.bincount(labels, minlength=10).tolist() == [1000] * 10
    images = torch.from_numpy(raw[b"data"].reshape(-1, 3, 32, 32)).float() / 255
    return images, labels

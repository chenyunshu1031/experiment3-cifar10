"""Load verified CIFAR-10 files and indices for training and evaluation."""
import torch
from src.data.prepare_data import ARCHIVE, DATA, file_digest, read_verified_batches
from src.data.prepare_data import load_json


class CifarData:
    """CIFAR-10 train tensors and the two indexed training/selection subsets."""
    def __init__(self, device, data_dir=DATA):
        split_path = data_dir / "cifar10_split_v1.json"
        audit = load_json(data_dir / "cifar10_audit_v1.json")
        self.split_sha256 = file_digest(split_path, "sha256")
        if self.split_sha256 != audit["split_sha256"]:
            raise ValueError("Split fingerprint differs from the frozen data audit")
        split = load_json(split_path)
        images, labels = read_verified_batches(ARCHIVE)
        self.images = torch.from_numpy(images).to(device)
        self.labels = torch.from_numpy(labels).to(device)
        self.train = torch.tensor(split["indices"]["train"], device=device)
        self.val = torch.tensor(split["indices"]["val_select"], device=device)
        self.stats = audit["training_rgb_statistics"]
        self.mean = torch.tensor(self.stats["mean"], device=device)[None, :, None, None]
        self.std = torch.tensor(self.stats["std"], device=device)[None, :, None, None]
        self.classes = split["classes"]

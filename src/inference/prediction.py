"""Load a checked model and run normalized fixed-weight forward batches."""
import torch
from torch.nn import functional as F
from src.paths import RESULTS, best_checkpoint
from src.data.prepare_data import file_digest, load_json
from src.models.factory import model_for


def model_bundle(name, device):
    """Verify a run's best checkpoint before constructing its inference bundle."""
    path = best_checkpoint(RESULTS / name)
    digest = file_digest(path, "sha256")
    if digest != load_json(RESULTS / name / "summary.json")["best_sha256"]:
        raise ValueError(f"Weight digest mismatch: {name}")
    checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    config = checkpoint["config"]
    model = model_for(config, device=device).eval()
    model.load_state_dict(checkpoint["model"])
    mean = torch.tensor(config["normalization"]["mean"], device=device)[None, :, None, None]
    std = torch.tensor(config["normalization"]["std"], device=device)[None, :, None, None]
    return model, config.get("input_size", 32), mean, std, digest


def prepare(images, size, mean, std):
    if size != 32:
        images = F.interpolate(images, (size, size), mode="bilinear", align_corners=False)
    return ((images - mean) / std).contiguous(memory_format=torch.channels_last)


@torch.inference_mode()
def predict(bundle, images):
    model, size, mean, std, _ = bundle
    return torch.cat([model(prepare(batch, size, mean, std)) for batch in images.split(64)])

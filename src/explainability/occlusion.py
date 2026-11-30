"""Paired hot-window and random-window occlusion comparison."""
import numpy as np
from src.inference.prediction import predict
from src.explainability.grad_cam import margin

SEED = 20261129
SIZE = 12
STARTS = range(0, 21, 5)


def occlusion_audit(bundle, images, labels, heat, clean_logits):
    positions = [(r, c) for r in STARTS for c in STARTS]
    rng = np.random.default_rng(SEED)
    pairs = []
    for i, picture in enumerate(images):
        scores = np.array([float(heat[i, r:r+SIZE, c:c+SIZE].mean()) for r, c in positions])
        if scores.max() == scores.min():
            continue
        hot = int(scores.argmax())
        random = rng.choice([j for j in range(len(positions)) if j != hot], size=8, replace=False)
        patches = [positions[hot], *(positions[j] for j in random)]
        variant = picture.expand(len(patches), -1, -1, -1).clone()
        for j, (r, c) in enumerate(patches):
            variant[j, :, r:r+SIZE, c:c+SIZE] = .5
        masked = predict(bundle, variant)
        drops = margin(clean_logits[i:i+1], labels[i:i+1]) - margin(masked, labels[i:i+1].expand(len(patches)))
        pairs.append((i, float(drops[0]), float(drops[1:].mean())))
    items = np.array(pairs)
    diff = items[:, 1] - items[:, 2]
    boot = rng.choice(diff, size=(5000, len(diff)), replace=True).mean(axis=1)
    return items, {
        "n": len(diff), "flat_heatmaps": len(images) - len(diff),
        "mean_hot_drop": float(items[:, 1].mean()), "mean_random_drop": float(items[:, 2].mean()),
        "mean_paired_difference": float(diff.mean()), "paired_bootstrap_95": np.quantile(boot, [.025, .975]).tolist(),
        "hot_greater_count": int((diff > 0).sum()),
    }

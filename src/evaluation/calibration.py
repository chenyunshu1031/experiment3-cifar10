"""Temperature fitting and probability quality metrics on held-out logits."""
import torch
from torch.nn import functional as F


def fit_temperature(logits, labels):
    # Fixed positive search range, bounded search in log-temperature.
    left, right = -4.0, 4.0
    for _ in range(55):
        one = left + (right - left) / 3
        two = right - (right - left) / 3
        if F.cross_entropy(logits / torch.exp(torch.tensor(one, dtype=torch.float64)), labels) < F.cross_entropy(
                logits / torch.exp(torch.tensor(two, dtype=torch.float64)), labels):
            right = two
        else:
            left = one
    temperature = torch.exp(torch.tensor((left + right) / 2, dtype=torch.float64)).item()
    if not 0.019 < temperature < 53:
        raise ValueError("Temperature optimum reached the search boundary")
    return temperature


def scores(logits, labels, temperature):
    logit = logits / temperature
    probability = logit.softmax(1)
    confidence, prediction = probability.max(1)
    correct = (prediction == labels).double()
    assignment = (confidence * 15).long().clamp(max=14)
    bins = []
    ece = 0.0
    for index in range(15):
        in_bin = assignment == index
        count = int(in_bin.sum())
        conf, accuracy = (float(x[in_bin].mean()) for x in (confidence, correct)) if count else (None, None)
        if count:
            ece += count / len(labels) * abs(accuracy - conf)
        bins.append({"left": index / 15, "right": (index + 1) / 15, "count": count,
                     "mean_confidence": conf, "accuracy": accuracy})
    brier = (probability - F.one_hot(labels, num_classes=10)).square().sum(1).mean().item()
    return {"accuracy": correct.mean().item(), "nll": F.cross_entropy(logit, labels).item(),
            "brier": brier, "ece_15": ece, "bins": bins}

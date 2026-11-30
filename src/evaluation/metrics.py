"""Accuracy and per-class accuracy on fixed labels."""
import numpy as np
import torch


def classification_metrics(truth, predicted):
    """Return the true-by-predicted confusion matrix, correct count and accuracy."""
    matrix = np.bincount(10 * truth + predicted, minlength=100).reshape(10, 10)
    return matrix, int(matrix.trace()), float(matrix.trace() / len(truth))


def accuracy_summary(logits, labels):
    correct = logits.argmax(1).eq(labels)
    counts = torch.bincount(labels, minlength=10)
    hits = torch.bincount(labels[correct], minlength=10)
    return {"accuracy": correct.double().mean().item(), "correct": int(correct.sum()),
            "class_accuracy": (hits / counts).tolist()}

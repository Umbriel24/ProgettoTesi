"""Metriche sul task fine, distinguendo classi note e classi rimosse dal training."""

from __future__ import annotations

from collections.abc import Collection
from dataclasses import dataclass

import numpy as np
import torch
from sklearn.metrics import precision_recall_fscore_support
from torch.utils.data import DataLoader

from dropstudy.models import MultiTaskNet


@dataclass(frozen=True)
class ClassMetrics:
    fine: int
    seen_in_training: bool
    precision: float
    recall: float
    f1: float
    support: int


@dataclass(frozen=True)
class Metrics:
    accuracy: float  # su tutto il test set
    accuracy_known: float  # sui soli campioni di classi note
    accuracy_unseen: float  # sui soli campioni di classi rimosse (nan se non ce ne sono)
    precision_known: float
    f1_global: float
    f1_known: float
    f1_unseen: float
    per_class: list[ClassMetrics]


@torch.no_grad()
def predict(
    model: MultiTaskNet, loader: DataLoader, device: torch.device
) -> tuple[np.ndarray, np.ndarray]:
    model.eval()
    targets, predictions = [], []
    for images, fine, _ in loader:
        fine_logits, _ = model(images.to(device))
        predictions.append(fine_logits.argmax(dim=1).cpu())
        targets.append(fine)
    return torch.cat(targets).numpy(), torch.cat(predictions).numpy()


def _mean(values: np.ndarray) -> float:
    return float(values.mean()) if values.size else float("nan")


def compute_metrics(
    targets: np.ndarray, predictions: np.ndarray, num_classes: int, dropped: Collection[int]
) -> Metrics:
    # Le etichette esplicite tengono nel conto anche le classi mai predette (F1 = 0).
    precision, recall, f1, support = precision_recall_fscore_support(
        targets, predictions, labels=range(num_classes), average=None, zero_division=0.0
    )
    unseen = np.isin(np.arange(num_classes), list(dropped))
    correct, from_unseen = targets == predictions, unseen[targets]
    return Metrics(
        accuracy=_mean(correct),
        accuracy_known=_mean(correct[~from_unseen]),
        accuracy_unseen=_mean(correct[from_unseen]),
        precision_known=_mean(precision[~unseen]),
        f1_global=_mean(f1),
        f1_known=_mean(f1[~unseen]),
        f1_unseen=_mean(f1[unseen]),
        per_class=[
            ClassMetrics(
                c,
                not unseen[c],
                float(precision[c]),
                float(recall[c]),
                float(f1[c]),
                int(support[c]),
            )
            for c in range(num_classes)
        ],
    )

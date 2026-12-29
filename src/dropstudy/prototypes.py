"""Recupero few-shot delle classi rimosse con un classificatore a prototipi.

Il modello addestrato con micro-drop resta congelato. Ogni classe è rappresentata dalla
media dei suoi embedding: tutto il training set per le classi note, poche immagini per
quelle rimosse. Un'immagine di test prende la classe del prototipo più vicino.
"""

from __future__ import annotations

import random

import torch

from dropstudy.config import ExperimentConfig
from dropstudy.data import ExperimentData, Sample
from dropstudy.data.samples import make_loader
from dropstudy.evaluation import Metrics, compute_metrics
from dropstudy.models import MultiTaskNet


@torch.no_grad()
def extract_embeddings(
    model: MultiTaskNet,
    samples: list[Sample],
    device: torch.device,
    batch_size: int = 32,
    num_workers: int = 0,
) -> tuple[torch.Tensor, torch.Tensor]:
    model.eval()
    embeddings, labels = [], []
    for images, fine, _ in make_loader(samples, batch_size, num_workers=num_workers):
        embeddings.append(model.embed(images.to(device)).cpu())
        labels.append(fine)
    return torch.cat(embeddings), torch.cat(labels)


def compute_prototypes(
    embeddings: torch.Tensor, labels: torch.Tensor, num_classes: int
) -> torch.Tensor:
    """Media degli embedding di ciascuna classe, una riga per classe."""
    counts = torch.bincount(labels, minlength=num_classes)
    if (counts == 0).any():
        missing = torch.nonzero(counts == 0).flatten().tolist()
        raise ValueError(f"Classi senza campioni di supporto: {missing}")
    sums = torch.zeros(num_classes, embeddings.shape[1]).index_add_(0, labels, embeddings)
    return sums / counts.unsqueeze(1)


def nearest_prototype(queries: torch.Tensor, prototypes: torch.Tensor) -> torch.Tensor:
    """Classe del prototipo a distanza euclidea minima (la stessa che massimizza la softmax)."""
    return torch.cdist(queries, prototypes).argmin(dim=1)


def sample_support(labels: torch.Tensor, shots: int, rng: random.Random) -> list[int]:
    """Indici di `shots` campioni casuali per ogni classe presente in `labels`."""
    indices: list[int] = []
    for fine in labels.unique().tolist():
        pool = torch.nonzero(labels == fine).flatten().tolist()
        indices += rng.sample(pool, min(shots, len(pool)))
    return indices


def evaluate_prototypes(
    model: MultiTaskNet,
    config: ExperimentConfig,
    data: ExperimentData,
    device: torch.device,
    *,
    shots: int = 5,
    episodes: int = 30,
    support_seed: int = 777,
    num_workers: int = 0,
) -> list[Metrics]:
    """Valuta il modello su più episodi, che differiscono solo per il support set.

    `support_seed` governa esclusivamente la scelta delle immagini di supporto: dati e
    classi rimosse dipendono dal seed con cui il modello è stato addestrato.
    """
    if not data.dropped_classes:
        raise ValueError("Servono classi rimosse per intero: usa un modello con micro-drop")

    # Il modello è congelato: gli embedding si calcolano una volta per tutti gli episodi.
    known, known_labels = extract_embeddings(model, data.train, device, num_workers=num_workers)
    pool = [s for s in data.removed if s.fine in data.dropped_classes]
    unseen, unseen_labels = extract_embeddings(model, pool, device, num_workers=num_workers)
    queries, targets = extract_embeddings(model, data.test, device, num_workers=num_workers)

    rng = random.Random(support_seed)
    results = []
    for _ in range(episodes):
        support = sample_support(unseen_labels, shots, rng)
        prototypes = compute_prototypes(
            torch.cat([known, unseen[support]]),
            torch.cat([known_labels, unseen_labels[support]]),
            config.spec.num_fine,
        )
        predictions = nearest_prototype(queries, prototypes)
        results.append(
            compute_metrics(
                targets.numpy(), predictions.numpy(), config.spec.num_fine, data.dropped_classes
            )
        )
    return results

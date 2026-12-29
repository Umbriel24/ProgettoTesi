"""Degradazione controllata del training set: macro-drop e micro-drop.

Entrambe le procedure rimuovono lo stesso numero di immagini a parità di percentuale
e di insieme di partenza, ma in modo opposto: il macro-drop un po' da ogni classe,
il micro-drop classi intere.
"""

from __future__ import annotations

import math
import random
from collections.abc import Sequence
from dataclasses import dataclass

from dropstudy.config import ExperimentConfig
from dropstudy.data.samples import Sample, group_by_class


@dataclass(frozen=True)
class Degradation:
    kept: list[Sample]
    removed: list[Sample]
    # Solo le classi rimosse per intero: quella svuotata in parte resta nota al modello.
    dropped_classes: frozenset[int] = frozenset()


def _partition(samples: Sequence[Sample], removed: set[Sample]) -> tuple[list, list]:
    kept = [s for s in samples if s not in removed]
    return kept, [s for s in samples if s in removed]


def _check_fraction(fraction: float) -> None:
    if not 0.0 <= fraction <= 1.0:
        raise ValueError("La frazione da rimuovere deve essere tra 0 e 1")


def macro_drop(samples: Sequence[Sample], fraction: float, seed: int) -> Degradation:
    """Rimuove da ogni classe la stessa proporzione di campioni.

    I resti dell'arrotondamento vanno alle classi con la parte decimale maggiore,
    così il totale rimosso è esattamente quello richiesto.
    """
    _check_fraction(fraction)
    rng = random.Random(seed)
    groups = group_by_class(samples)

    quotas = {fine: math.floor(len(group) * fraction) for fine, group in groups.items()}
    leftover = round(len(samples) * fraction) - sum(quotas.values())
    order = sorted(groups)
    rng.shuffle(order)  # a parità di resto decide il seed
    order.sort(key=lambda fine: len(groups[fine]) * fraction - quotas[fine], reverse=True)
    for fine in order[:leftover]:
        quotas[fine] += 1

    removed = {s for fine in sorted(groups) for s in rng.sample(groups[fine], quotas[fine])}
    return Degradation(*_partition(samples, removed))


def micro_drop(
    samples: Sequence[Sample],
    fraction: float,
    seed: int,
    *,
    coarse: int | None = None,
    first_class_id: int = 0,
) -> Degradation:
    """Rimuove classi intere, una alla volta, fino al numero di immagini richiesto.

    L'ultima classe può essere svuotata solo in parte. Con `coarse` la selezione si
    limita alle classi di quella categoria, e la frazione si calcola sulle sue immagini.
    """
    _check_fraction(fraction)
    rng = random.Random(seed)
    candidates = [s for s in samples if coarse is None or s.coarse == coarse]
    groups = group_by_class(candidates)

    # L'ordine di partenza è quello degli id originali come testo ("10" precede "2"):
    # cambiarlo cambierebbe le classi estratte rispetto a quelle citate nella tesi.
    order = sorted(groups, key=lambda fine: str(fine + first_class_id))
    rng.shuffle(order)

    budget = round(len(candidates) * fraction)
    removed: set[Sample] = set()
    dropped: set[int] = set()
    for fine in order:
        if budget <= 0:
            break
        group = groups[fine]
        if len(group) <= budget:
            removed.update(group)
            dropped.add(fine)
            budget -= len(group)
        else:
            removed.update(rng.sample(group, budget))
            budget = 0

    return Degradation(*_partition(samples, removed), frozenset(dropped))


def degrade(samples: Sequence[Sample], config: ExperimentConfig) -> Degradation:
    """Applica la degradazione prevista da `config`."""
    fraction = config.drop_percentage / 100
    if config.drop_type == "macro":
        return macro_drop(samples, fraction, config.seed)
    if config.drop_type == "micro":
        return micro_drop(
            samples,
            fraction,
            config.seed,
            coarse=config.spec.micro_drop_coarse,
            first_class_id=config.spec.first_class_id,
        )
    return Degradation(list(samples), [])

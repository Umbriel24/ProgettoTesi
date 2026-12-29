"""Dalla configurazione di una run ai suoi dati: unico punto usato da tutte le fasi."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

from sklearn.model_selection import train_test_split

from dropstudy.config import TEST_RATIO, VAL_RATIO, ExperimentConfig
from dropstudy.data import cifar100, oxford_pet
from dropstudy.data.degradation import degrade
from dropstudy.data.samples import Sample


@dataclass(frozen=True)
class ExperimentData:
    train: list[Sample]  # già degradato
    removed: list[Sample]  # campioni tolti dal training
    val: list[Sample]  # sempre integro
    test: list[Sample]  # sempre integro
    dropped_classes: frozenset[int]
    class_names: list[str]


def stratified_split(
    samples: Sequence[Sample], seed: int
) -> tuple[list[Sample], list[Sample], list[Sample]]:
    """Divide in training, validazione e test (70/15/15) mantenendo le proporzioni tra classi."""
    train, held_out = train_test_split(
        samples,
        test_size=VAL_RATIO + TEST_RATIO,
        stratify=[s.fine for s in samples],
        random_state=seed,
    )
    val, test = train_test_split(
        held_out,
        test_size=TEST_RATIO / (VAL_RATIO + TEST_RATIO),
        stratify=[s.fine for s in held_out],
        random_state=seed,
    )
    return train, val, test


def load_experiment_data(config: ExperimentConfig, data_dir: Path) -> ExperimentData:
    if config.dataset == "pets":
        samples, names = oxford_pet.load(data_dir)
    else:
        samples, names = cifar100.load(data_dir, config.seed)

    train, val, test = stratified_split(samples, config.seed)
    degradation = degrade(train, config)
    return ExperimentData(
        train=degradation.kept,
        removed=degradation.removed,
        val=val,
        test=test,
        dropped_classes=degradation.dropped_classes,
        class_names=names,
    )

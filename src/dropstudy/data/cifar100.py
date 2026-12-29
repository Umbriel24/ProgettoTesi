"""CIFAR-100: 100 classi (fine) raggruppate in 20 superclassi (coarse)."""

from __future__ import annotations

import pickle
import random
from pathlib import Path

from torchvision.datasets import CIFAR100

from dropstudy.data.samples import Sample, group_by_class

ROOT = "cifar-100-python"
SAMPLES_PER_CLASS = 200


def download(data_dir: Path) -> None:
    CIFAR100(str(data_dir), download=True)


def _read(path: Path) -> dict:
    # Sicuro solo sui file ufficiali: torchvision ne verifica l'MD5 al download.
    with path.open("rb") as file:
        return pickle.load(file, encoding="latin1")


def load(data_dir: Path, seed: int) -> tuple[list[Sample], list[str]]:
    """Estrae 200 immagini per classe dal file di training ufficiale.

    Il campionamento precede la suddivisione 70/15/15, come descritto nella tesi.
    torchvision non espone le superclassi, quindi i file vengono letti direttamente.
    """
    raw = _read(data_dir / ROOT / "train")
    names = _read(data_dir / ROOT / "meta")["fine_label_names"]

    images = raw["data"].reshape(-1, 3, 32, 32).transpose(0, 2, 3, 1)
    samples = [
        Sample(image, fine, coarse)
        for image, fine, coarse in zip(
            images, raw["fine_labels"], raw["coarse_labels"], strict=True
        )
    ]

    rng = random.Random(seed)
    groups = group_by_class(samples)
    subset = [s for fine in sorted(groups) for s in rng.sample(groups[fine], SAMPLES_PER_CLASS)]
    return subset, list(names)

"""Rappresentazione comune dei campioni e dataset PyTorch."""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms

IMAGE_SIZE = (224, 224)
_NORMALIZE = transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])

TRAIN_TRANSFORM = transforms.Compose(
    [
        transforms.Resize(IMAGE_SIZE),
        transforms.RandomHorizontalFlip(p=0.5),
        transforms.ToTensor(),
        _NORMALIZE,
    ]
)

# Nessuna trasformazione casuale: validazione, test e prototipi sono deterministici.
EVAL_TRANSFORM = transforms.Compose(
    [transforms.Resize(IMAGE_SIZE), transforms.ToTensor(), _NORMALIZE]
)


@dataclass(frozen=True, eq=False)
class Sample:
    """Un'immagine con le sue etichette, numerate da 0.

    `image` è un percorso (Pet) oppure i pixel già in memoria (CIFAR-100).
    """

    image: Path | np.ndarray
    fine: int
    coarse: int


class ImageDataset(Dataset):
    def __init__(self, samples: Sequence[Sample], transform=None) -> None:
        self.samples = samples
        self.transform = transform

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, index: int):
        sample = self.samples[index]
        if isinstance(sample.image, np.ndarray):
            image = Image.fromarray(sample.image)
        else:
            with Image.open(sample.image) as file:
                image = file.convert("RGB")
        if self.transform is not None:
            image = self.transform(image)
        return image, sample.fine, sample.coarse


def group_by_class(samples: Iterable[Sample]) -> dict[int, list[Sample]]:
    groups: dict[int, list[Sample]] = defaultdict(list)
    for sample in samples:
        groups[sample.fine].append(sample)
    return dict(groups)


def make_loader(
    samples: Sequence[Sample],
    batch_size: int,
    *,
    training: bool = False,
    seed: int = 0,
    num_workers: int = 0,
) -> DataLoader:
    return DataLoader(
        ImageDataset(samples, TRAIN_TRANSFORM if training else EVAL_TRANSFORM),
        batch_size=batch_size,
        shuffle=training,
        num_workers=num_workers,
        generator=torch.Generator().manual_seed(seed),
    )

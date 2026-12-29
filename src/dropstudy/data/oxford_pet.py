"""Oxford-IIIT Pet: 37 razze (fine) di gatti e cani (coarse)."""

from __future__ import annotations

from pathlib import Path

from torchvision.datasets import OxfordIIITPet

from dropstudy.data.samples import Sample

ROOT = "oxford-iiit-pet"


def download(data_dir: Path) -> None:
    OxfordIIITPet(str(data_dir), download=True)


def load(data_dir: Path) -> tuple[list[Sample], list[str]]:
    """Legge `annotations/list.txt`, le cui righe sono: nome, razza, specie, id nella specie."""
    annotations = data_dir / ROOT / "annotations" / "list.txt"
    images = data_dir / ROOT / "images"

    samples: list[Sample] = []
    names: dict[int, str] = {}
    for line in annotations.read_text().splitlines():
        if not line.strip() or line.startswith("#"):
            continue
        image_name, breed, species, *_ = line.split()
        # Le annotazioni contano da 1; specie: 1 = gatto, 2 = cane.
        fine, coarse = int(breed) - 1, int(species) - 1
        samples.append(Sample(images / f"{image_name}.jpg", fine, coarse))
        names[fine] = image_name.rsplit("_", 1)[0]
    return samples, [names[index] for index in sorted(names)]

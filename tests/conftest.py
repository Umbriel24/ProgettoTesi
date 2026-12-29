"""Dataset sintetici con lo stesso formato su disco di quelli originali."""

import pickle

import numpy as np
import pytest
from PIL import Image

from dropstudy.data import cifar100

CAT_BREEDS = {1, 6, 7, 8, 10, 12, 21, 24, 27, 28, 33, 34}  # id originali delle razze feline


@pytest.fixture
def pets_dir(tmp_path):
    root = tmp_path / "data" / "oxford-iiit-pet"
    (root / "annotations").mkdir(parents=True)
    (root / "images").mkdir()
    lines = ["#Image CLASS-ID SPECIES BREED ID"]
    for breed in range(1, 38):
        species = 1 if breed in CAT_BREEDS else 2
        for index in range(20):
            name = f"breed_{breed}_{index}"
            lines.append(f"{name} {breed} {species} 1")
            Image.new("RGB", (8, 8), (breed * 6, index * 10, 0)).save(
                root / "images" / f"{name}.jpg"
            )
    (root / "annotations" / "list.txt").write_text("\n".join(lines))
    return tmp_path / "data"


@pytest.fixture
def cifar_dir(tmp_path, monkeypatch):
    monkeypatch.setattr(cifar100, "SAMPLES_PER_CLASS", 20)
    root = tmp_path / "data" / "cifar-100-python"
    root.mkdir(parents=True)
    fine = [c for c in range(100) for _ in range(25)]
    train = {
        "data": np.random.default_rng(0).integers(0, 256, (len(fine), 3072), dtype=np.uint8),
        "fine_labels": fine,
        "coarse_labels": [c // 5 for c in fine],
    }
    (root / "train").write_bytes(pickle.dumps(train))
    meta = {"fine_label_names": [f"class_{c}" for c in range(100)]}
    (root / "meta").write_bytes(pickle.dumps(meta))
    return tmp_path / "data"

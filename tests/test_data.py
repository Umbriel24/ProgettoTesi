"""Lettura dei dataset e ricostruzione dei dati di una run."""

from collections import Counter

import numpy as np
import pytest

from dropstudy.config import ExperimentConfig
from dropstudy.data import ImageDataset, Sample, load_experiment_data


def config(dataset, drop_type="baseline", percentage=0, seed=42):
    return ExperimentConfig(dataset, "resnet18", drop_type, percentage, seed)


def images(samples):
    return {
        str(s.image) if not isinstance(s.image, np.ndarray) else s.image.tobytes() for s in samples
    }


def test_pets_annotations(pets_dir):
    data = load_experiment_data(config("pets"), pets_dir)
    samples = data.train + data.val + data.test
    assert {s.fine for s in samples} == set(range(37))
    assert {s.coarse for s in samples} == {0, 1}
    assert data.class_names[0] == "breed_1"
    assert all(s.image.exists() for s in samples)


def test_cifar_is_subsampled_before_the_split(cifar_dir):
    data = load_experiment_data(config("cifar100"), cifar_dir)
    # 20 immagini per classe (200 nella tesi) divise 70/15/15.
    for subset, expected in ((data.train, 14), (data.val, 3), (data.test, 3)):
        assert set(Counter(s.fine for s in subset).values()) == {expected}


def test_cifar_pixels_are_rgb_images():
    pixels = np.zeros((32, 32, 3), dtype=np.uint8)
    pixels[..., 0] = 255
    image, fine, coarse = ImageDataset([Sample(pixels, 5, 1)])[0]
    assert image.size == (32, 32) and image.getpixel((0, 0)) == (255, 0, 0)
    assert (fine, coarse) == (5, 1)


@pytest.mark.parametrize("drop_type", ["macro", "micro"])
@pytest.mark.parametrize("dataset", ["pets", "cifar100"])
def test_only_the_training_set_is_degraded(dataset, drop_type, request):
    data_dir = request.getfixturevalue({"pets": "pets_dir", "cifar100": "cifar_dir"}[dataset])
    baseline = load_experiment_data(config(dataset), data_dir)
    degraded = load_experiment_data(config(dataset, drop_type, 40), data_dir)
    assert images(degraded.val) == images(baseline.val)
    assert images(degraded.test) == images(baseline.test)
    assert images(degraded.train + degraded.removed) == images(baseline.train)
    assert degraded.removed


def test_macro_drop_affects_every_class(cifar_dir):
    data = load_experiment_data(config("cifar100", "macro", 40), cifar_dir)
    assert {s.fine for s in data.removed} == set(range(100))
    assert {s.fine for s in data.train} == set(range(100))


def test_micro_drop_on_pets_removes_only_dogs(pets_dir):
    data = load_experiment_data(config("pets", "micro", 40), pets_dir)
    assert {s.coarse for s in data.removed} == {1}


def test_baseline_and_zero_percent_coincide():
    with pytest.raises(ValueError):
        config("pets", "macro", 0)
    with pytest.raises(ValueError):
        config("pets", "baseline", 20)

import random
from collections import Counter

import pytest
import torch

from dropstudy import prototypes
from dropstudy.config import ExperimentConfig
from dropstudy.data import load_experiment_data
from dropstudy.models import build_model


def test_prototypes_are_class_means():
    embeddings = torch.tensor([[1.0, 1.0], [3.0, 3.0], [10.0, 0.0], [10.0, 4.0]])
    result = prototypes.compute_prototypes(embeddings, torch.tensor([0, 0, 1, 1]), 2)
    assert torch.equal(result, torch.tensor([[2.0, 2.0], [10.0, 2.0]]))


def test_class_without_support_is_an_error():
    with pytest.raises(ValueError, match=r"\[1\]"):
        prototypes.compute_prototypes(torch.ones(1, 2), torch.tensor([0]), 2)


def test_nearest_prototype():
    centers = torch.tensor([[0.0, 0.0], [10.0, 10.0]])
    queries = torch.tensor([[1.0, 0.5], [9.0, 10.5]])
    assert prototypes.nearest_prototype(queries, centers).tolist() == [0, 1]


def test_support_has_the_requested_shots_per_class():
    labels = torch.tensor([4] * 10 + [7] * 10 + [9] * 3)
    chosen = prototypes.sample_support(labels, 5, random.Random(777))
    assert Counter(labels[chosen].tolist()) == {4: 5, 7: 5, 9: 3}
    assert len(set(chosen)) == len(chosen)


def test_support_seed_changes_only_the_support_set(pets_dir, monkeypatch):
    """Dati, embedding e classi rimosse dipendono dal seed del modello, non da support_seed."""
    config = ExperimentConfig("pets", "resnet18", "micro", 40, 42)
    data = load_experiment_data(config, pets_dir)
    device = torch.device("cpu")
    model = build_model("resnet18", config.spec, pretrained=False)

    embedded, supports = [], []

    def fake_embeddings(model, samples, device, **_):
        embedded.append(samples)
        labels = torch.tensor([s.fine for s in samples])
        return torch.nn.functional.one_hot(labels, 37).float(), labels

    original = prototypes.sample_support

    def spy(labels, shots, rng):
        supports.append(original(labels, shots, rng))
        return supports[-1]

    monkeypatch.setattr(prototypes, "extract_embeddings", fake_embeddings)
    monkeypatch.setattr(prototypes, "sample_support", spy)
    first = prototypes.evaluate_prototypes(model, config, data, device, episodes=2, support_seed=1)
    second = prototypes.evaluate_prototypes(model, config, data, device, episodes=1, support_seed=2)

    known, pool, queries = embedded[:3]
    assert known is data.train and queries is data.test
    assert {s.fine for s in pool} == data.dropped_classes
    assert supports[0] != supports[1] and supports[0] != supports[2]
    for metrics in first + second:
        assert {c.fine for c in metrics.per_class if not c.seen_in_training} == data.dropped_classes
        assert metrics.accuracy == 1.0  # embedding perfetti: anche le classi rimosse tornano


def test_model_without_dropped_classes_is_rejected(pets_dir):
    config = ExperimentConfig("pets", "resnet18", "macro", 40, 42)
    data = load_experiment_data(config, pets_dir)
    with pytest.raises(ValueError):
        prototypes.evaluate_prototypes(None, config, data, torch.device("cpu"))

"""Macro-drop e micro-drop, su campioni sintetici."""

from collections import Counter

import pytest

from dropstudy.data.degradation import macro_drop, micro_drop
from dropstudy.data.samples import Sample

CAT, DOG = 0, 1


def make_samples(sizes, coarse=DOG):
    return [
        Sample(f"{coarse}_{fine}_{i}", fine, coarse)
        for fine, size in sizes.items()
        for i in range(size)
    ]


def counts(samples):
    return Counter(s.fine for s in samples)


def names(samples):
    return [s.image for s in samples]


@pytest.fixture
def samples():
    # Cani: 10 + 20 + 30 + 40 = 100 immagini; gatti: 15.
    return make_samples({1: 10, 2: 20, 3: 30, 4: 40}) + make_samples({0: 15}, coarse=CAT)


@pytest.mark.parametrize("drop", [macro_drop, micro_drop])
class TestCommonBehaviour:
    def test_zero_keeps_everything(self, drop, samples):
        result = drop(samples, 0.0, seed=777)
        assert result.kept == samples
        assert not result.removed and not result.dropped_classes

    def test_kept_and_removed_partition_the_input(self, drop, samples):
        result = drop(samples, 0.4, seed=777)
        assert len(result.removed) == round(len(samples) * 0.4)
        assert set(result.kept) | set(result.removed) == set(samples)
        assert not set(result.kept) & set(result.removed)

    def test_same_seed_same_result(self, drop, samples):
        first, second = (drop(samples, 0.4, seed=777) for _ in range(2))
        assert names(first.kept) == names(second.kept)
        assert names(first.kept) != names(drop(samples, 0.4, seed=42).kept)

    @pytest.mark.parametrize("fraction", [-0.1, 1.5])
    def test_invalid_fraction(self, drop, samples, fraction):
        with pytest.raises(ValueError):
            drop(samples, fraction, seed=777)


class TestMacroDrop:
    def test_every_class_loses_the_same_share(self, samples):
        result = macro_drop(samples, 0.2, seed=777)
        assert counts(result.removed) == {0: 3, 1: 2, 2: 4, 3: 6, 4: 8}

    def test_remainders_reach_the_exact_total(self):
        # 10 classi da 7: il 25% è 1.75 a testa, 17.5 -> 18 in tutto.
        result = macro_drop(make_samples(dict.fromkeys(range(10), 7)), 0.25, seed=777)
        assert len(result.removed) == 18
        assert set(counts(result.removed).values()) == {1, 2}

    def test_no_class_disappears(self, samples):
        result = macro_drop(samples, 0.4, seed=777)
        assert counts(result.kept).keys() == counts(samples).keys()
        assert result.dropped_classes == frozenset()


class TestMicroDrop:
    def test_restricted_to_one_coarse_class(self, samples):
        result = micro_drop(samples, 0.3, seed=777, coarse=DOG)
        assert len(result.removed) == 30  # il 30% dei soli cani
        assert all(s.coarse == DOG for s in result.removed)

    def test_at_most_one_class_is_partially_removed(self, samples):
        result = micro_drop(samples, 0.35, seed=777, coarse=DOG)
        original, kept = counts(samples), counts(result.kept)
        partial = {c for c in kept if kept[c] != original[c]}
        assert len(partial) <= 1
        assert not partial & result.dropped_classes
        assert result.dropped_classes == original.keys() - kept.keys()

    def test_balanced_dataset_loses_whole_classes(self):
        samples = make_samples(dict.fromkeys(range(100), 140))
        result = micro_drop(samples, 0.2, seed=42)
        assert len(result.dropped_classes) == 20
        assert set(counts(result.kept).values()) == {140}

    def test_breeds_cited_in_the_thesis(self):
        """Sezione 3.4: micro-drop al 20% su Oxford-IIIT Pet con seed 777."""
        # Le 25 razze canine (id originali) e i 3484 cani del training set.
        cats = {1, 6, 7, 8, 10, 12, 21, 24, 27, 28, 33, 34}
        sizes = {breed - 1: 140 for breed in range(1, 38) if breed not in cats}
        sizes[35 - 1] -= 10
        sizes[13 - 1] -= 6
        assert sum(sizes.values()) == 3484

        result = micro_drop(make_samples(sizes), 0.2, seed=777, coarse=DOG, first_class_id=1)

        boxer, english_setter, german_shorthaired, yorkshire_terrier = 9, 14, 15, 37
        assert {fine + 1 for fine in result.dropped_classes} == {
            boxer,
            english_setter,
            german_shorthaired,
            yorkshire_terrier,
        }
        assert len(result.removed) == 697

"""Percorso completo da riga di comando, su dataset sintetici e immagini ridotte."""

import csv

import pytest
from torchvision import transforms

from dropstudy.cli import build_parser, experiment_grid, main
from dropstudy.data import samples


@pytest.fixture
def small_images(monkeypatch):
    transform = transforms.Compose([transforms.Resize((32, 32)), transforms.ToTensor()])
    monkeypatch.setattr(samples, "TRAIN_TRANSFORM", transform)
    monkeypatch.setattr(samples, "EVAL_TRANSFORM", transform)


def read(path):
    with path.open(newline="") as file:
        return list(csv.DictReader(file))


@pytest.mark.parametrize(("dataset", "runs"), [("pets", 136), ("cifar100", 34)])
def test_default_grid_is_the_one_in_the_thesis(dataset, runs):
    configs = list(experiment_grid(build_parser().parse_args(["train", "--dataset", dataset])))
    assert len(configs) == len(set(configs)) == runs


@pytest.mark.parametrize("dataset", ["pets", "cifar100"])
def test_full_pipeline(dataset, request, tmp_path, small_images, capsys):
    data_dir = request.getfixturevalue({"pets": "pets_dir", "cifar100": "cifar_dir"}[dataset])
    output = tmp_path / "outputs"
    common = ["--dataset", dataset, "--data-dir", str(data_dir), "--output-dir", str(output)]
    common += ["--num-workers", "0"]
    train = ["train", *common, "--backbones", "resnet18", "--percentages", "0", "40"]
    train += ["--seeds", "42", "--epochs", "1", "--no-pretrained"]

    main(train)
    main(["evaluate", *common])
    main(["evaluate", *common])  # ripetere non deve duplicare le righe
    main(["prototypes", *common, "--episodes", "3"])
    main(["plot", *common])

    results = output / dataset
    report = read(results / "resnet18_report.csv")
    assert sorted(r["drop_type"] for r in report) == ["baseline", "macro", "micro"]
    assert len(read(results / "resnet18_training_log.csv")) == 3

    num_classes = {"pets": 37, "cifar100": 100}[dataset]
    classes = read(results / "resnet18_class_report.csv")
    assert len(classes) == 3 * num_classes
    (prototypes,) = read(results / "resnet18_prototypes.csv")
    unseen = [r for r in classes if r["seen_in_training"] == "no"]
    assert prototypes["episodes"] == "3" and prototypes["support_seed"] == "777"
    assert int(prototypes["dropped_classes"]) == len(unseen) > 0

    figures = {p.name for p in (results / "figures").iterdir()}
    assert figures == {"macro_drop_f1.png", "micro_drop_f1.png", "prototypes_accuracy.png"}

    capsys.readouterr()
    main(train)
    assert capsys.readouterr().out.count("già addestrato") == 3

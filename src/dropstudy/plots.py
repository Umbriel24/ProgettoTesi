"""Grafici dei risultati, con lo stile usato nella tesi."""

from __future__ import annotations

from collections import defaultdict
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np

from dropstudy.config import BACKBONES, DROP_PERCENTAGES
from dropstudy.reports import read_rows

# Colore e marcatore fissi per rete: le curve restano distinguibili anche senza colore.
STYLES = {
    "efficientnet_b0": ("EfficientNet-B0", "#2166b1", "o"),
    "densenet121": ("DenseNet121", "#24855a", "s"),
    "resnet50": ("ResNet50", "#b87a1a", "^"),
    "resnet18": ("ResNet18", "#c62f33", "D"),
}
DATASET_TITLES = {"pets": "Oxford-IIIT Pet", "cifar100": "CIFAR-100"}


def _style_axes(ax: plt.Axes, xlabel: str, ylabel: str) -> None:
    ax.set(xlabel=xlabel, ylabel=ylabel, xticks=DROP_PERCENTAGES)
    ax.spines[["top", "right"]].set_visible(False)
    ax.grid(axis="y", color="#dddddd", linewidth=0.6)
    ax.set_axisbelow(True)


def _draw(ax: plt.Axes, backbone: str, points: dict[int, tuple[float, float]]) -> None:
    label, color, marker = STYLES[backbone]
    x = np.array(sorted(points))
    mean, std = np.array([points[p] for p in x]).T
    ax.plot(x, mean, color=color, marker=marker, linewidth=2, markersize=6, label=label)
    if std.any():
        ax.fill_between(x, mean - std, mean + std, color=color, alpha=0.15, linewidth=0)


def _save(fig: plt.Figure, path: Path) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return path


def plot_drop(directory: Path, dataset: str, drop_type: str) -> Path | None:
    """Macro F1 sulle classi note al crescere del drop; banda = ±1 std tra i seed."""
    fig, ax = plt.subplots(figsize=(7, 4.2))
    for backbone in BACKBONES:
        values = defaultdict(list)
        for row in read_rows(directory / f"{backbone}_report.csv"):
            if row["drop_type"] in ("baseline", drop_type):
                values[int(row["drop_percentage"])].append(float(row["macro_f1_known"]))
        if values:
            _draw(ax, backbone, {p: (np.mean(v), np.std(v)) for p, v in values.items()})
    if not ax.lines:
        plt.close(fig)
        return None
    _style_axes(ax, f"Percentuale di {drop_type}-drop (%)", "Macro F1-score (classi note)")
    ax.set_title(f"{DATASET_TITLES[dataset]}: effetto del {drop_type}-drop")
    ax.legend(frameon=False)
    return _save(fig, directory / "figures" / f"{drop_type}_drop_f1.png")


def plot_prototypes(directory: Path, dataset: str) -> Path | None:
    """Accuracy del classificatore a prototipi; banda = ±1 std tra gli episodi."""
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2), sharey=True)
    for backbone in BACKBONES:
        rows = read_rows(directory / f"{backbone}_prototypes.csv")
        for ax, group in zip(axes, ("known", "unseen"), strict=True):
            values = defaultdict(list)
            for row in rows:
                values[int(row["drop_percentage"])].append(
                    (
                        100 * float(row[f"accuracy_{group}_mean"]),
                        100 * float(row[f"accuracy_{group}_std"]),
                    )
                )
            if values:
                _draw(ax, backbone, {p: tuple(np.mean(v, axis=0)) for p, v in values.items()})
    if not axes[0].lines:
        plt.close(fig)
        return None
    for ax, title in zip(axes, ("Classi note", "Classi recuperate (few-shot)"), strict=True):
        _style_axes(ax, "Percentuale di micro-drop (%)", "Accuracy (%)")
        ax.set_title(title)
        ax.set_ylim(0, 100)
    axes[1].set_ylabel("")
    axes[0].legend(frameon=False)
    fig.suptitle(f"{DATASET_TITLES[dataset]}: classificatore a prototipi")
    return _save(fig, directory / "figures" / "prototypes_accuracy.png")


def plot_all(directory: Path, dataset: str) -> list[Path]:
    paths = [plot_drop(directory, dataset, kind) for kind in ("macro", "micro")]
    paths.append(plot_prototypes(directory, dataset))
    return [path for path in paths if path is not None]

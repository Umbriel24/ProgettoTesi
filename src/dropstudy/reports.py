"""Scrittura dei risultati in CSV: log di training, report globale, per classe e prototipi."""

from __future__ import annotations

import csv
from collections.abc import Sequence
from pathlib import Path

import numpy as np

from dropstudy.config import ExperimentConfig
from dropstudy.evaluation import Metrics
from dropstudy.training import EpochLog

RUN_KEY = ("drop_type", "drop_percentage", "seed")


def read_rows(path: Path) -> list[dict[str, str]]:
    if not path.exists():
        return []
    with path.open(newline="", encoding="utf-8") as file:
        return list(csv.DictReader(file))


def upsert_rows(path: Path, rows: Sequence[dict], key: Sequence[str]) -> None:
    """Aggiunge le righe sostituendo quelle con la stessa chiave.

    Ripetere una valutazione aggiorna quindi il report invece di duplicarlo.
    """
    replaced = {tuple(str(row[k]) for k in key) for row in rows}
    existing = [r for r in read_rows(path) if tuple(r[k] for k in key) not in replaced]
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows([*existing, *rows])


def _run_fields(config: ExperimentConfig) -> dict:
    return {key: getattr(config, key) for key in RUN_KEY}


def write_training_log(directory: Path, config: ExperimentConfig, history: list[EpochLog]) -> None:
    rows = [
        {
            **_run_fields(config),
            "epoch": log.epoch,
            "train_loss": f"{log.train_loss:.4f}",
            "val_loss": f"{log.val_loss:.4f}",
        }
        for log in history
    ]
    upsert_rows(directory / f"{config.backbone}_training_log.csv", rows, RUN_KEY)


def write_evaluation(
    directory: Path, config: ExperimentConfig, metrics: Metrics, class_names: Sequence[str]
) -> None:
    run = _run_fields(config)
    summary = {
        **run,
        "accuracy": f"{metrics.accuracy:.4f}",
        "macro_f1_global": f"{metrics.f1_global:.4f}",
        "macro_f1_known": f"{metrics.f1_known:.4f}",
        "macro_precision_known": f"{metrics.precision_known:.4f}",
    }
    upsert_rows(directory / f"{config.backbone}_report.csv", [summary], RUN_KEY)

    per_class = [
        {
            **run,
            "class": class_names[c.fine],
            "seen_in_training": "yes" if c.seen_in_training else "no",
            "precision": f"{c.precision:.4f}",
            "recall": f"{c.recall:.4f}",
            "f1": f"{c.f1:.4f}",
            "support": c.support,
        }
        for c in metrics.per_class
    ]
    upsert_rows(directory / f"{config.backbone}_class_report.csv", per_class, RUN_KEY)


def write_prototypes(
    directory: Path,
    config: ExperimentConfig,
    episodes: list[Metrics],
    *,
    shots: int,
    support_seed: int,
    num_dropped: int,
) -> None:
    row = {
        **_run_fields(config),
        "shots": shots,
        "support_seed": support_seed,
        "episodes": len(episodes),
        "dropped_classes": num_dropped,
    }
    for name in ("accuracy_known", "accuracy_unseen", "f1_known", "f1_unseen"):
        values = [getattr(metrics, name) for metrics in episodes]
        row[f"{name}_mean"] = f"{np.mean(values):.4f}"
        row[f"{name}_std"] = f"{np.std(values):.4f}"
    key = (*RUN_KEY, "shots", "support_seed")
    upsert_rows(directory / f"{config.backbone}_prototypes.csv", [row], key)

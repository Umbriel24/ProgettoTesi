"""Interfaccia a riga di comando: `dropstudy <comando> --dataset pets|cifar100`."""

from __future__ import annotations

import argparse
import os
from collections.abc import Iterator, Sequence
from pathlib import Path

import torch

from dropstudy import plots, reports
from dropstudy.config import (
    BACKBONES,
    DATASETS,
    DROP_PERCENTAGES,
    ExperimentConfig,
    TrainingParams,
)
from dropstudy.data import cifar100, load_experiment_data, oxford_pet
from dropstudy.data.samples import make_loader
from dropstudy.evaluation import compute_metrics, predict
from dropstudy.prototypes import evaluate_prototypes
from dropstudy.training import load_checkpoint, save_checkpoint, train


def _device() -> torch.device:
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def _results_dir(args: argparse.Namespace) -> Path:
    return args.output_dir / args.dataset


def _checkpoints(args: argparse.Namespace) -> list[Path]:
    paths = sorted((_results_dir(args) / "models").glob("*.pt"))
    if not paths:
        raise SystemExit(f"Nessun modello in {_results_dir(args) / 'models'}: esegui prima train")
    return paths


def experiment_grid(args: argparse.Namespace) -> Iterator[ExperimentConfig]:
    """Tutte le run richieste. Lo 0% è comune ai due tipi di drop e si addestra una volta."""
    spec = DATASETS[args.dataset]
    for seed in args.seeds or spec.seeds:
        for backbone in args.backbones or spec.backbones:
            for percentage in args.percentages:
                for drop_type in args.drop_types if percentage else ("baseline",):
                    yield ExperimentConfig(args.dataset, backbone, drop_type, percentage, seed)


def cmd_download(args: argparse.Namespace) -> None:
    args.data_dir.mkdir(parents=True, exist_ok=True)
    {"pets": oxford_pet, "cifar100": cifar100}[args.dataset].download(args.data_dir)


def cmd_train(args: argparse.Namespace) -> None:
    params = TrainingParams(epochs=args.epochs, pretrained=not args.no_pretrained)
    directory = _results_dir(args)
    for config in experiment_grid(args):
        path = directory / "models" / f"{config.run_name}.pt"
        if path.exists():
            print(f"{config.run_name}: già addestrato")
            continue
        data = load_experiment_data(config, args.data_dir)
        print(
            f"{config.run_name}: {len(data.train)} immagini di training, "
            f"{len(data.dropped_classes)} classi rimosse"
        )
        model, history = train(config, data, params, _device(), args.num_workers)
        reports.write_training_log(directory, config, history)
        save_checkpoint(path, model, config)


def cmd_evaluate(args: argparse.Namespace) -> None:
    for path in _checkpoints(args):
        model, config = load_checkpoint(path, _device())
        data = load_experiment_data(config, args.data_dir)
        loader = make_loader(data.test, batch_size=32, num_workers=args.num_workers)
        targets, predictions = predict(model, loader, _device())
        metrics = compute_metrics(targets, predictions, config.spec.num_fine, data.dropped_classes)
        reports.write_evaluation(_results_dir(args), config, metrics, data.class_names)
        print(
            f"{config.run_name}: accuracy {metrics.accuracy:.3f}, "
            f"F1 classi note {metrics.f1_known:.3f}"
        )


def cmd_prototypes(args: argparse.Namespace) -> None:
    episodes = args.episodes or DATASETS[args.dataset].prototype_episodes
    for path in _checkpoints(args):
        model, config = load_checkpoint(path, _device())
        if config.drop_type != "micro":
            continue
        data = load_experiment_data(config, args.data_dir)
        if not data.dropped_classes:
            print(f"{config.run_name}: nessuna classe rimossa per intero, saltato")
            continue
        results = evaluate_prototypes(
            model,
            config,
            data,
            _device(),
            shots=args.shots,
            episodes=episodes,
            support_seed=args.support_seed,
            num_workers=args.num_workers,
        )
        reports.write_prototypes(
            _results_dir(args),
            config,
            results,
            shots=args.shots,
            support_seed=args.support_seed,
            num_dropped=len(data.dropped_classes),
        )
        print(f"{config.run_name}: valutato su {episodes} episodi")


def cmd_plot(args: argparse.Namespace) -> None:
    paths = plots.plot_all(_results_dir(args), args.dataset)
    if not paths:
        raise SystemExit("Nessun report da disegnare: esegui prima evaluate o prototypes")
    for path in paths:
        print(path)


def build_parser() -> argparse.ArgumentParser:
    common = argparse.ArgumentParser(add_help=False)
    common.add_argument("--dataset", choices=sorted(DATASETS), required=True)
    common.add_argument("--data-dir", type=Path, default=Path("data"))
    common.add_argument("--output-dir", type=Path, default=Path("outputs"))
    common.add_argument("--num-workers", type=int, default=min(8, os.cpu_count() or 1))

    parser = argparse.ArgumentParser(prog="dropstudy", description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)

    def add(name: str, handler, description: str) -> argparse.ArgumentParser:
        command = commands.add_parser(name, parents=[common], help=description)
        command.set_defaults(handler=handler)
        return command

    add("download", cmd_download, "scarica il dataset")

    command = add("train", cmd_train, "addestra i modelli mancanti (default: griglia della tesi)")
    command.add_argument("--backbones", nargs="+", choices=BACKBONES)
    command.add_argument(
        "--drop-types", nargs="+", choices=("macro", "micro"), default=("macro", "micro")
    )
    command.add_argument("--percentages", nargs="+", type=int, default=DROP_PERCENTAGES)
    command.add_argument("--seeds", nargs="+", type=int)
    command.add_argument("--epochs", type=int, default=TrainingParams.epochs)
    command.add_argument("--no-pretrained", action="store_true", help="non usare i pesi ImageNet")

    add("evaluate", cmd_evaluate, "valuta i modelli salvati sul test set")

    command = add("prototypes", cmd_prototypes, "recupera le classi rimosse con i prototipi")
    command.add_argument("--shots", type=int, default=5)
    command.add_argument("--episodes", type=int, help="default: 30 per Pet, 1 per CIFAR-100")
    command.add_argument("--support-seed", type=int, default=777)

    add("plot", cmd_plot, "disegna i grafici dai report")
    return parser


def main(argv: Sequence[str] | None = None) -> None:
    args = build_parser().parse_args(argv)
    args.handler(args)


if __name__ == "__main__":
    main()

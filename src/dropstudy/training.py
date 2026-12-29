"""Addestramento con loss multi-task, early stopping e salvataggio del checkpoint."""

from __future__ import annotations

import copy
import random
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn.functional import cross_entropy
from torch.utils.data import DataLoader

from dropstudy.config import ExperimentConfig, TrainingParams
from dropstudy.data import ExperimentData
from dropstudy.data.samples import make_loader
from dropstudy.models import MultiTaskNet, build_model


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)  # copre anche tutte le GPU
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True


class EarlyStopping:
    """Ferma il training quando la loss di validazione smette di migliorare.

    Dopo l'arresto `restore_best` riporta il modello all'epoca con la loss minima.
    """

    def __init__(self, patience: int) -> None:
        self.patience = patience
        self.best_loss = float("inf")
        self.best_state: dict[str, torch.Tensor] | None = None
        self.epochs_without_improvement = 0

    def update(self, val_loss: float, model: nn.Module) -> bool:
        """Registra l'esito di un'epoca. Restituisce True se il training deve fermarsi."""
        if val_loss < self.best_loss:
            self.best_loss = val_loss
            # state_dict() restituisce riferimenti ai pesi: senza copia seguirebbero il training.
            self.best_state = copy.deepcopy(model.state_dict())
            self.epochs_without_improvement = 0
        else:
            self.epochs_without_improvement += 1
        return self.epochs_without_improvement >= self.patience

    def restore_best(self, model: nn.Module) -> None:
        if self.best_state is not None:
            model.load_state_dict(self.best_state)


@dataclass(frozen=True)
class EpochLog:
    epoch: int
    train_loss: float
    val_loss: float


def multitask_loss(
    model: MultiTaskNet, batch, params: TrainingParams, device: torch.device
) -> torch.Tensor:
    images, fine, coarse = (tensor.to(device) for tensor in batch)
    fine_logits, coarse_logits = model(images)
    return params.lambda_micro * cross_entropy(
        fine_logits, fine
    ) + params.lambda_macro * cross_entropy(coarse_logits, coarse)


def train_one_epoch(
    model: MultiTaskNet,
    loader: DataLoader,
    optimizer: torch.optim.Optimizer,
    params: TrainingParams,
    device: torch.device,
) -> float:
    model.train()
    total = 0.0
    for batch in loader:
        optimizer.zero_grad()
        loss = multitask_loss(model, batch, params, device)
        loss.backward()
        optimizer.step()
        total += loss.item()
    return total / len(loader)


@torch.no_grad()
def validation_loss(
    model: MultiTaskNet, loader: DataLoader, params: TrainingParams, device: torch.device
) -> float:
    model.eval()
    return sum(multitask_loss(model, b, params, device).item() for b in loader) / len(loader)


def train(
    config: ExperimentConfig,
    data: ExperimentData,
    params: TrainingParams,
    device: torch.device,
    num_workers: int = 0,
) -> tuple[MultiTaskNet, list[EpochLog]]:
    """Addestra una run e restituisce il modello dell'epoca migliore."""
    set_seed(config.seed)
    model = build_model(config.backbone, config.spec, pretrained=params.pretrained).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=params.learning_rate)
    options = {"seed": config.seed, "num_workers": num_workers}
    train_loader = make_loader(data.train, params.batch_size, training=True, **options)
    val_loader = make_loader(data.val, params.batch_size, **options)

    stopping = EarlyStopping(params.patience)
    history: list[EpochLog] = []
    for epoch in range(1, params.epochs + 1):
        train_loss = train_one_epoch(model, train_loader, optimizer, params, device)
        val_loss = validation_loss(model, val_loader, params, device)
        history.append(EpochLog(epoch, train_loss, val_loss))
        print(f"  epoca {epoch:2d}: train {train_loss:.4f}, val {val_loss:.4f}")
        if stopping.update(val_loss, model):
            print(f"  early stopping, loss di validazione migliore {stopping.best_loss:.4f}")
            break
    stopping.restore_best(model)
    return model, history


def save_checkpoint(path: Path, model: nn.Module, config: ExperimentConfig) -> None:
    """Salva i pesi insieme alla configurazione, così il file si descrive da solo."""
    path.parent.mkdir(parents=True, exist_ok=True)
    partial = path.with_suffix(".tmp")
    torch.save({"config": config.to_dict(), "state_dict": model.state_dict()}, partial)
    partial.replace(path)  # un'interruzione non lascia checkpoint incompleti


def load_checkpoint(path: Path, device: torch.device) -> tuple[MultiTaskNet, ExperimentConfig]:
    checkpoint = torch.load(path, map_location=device, weights_only=True)
    config = ExperimentConfig(**checkpoint["config"])
    model = build_model(config.backbone, config.spec, pretrained=False).to(device)
    model.load_state_dict(checkpoint["state_dict"])
    return model.eval(), config

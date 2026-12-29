"""Configurazione degli esperimenti: dataset, iperparametri e identità di una run."""

from __future__ import annotations

from dataclasses import asdict, dataclass

BACKBONES = ("resnet18", "resnet50", "densenet121", "efficientnet_b0")
DROP_TYPES = ("baseline", "macro", "micro")
DROP_PERCENTAGES = (0, 5, 10, 15, 20, 25, 30, 35, 40)

VAL_RATIO, TEST_RATIO = 0.15, 0.15  # il resto, 70%, è il training set


@dataclass(frozen=True)
class DatasetSpec:
    """Caratteristiche di un dataset e impostazioni usate nella tesi."""

    name: str
    num_fine: int
    num_coarse: int
    # Primo id di classe nelle annotazioni originali (1 per Pet, 0 per CIFAR-100).
    first_class_id: int
    # Classe coarse a cui è limitato il micro-drop; None = tutte.
    micro_drop_coarse: int | None
    backbones: tuple[str, ...]
    seeds: tuple[int, ...]
    prototype_episodes: int


DATASETS = {
    "pets": DatasetSpec(
        name="pets",
        num_fine=37,
        num_coarse=2,
        first_class_id=1,
        micro_drop_coarse=1,  # solo cani: i gatti hanno 12 razze contro 25
        backbones=BACKBONES,
        seeds=(42, 777),
        prototype_episodes=30,
    ),
    "cifar100": DatasetSpec(
        name="cifar100",
        num_fine=100,
        num_coarse=20,
        first_class_id=0,
        micro_drop_coarse=None,
        backbones=("resnet50", "efficientnet_b0"),
        seeds=(42,),
        prototype_episodes=1,
    ),
}


@dataclass(frozen=True)
class TrainingParams:
    epochs: int = 50
    batch_size: int = 32
    learning_rate: float = 1e-3
    patience: int = 6
    lambda_micro: float = 1.0
    lambda_macro: float = 0.5
    pretrained: bool = True


@dataclass(frozen=True)
class ExperimentConfig:
    """Identifica una run. Da qui si ricostruiscono sempre gli stessi dati."""

    dataset: str
    backbone: str
    drop_type: str
    drop_percentage: int
    seed: int

    def __post_init__(self) -> None:
        if self.dataset not in DATASETS:
            raise ValueError(f"Dataset non supportato: {self.dataset}")
        if self.backbone not in BACKBONES:
            raise ValueError(f"Backbone non supportato: {self.backbone}")
        if self.drop_type not in DROP_TYPES:
            raise ValueError(f"Tipo di drop non supportato: {self.drop_type}")
        if not 0 <= self.drop_percentage <= 100:
            raise ValueError("La percentuale di drop deve essere tra 0 e 100")
        if (self.drop_type == "baseline") != (self.drop_percentage == 0):
            raise ValueError("Il drop allo 0% è la baseline, e viceversa")

    @property
    def spec(self) -> DatasetSpec:
        return DATASETS[self.dataset]

    @property
    def run_name(self) -> str:
        return f"{self.backbone}_{self.drop_type}{self.drop_percentage}_seed{self.seed}"

    def to_dict(self) -> dict:
        return asdict(self)

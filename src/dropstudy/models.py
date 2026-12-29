"""Rete multi-task: un backbone condiviso e due head lineari (fine e coarse)."""

from __future__ import annotations

import torch
from torch import nn
from torchvision.models import get_model

from dropstudy.config import DatasetSpec

# Attributo che contiene il classificatore ImageNet, da sostituire con le due head.
_CLASSIFIER_ATTRIBUTE = {
    "resnet18": "fc",
    "resnet50": "fc",
    "densenet121": "classifier",
    "efficientnet_b0": "classifier",
}


class MultiTaskNet(nn.Module):
    """Le head hanno sempre un'uscita per ogni classe del dataset, anche se rimossa.

    Così il modello resta valutabile sul test set completo.
    """

    def __init__(
        self, backbone: str, num_fine: int, num_coarse: int, *, pretrained: bool = True
    ) -> None:
        super().__init__()
        attribute = _CLASSIFIER_ATTRIBUTE[backbone]
        self.backbone = get_model(backbone, weights="DEFAULT" if pretrained else None)
        classifier = getattr(self.backbone, attribute)
        # EfficientNet ha Sequential(Dropout, Linear), gli altri un singolo Linear.
        linear = classifier[-1] if isinstance(classifier, nn.Sequential) else classifier
        setattr(self.backbone, attribute, nn.Identity())

        self.embedding_dim: int = linear.in_features
        self.fine_head = nn.Linear(self.embedding_dim, num_fine)
        self.coarse_head = nn.Linear(self.embedding_dim, num_coarse)

    def embed(self, images: torch.Tensor) -> torch.Tensor:
        """Feature dopo il global average pooling, prima delle head."""
        return self.backbone(images)

    def forward(self, images: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        embeddings = self.embed(images)
        return self.fine_head(embeddings), self.coarse_head(embeddings)


def build_model(backbone: str, spec: DatasetSpec, *, pretrained: bool) -> MultiTaskNet:
    return MultiTaskNet(backbone, spec.num_fine, spec.num_coarse, pretrained=pretrained)

import pytest
import torch
from torch import nn

from dropstudy.models import MultiTaskNet


@pytest.mark.parametrize(
    ("backbone", "dimension"),
    [("resnet18", 512), ("resnet50", 2048), ("densenet121", 1024), ("efficientnet_b0", 1280)],
)
def test_embedding_dimensions_match_the_thesis(backbone, dimension):
    model = MultiTaskNet(backbone, 37, 2, pretrained=False).eval()
    images = torch.randn(2, 3, 64, 64)
    with torch.no_grad():
        embeddings = model.embed(images)
        fine, coarse = model(images)
    assert model.embedding_dim == dimension
    assert embeddings.shape == (2, dimension)
    assert fine.shape == (2, 37) and coarse.shape == (2, 2)


def test_heads_are_single_linear_layers_on_the_embedding():
    model = MultiTaskNet("resnet18", 100, 20, pretrained=False).eval()
    images = torch.randn(2, 3, 64, 64)
    assert isinstance(model.fine_head, nn.Linear) and isinstance(model.coarse_head, nn.Linear)
    with torch.no_grad():
        assert torch.allclose(model(images)[0], model.fine_head(model.embed(images)))

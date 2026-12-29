import torch
from torch import nn

from dropstudy.training import EarlyStopping


def run(losses, patience=6):
    """Simula un training: all'epoca i (da 1) tutti i pesi del modello valgono i."""
    model, stopping = nn.Linear(1, 1), EarlyStopping(patience)
    epoch = 0
    for epoch, loss in enumerate(losses, start=1):
        with torch.no_grad():
            for parameter in model.parameters():
                parameter.fill_(epoch)
        if stopping.update(loss, model):
            break
    return epoch, model, stopping


def test_stops_after_six_epochs_without_improvement():
    last_epoch, _, stopping = run([1.0, 0.5] + [0.9] * 20)
    assert last_epoch == 2 + 6
    assert stopping.best_loss == 0.5


def test_restores_the_weights_of_the_best_epoch():
    _, model, stopping = run([1.0, 0.5] + [0.9] * 20)
    assert model.weight.item() == 8  # i pesi correnti sono quelli dell'ultima epoca
    stopping.restore_best(model)
    assert model.weight.item() == 2 and model.bias.item() == 2


def test_improvement_resets_the_counter():
    last_epoch, _, _ = run([1.0] + [1.1] * 5 + [0.9] + [1.0] * 20)
    assert last_epoch == 7 + 6


def test_equal_loss_is_not_an_improvement():
    last_epoch, _, _ = run([0.5] * 20)
    assert last_epoch == 1 + 6


def test_keeps_going_while_improving():
    last_epoch, _, _ = run([1 / n for n in range(1, 31)])
    assert last_epoch == 30

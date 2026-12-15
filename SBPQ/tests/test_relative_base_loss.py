from types import SimpleNamespace

import pytest
import torch

from SBPQ.poseidon import relative_base_loss as implementation


def test_round_forward_and_surrogate_step_gradient():
    weight = torch.tensor([[0.5, 0.9], [-0.7, 0.25]])
    step = torch.tensor([0.3, 0.2], requires_grad=True)
    normalized = weight / step.detach().reshape(-1, 1)
    rounded = implementation.rounded_with_step_gradient(weight, step)
    torch.testing.assert_close(rounded, normalized.round() * step.detach().reshape(-1, 1), rtol=0, atol=0)
    rounded.sum().backward()
    torch.testing.assert_close(step.grad, (normalized.round() - normalized).sum(dim=1))


def test_relative_loss_uses_sample_weighted_fp_baseline_and_removes_hooks(monkeypatch):
    model = torch.nn.Sequential(torch.nn.Linear(1, 1, bias=False))
    with torch.no_grad():
        model[0].weight.fill_(0.75)
    model.requires_grad_(False)
    batches = {0: torch.ones(1, 1), 1: torch.ones(3, 1)}

    class Calibration:
        batch_sizes = (1, 3)

        def __getitem__(self, index):
            return batches[index]

    def supervised(model, batch, _device):
        return SimpleNamespace(loss=model(batch).square().mean())

    monkeypatch.setattr(implementation, "supervised_output", supervised)
    objective = implementation.RelativePoseidonBaseLoss(model, Calibration(), (0.5, 1.0), "cpu")
    assert objective.fp_base_loss == 0.875
    steps = {"0": torch.tensor([0.4], requires_grad=True)}
    loss = objective(steps, 1)
    assert float(loss) == pytest.approx(1.5 * (0.8 ** 2 - 1.0) / 0.875)
    loss.backward()
    assert steps["0"].grad.abs().item() > 0
    torch.testing.assert_close(model(torch.ones(1, 1)), torch.tensor([[0.75]]))

from types import SimpleNamespace

import torch
import torch.nn as nn

from SBPQ.poseidon.likelihood import (
    compute_network_mc_likelihood_single_batch, spatial_sobolev_energy,
)


class TinyPoseidonLikeModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.linear = nn.Linear(2, 1, bias=False)
        nn.init.constant_(self.linear.weight, 1.0)

    def forward(
        self,
        pixel_values,
        time=None,
        pixel_mask=None,
        labels=None,
    ):
        output = self.linear(pixel_values).reshape(-1, 1, 1, 1)
        return SimpleNamespace(output=output)


def test_network_likelihood_backpropagates_to_step_size():
    torch.manual_seed(7)

    model = TinyPoseidonLikeModel()
    batch = {
        "pixel_values": torch.tensor([[1.0, 2.0], [3.0, 4.0]]),
        "labels": torch.zeros(2, 1, 1, 1),
    }
    clean_output = torch.zeros(2, 1, 1, 1)
    step_size = nn.Parameter(torch.tensor([0.25]))

    loss = compute_network_mc_likelihood_single_batch(
        model=model,
        step_sizes={"linear": step_size},
        frozen_batches=[batch],
        clean_network_outputs=[clean_output],
        batch_index=0,
        num_mc_samples=3,
        eta=1.0,
        device="cpu",
    )

    loss.backward()

    assert torch.isfinite(loss)
    assert step_size.grad is not None
    assert torch.isfinite(step_size.grad).all()


def test_sobolev_is_added_to_each_mc_draw_before_marginalization(monkeypatch):
    from SBPQ.poseidon import likelihood

    step = nn.Parameter(torch.tensor(1.0))
    first = torch.tensor([[[[0., 2.], [0., 2.]]], [[[1., 1.], [1., 1.]]]])
    second = torch.tensor([[[[1., 1.], [1., 1.]]], [[[0., 0.], [3., 3.]]]])
    draws = iter((first, second))
    monkeypatch.setattr(likelihood, "run_poseidon_with_weight_noise",
                        lambda **kwargs: next(draws) * step)
    torch.testing.assert_close(spatial_sobolev_energy(first, (1.,)), torch.tensor([8., 0.]))
    torch.testing.assert_close(spatial_sobolev_energy(second, (1.,)), torch.tensor([0., 18.]))
    actual = compute_network_mc_likelihood_single_batch(
        nn.Identity(), {"linear": step}, [{}], [torch.zeros_like(first)], 0,
        num_mc_samples=2, eta=2., device="cpu", memory_efficient=False,
        sobolev_derivative_weights=(1.,),
    )
    energies = torch.tensor([[16., 4.], [4., 36.]]) * step.square()
    expected = (-torch.logsumexp(-energies / 4, dim=0) + torch.log(torch.tensor(2.))).sum()
    torch.testing.assert_close(actual, expected)
    torch.testing.assert_close(torch.autograd.grad(actual, step), torch.autograd.grad(expected, step))


def test_supervised_base_loss_and_weighted_sobolev_are_marginalized_together(monkeypatch):
    from SBPQ.poseidon import likelihood

    step = nn.Parameter(torch.tensor(1.0))
    first = torch.tensor([[[[0., 2.], [0., 2.]]], [[[1., 1.], [1., 1.]]]])
    second = torch.tensor([[[[1., 1.], [1., 1.]]], [[[0., 0.], [3., 3.]]]])
    draws = iter(((first, 0.2), (second, 0.3)))

    def draw(*, return_model_output, **kwargs):
        assert return_model_output
        output, base_loss = next(draws)
        return SimpleNamespace(output=output * step, loss=base_loss * step)

    monkeypatch.setattr(likelihood, "run_poseidon_with_weight_noise", draw)
    actual = compute_network_mc_likelihood_single_batch(
        nn.Identity(), {"linear": step}, [{}], [torch.zeros_like(first)], 0,
        num_mc_samples=2, eta=2., device="cpu", memory_efficient=False,
        sobolev_derivative_weights=(10.,), use_supervised_base_loss=True,
    )
    energies = torch.tensor([0.2, 0.3]) * step + torch.tensor([40., 90.]) * step.square()
    expected = 2 * (-torch.logsumexp(-energies / 4, dim=0) + torch.log(torch.tensor(2.)))
    torch.testing.assert_close(actual, expected)
    torch.testing.assert_close(torch.autograd.grad(actual, step), torch.autograd.grad(expected, step))


def test_supervised_mc_replays_real_scot_loss_and_gradients():
    from scOT.model import ScOT, ScOTConfig

    torch.manual_seed(19)
    model = ScOT(ScOTConfig(
        image_size=8, patch_size=2, embed_dim=8, depths=[1, 1], num_heads=[2, 4],
        window_size=2, skip_connections=[1, 1], num_channels=2, num_out_channels=2,
        use_conditioning=True, drop_path_rate=0, p=1,
        channel_slice_list_normalized_loss=[0, 1, 2],
    )).eval().requires_grad_(False)
    batch = {"pixel_values": torch.randn(2, 2, 8, 8), "labels": torch.randn(2, 2, 8, 8),
             "time": torch.tensor([0.1, 0.2])}
    with torch.no_grad():
        target = model(**batch).output
    name, layer = next((name, layer) for name, layer in model.named_modules()
                       if isinstance(layer, nn.Linear) and name.endswith(".query"))
    results = []
    for replay in (False, True):
        torch.manual_seed(29)
        step = nn.Parameter(torch.full((layer.out_features,), 0.01))
        loss = compute_network_mc_likelihood_single_batch(
            model, {name: step}, [batch], [target], 0, num_mc_samples=2, eta=1e-3,
            device="cpu", memory_efficient=replay, sobolev_derivative_weights=(10.,),
            use_supervised_base_loss=True,
        )
        gradient, = torch.autograd.grad(loss, step)
        assert torch.isfinite(gradient).all() and gradient.abs().max() > 0
        assert not layer._forward_hooks
        results.append((loss.detach(), gradient))
    torch.testing.assert_close(results[0], results[1])

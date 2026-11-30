"""Check grouped quantization grids and the shared Poseidon artifact route."""

import json

import pytest
import torch

from evaluation.reporting import final_average_weight_bits
from quantization import gptq
from quantization.artifacts import load_quantized_artifact
from quantization.common import forward_model, select_quantizable_layers
from quantization.experiments import effective_settings
from quantization.grouped_weights import effective_bit_sum, grouped_qdq, quantize_on_grid
from quantization.runner import parse_args, run_quantization, validate_args


def test_grouped_grid_preserves_a_single_column_tail_and_weights_its_bits():
    weight = torch.tensor([[-1.0, 1.0, 2.0, 3.0, 7.0]])
    rounded, scale, zero = grouped_qdq(weight, 3, 2)
    assert scale.shape == zero.shape == (1, 3)
    torch.testing.assert_close(rounded[:, -1], weight[:, -1])
    total = effective_bit_sum(weight, torch.tensor([[1.0, 2.0, 4.0]]), 2, 1e-4)
    fp_range = torch.quantile(weight, 0.9999) - torch.quantile(weight, 0.0001)
    expected = (torch.log2(fp_range / torch.tensor([1.0, 2.0, 4.0])) * torch.tensor([2, 2, 1])).sum()
    assert total == pytest.approx(expected.item())


def test_gptq_block_update_matches_columnwise_compensation():
    generator = torch.Generator().manual_seed(19)
    inputs = torch.randn(160, 131, generator=generator)
    weight = torch.randn(3, 131, generator=generator)
    factor = gptq.prepare_hessian(inputs.T @ inputs, 0.01, True)
    actual, state = gptq.quantize_weight(weight, factor, 4, 17)
    inverse, _, permutation = factor
    grouped_columns = (permutation // 17).tolist()
    remaining = weight[:, permutation].clone()
    expected = torch.empty_like(remaining)
    for index, group in enumerate(grouped_columns):
        original = remaining[:, index]
        value = quantize_on_grid(original, state["weight_scale"][:, group], state["zero_point"][:, group], 4)
        expected[:, index] = value
        error = (original - value) / inverse[index, index]
        remaining[:, index + 1:] -= error[:, None] * inverse[index, index + 1:]
    torch.testing.assert_close(actual, expected[:, permutation.argsort()], rtol=0, atol=0)


def test_new_cli_options_do_not_change_existing_settings():
    _, args = parse_args(["--method", "brecq"])
    settings = effective_settings(validate_args(args))
    assert not {"ptq_group_size", "gptq_damp", "gptq_act_order", "awq_calibration_rows"} & settings.keys()


@pytest.mark.parametrize("method,bits", [("gptq", 3), ("gptq", 4), ("gptq", 8), ("awq", 3), ("awq", 4), ("awq", 8)])
def test_poseidon_ptq_export_uses_the_grouped_grid(method, bits, tmp_path):
    from scOT.model import ScOT, ScOTConfig

    torch.manual_seed(7)
    model = ScOT(ScOTConfig(
        image_size=8, patch_size=2, num_channels=3, num_out_channels=3,
        embed_dim=8, depths=[1, 1], num_heads=[2, 4], window_size=2,
        skip_connections=[True, True], use_conditioning=True,
        residual_model="convnext", drop_path_rate=0.0,
    )).eval()
    before = {name: layer.weight.detach().clone()
              for name, layer in select_quantizable_layers(model).items()}
    batches = [
        {"pixel_values": torch.randn(2, 3, 8, 8), "time": torch.tensor([0.25, 0.5])},
        {"pixel_values": torch.randn(1, 3, 8, 8), "time": torch.tensor([0.75])},
    ]
    extra = ["--gptq_act_order"] if method == "gptq" else ["--awq_calibration_rows", "12"]
    _, args = parse_args([
        "--config", f"configs/{method}/default.json", "--weight_bits", str(bits),
        "--ptq_group_size", "3", "--DEV", "cpu", "--save_path", str(tmp_path), *extra,
    ])
    run_quantization(args, model=model, calibration_loader=iter(batches),
                     calibration_metadata={"dataset": args.dataset, "num_samples": 3})
    assert json.loads((tmp_path / "run_state.json").read_text())["status"] == "completed"
    restored, metadata = load_quantized_artifact(tmp_path, "cpu")
    state = torch.load(tmp_path / "quantization_state.pt", weights_only=True)
    report = metadata["quantization"]
    assert report["method"] == method
    assert report["weight_bits"] == bits
    assert report["activation_bits"] == 32
    assert report["calibration_samples"] == 3
    assert report["calibration_batches"] == 2
    assert set(report["quantized_layers"]) == set(state) == set(before)
    assert any(".attention.self.query" in name for name in state)
    assert any(name.endswith(".upsample") for name in state)
    assert final_average_weight_bits(metadata, model_path=tmp_path) == report["avg_weight_bits"]
    assert torch.isfinite(torch.tensor(report["avg_weight_bits"]))
    assert any(not torch.equal(restored.get_submodule(name).weight, original)
               for name, original in before.items())

    for name, layer in select_quantizable_layers(restored).items():
        record = state[name]
        groups = torch.arange(layer.in_features) // 3
        scale, zero = record["weight_scale"][:, groups], record["zero_point"][:, groups]
        weight = layer.weight * record.get("input_ratio", 1)
        codes = weight / scale + zero
        torch.testing.assert_close(codes, codes.round(), atol=1e-4, rtol=0)
        assert bool(((0 <= codes.round()) & (codes.round() <= 2 ** bits - 1)).all())
        if method == "awq" and name.endswith((".query", ".key")):
            assert record["clipping_applied"] is False

    actual = forward_model(model, batches[0], "cpu")
    assert actual.shape == (2, 3, 8, 8) and torch.isfinite(actual).all()
    torch.testing.assert_close(actual, forward_model(restored, batches[0], "cpu"), rtol=0, atol=0)
    assert not list(tmp_path.glob("work-*"))

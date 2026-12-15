"""Network-wise SBPQ for SafeSVD's VICON model and calibration protocol."""
from __future__ import annotations

import json
import os
from pathlib import Path

import torch

from SBPQ.beta_parameters import build_beta_parameters, save_beta_parameters
from SBPQ.resume import atomic_save, fingerprint
from SBPQ.storage import DiskSequence
from SBPQ.trainer import SBPQTrainer, freeze_model_parameters
from quantization.cache import PersistentCalibration
from quantization.checkpoints import file_sha256, resolve_resume
from quantization.common import QuantizationResult
from quantization.costs import phase
from quantization.progress import progress_write
from .blocks import build_block_mapping
from .model_utils import expose_attention, model_forward
from .likelihood import ViconNetworkLikelihood
from .physics import SOBOLEV_ORDERS
from .sensitivity import compute_sensitivity
from .sobolev import query_fields
from .ranges import compute_weight_ranges


def implementation_identity(args):
    local = Path(__file__).resolve().parents[2]
    paths = [*sorted((local / "SBPQ/vicon").glob("*.py")),
             local / "SBPQ/beta_parameters.py", local / "SBPQ/poseidon/beta_parameter_builder.py",
             local / "SBPQ/noise.py", local / "SBPQ/trainer.py", local / "SBPQ/step_sizes.py",
             *sorted((local / "SBPQ/vicon/configs").rglob("*.yaml")),
             local / "SBPQ/vicon/configs/research_calibration_order.json"]
    return {str(path.relative_to(local)): file_sha256(path) for path in paths}


def quantize(model, calibration_loader, args, device, work_dir):
    model.to(device).eval()
    expose_attention(model)
    torch.set_float32_matmul_precision("high")
    destination = Path(args.save_path)
    checkpoint = destination / "sbpq_checkpoint.pt"
    if checkpoint.exists() and not args.resume and not args.overwrite:
        raise FileExistsError(f"SBPQ checkpoint exists: {checkpoint}; use --resume or a new save_path")
    blocks, layers, mapping, counts, channel_weights = build_block_mapping(model)
    supervised = getattr(args, "precision_objective", "mc_fidelity") == "mc_base_loss"
    mc_sobolev_weight = getattr(args, "mc_sobolev_weight", 0.0)
    orders = {category: min(order, args.sobolev_order) for category, order in SOBOLEV_ORDERS.items()}
    progress_write(f"[INFO] VICON: {len(layers)} candidate Linear layers in {len(blocks)} blocks.")
    with phase("identity_verification"):
        implementation = implementation_identity(args)
        identity = {"version": 1, "model": fingerprint(model.state_dict()), "implementation": implementation,
                    "torch_version": str(torch.__version__), "device_type": torch.device(device).type,
                    "matmul_precision": torch.get_float32_matmul_precision()}
    def clean_record(batch):
        with torch.no_grad():
            return {"clean": query_fields(model_forward(model, batch, device), batch).detach().cpu()}
    with phase("fp_output_cache"):
        snapshot = PersistentCalibration(calibration_loader, Path(work_dir) / "sbpq-calibration", identity,
                                         build_record=clean_record)
    progress_write(f"[INFO] VICON calibration cached: {snapshot.samples} samples in {len(snapshot)} batches; "
                   f"categories={args._calibration_metadata.get('category_samples')}")
    batches = DiskSequence(snapshot.paths, key="batch")
    batches.batch_sizes = snapshot.batch_sizes
    outputs = DiskSequence(snapshot.paths, key="clean")
    preparation_identity = {
        **identity, "calibration": snapshot.digest, "layer_to_block": mapping,
        "calibration_metadata": fingerprint(args._calibration_metadata),
        "sobolev_orders": orders,
        "loss": {key: getattr(args, key) for key in ("percentile", "sobolev_order", "sobolev_order_weights",
                  "sobolev_norm", "sobolev_transpose", "task_loss_weight", "sobolev_loss_weight")},
    }
    preparation_path = destination / "sbpq_preparation.pt"
    with phase("preparation"):
        prepared = torch.load(preparation_path, map_location="cpu", weights_only=True) if preparation_path.exists() else None
        if prepared and prepared["identity"] != preparation_identity:
            raise ValueError("VICON SBPQ preparation changed (model/data/source/loss); use a new save_path")
        if prepared is None:
            with phase("range_estimation"), torch.no_grad():
                ranges = compute_weight_ranges(layers, args.percentile)
            with phase("sensitivity"):
                raw = compute_sensitivity(model, batches, blocks, args, device)
            prepared = {"identity": preparation_identity, "ranges": ranges, "raw_sensitivity": raw}
            atomic_save(prepared, preparation_path)
        else:
            progress_write("[INFO] Reusing content-verified VICON ranges and sensitivity.")
        beta = build_beta_parameters(
            prepared["raw_sensitivity"], args.minimum_bits, args.maximum_bits, args.target_bits,
            args.delta_bits, args.beta_kappa, block_parameter_counts=counts,
            mean_epsilon=args.beta_epsilon, relative_epsilon=args.beta_relative_epsilon,
        )
        beta_path = destination / "sbpq_beta_parameters.pt"
        save_beta_parameters(beta, beta_path, metadata={"model": "vicon", "identity": fingerprint(preparation_identity)})
    freeze_model_parameters(model)
    likelihood_options = {"supervised_order": args.sobolev_order, "sobolev_weight": mc_sobolev_weight} if supervised else {}
    if supervised and getattr(args, "sbpq_sobolev_reference", "label") == "fp":
        likelihood_options["sobolev_reference"] = "fp"
    if supervised and getattr(args, "sbpq_physical_relative", False):
        likelihood_options["physical_relative"] = True
    with phase("optimizer_setup"):
        trainer = SBPQTrainer(
            model, batches, outputs, prepared["ranges"], mapping, beta_path,
            initial_bits=args.init_bits, minimum_bits=args.minimum_bits, maximum_bits=args.maximum_bits,
            learning_rate=args.learning_rate, num_mc_samples=args.mc_samples, eta=args.eta,
            prior_scale=args.prior_scale, likelihood_scale=args.likelihood_scale,
            beta_boundary_epsilon=args.beta_epsilon, weight_decay=0.0, gradient_clip_norm=None,
            channel_weights=channel_weights, device=device, likelihood_factory=ViconNetworkLikelihood,
            likelihood_options=likelihood_options,
        )
    if os.environ.get("SBPQ_FP_PDE_SCALE") == "1":
        from SBPQ.pde_scaling import apply_fp_pde_scaling
        apply_fp_pde_scaling(trainer, batches, outputs, destination, "vicon")
    resume_metadata = {"protocol": "safe-svd-vicon-sbpq-v1", "preparation_identity": fingerprint(preparation_identity)}
    if args.resume:
        _, resume_path = resolve_resume(args.resume, "sbpq")
        if resume_path:
            trainer.load(resume_path, expected_metadata=resume_metadata)
    if args.total_steps < len(batches):
        progress_write(f"[INFO] {len(batches)} calibration batches; {args.total_steps} optimization steps use a prefix. "
                       "Sensitivity uses every selected batch.")
    with phase("optimization"):
        trainer.optimize(args.total_steps, checkpoint_path=checkpoint, save_every=args.save_every,
                         checkpoint_metadata={**resume_metadata, "target_total_steps": args.total_steps})
    trainer.save(destination / "sbpq_trainer_state.pt", metadata=resume_metadata)
    (destination / "history.json").write_text(json.dumps(trainer.history, indent=2) + "\n")
    steps = {name: value.detach().cpu().clone() for name, value in trainer.get_step_sizes().items()}
    average = trainer.calculate_average_bitwidth(parameter_weighted=True)
    with phase("materialization"), torch.no_grad():
        for name, layer in layers.items():
            step = steps[name].to(layer.weight).reshape(-1, 1).clamp_min(1e-12)
            layer.weight.copy_(torch.round(layer.weight / step) * step)
    details = {
        "method": "sbpq", "model_family": "vicon", "weight_only": True, "activation_bits": 32,
        "representation": "materialized_float_fake_quantized_weights", "packed_integer_weights": False,
        "scope": "pre_proj, post_proj and all encoder Q/K/V/out/MLP Linears", "layer_names": list(layers),
        "num_layers": len(layers), "num_blocks": len(blocks), "avg_weight_bits": average,
        "initial_bits": args.init_bits, "target_bits": args.target_bits,
        "calibration_samples": snapshot.samples, "calibration_batches": len(batches),
        "calibration_storage": "persistent_verified_disk", "sensitivity_batches": len(batches),
        "completed_steps": len(trainer.history), "optimization_unique_batches": min(len(trainer.history), len(batches)),
        "optimization_batch_schedule": "cyclic_category_source_order",
        "likelihood": ("masked_query_mc_log_mean_exp_supervised_base_loss"
                       if supervised else "masked_query_mc_log_mean_exp_output_sum_squared"),
        "precision_objective": "mc_base_loss" if supervised else "mc_fidelity",
        "mc_sobolev_weight": mc_sobolev_weight,
        "mc_sobolev_reference": "normalized_calibration_labels" if supervised and mc_sobolev_weight else None,
        "prior": "parameter_weighted_centered_block_beta", "sobolev_order": args.sobolev_order,
        "sobolev_orders": orders,
        "sobolev_units": "denormalized_physical_fields", "evaluated_test_data": False,
    }
    state = {"steps": steps, "ranges": prepared["ranges"], "sensitivity_raw": prepared["raw_sensitivity"],
             "layer_to_block": mapping, "history": list(trainer.history), "training_signature": trainer.training_signature}
    if supervised and getattr(args, "sbpq_sobolev_reference", "label") == "fp":
        details["mc_sobolev_reference"] = "clean_fp_predictions"
    if supervised and getattr(args, "sbpq_physical_relative", False):
        details["mc_sobolev_space"] = "valid_physical_channels_positive_derivatives_relative_to_labels"
    return QuantizationResult(model, details, state)

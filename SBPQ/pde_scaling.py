"""Fixed per-PDE likelihood multipliers estimated from FP training-calibration error."""
import math
from collections import defaultdict

import torch
from torch import nn

from quantization.checkpoints import atomic_json


class ScaledBatchLikelihood(nn.Module):
    def __init__(self, likelihood, factors):
        super().__init__()
        self.likelihood = likelihood
        self.factors = tuple(factors)

    def forward(self, step_sizes, batch_index):
        return self.factors[batch_index] * self.likelihood(step_sizes=step_sizes, batch_index=batch_index)


@torch.no_grad()
def apply_fp_pde_scaling(trainer, batches, clean, destination, model):
    totals, counts, categories = defaultdict(float), defaultdict(int), []
    for i in range(len(batches)):
        batch, output = batches[i], clean[i]
        cat = batch["category"]
        if model == "vicon":
            from SBPQ.vicon.sobolev import query_fields, valid_mask
            error = output - query_fields(batch["labels"], batch).to(output)
            mask = valid_mask(batch).expand_as(error)
            totals[cat] += (error.square() * mask).sum(dtype=torch.float64).item()
            counts[cat] += int(mask.sum(dtype=torch.float64).item())
        elif model == "mpp":
            error = output - batch["target"].to(output)
            totals[cat] += error.square().sum(dtype=torch.float64).item()
            counts[cat] += error.numel()
        else:
            raise ValueError(model)
        categories.append(cat)
    expected = {"NS2D","COMPRESSIBLE2D","EULER2D"} if model == "vicon" else {"incompNS","compNS","swe","diffre2d"}
    if set(counts) != expected or any(n <= 0 for n in counts.values()):
        raise ValueError(f"Incomplete FP calibration counts: {counts}")
    errors = {cat:totals[cat]/n for cat,n in counts.items()}
    if any(not math.isfinite(v) or v < 0 for v in errors.values()):
        raise ValueError(f"Invalid FP calibration error: {errors}")
    anchor = math.exp(sum(math.log(max(v,1e-12)) for v in errors.values())/len(errors))
    multipliers = {cat:max(1/32,min(32,anchor/max(v,1e-12))) for cat,v in errors.items()}
    record = dict(mode="inverse_fp_training_mse",counts=dict(counts),fp_mse=errors,geometric_mean=anchor,
                  clamp=[1/32,32],multipliers=multipliers,batch_categories=categories,
                  global_scale=trainer.likelihood_scale,
                  effective_scales={c:trainer.likelihood_scale*v for c,v in multipliers.items()})
    trainer.likelihood = ScaledBatchLikelihood(trainer.likelihood,[multipliers[c] for c in categories])
    trainer.training_signature["fp_pde_scaling"] = record
    atomic_json(record,destination/"fp_pde_scaling.json")
    return record

"""VICON query masks and physical-unit Sobolev sensitivity objective."""
import torch

from .physics import SOBOLEV_ORDERS


def query_fields(output, batch):
    return output[:, batch["min_ex"]:, :-1]



def valid_mask(batch):
    return ((batch["labels"][:, batch["min_ex"]:, -1:] == 0)
            * batch["channel_mask"][:, :, :-1]).float()



def masked_mean(error, mask):
    mask = mask.expand_as(error)
    return (error * mask).sum() / mask.sum().clamp_min(1)



def batch_sobolev_order(batch, maximum_order):
    return min(SOBOLEV_ORDERS[batch["category"]], maximum_order)


def supervised_energy(prediction, batch, mask, maximum_order, sobolev_weight, *,
                      derivative_reference=None, physical_relative=False):
    """SafeSVD's VICON training loss on normalized, valid query cells."""
    labels = query_fields(batch["labels"], batch)
    error = prediction - labels
    base = masked_mean(error.square(), mask)
    order = batch_sobolev_order(batch, maximum_order)
    if not sobolev_weight or not order:
        return base
    if order >= min(error.shape[-2:]):
        raise ValueError("VICON Sobolev order must be smaller than the output spatial dimensions")
    if derivative_reference is not None:
        error = prediction - derivative_reference
    if physical_relative:
        channels = [1, 2, 5] if batch["category"] == "NS2D" else [0, 1, 2, 3]
        scale = batch["std"][:, :, :-1]
        mask = mask.expand_as(error)[:, :, channels]
        def seminorm(field):
            terms = [(field, mask)]
            result = field.new_zeros(())
            for _ in range(order):
                derived = []
                for value, valid in terms:
                    for axis in (-1, -2):
                        length = value.shape[axis] - 1
                        next_mask = torch.minimum(valid.narrow(axis, 1, length), valid.narrow(axis, 0, length))
                        diff = value.diff(dim=axis) * 128
                        result = result + masked_mean(diff.abs(), next_mask)
                        derived.append((diff, next_mask))
                terms = derived
            return result
        # The GT denominator is identical in the teacher- and label-reference arms.
        numerator = seminorm((error * scale)[:, :, channels])
        denominator = seminorm((labels * scale)[:, :, channels]).clamp_min(1e-12)
        return base + sobolev_weight * numerator / denominator
    sobolev = error.new_zeros(())
    for axis in (-1, -2):
        derivative, valid = error, mask
        for _ in range(order):
            derivative = torch.diff(derivative, dim=axis)
            valid = torch.minimum(valid.narrow(axis, 1, valid.shape[axis] - 1),
                                  valid.narrow(axis, 0, valid.shape[axis] - 1))
            sobolev = sobolev + masked_mean(derivative.abs(), valid)
    return base + sobolev_weight * sobolev


def sensitivity_loss(output, batch, args):
    prediction = query_fields(output, batch)
    reference = query_fields(batch["labels"], batch)
    mask = valid_mask(batch)
    if not mask.any():
        raise ValueError("VICON sensitivity batch has no valid interior query cells")
    task = masked_mean((prediction - reference).square(), mask)
    # Restore physical units before comparing spatial derivatives. Match SBPQ:
    # all (dx,dy) of each total order, averaged within that order (including xy).
    error = (prediction - reference) * batch["std"][:, :, :-1]
    if args.sobolev_transpose:
        error, mask = error.transpose(-2, -1), mask.transpose(-2, -1)
    maximum_order = batch_sobolev_order(batch, args.sobolev_order)
    if maximum_order >= min(error.shape[-2:]):
        raise ValueError("VICON Sobolev order must be smaller than the output spatial dimensions")
    weights = args.sobolev_order_weights
    if isinstance(weights, (int, float)):
        weights = [weights] * (maximum_order + 1)
    sobolev = error.new_zeros(())
    for order in range(maximum_order + 1):
        order_loss = error.new_zeros(())
        for x_order in range(order + 1):
            derivative, current_mask = error, mask
            for axis, count in ((-1, x_order), (-2, order - x_order)):
                for _ in range(count):
                    derivative = torch.diff(derivative, dim=axis)
                    current_mask = torch.minimum(current_mask.narrow(axis, 1, current_mask.shape[axis] - 1),
                                                 current_mask.narrow(axis, 0, current_mask.shape[axis] - 1))
            discrepancy = derivative.abs() if args.sobolev_norm == "l1" else derivative.square()
            order_loss = order_loss + masked_mean(discrepancy, current_mask)
        sobolev = sobolev + weights[order] * order_loss / (order + 1)
    return args.task_loss_weight * task + args.sobolev_loss_weight * sobolev


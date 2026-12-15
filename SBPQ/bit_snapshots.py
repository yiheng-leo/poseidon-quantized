"""Capture SBPQ step sizes in average-bit bands and export standalone Poseidon models."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch

from quantization.checkpoints import atomic_json
from quantization.progress import progress, progress_write
from SBPQ.resume import atomic_save, fingerprint
from SBPQ.step_sizes import effective_bitwidth_from_step_size


BAND_WIDTH = 0.1


def validate_snapshot_options(args):
    try:
        targets = [int(value) for value in args.snapshot_bits.split(',')]
    except ValueError as error:
        raise ValueError('--snapshot_bits must be comma-separated integers') from error
    if len(set(targets)) != len(targets):
        raise ValueError('--snapshot_bits must contain distinct targets')
    if any(target - BAND_WIDTH < args.minimum_bits or target > args.maximum_bits for target in targets):
        raise ValueError('Snapshot bit bands must lie within the configured bit bounds')
    if args.snapshots_per_bit < 1:
        raise ValueError('--snapshots_per_bit must be positive')
    args.snapshot_bits = ','.join(str(target) for target in sorted(targets, reverse=True))


class BitSnapshots:
    def __init__(self, directory, targets, count, restored_step=0):
        self.directory = Path(directory)
        self.targets = targets
        self.count = count
        self.pending = {}
        self.saved = {}
        self.previous = None
        width = BAND_WIDTH / count
        for target in targets:
            for slot in range(1, count + 1):
                key = (target, slot)
                path = self.directory / f'bit{target}-candidate-{slot:02}.pt'
                if path.is_file():
                    snapshot = torch.load(path, map_location='cpu', weights_only=True)
                    if snapshot['record']['source_steps'][-1] <= restored_step:
                        self.saved[key] = snapshot['record']
                        continue
                self.pending[key] = (path, target - slot * width, target - (slot - 1) * width)

    def __call__(self, step, average_bits, step_sizes):
        if not self.pending:
            return
        current = {name: value.detach().to('cpu', copy=True) for name, value in step_sizes.items()}
        for key, (path, lower, upper) in list(self.pending.items()):
            if lower < average_bits <= upper or (key[1] == self.count and average_bits == lower):
                sizes = current
                record = {'source_steps': [step], 'source_average_bits': [average_bits],
                          'interpolation_fraction': None}
            elif self.previous is not None and self.previous[1] > upper and average_bits <= lower:
                previous_step, previous_bits, previous_sizes = self.previous
                # Mean bits are affine in log step sizes, so each skipped slot gets
                # its midpoint using interpolation between consecutive iterates.
                midpoint = (lower + upper) / 2
                fraction = (previous_bits - midpoint) / (previous_bits - average_bits)
                sizes = {name: previous_sizes[name].log().lerp(value.log(), fraction).exp()
                         for name, value in current.items()}
                record = {'source_steps': [previous_step, step],
                          'source_average_bits': [previous_bits, average_bits],
                          'interpolation_fraction': fraction}
            else:
                continue
            target, slot = key
            record.update(target_bits=target, slot=slot, file=path.name, interval=[lower, upper])
            atomic_save({'record': record, 'steps': sizes}, path)
            progress_write(f'SBPQ bit snapshot {path.name} from steps {record["source_steps"]}')
            self.saved[key] = record
            del self.pending[key]
        self.previous = (step, average_bits, current) if self.pending else None

    def write_manifest(self):
        atomic_json({
            'targets': self.targets, 'snapshots_per_bit': self.count,
            'snapshots': [self.saved[key] for key in sorted(self.saved, key=lambda k: (-k[0], k[1]))],
            'missing': [{'target_bits': target, 'slot': slot} for target, slot in self.pending],
        }, self.directory / 'manifest.json')


@torch.no_grad()
def materialize_weights(layers, steps, original_weights=None):
    """Apply the same rounding grid as the ordinary SBPQ artifact export."""
    for name, layer in progress(layers.items(), desc='SBPQ materialize weights', unit='layer'):
        weight = layer.weight if original_weights is None else original_weights[name]
        step = steps[name].to(device=weight.device, dtype=weight.dtype).reshape(-1, 1).clamp_min(1e-12)
        layer.weight.copy_(torch.round(weight / step) * step)


def export_models(run):
    from quantization.artifacts import save_quantized_artifact
    from quantization.common import QuantizationResult
    from quantization.runner import _load_model

    run = Path(run)
    state = json.loads((run / 'run_state.json').read_text())
    if state != {'status': 'completed', 'method': 'sbpq'}:
        raise ValueError(f'Expected a completed SBPQ run: {run}')
    metadata = json.loads((run / 'metadata.json').read_text())
    index_path = run / metadata['quantization']['bit_snapshot_manifest']
    index = json.loads(index_path.read_text())
    if not index['snapshots']:
        raise ValueError(f'No snapshot intervals were visited: {index_path}')
    prepared = torch.load(run / 'sbpq_preparation.pt', map_location='cpu', weights_only=True)
    model = _load_model(metadata['source_model_path'], torch.device('cpu'))
    if fingerprint(model.state_dict()) != prepared['identity']['model']:
        raise ValueError('The FP checkpoint no longer matches the snapshot training run')
    modules = dict(model.named_modules())
    ranges = prepared['ranges']
    layers = {name: modules[name] for name in ranges}
    original_weights = {name: layer.weight.detach().clone() for name, layer in layers.items()}
    total_weights = sum(layer.weight.numel() for layer in layers.values())
    exported = []
    for record in index['snapshots']:
        snapshot = torch.load(index_path.parent / record['file'], map_location='cpu', weights_only=True)
        steps = snapshot['steps']
        if snapshot['record'] != record or steps.keys() != layers.keys():
            raise ValueError(f'Snapshot does not match its manifest: {record["file"]}')
        average = sum(
            float(effective_bitwidth_from_step_size(ranges[name]['weight_ranges'], steps[name]).sum())
            * layer.in_features for name, layer in layers.items()
        ) / total_weights
        lower, upper = record['interval']
        if not lower - 1e-5 <= average <= upper + 1e-5:
            raise ValueError(f'Snapshot mean {average:.8g} is outside [{lower}, {upper}]: {record["file"]}')
        path = run / 'snapshot-models' / f'bit{record["target_bits"]}' / f'candidate-{record["slot"]:02}'
        digest = fingerprint(snapshot)
        artifact_metadata = path / 'metadata.json'
        existing = json.loads(artifact_metadata.read_text()) if artifact_metadata.is_file() else {}
        if existing.get('snapshot_sha256') != digest or not (path / 'compressed_model.pt').is_file():
            materialize_weights(layers, steps, original_weights)
            quantization = {**metadata['quantization'], 'avg_weight_bits': average,
                            'completed_steps': record['source_steps'][-1]}
            provenance = {key: metadata[key] for key in ('method', 'settings', 'source_model_path', 'calibration')}
            save_quantized_artifact(QuantizationResult(model, quantization, {'steps': steps}), path,
                                    {**provenance, 'snapshot': record, 'snapshot_sha256': digest}, overwrite=True)
        exported.append({**record, 'avg_weight_bits': average, 'model': str(path)})
    manifest = {**index, 'snapshots': exported}
    atomic_json(manifest, run / 'snapshot-models' / 'manifest.json')
    return manifest


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('run', type=Path, help='Completed Poseidon SBPQ experiment directory')
    args = parser.parse_args()
    print(json.dumps(export_models(args.run), indent=2, allow_nan=False))


if __name__ == '__main__':
    main()

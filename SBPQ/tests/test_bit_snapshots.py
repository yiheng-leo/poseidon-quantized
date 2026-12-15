import json

import pytest
import torch

from SBPQ.bit_snapshots import BitSnapshots, export_models
from SBPQ.resume import fingerprint
from quantization.artifacts import load_quantized_artifact


def sizes(bits):
    return {'0': torch.full((2,), 2 ** -bits)}


def test_skipped_slots_and_real_iterates(tmp_path):
    capture = BitSnapshots(tmp_path, [8, 7], 3)
    for step, bits in enumerate((9.0, 7.92, 6.98, 6.92)):
        capture(step, bits, sizes(bits))
    capture.write_manifest()
    manifest = json.loads((tmp_path / 'manifest.json').read_text())
    assert not manifest['missing']
    assert len(manifest['snapshots']) == 6
    for record in manifest['snapshots']:
        state = torch.load(tmp_path / record['file'], weights_only=True)
        average = float(-state['steps']['0'].log2().mean())
        lower, upper = record['interval']
        if record['interpolation_fraction'] is None:
            assert average == pytest.approx(record['source_average_bits'][0])
        else:
            assert average == pytest.approx((lower + upper) / 2)
    assert [len(record['source_steps']) for record in manifest['snapshots']] == [2, 2, 1, 1, 2, 1]


def test_restart_ignores_snapshots_past_checkpoint(tmp_path):
    capture = BitSnapshots(tmp_path, [4], 3)
    capture(0, 4.1, sizes(4.1))
    capture(1, 3.99, sizes(3.99))
    capture(2, 3.92, sizes(3.92))
    restarted = BitSnapshots(tmp_path, [4], 3, restored_step=1)
    restarted(1, 3.99, sizes(3.99))
    restarted.write_manifest()
    index = json.loads((tmp_path / 'manifest.json').read_text())
    assert [record['slot'] for record in index['snapshots']] == [1]
    assert [record['slot'] for record in index['missing']] == [2, 3]


def test_export_uses_original_fp_weights_for_each_snapshot(tmp_path):
    source = torch.nn.Sequential(torch.nn.Linear(2, 2, bias=False))
    with torch.no_grad():
        source[0].weight.copy_(torch.tensor([[0.241, 0.164], [-0.184, -0.191]]))
    fp_path = tmp_path / 'source.pt'
    torch.save(source, fp_path)
    run = tmp_path / 'run'
    capture = BitSnapshots(run / 'bit-snapshots', [4, 3], 2)
    capture(0, 4.1, sizes(4.1))
    capture(1, 2.89, sizes(2.89))
    capture.write_manifest()
    torch.save({'identity': {'model': fingerprint(source.state_dict())},
                'ranges': {'0': {'weight_ranges': torch.ones(2)}}}, run / 'sbpq_preparation.pt')
    (run / 'run_state.json').write_text(json.dumps({'status': 'completed', 'method': 'sbpq'}))
    quantization = {'bit_snapshot_manifest': 'bit-snapshots/manifest.json'}
    metadata = {'method': 'sbpq', 'settings': {}, 'calibration': {}, 'source_model_path': str(fp_path),
                'quantization': quantization}
    (run / 'metadata.json').write_text(json.dumps(metadata))

    exported = export_models(run)
    assert len(exported['snapshots']) == 4
    for snapshot in exported['snapshots']:
        model, artifact = load_quantized_artifact(snapshot['model'])
        state = torch.load(run / 'bit-snapshots' / snapshot['file'], weights_only=True)
        step = state['steps']['0'].reshape(-1, 1)
        torch.testing.assert_close(model[0].weight, torch.round(source[0].weight / step) * step)
        assert artifact['quantization']['avg_weight_bits'] == snapshot['avg_weight_bits']
    assert export_models(run) == exported

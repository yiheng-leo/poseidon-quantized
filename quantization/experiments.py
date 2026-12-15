"""Stable experiment names and immutable effective configurations."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
import re
import shutil
from tempfile import TemporaryDirectory

from SBPQ.poseidon.likelihood_scaling import FP_BASE_LOSS_SCALE_FILE, NS_PWC_FP_BASE_LOSS_MODE

from .checkpoints import RESUMABLE, atomic_json, resolve_resume
from .paths import default_artifact_path, poseidon_run_name, uses_poseidon_paths

# Operational switches may change on resume; the numerical experiment may not.
_OPERATIONAL = {'config', 'save_path', 'output_root', 'resume', 'overwrite', 'keep_work_dir',
                'save_every', 'profile_interval'}


def effective_settings(args):
    values = {key: value for key, value in vars(args).items()
              if key not in _OPERATIONAL and not key.startswith('_')}
    values.pop('variant', None)  # method already resolves the variant uniquely.
    if not values.get('early_stop'):
        values.pop('early_stop', None)
    if values.get('precision_objective') == 'mc_fidelity':
        values.pop('precision_objective')
    if not values.get('snapshot_bits'):
        values.pop('snapshot_bits', None)
        values.pop('snapshots_per_bit', None)
    if values.get('model_type', 'poseidon') == 'poseidon':
        # New model-routing options do not invalidate existing Poseidon resumes.
        for key in ('model_type', 'calibration_num', 'config_dir', 'config_name',
                    'config_override', 'vicon_file_order'):
            values.pop(key, None)
    for key in ('model_path', 'data_path'):
        if values.get(key):
            values[key] = str(Path(values[key]).expanduser().resolve())
    return json.loads(json.dumps(values, sort_keys=True, allow_nan=False))


def config_digest(settings):
    return hashlib.sha256(json.dumps(settings, sort_keys=True, separators=(',', ':'),
                                     allow_nan=False).encode()).hexdigest()


def token(value):
    if isinstance(value, float):
        value = format(value, '.8g')
    if isinstance(value, (list, tuple)):
        value = '-'.join(token(item) for item in value)
    return re.sub(r'[^a-zA-Z0-9.-]+', '-', str(value)).replace('.', 'p').replace('-', 'm')


def run_name(args):
    if uses_poseidon_paths(args):
        return poseidon_run_name(args)
    common = (f'traj{args.traj_num}_{"rnd" if args.random_calibration == "y" else "fix"}'
              f'_cs{args.calibration_seed}_ft{args.final_time}_tb{args.time_back}'
              f'_bs{args.batch_size}_s{args.seed}')
    if getattr(args, 'model_type', 'poseidon') == 'vicon':
        common = (f'vicon_cali{args.calibration_num}_cs{args.calibration_seed}'
                  f'_bs{args.batch_size}_nw{args.num_workers}_{args.random_calibration}_s{args.seed}')
    if args.method == 'sbpq':
        parameters = (f'i{args.init_bits}_t{token(args.target_bits)}_k{token(args.beta_kappa)}'
                      f'_d{token(args.delta_bits)}_mc{args.mc_samples}_eta{token(args.eta)}'
                      f'_lr{token(args.learning_rate)}_ps{token(args.prior_scale)}'
                      f'_so{args.sobolev_order}_sw{token(args.sobolev_order_weights)}'
                      f'_steps{args.total_steps}')
    elif args.method == 'brecq':
        parameters = (f'w{args.weight_bits}a{args.activation_bits}_recbs{args.rec_batchsize}'
                      f'_iter{args.reconstruction_iterations}_lr{token(args.reconstruction_lr)}')
    else:
        parameters = (f'i{args.init_bits}_t{token(args.target_bits)}_ep{args.epochs}'
                      f'_mc{args.mc_samples}_eta{token(args.eta)}_lr{token(args.learning_rate)}')
    readable = f'{args.method}_{parameters}_{common}'
    return readable[:200] + '_cfg-' + config_digest(effective_settings(args))[:20]


def resolve_output(args):
    args._sbpq_extension = None
    if args.resume and args.method in RESUMABLE:
        source, checkpoint = resolve_resume(args.resume, args.method)
        directory = source
        if args.method == 'sbpq' and args.save_path is not None:
            directory = Path(args.save_path).expanduser().resolve()
            if directory != source:
                args._sbpq_extension = (source, checkpoint)
        args.save_path = str(directory)
    elif uses_poseidon_paths(args):
        if not hasattr(args, '_requested_save_path'):
            args._requested_save_path = args.save_path
        if args._requested_save_path is not None:
            args.save_path = str(Path(args._requested_save_path).expanduser())
        elif args.output_root:
            args.save_path = str(Path(args.output_root).expanduser() / run_name(args))
        else:
            args.save_path = str(default_artifact_path(args))
    elif args.method in RESUMABLE:
        if not hasattr(args, '_requested_output_root'):
            args._requested_output_root = (args.output_root or args.save_path or
                                          str(Path('quantization_artifacts') / args.model_name / args.dataset))
        args.save_path = str(Path(args._requested_output_root) / run_name(args))
    else:
        return
    args._experiment_settings = effective_settings(args)
    args._experiment_id = config_digest(args._experiment_settings)


def register_experiment(args):
    directory = Path(args.save_path)
    path = directory / 'experiment.json'
    settings = effective_settings(args)
    extension = getattr(args, '_sbpq_extension', None)
    if path.exists() and extension is None:
        saved = json.loads(path.read_text())
        if saved['settings'] != settings:
            changed = sorted(key for key in saved['settings'].keys() | settings.keys()
                             if saved['settings'].get(key) != settings.get(key))
            raise ValueError(f'Experiment hyperparameters changed: {changed}; use a new run directory')
        if not args.resume and not args.overwrite:
            raise FileExistsError(f'Experiment exists: {directory}; use --resume or --overwrite')
        return saved
    from datetime import datetime, timezone
    saved = {'schema_version': 2, 'method': args.method, 'run_name': directory.name,
             'config_sha256': config_digest(settings), 'settings': settings,
             'created_at_utc': datetime.now(timezone.utc).isoformat(),
             'legacy_resume': bool(args.resume) and extension is None}
    if extension is None:
        atomic_json(saved, path)
    else:
        _stage_sbpq_extension(directory, saved, *extension)
    return saved


def _stage_sbpq_extension(directory, manifest, source, checkpoint):
    source_manifest = source / 'experiment.json'
    if checkpoint is None or not source_manifest.is_file():
        raise ValueError('SBPQ extension requires a source experiment.json and optimizer checkpoint')
    if directory.is_relative_to(source) or source.is_relative_to(directory):
        raise ValueError('SBPQ extension requires a new directory outside the source experiment')
    if directory.exists():
        raise FileExistsError(f'SBPQ extension output already exists: {directory}; resume that directory instead')

    source_settings = json.loads(source_manifest.read_text())['settings']
    settings = manifest['settings']
    changed = sorted(key for key in (source_settings.keys() | settings.keys()) - {'total_steps'}
                     if source_settings.get(key) != settings.get(key))
    if changed:
        raise ValueError(f'SBPQ extension can only change total_steps; other settings changed: {changed}')
    source_steps = source_settings['total_steps']
    if settings['total_steps'] <= source_steps:
        raise ValueError(f'SBPQ extension total_steps must be greater than {source_steps}')

    import torch

    directory.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix='.sbpq-extension-', dir=directory.parent) as temporary:
        staged = Path(temporary) / 'run'
        staged.mkdir()
        staged_checkpoint = staged / 'sbpq_checkpoint.pt'
        shutil.copyfile(checkpoint, staged_checkpoint)
        state = torch.load(staged_checkpoint, map_location='cpu', weights_only=True)
        if (state.get('completed_steps') != source_steps or len(state.get('history', ())) != source_steps
                or not all(key in state for key in ('training_signature', 'optimizer_state_dict', 'rng_state'))):
            raise ValueError(f'SBPQ extension requires a full optimizer checkpoint at step {source_steps}: {checkpoint}')
        preparation = source / 'sbpq_preparation.pt'
        if preparation.is_file():
            shutil.copyfile(preparation, staged / preparation.name)
        precision_calibration = source / 'sbpq_relative_base_loss_calibration.json'
        if settings.get('precision_objective') == 'relative_base_loss' and precision_calibration.is_file():
            shutil.copyfile(precision_calibration, staged / precision_calibration.name)
        scale_calibration = source / FP_BASE_LOSS_SCALE_FILE
        if settings.get('likelihood_scale') == NS_PWC_FP_BASE_LOSS_MODE and scale_calibration.is_file():
            shutil.copyfile(scale_calibration, staged / scale_calibration.name)
        snapshots = source / 'bit-snapshots'
        if settings.get('snapshot_bits') and snapshots.is_dir():
            shutil.copytree(snapshots, staged / snapshots.name)
        manifest['extended_from'] = {'checkpoint': str(checkpoint), 'total_steps': source_steps}
        atomic_json(manifest, staged / 'experiment.json')
        # Claim the new output before publishing the complete, resumable directory.
        directory.mkdir()
        try:
            staged.rename(directory)
        except BaseException:
            directory.rmdir()
            raise


def resume_defaults(path, method=None):
    directory, _ = resolve_resume(path, method)
    manifest = directory / 'experiment.json'
    if manifest.is_file():
        return json.loads(manifest.read_text())['settings']
    legacy = directory / 'metadata.json'
    if legacy.is_file():
        return json.loads(legacy.read_text()).get('settings', {})
    return {}

#%%
#! /usr/bin/env python3
import atexit
import datetime
import json
import os
import platform
from argparse import ArgumentParser
from pathlib import Path

import torch
from torch.utils.data import ConcatDataset, DataLoader, WeightedRandomSampler

import sys
sys.path.append(str(Path(__file__).resolve().parents[1]))
from data_utils.load_data_scene_seg import SceneSegTorchDataset
from training.scene_seg_trainer import SceneSegTrainer


class _TeeStream:
    def __init__(self, *streams):
        self.streams = streams

    def write(self, data):
        for stream in self.streams:
            stream.write(data)
        return len(data)

    def flush(self):
        for stream in self.streams:
            stream.flush()

    def isatty(self):
        return any(getattr(stream, 'isatty', lambda: False)() for stream in self.streams)

    @property
    def encoding(self):
        return getattr(self.streams[0], 'encoding', 'utf-8')


def _start_file_logging(log_path):
    log_path = os.path.abspath(log_path)
    os.makedirs(os.path.dirname(log_path), exist_ok=True)

    log_file = open(log_path, 'a', encoding='utf-8', buffering=1)
    original_stdout = sys.stdout
    original_stderr = sys.stderr
    sys.stdout = _TeeStream(original_stdout, log_file)
    sys.stderr = _TeeStream(original_stderr, log_file)

    def cleanup():
        try:
            sys.stdout.flush()
            sys.stderr.flush()
        finally:
            sys.stdout = original_stdout
            sys.stderr = original_stderr
            log_file.close()

    atexit.register(cleanup)
    return log_path


def _log_run_header(args, log_path):
    print('=' * 80)
    print('SceneSeg training run started:', datetime.datetime.now().isoformat(timespec='seconds'))
    print('Command argv:', sys.argv)
    print('Working directory:', os.getcwd())
    print('Python:', sys.version.replace('\n', ' '))
    print('Platform:', platform.platform())
    print('PyTorch:', torch.__version__)
    print('CUDA available:', torch.cuda.is_available())
    if torch.cuda.is_available():
        print('CUDA device count:', torch.cuda.device_count())
        print('CUDA current device:', torch.cuda.current_device())
        print('CUDA device name:', torch.cuda.get_device_name(torch.cuda.current_device()))
    print('File log:', log_path if log_path else 'disabled')
    print('Arguments:', vars(args))
    print('=' * 80)


def _cuda_memory_stats():
    if not torch.cuda.is_available():
        return None
    device = torch.cuda.current_device()
    return {
        'allocated_mb': torch.cuda.memory_allocated(device) / (1024 ** 2),
        'reserved_mb': torch.cuda.memory_reserved(device) / (1024 ** 2),
        'max_allocated_mb': torch.cuda.max_memory_allocated(device) / (1024 ** 2),
        'max_reserved_mb': torch.cuda.max_memory_reserved(device) / (1024 ** 2),
    }


def _log_cuda_memory(label):
    stats = _cuda_memory_stats()
    if stats is None:
        return
    print(
        f"CUDA memory [{label}]: "
        f"allocated={stats['allocated_mb']:.1f} MiB, "
        f"reserved={stats['reserved_mb']:.1f} MiB, "
        f"max_allocated={stats['max_allocated_mb']:.1f} MiB, "
        f"max_reserved={stats['max_reserved_mb']:.1f} MiB"
    )


def _dataset_paths(root):
    root_path = Path(root).expanduser()
    return {
        'ACDC': (root_path / 'ACDC' / 'gt_masks', root_path / 'ACDC' / 'images'),
        'IDDAW': (root_path / 'IDDAW' / 'gt_masks', root_path / 'IDDAW' / 'images'),
        'MUSES': (root_path / 'MUSES' / 'gt_masks', root_path / 'MUSES' / 'images'),
        'MAPILLARY': (
            root_path / 'Mapillary_Vistas' / 'gt_masks',
            root_path / 'Mapillary_Vistas' / 'images',
        ),
        'COMMA10K': (root_path / 'comma10k' / 'gt_masks', root_path / 'comma10k' / 'images'),
    }


def _build_datasets(root):
    train_sets = []
    val_sets = {}
    train_sample_counts = {}
    val_sample_counts = {}
    total_train_samples = 0
    total_val_samples = 0

    for dataset_name, (labels_path, images_path) in _dataset_paths(root).items():
        train_ds = SceneSegTorchDataset(
            labels_path,
            images_path,
            dataset_name,
            split='train',
            apply_augmentations=True,
        )
        val_ds = SceneSegTorchDataset(
            labels_path,
            images_path,
            dataset_name,
            split='val',
            apply_augmentations=False,
        )
        train_sets.append(train_ds)
        val_sets[dataset_name] = val_ds

        train_count = len(train_ds)
        val_count = len(val_ds)
        train_sample_counts[dataset_name] = train_count
        val_sample_counts[dataset_name] = val_count
        total_train_samples += train_count
        total_val_samples += val_count

    train_dataset = ConcatDataset(train_sets)
    return (
        train_dataset,
        val_sets,
        train_sample_counts,
        val_sample_counts,
        total_train_samples,
        total_val_samples,
    )


def _build_dataset_balanced_sampler(concat_dataset):
    sample_weights = []
    for dataset in concat_dataset.datasets:
        if len(dataset) == 0:
            continue
        sample_weights.extend([1.0 / len(dataset)] * len(dataset))

    return WeightedRandomSampler(
        weights=torch.as_tensor(sample_weights, dtype=torch.double),
        num_samples=len(sample_weights),
        replacement=True,
    )


def _empty_metric_totals():
    return {
        'overall': 0.0,
        'bg': 0.0,
        'fg': 0.0,
        'rd': 0.0,
        'fg_tp': 0.0,
        'fg_pred_pixels': 0.0,
        'fg_gt_pixels': 0.0,
        'pixel_correct': 0.0,
        'pixel_total': 0.0,
    }


def _finalize_metrics(metric_totals, sample_count):
    overall = metric_totals['overall'] / sample_count
    bg = metric_totals['bg'] / sample_count
    fg = metric_totals['fg'] / sample_count
    rd = metric_totals['rd'] / sample_count
    return {
        'overall': overall,
        'bg': bg,
        'fg': fg,
        'rd': rd,
        'class_average': (bg + fg + rd) / 3.0,
        'fg_precision': metric_totals['fg_tp'] / max(metric_totals['fg_pred_pixels'], 1.0),
        'fg_recall': metric_totals['fg_tp'] / max(metric_totals['fg_gt_pixels'], 1.0),
        'pixel_accuracy': metric_totals['pixel_correct'] / max(metric_totals['pixel_total'], 1.0),
    }


def _evaluate_validation_loader(trainer, val_loader):
    metric_totals = _empty_metric_totals()
    sample_count = 0

    for val_batch in val_loader:
        batch_metrics = trainer.validate_batch(val_batch)
        current_batch_size = val_batch['image'].shape[0]
        sample_count += current_batch_size
        for key in metric_totals:
            metric_totals[key] += batch_metrics[key]

    return metric_totals, sample_count


def _log_validation_metrics(trainer, metrics, tag_prefix):
    trainer.log_iou(
        trainer.global_step,
        metrics['overall'],
        metrics['bg'],
        metrics['fg'],
        metrics['rd'],
        metrics['class_average'],
        metrics['fg_precision'],
        metrics['fg_recall'],
        metrics['pixel_accuracy'],
        tag_prefix=tag_prefix,
    )


def _write_metrics_json(
    metrics_path,
    trainer,
    epoch,
    current_metrics,
    per_domain_metrics,
    sampling_config,
    loader_config,
):
    payload = {
        'last_validation': {
            'epoch': epoch,
            'global_step': trainer.global_step,
            'samples': int(current_metrics['samples']),
            'overall': float(current_metrics['overall']),
            'background': float(current_metrics['bg']),
            'foreground': float(current_metrics['fg']),
            'road': float(current_metrics['rd']),
            'class_average': float(current_metrics['class_average']),
            'foreground_precision': float(current_metrics['fg_precision']),
            'foreground_recall': float(current_metrics['fg_recall']),
            'pixel_accuracy': float(current_metrics['pixel_accuracy']),
        },
        'per_domain_validation': {
            dataset_name: {
                'samples': int(metrics['samples']),
                'overall': float(metrics['overall']),
                'background': float(metrics['bg']),
                'foreground': float(metrics['fg']),
                'road': float(metrics['rd']),
                'class_average': float(metrics['class_average']),
                'foreground_precision': float(metrics['fg_precision']),
                'foreground_recall': float(metrics['fg_recall']),
                'pixel_accuracy': float(metrics['pixel_accuracy']),
            }
            for dataset_name, metrics in per_domain_metrics.items()
        },
        'best_overall': {
            'value': float(trainer.best_val_iou),
            'global_step': trainer.best_overall_step,
            'weights': 'best_overall.pth',
            'resume_checkpoint': 'best_overall_resume.pth',
        },
        'best_foreground': {
            'value': float(trainer.best_val_fg_iou),
            'global_step': trainer.best_foreground_step,
            'weights': 'best_foreground.pth',
            'resume_checkpoint': 'best_foreground_resume.pth',
        },
        'latest_epoch_checkpoint': {
            'weights': 'latest_epoch.pth',
            'resume_checkpoint': 'latest_epoch_resume.pth',
        },
        'loss_config': {
            'loss_type': trainer.loss_type,
            'dice_weight': trainer.dice_weight,
            'foreground_dice_weight': trainer.foreground_dice_weight,
            'focal_gamma': trainer.focal_gamma,
            'class_weight_max': trainer.class_weight_max,
            'debug_loss_checks': trainer.debug_loss_checks,
        },
        'sampling_config': sampling_config,
        'loader_config': loader_config,
    }

    with open(metrics_path, 'w', encoding='utf-8') as metrics_file:
        json.dump(payload, metrics_file, indent=2)
        metrics_file.write('\n')


def main():
    parser = ArgumentParser()
    parser.add_argument('-s', '--model_save_root_path', dest='model_save_root_path', required=True,
                        help='root path where SceneSeg checkpoints should be saved')
    parser.add_argument('-r', '--root', dest='root', required=True,
                        help='root path to folder where training data is stored')
    parser.add_argument('-c', '--checkpoint_path', dest='checkpoint_path', default='',
                        help='optional path to a .pth checkpoint for resume or fine-tune')
    parser.add_argument('--batch-size', dest='batch_size', type=int, default=4,
                        help='physical batch size on device')
    parser.add_argument('--grad-accum-steps', dest='grad_accum_steps', type=int, default=1,
                        help='number of gradient accumulation steps')
    parser.add_argument('--num-workers', dest='num_workers', type=int, default=4,
                        help='training DataLoader worker processes')
    parser.add_argument('--val-num-workers', dest='val_num_workers', type=int, default=0,
                        help='validation DataLoader worker processes; 0 avoids extra worker memory spikes')
    parser.add_argument('--val-batch-size', dest='val_batch_size', type=int, default=0,
                        help='validation batch size; defaults to --batch-size when <=0')
    parser.add_argument('--num-epochs', dest='num_epochs', type=int, default=10,
                        help='total training epochs')
    parser.add_argument('--log-every', dest='log_every', type=int, default=250,
                        help='log training loss every N optimizer steps')
    parser.add_argument('--vis-every', dest='vis_every', type=int, default=1000,
                        help='log visualization every N optimizer steps; set <=0 to disable')
    parser.add_argument('--val-every', dest='val_every', type=int, default=8000,
                        help='run validation every N optimizer steps')
    parser.add_argument('--save-step-checkpoints', dest='save_step_checkpoints', action='store_true',
                        help='also save legacy iter_* checkpoints after each validation')
    parser.add_argument('--loss-type', dest='loss_type', default='weighted_ce_dice',
                        choices=['weighted_ce', 'weighted_ce_dice', 'weighted_focal', 'weighted_focal_dice'],
                        help='training loss; weighted_ce keeps the previous behavior')
    parser.add_argument('--dice-weight', dest='dice_weight', type=float, default=0.5,
                        help='weight applied to Dice loss when using a *_dice loss type')
    parser.add_argument('--foreground-dice-weight', dest='foreground_dice_weight', type=float, default=2.0,
                        help='class weight for foreground inside Dice loss')
    parser.add_argument('--focal-gamma', dest='focal_gamma', type=float, default=2.0,
                        help='gamma parameter for focal loss')
    parser.add_argument('--class-weight-max', dest='class_weight_max', type=float, default=25.0,
                        help='cap per-image CE class weights; set <=0 to disable capping')
    parser.add_argument('--sampling-strategy', dest='sampling_strategy', default='dataset_balanced',
                        choices=['dataset_balanced', 'sample_proportional'],
                        help='dataset_balanced gives each dataset equal expected sampling mass per epoch')
    parser.add_argument('--log-file', dest='log_file', default='',
                        help='file that receives a copy of stdout/stderr; defaults to train.log in save root')
    parser.add_argument('--disable-file-log', dest='disable_file_log', action='store_true',
                        help='disable stdout/stderr file logging')
    parser.add_argument('--debug-loss-checks', dest='debug_loss_checks', action='store_true',
                        help='synchronize finite checks around loss tensors for short CUDA debugging runs')
    parser.add_argument('--disable-pin-memory', dest='disable_pin_memory', action='store_true',
                        help='disable pinned host memory in DataLoaders')
    parser.add_argument('--log-cuda-memory', dest='log_cuda_memory', action='store_true',
                        help='print CUDA allocated/reserved memory around validation and checkpoints')
    parser.add_argument('--empty-cache-after-validation', dest='empty_cache_after_validation', action='store_true',
                        help='call torch.cuda.empty_cache() after validation/checkpoint for memory debugging')
    args = parser.parse_args()

    root = args.root
    model_save_root_path = args.model_save_root_path
    os.makedirs(model_save_root_path, exist_ok=True)
    log_path = None
    if not args.disable_file_log:
        log_path = args.log_file or os.path.join(model_save_root_path, 'train.log')
        log_path = _start_file_logging(log_path)
    _log_run_header(args, log_path)

    (
        train_dataset,
        val_datasets,
        train_sample_counts,
        val_sample_counts,
        total_train_samples,
        total_val_samples,
    ) = _build_datasets(root)
    print(total_train_samples, ': total training samples')
    print(total_val_samples, ': total validation samples')
    print('Training samples by dataset:', train_sample_counts)
    print('Validation samples by dataset:', val_sample_counts)
    print('Sampling strategy:', args.sampling_strategy)

    pin_memory = torch.cuda.is_available() and not args.disable_pin_memory
    val_batch_size = args.val_batch_size if args.val_batch_size > 0 else args.batch_size
    print('Training DataLoader workers:', args.num_workers)
    print('Validation DataLoader workers:', args.val_num_workers)
    print('Training batch size:', args.batch_size)
    print('Validation batch size:', val_batch_size)
    print('Pin memory:', pin_memory)
    train_sampler = None
    shuffle_train = True
    if args.sampling_strategy == 'dataset_balanced':
        train_sampler = _build_dataset_balanced_sampler(train_dataset)
        shuffle_train = False

    train_loader = DataLoader(
        train_dataset,
        batch_size=args.batch_size,
        shuffle=shuffle_train,
        sampler=train_sampler,
        num_workers=args.num_workers,
        pin_memory=pin_memory,
        persistent_workers=args.num_workers > 0,
        drop_last=False,
    )
    val_loaders = {
        dataset_name: DataLoader(
            val_dataset,
            batch_size=val_batch_size,
            shuffle=False,
            num_workers=args.val_num_workers,
            pin_memory=pin_memory,
            persistent_workers=False,
            drop_last=False,
        )
        for dataset_name, val_dataset in val_datasets.items()
    }

    sampling_config = {
        'strategy': args.sampling_strategy,
        'train_sample_counts': train_sample_counts,
        'val_sample_counts': val_sample_counts,
        'epoch_num_samples': len(train_dataset),
    }
    loader_config = {
        'train_batch_size': args.batch_size,
        'val_batch_size': val_batch_size,
        'train_num_workers': args.num_workers,
        'val_num_workers': args.val_num_workers,
        'pin_memory': pin_memory,
        'persistent_train_workers': args.num_workers > 0,
        'persistent_val_workers': False,
        'visualization_every_steps': args.vis_every,
        'empty_cache_after_validation': args.empty_cache_after_validation,
        'save_step_checkpoints': args.save_step_checkpoints,
    }

    trainer = SceneSegTrainer(
        checkpoint_path=args.checkpoint_path,
        log_dir=os.path.join(model_save_root_path, 'runs'),
        loss_type=args.loss_type,
        dice_weight=args.dice_weight,
        foreground_dice_weight=args.foreground_dice_weight,
        focal_gamma=args.focal_gamma,
        class_weight_max=args.class_weight_max,
        debug_loss_checks=args.debug_loss_checks,
    )
    trainer.zero_grad()
    if args.log_cuda_memory:
        _log_cuda_memory('after trainer init')

    for epoch in range(trainer.start_epoch, args.num_epochs):
        trainer.set_train_mode()

        for batch_idx, batch in enumerate(train_loader):
            loss, preds, images, masks = trainer.train_batch(
                batch,
                grad_accum_steps=args.grad_accum_steps,
            )

            should_step = ((batch_idx + 1) % args.grad_accum_steps == 0) or ((batch_idx + 1) == len(train_loader))
            if not should_step:
                continue

            trainer.optimizer_step()
            trainer.global_step += 1

            if trainer.global_step % args.log_every == 0:
                trainer.log_loss(trainer.global_step, loss)

            if args.vis_every > 0 and trainer.global_step % args.vis_every == 0:
                trainer.save_visualization(
                    trainer.global_step,
                    images[0],
                    masks[0],
                    preds[0],
                )

            if trainer.global_step % args.val_every == 0:
                print('Validating')
                if args.log_cuda_memory:
                    _log_cuda_memory('before validation')
                trainer.set_eval_mode()

                aggregate_totals = _empty_metric_totals()
                aggregate_sample_count = 0
                per_domain_metrics = {}

                with torch.no_grad():
                    for dataset_name, val_loader in val_loaders.items():
                        domain_totals, domain_sample_count = _evaluate_validation_loader(trainer, val_loader)
                        domain_metrics = _finalize_metrics(domain_totals, domain_sample_count)
                        domain_metrics['samples'] = domain_sample_count
                        per_domain_metrics[dataset_name] = domain_metrics
                        _log_validation_metrics(
                            trainer,
                            domain_metrics,
                            tag_prefix=f'Val/{dataset_name}',
                        )

                        aggregate_sample_count += domain_sample_count
                        for key in aggregate_totals:
                            aggregate_totals[key] += domain_totals[key]

                aggregate_metrics = _finalize_metrics(aggregate_totals, aggregate_sample_count)
                _log_validation_metrics(trainer, aggregate_metrics, tag_prefix='Val')
                if args.log_cuda_memory:
                    _log_cuda_memory('after validation')
                improved_overall, improved_foreground = trainer.update_best_metrics(
                    aggregate_metrics['overall'],
                    aggregate_metrics['fg'],
                )
                aggregate_metrics['samples'] = aggregate_sample_count

                if args.save_step_checkpoints:
                    checkpoint_stem = os.path.join(
                        model_save_root_path,
                        f'iter_{trainer.global_step:07d}_epoch_{epoch + 1:02d}',
                    )
                    trainer.save_weights(checkpoint_stem + '.pth')
                    trainer.save_checkpoint(checkpoint_stem + '_resume.pth', epoch + 1)

                if improved_overall:
                    print('Saving best overall checkpoint')
                    trainer.save_weights(os.path.join(model_save_root_path, 'best_overall.pth'))
                    trainer.save_checkpoint(
                        os.path.join(model_save_root_path, 'best_overall_resume.pth'),
                        epoch + 1,
                    )

                if improved_foreground:
                    print('Saving best foreground checkpoint')
                    trainer.save_weights(os.path.join(model_save_root_path, 'best_foreground.pth'))
                    trainer.save_checkpoint(
                        os.path.join(model_save_root_path, 'best_foreground_resume.pth'),
                        epoch + 1,
                    )

                _write_metrics_json(
                    os.path.join(model_save_root_path, 'metrics.json'),
                    trainer,
                    epoch + 1,
                    aggregate_metrics,
                    per_domain_metrics,
                    sampling_config,
                    loader_config,
                )
                if args.log_cuda_memory:
                    _log_cuda_memory('after checkpoint')
                if args.empty_cache_after_validation and torch.cuda.is_available():
                    torch.cuda.empty_cache()
                    if args.log_cuda_memory:
                        _log_cuda_memory('after empty_cache')
                trainer.set_train_mode()

        print('Saving latest epoch checkpoint')
        trainer.save_weights(os.path.join(model_save_root_path, 'latest_epoch.pth'))
        trainer.save_checkpoint(os.path.join(model_save_root_path, 'latest_epoch_resume.pth'), epoch + 1)

    trainer.cleanup()
    print('SceneSeg training run completed:', datetime.datetime.now().isoformat(timespec='seconds'))


if __name__ == '__main__':
    main()
# %%

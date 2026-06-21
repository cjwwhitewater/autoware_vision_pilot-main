#%%
#! /usr/bin/env python3
from argparse import ArgumentParser
from pathlib import Path

import torch
from torch.utils.data import DataLoader

import sys
sys.path.append(str(Path(__file__).resolve().parents[1]))
from data_utils.load_data_scene_seg import SceneSegTorchDataset
from training.scene_seg_trainer import SceneSegTrainer


def _make_dataset(root, dataset_name, split):
    root_path = Path(root).expanduser()
    paths = {
        'ACDC': (root_path / 'ACDC' / 'gt_masks', root_path / 'ACDC' / 'images'),
        'BDD100K': (root_path / 'BDD100K' / 'gt_masks', root_path / 'BDD100K' / 'images'),
        'IDDAW': (root_path / 'IDDAW' / 'gt_masks', root_path / 'IDDAW' / 'images'),
        'MUSES': (root_path / 'MUSES' / 'gt_masks', root_path / 'MUSES' / 'images'),
        'MAPILLARY': (
            root_path / 'Mapillary_Vistas' / 'gt_masks',
            root_path / 'Mapillary_Vistas' / 'images',
        ),
        'COMMA10K': (root_path / 'comma10k' / 'gt_masks', root_path / 'comma10k' / 'images'),
    }
    labels_path, images_path = paths[dataset_name]
    return SceneSegTorchDataset(labels_path, images_path, dataset_name, split=split, apply_augmentations=False)


def _evaluate_loader(trainer, dataloader):
    totals = {'overall': 0.0, 'bg': 0.0, 'fg': 0.0, 'rd': 0.0}
    sample_count = 0

    with torch.no_grad():
        for batch in dataloader:
            metrics = trainer.validate_batch(batch)
            current_batch_size = batch['image'].shape[0]
            sample_count += current_batch_size
            for key in totals:
                totals[key] += metrics[key]

    return {key: value / sample_count for key, value in totals.items()}, sample_count


def main():
    parser = ArgumentParser()
    parser.add_argument('-c', '--checkpoint_path', dest='checkpoint_path', required=True,
                        help='path to SceneSeg checkpoint file')
    parser.add_argument('-r', '--root', dest='root', required=True,
                        help='root path to folder where data training data is stored')
    parser.add_argument('--batch-size', dest='batch_size', type=int, default=8,
                        help='evaluation batch size')
    parser.add_argument('--num-workers', dest='num_workers', type=int, default=0,
                        help='DataLoader worker processes; 0 avoids extra worker memory spikes')
    parser.add_argument('--disable-pin-memory', dest='disable_pin_memory', action='store_true',
                        help='disable pinned host memory in DataLoaders')
    args = parser.parse_args()

    pin_memory = torch.cuda.is_available() and not args.disable_pin_memory
    trainer = SceneSegTrainer(checkpoint_path=args.checkpoint_path)
    trainer.set_eval_mode()

    val_data_list = ['ACDC', 'MUSES', 'IDDAW', 'COMMA10K', 'MAPILLARY']
    running_totals = {'overall': 0.0, 'bg': 0.0, 'fg': 0.0, 'rd': 0.0}
    total_val_samples = 0

    for dataset_name in val_data_list:
        dataset = _make_dataset(args.root, dataset_name, split='val')
        dataloader = DataLoader(
            dataset,
            batch_size=args.batch_size,
            shuffle=False,
            num_workers=args.num_workers,
            pin_memory=pin_memory,
            persistent_workers=args.num_workers > 0,
        )

        metrics, sample_count = _evaluate_loader(trainer, dataloader)
        total_val_samples += sample_count
        for key in running_totals:
            running_totals[key] += metrics[key] * sample_count

        print('-----------------------------------')
        print('Dataset:', dataset_name, 'Validation Samples:', sample_count)
        print(dataset_name, 'IoU Overall', metrics['overall'])
        print(dataset_name, 'IoU Background', metrics['bg'])
        print(dataset_name, 'IoU Foreground', metrics['fg'])
        print(dataset_name, 'IoU Road', metrics['rd'])

    overall_metrics = {key: value / total_val_samples for key, value in running_totals.items()}
    print('Overall Validation Set with Total Validation Samples:', total_val_samples)
    print('Cross Dataset IoU Overall', overall_metrics['overall'])
    print('Cross Dataset IoU Background', overall_metrics['bg'])
    print('Cross Dataset IoU Foreground', overall_metrics['fg'])
    print('Cross Dataset IoU Road', overall_metrics['rd'])

    bdd_val_dataset = _make_dataset(args.root, 'BDD100K', split='val')
    bdd_train_dataset = _make_dataset(args.root, 'BDD100K', split='train')
    bdd_val_loader = DataLoader(
        bdd_val_dataset,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        pin_memory=pin_memory,
        persistent_workers=args.num_workers > 0,
    )
    bdd_train_loader = DataLoader(
        bdd_train_dataset,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        pin_memory=pin_memory,
        persistent_workers=args.num_workers > 0,
    )

    bdd_val_metrics, bdd_val_count = _evaluate_loader(trainer, bdd_val_loader)
    bdd_train_metrics, bdd_train_count = _evaluate_loader(trainer, bdd_train_loader)
    total_test_samples = bdd_val_count + bdd_train_count

    test_metrics = {}
    for key in ['overall', 'bg', 'fg', 'rd']:
        weighted_sum = bdd_val_metrics[key] * bdd_val_count + bdd_train_metrics[key] * bdd_train_count
        test_metrics[key] = weighted_sum / total_test_samples

    print('BDD100K - Overall Test Set with Total Testing Samples:', total_test_samples)
    print('Test Dataset IoU Overall', test_metrics['overall'])
    print('Test Dataset IoU Background', test_metrics['bg'])
    print('Test Dataset IoU Foreground', test_metrics['fg'])
    print('Test Dataset IoU Road', test_metrics['rd'])


if __name__ == '__main__':
    main()
# %%

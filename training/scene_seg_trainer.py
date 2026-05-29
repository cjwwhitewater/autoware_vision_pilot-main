import os
from pathlib import Path

import matplotlib.pyplot as plt
import torch
import torch.nn.functional as F
from torch import optim
from torch.utils.tensorboard import SummaryWriter

import sys
sys.path.append(str(Path(__file__).resolve().parents[1]))
from model_components.scene_seg_network import SceneSegNetwork


class SceneSegTrainer:
    def __init__(
        self,
        checkpoint_path='',
        log_dir=None,
        learning_rate=0.0001,
        loss_type='weighted_ce_dice',
        dice_weight=0.5,
        foreground_dice_weight=2.0,
        focal_gamma=2.0,
        class_weight_max=25.0,
        debug_loss_checks=False,
    ):
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        print(f'Using {self.device} for training')
        print(f'Using {loss_type} loss for SceneSeg training')

        self.model = SceneSegNetwork().to(self.device)
        self.optimizer = optim.AdamW(self.model.parameters(), learning_rate)
        self.writer = SummaryWriter(log_dir=log_dir)
        self.loss_type = loss_type
        self.dice_weight = dice_weight
        self.foreground_dice_weight = foreground_dice_weight
        self.focal_gamma = focal_gamma
        self.class_weight_max = class_weight_max
        self.debug_loss_checks = debug_loss_checks
        self.last_loss_components = {}

        self.start_epoch = 0
        self.global_step = 0
        self.best_val_iou = 0.0
        self.best_val_fg_iou = 0.0
        self.best_overall_step = 0
        self.best_foreground_step = 0

        if checkpoint_path:
            self._load_checkpoint(checkpoint_path)

    def _load_checkpoint(self, checkpoint_path):
        checkpoint = torch.load(checkpoint_path, map_location=self.device)

        if isinstance(checkpoint, dict) and 'model_state_dict' in checkpoint:
            self.model.load_state_dict(checkpoint['model_state_dict'])
            optimizer_state = checkpoint.get('optimizer_state_dict')
            if optimizer_state is not None:
                self.optimizer.load_state_dict(optimizer_state)
            self.start_epoch = int(checkpoint.get('epoch', 0))
            self.global_step = int(checkpoint.get('global_step', 0))
            self.best_val_iou = float(checkpoint.get('best_val_iou', 0.0))
            self.best_val_fg_iou = float(checkpoint.get('best_val_fg_iou', 0.0))
            self.best_overall_step = int(
                checkpoint.get('best_overall_step', self.global_step if self.best_val_iou > 0.0 else 0)
            )
            self.best_foreground_step = int(
                checkpoint.get('best_foreground_step', self.global_step if self.best_val_fg_iou > 0.0 else 0)
            )
            print(f"Resumed checkpoint from epoch {self.start_epoch}, global_step {self.global_step}")
        else:
            self.model.load_state_dict(checkpoint)
            print('Loaded model weights only; optimizer state was not restored')

    def zero_grad(self):
        self.optimizer.zero_grad(set_to_none=True)

    def set_train_mode(self):
        self.model.train()

    def set_eval_mode(self):
        self.model.eval()

    def _prepare_class_weights(self, class_weights):
        class_weights = class_weights.float()
        if self.class_weight_max is None or self.class_weight_max <= 0:
            return class_weights
        return class_weights.clamp(max=self.class_weight_max)

    def _validate_targets(self, targets):
        if targets.dtype != torch.long:
            raise ValueError(f'SceneSeg targets must be torch.long class indices; got {targets.dtype}')
        if targets.ndim != 3:
            raise ValueError(f'SceneSeg targets must have shape [B, H, W]; got {tuple(targets.shape)}')
        min_target = int(targets.min().item())
        max_target = int(targets.max().item())
        if min_target < 0 or max_target >= 3:
            unique_values = torch.unique(targets).detach().cpu().tolist()
            raise ValueError(
                'SceneSeg targets must contain class indices 0, 1, 2 only; '
                f'got min={min_target}, max={max_target}, unique={unique_values[:20]}'
            )

    def _validate_class_weights(self, class_weights):
        if class_weights.ndim != 2 or class_weights.shape[1] != 3:
            raise ValueError(
                'SceneSeg class_weights must have shape [B, 3]; '
                f'got {tuple(class_weights.shape)}'
            )
        if not torch.isfinite(class_weights).all().item():
            bad_values = class_weights[~torch.isfinite(class_weights)].detach().cpu().tolist()
            raise ValueError(
                'SceneSeg class_weights contain NaN or Inf before CUDA transfer; '
                f'first bad values={bad_values[:10]}'
            )
        if (class_weights < 0).any().item():
            min_weight = float(class_weights.min().item())
            raise ValueError(f'SceneSeg class_weights must be non-negative; min={min_weight}')

    def _check_finite_tensor(self, tensor, name):
        if not self.debug_loss_checks:
            return
        if torch.isfinite(tensor).all().item():
            return
        finite_mask = torch.isfinite(tensor)
        bad_count = int((~finite_mask).sum().item())
        finite_values = tensor[finite_mask]
        if finite_values.numel() > 0:
            min_value = float(finite_values.min().item())
            max_value = float(finite_values.max().item())
        else:
            min_value = float('nan')
            max_value = float('nan')
        raise FloatingPointError(
            f'{name} contains NaN or Inf at global_step={self.global_step}; '
            f'bad_count={bad_count}, finite_min={min_value}, finite_max={max_value}'
        )

    def _compute_log_probs(self, logits):
        if logits.ndim != 4 or logits.shape[1] != 3:
            raise ValueError(f'SceneSeg logits must have shape [B, 3, H, W]; got {tuple(logits.shape)}')
        logits = logits.float().contiguous()
        self._check_finite_tensor(logits, 'SceneSeg logits')
        log_probs = F.log_softmax(logits, dim=1)
        self._check_finite_tensor(log_probs, 'SceneSeg log probabilities')
        return log_probs

    def _weighted_cross_entropy_from_log_probs(self, log_probs, targets, class_weights):
        class_weights = self._prepare_class_weights(class_weights)
        target_log_probs = log_probs.gather(1, targets.unsqueeze(1)).squeeze(1)

        flat_targets = targets.view(targets.shape[0], -1)
        pixel_weights = class_weights.gather(1, flat_targets).view_as(targets)
        self._check_finite_tensor(pixel_weights, 'SceneSeg CE pixel weights')
        loss = -(target_log_probs * pixel_weights).sum() / pixel_weights.sum().clamp_min(1e-6)
        self._check_finite_tensor(loss, 'SceneSeg weighted CE loss')
        return loss

    def _weighted_focal_loss_from_log_probs(self, log_probs, targets, class_weights):
        class_weights = self._prepare_class_weights(class_weights)
        target_log_probs = log_probs.gather(1, targets.unsqueeze(1)).squeeze(1)
        target_probs = target_log_probs.exp()
        focal_factor = (1.0 - target_probs).pow(self.focal_gamma)

        flat_targets = targets.view(targets.shape[0], -1)
        pixel_weights = class_weights.gather(1, flat_targets).view_as(targets)
        self._check_finite_tensor(pixel_weights, 'SceneSeg focal pixel weights')
        loss = -(target_log_probs * focal_factor * pixel_weights).sum()
        loss = loss / pixel_weights.sum().clamp_min(1e-6)
        self._check_finite_tensor(loss, 'SceneSeg weighted focal loss')
        return loss

    def _foreground_weighted_dice_loss_from_log_probs(self, log_probs, targets):
        probs = log_probs.exp()
        self._check_finite_tensor(probs, 'SceneSeg probabilities for Dice loss')
        class_weights = [1.0, float(self.foreground_dice_weight), 1.0]
        dice_terms = []
        total_weight = sum(class_weights)

        for class_idx, class_weight in enumerate(class_weights):
            class_probs = probs[:, class_idx, :, :]
            class_targets = (targets == class_idx).to(dtype=probs.dtype)
            intersection = (class_probs * class_targets).sum()
            denominator = class_probs.sum() + class_targets.sum()
            dice_loss = 1.0 - (2.0 * intersection + 1.0) / (denominator + 1.0)
            dice_terms.append(dice_loss * class_weight)

        loss = torch.stack(dice_terms).sum() / total_weight
        self._check_finite_tensor(loss, 'SceneSeg Dice loss')
        return loss

    def _compute_loss(self, logits, targets, class_weights):
        log_probs = self._compute_log_probs(logits)

        if self.loss_type == 'weighted_ce':
            ce_loss = self._weighted_cross_entropy_from_log_probs(log_probs, targets, class_weights)
            self.last_loss_components = {'weighted_ce': ce_loss.detach().item()}
            return ce_loss

        if self.loss_type == 'weighted_focal':
            focal_loss = self._weighted_focal_loss_from_log_probs(log_probs, targets, class_weights)
            self.last_loss_components = {'weighted_focal': focal_loss.detach().item()}
            return focal_loss

        if self.loss_type == 'weighted_ce_dice':
            ce_loss = self._weighted_cross_entropy_from_log_probs(log_probs, targets, class_weights)
            dice_loss = self._foreground_weighted_dice_loss_from_log_probs(log_probs, targets)
            total_loss = ce_loss + self.dice_weight * dice_loss
            self._check_finite_tensor(total_loss, 'SceneSeg weighted CE + Dice loss')
            self.last_loss_components = {
                'weighted_ce': ce_loss.detach().item(),
                'dice': dice_loss.detach().item(),
            }
            return total_loss

        if self.loss_type == 'weighted_focal_dice':
            focal_loss = self._weighted_focal_loss_from_log_probs(log_probs, targets, class_weights)
            dice_loss = self._foreground_weighted_dice_loss_from_log_probs(log_probs, targets)
            total_loss = focal_loss + self.dice_weight * dice_loss
            self._check_finite_tensor(total_loss, 'SceneSeg weighted focal + Dice loss')
            self.last_loss_components = {
                'weighted_focal': focal_loss.detach().item(),
                'dice': dice_loss.detach().item(),
            }
            return total_loss

        raise ValueError(f'Unsupported loss_type: {self.loss_type}')

    def train_batch(self, batch, grad_accum_steps=1):
        self._validate_targets(batch['mask'])
        self._validate_class_weights(batch['class_weights'])
        images = batch['image'].to(self.device, non_blocking=True).contiguous()
        masks = batch['mask'].to(self.device, non_blocking=True).long().contiguous()
        class_weights = batch['class_weights'].to(self.device, non_blocking=True).float().contiguous()

        logits = self.model(images)
        loss = self._compute_loss(logits, masks, class_weights)
        (loss / grad_accum_steps).backward()

        preds = torch.argmax(logits.detach(), dim=1)
        return loss.item(), preds, images.detach(), masks.detach()

    def optimizer_step(self):
        self.optimizer.step()
        self.optimizer.zero_grad(set_to_none=True)

    def validate_batch(self, batch):
        self._validate_targets(batch['mask'])
        images = batch['image'].to(self.device, non_blocking=True).contiguous()
        masks = batch['mask'].to(self.device, non_blocking=True).long().contiguous()

        logits = self.model(images)
        preds = torch.argmax(logits, dim=1)
        return self.compute_batch_iou(preds, masks)

    def compute_batch_iou(self, preds, masks):
        batch_size = preds.shape[0]
        metrics = {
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

        for class_idx, name in enumerate(['bg', 'fg', 'rd']):
            pred_mask = preds == class_idx
            gt_mask = masks == class_idx
            intersection = (pred_mask & gt_mask).sum(dim=(1, 2)).float()
            union = (pred_mask | gt_mask).sum(dim=(1, 2)).float()
            metrics[name] = ((intersection + 1.0) / (union + 1.0)).sum().item()

        overall_intersection = torch.zeros(batch_size, device=preds.device, dtype=torch.float32)
        overall_union = torch.zeros(batch_size, device=preds.device, dtype=torch.float32)
        for class_idx in range(3):
            pred_mask = preds == class_idx
            gt_mask = masks == class_idx
            overall_intersection += (pred_mask & gt_mask).sum(dim=(1, 2)).float()
            overall_union += (pred_mask | gt_mask).sum(dim=(1, 2)).float()
        metrics['overall'] = ((overall_intersection + 1.0) / (overall_union + 1.0)).sum().item()

        fg_pred_mask = preds == 1
        fg_gt_mask = masks == 1
        metrics['fg_tp'] = (fg_pred_mask & fg_gt_mask).sum().item()
        metrics['fg_pred_pixels'] = fg_pred_mask.sum().item()
        metrics['fg_gt_pixels'] = fg_gt_mask.sum().item()
        metrics['pixel_correct'] = (preds == masks).sum().item()
        metrics['pixel_total'] = masks.numel()

        return metrics

    def log_loss(self, step, loss):
        print('Logging Training Loss', step, loss)
        self.writer.add_scalar('Loss/train', loss, step)
        for name, value in self.last_loss_components.items():
            self.writer.add_scalar(f'Loss/{name}', value, step)

    def log_iou(
        self,
        step,
        mIoU_full,
        mIoU_bg,
        mIoU_fg,
        mIoU_rd,
        class_avg_iou=None,
        fg_precision=None,
        fg_recall=None,
        pixel_accuracy=None,
        tag_prefix='Val',
    ):
        print('Logging Validation')
        self.writer.add_scalars(
            f'{tag_prefix}/IoU_Classes',
            {
                'mIoU_bg': mIoU_bg,
                'mIoU_fg': mIoU_fg,
                'mIoU_rd': mIoU_rd,
            },
            step,
        )
        self.writer.add_scalar(f'{tag_prefix}/IoU', mIoU_full, step)
        self.writer.add_scalar(f'{tag_prefix}/Overall_IoU', mIoU_full, step)
        if class_avg_iou is not None:
            self.writer.add_scalar(f'{tag_prefix}/Class_Average_IoU', class_avg_iou, step)
        if fg_precision is not None and fg_recall is not None:
            self.writer.add_scalars(
                f'{tag_prefix}/Foreground_PR',
                {
                    'precision': fg_precision,
                    'recall': fg_recall,
                },
                step,
            )
        if pixel_accuracy is not None:
            self.writer.add_scalar(f'{tag_prefix}/Pixel_Accuracy', pixel_accuracy, step)

    def update_best_metrics(self, overall_iou, foreground_iou):
        improved_overall = overall_iou > self.best_val_iou
        improved_foreground = foreground_iou > self.best_val_fg_iou

        if improved_overall:
            self.best_val_iou = float(overall_iou)
            self.best_overall_step = int(self.global_step)

        if improved_foreground:
            self.best_val_fg_iou = float(foreground_iou)
            self.best_foreground_step = int(self.global_step)

        return improved_overall, improved_foreground

    def _colorize_mask(self, mask_tensor):
        color_map = torch.tensor(
            [
                [61, 93, 255],
                [255, 28, 145],
                [0, 255, 220],
            ],
            dtype=torch.uint8,
        )
        mask_cpu = mask_tensor.detach().cpu().to(torch.long)
        return color_map[mask_cpu].numpy()

    def save_visualization(self, step, image_tensor, gt_tensor, pred_tensor):
        print('Saving Visualization')
        mean = torch.tensor([0.485, 0.456, 0.406], dtype=torch.float32).view(3, 1, 1)
        std = torch.tensor([0.229, 0.224, 0.225], dtype=torch.float32).view(3, 1, 1)

        image_vis = image_tensor.detach().cpu() * std + mean
        image_vis = image_vis.clamp(0.0, 1.0).permute(1, 2, 0).numpy()
        gt_vis = self._colorize_mask(gt_tensor)
        pred_vis = self._colorize_mask(pred_tensor)

        fig, axs = plt.subplots(1, 3, figsize=(12, 4))
        axs[0].imshow(image_vis)
        axs[0].set_title('Image', fontweight='bold')
        axs[1].imshow(gt_vis)
        axs[1].set_title('Ground Truth', fontweight='bold')
        axs[2].imshow(pred_vis)
        axs[2].set_title('Prediction', fontweight='bold')
        for ax in axs:
            ax.axis('off')
        self.writer.add_figure('predictions vs. actuals', fig, global_step=step)
        plt.close(fig)

    def save_weights(self, model_save_path):
        os.makedirs(os.path.dirname(model_save_path), exist_ok=True)
        print('Saving model weights')
        torch.save(self.model.state_dict(), model_save_path)

    def save_checkpoint(self, checkpoint_path, epoch):
        os.makedirs(os.path.dirname(checkpoint_path), exist_ok=True)
        print('Saving resumable checkpoint')
        torch.save(
            {
                'model_state_dict': self.model.state_dict(),
                'optimizer_state_dict': self.optimizer.state_dict(),
                'epoch': epoch,
                'global_step': self.global_step,
                'best_val_iou': self.best_val_iou,
                'best_val_fg_iou': self.best_val_fg_iou,
                'best_overall_step': self.best_overall_step,
                'best_foreground_step': self.best_foreground_step,
                'loss_config': {
                    'loss_type': self.loss_type,
                    'dice_weight': self.dice_weight,
                    'foreground_dice_weight': self.foreground_dice_weight,
                    'focal_gamma': self.focal_gamma,
                    'class_weight_max': self.class_weight_max,
                    'debug_loss_checks': self.debug_loss_checks,
                },
            },
            checkpoint_path,
        )

    def cleanup(self):
        self.writer.flush()
        self.writer.close()
        print('Finished Training')

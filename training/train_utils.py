def train_epoch(model, train_loader, criterion, optimizer, device, metrics=None, epoch=None, max_epochs=None, lr=None, phase='Training', teacher_model=None, teacher_threshold=0.9, ignore_index=-100):
    """
    Run one training epoch.

    Args:
        model (torch.nn.Module): Model to train.
        train_loader (DataLoader): Training data loader.
        criterion (callable): Loss function.
        optimizer (torch.optim.Optimizer): Optimizer.
        device (torch.device): Device to use.
        metrics (object, optional): Metrics object.
        epoch (int, optional): Current epoch.
        max_epochs (int, optional): Total epochs.
        lr (float, optional): Learning rate.
        phase (str): Phase name for progress bar.

    Returns:
        tuple: (average loss, metrics dict or None)
    """
    return _run_epoch(model, train_loader, criterion, device, optimizer, metrics, epoch, max_epochs, lr, phase, is_train=True, teacher_model=teacher_model, teacher_threshold=teacher_threshold, ignore_index=ignore_index)
import torch
from tqdm import tqdm
import os
import logging

logger = logging.getLogger(__name__)

def _run_epoch(model, loader, criterion, device, optimizer=None, metrics=None, epoch=None, max_epochs=None, lr=None, phase='Training', is_train=True, teacher_model=None, teacher_threshold=0.9, ignore_index=-100):
    """
    Internal helper to run one epoch of training or validation.

    Args:
        model (torch.nn.Module): Model to train or evaluate.
        loader (DataLoader): DataLoader for the dataset.
        criterion (callable): Loss function.
        device (torch.device): Device to use.
        optimizer (torch.optim.Optimizer, optional): Optimizer for training. Required if is_train=True.
        metrics (object, optional): Metrics object with reset, update, and compute_metrics methods.
        epoch (int, optional): Current epoch number.
        max_epochs (int, optional): Total number of epochs.
        lr (float, optional): Learning rate.
        phase (str): Phase name for progress bar.
        is_train (bool): Whether to run in training mode.

    Returns:
        tuple: (average loss, metrics dict or None)
    """
    if is_train:
        model.train()
        # Prevent frozen layers (e.g., BatchNorm) from updating running statistics
        for module in model.modules():
            if isinstance(module, torch.nn.modules.batchnorm._BatchNorm):
                if hasattr(module, 'weight') and module.weight is not None and not module.weight.requires_grad:
                    module.eval()
    else:
        model.eval()
    total_loss = 0.0
    if metrics is not None:
        metrics.reset()
    desc = f"{phase} | Epoch {epoch}/{max_epochs} | LR {lr:.2e}" if epoch and max_epochs and lr is not None else phase
    pbar = tqdm(loader, desc=desc, leave=True, dynamic_ncols=True)
    scaler = torch.amp.GradScaler(device="cuda") if device.type == 'cuda' else None
    for batch in pbar:
        if len(batch) == 4:
            l_images, l_masks, u_images_clean, u_images_aug = batch
            l_images = l_images.to(device)
            l_masks = l_masks.to(device)
            u_images_clean = u_images_clean.to(device)
            u_images_aug = u_images_aug.to(device)
            
            if teacher_model is not None:
                with torch.no_grad():
                    teacher_logits = teacher_model(u_images_clean)
                    probabilities = torch.nn.functional.softmax(teacher_logits, dim=1)
                    confidence, pseudo_labels = torch.max(probabilities, dim=1)
                    if torch.is_tensor(teacher_threshold):  # one threshold per class
                        threshold = teacher_threshold.to(confidence.device)[pseudo_labels]
                    else:
                        threshold = teacher_threshold
                    pseudo_labels[confidence < threshold] = ignore_index
                
                images = torch.cat([l_images, u_images_aug], dim=0)
                masks = torch.cat([l_masks, pseudo_labels], dim=0)
            else:
                images = l_images
                masks = l_masks
        else:
            images, masks = batch
            images = images.to(device)
            masks = masks.to(device)

        if is_train:
            optimizer.zero_grad()
        
        with torch.set_grad_enabled(is_train):
            if scaler is not None:
                with torch.amp.autocast("cuda"):
                    outputs = model(images)
                    loss = criterion(outputs, masks)
            else:
                outputs = model(images)
                loss = criterion(outputs, masks)
                
        if is_train:
            if scaler is not None:
                scaler.scale(loss).backward()
                # Unscale before clipping
                scaler.unscale_(optimizer)
                # Clip gradients to prevent exploding gradients (crucial for Transformers + AMP + Augmentation)
                torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
                scaler.step(optimizer)
                scaler.update()
            else:
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
                optimizer.step()
                
        total_loss += loss.item()
        if metrics is not None:
            out_detach = outputs.detach() if is_train else outputs
            mask_detach = masks.detach() if is_train else masks
            metrics.update(out_detach, mask_detach)
            metrics_dict = metrics.compute_metrics()
            postfix = {'loss': f'{loss.item():.4f}'}
            postfix.update({
                'IoU': f"{metrics_dict.get('iou_mean', 0):.4f}",
                'wIoU': f"{metrics_dict.get('iou_weighted', 0):.4f}",
                'f1': f"{metrics_dict.get('f1_mean', 0):.4f}"
            })
            pbar.set_postfix(postfix)
        else:
            pbar.set_postfix({'loss': f'{loss.item():.4f}'})
    avg_loss = total_loss / max(1, len(loader))
    if metrics is not None:
        metrics_dict = metrics.compute_metrics()
        return avg_loss, metrics_dict
    return avg_loss, None

def validate(model, val_loader, criterion, device, metrics=None, epoch=None, max_epochs=None, lr=None, phase='Validation'):
    """
    Run one validation epoch.

    Args:
        model (torch.nn.Module): Model to validate.
        val_loader (DataLoader): Validation data loader.
        criterion (callable): Loss function.
        device (torch.device): Device to use.
        metrics (object, optional): Metrics object.
        epoch (int, optional): Current epoch.
        max_epochs (int, optional): Total epochs.
        lr (float, optional): Learning rate.
        phase (str): Phase name for progress bar.

    Returns:
        tuple: (average loss, metrics dict or None)
    """
    return _run_epoch(model, val_loader, criterion, device, None, metrics, epoch, max_epochs, lr, phase, is_train=False)

def evaluate_model(model, loader, device, metrics):
    """
    Evaluate a model on a dataset and compute metrics.

    Args:
        model (torch.nn.Module): Model to evaluate.
        loader (DataLoader): DataLoader for evaluation.
        device (torch.device): Device to use.
        metrics (object): Metrics object with reset, update, and compute_metrics methods.

    Returns:
        dict: Computed metrics.
    """
    model.eval()
    metrics.reset()
    with torch.no_grad():
        for images, masks in loader:
            images = images.to(device)
            masks = masks.to(device)
            outputs = model(images)
            metrics.update(outputs, masks)
    return metrics.compute_metrics()

# Transfer Learning Helpers
def apply_transfer_learning(model, checkpoint_path, device):
    if not os.path.exists(checkpoint_path):
        logger.warning(f"Transfer Learning requested, but checkpoint not found: {checkpoint_path}")
        return
    try:
        state_dict = torch.load(checkpoint_path, map_location=device)
        model_dict = model.state_dict()
        
        # Filter out mismatched shapes
        filtered_dict = {k: v for k, v in state_dict.items() if k in model_dict and v.shape == model_dict[k].shape}
        mismatched_keys = set(state_dict.keys()) - set(filtered_dict.keys())
        
        model.load_state_dict(filtered_dict, strict=False)
        logger.info(f"Loaded pretrained weights from {checkpoint_path}. Skipped {len(mismatched_keys)} mismatched layers (e.g. final classifier).")
    except Exception as e:
        logger.error(f"Failed to load checkpoint '{checkpoint_path}': {e}")

def resolve_teacher_checkpoint(model_name, teacher_checkpoint, pretrained_dir, suffix='_best.pth', fold_idx=None):
    """Return the Teacher checkpoint path.

    An explicit TEACHER_CHECKPOINT wins. Otherwise the file is looked up in
    PRETRAINED_CHECKPOINT_DIR, preferring a per-fold checkpoint when one exists.
    """
    if teacher_checkpoint:
        return str(teacher_checkpoint)
    if fold_idx is not None and suffix == '_best.pth':
        fold_path = os.path.join(pretrained_dir, f"{model_name}_fold{fold_idx}{suffix}")
        if os.path.exists(fold_path):
            return fold_path
    return os.path.join(pretrained_dir, f"{model_name}{suffix}")

def check_teacher_not_overwritten(teacher_path, save_paths):
    """Fail before training if any checkpoint to be written is the Teacher file itself."""
    teacher = os.path.realpath(teacher_path)
    for save_path in save_paths:
        if os.path.realpath(save_path) == teacher:
            raise ValueError(
                f"Self-training would overwrite the Teacher checkpoint {teacher_path}. "
                "Set CHECKPOINT_DIR to a different folder or point TEACHER_CHECKPOINT elsewhere.")

def load_teacher(model, checkpoint_path, device):
    """Load every Teacher weight (strictly), then freeze the model in eval mode."""
    if not os.path.exists(checkpoint_path):
        raise FileNotFoundError(f"Self-training enabled but Teacher checkpoint not found: {checkpoint_path}")
    model.load_state_dict(torch.load(checkpoint_path, map_location=device, weights_only=True))
    model.to(device).eval()
    for param in model.parameters():
        param.requires_grad = False
    logger.info("Loaded teacher model from %s", checkpoint_path)
    return model

def class_balanced_thresholds(teacher, image_dir, image_files, transform, num_classes, portion, device):
    """Per-class pseudo-label thresholds as in class-balanced self-training (Zou et al., 2018).

    For each class, the threshold is the Teacher confidence above which the top `portion`
    of the pixels it assigns to that class fall, so every class keeps the same share of its
    predicted pixels. The Teacher is run once over the unlabeled images with the weak
    transform used during training. Returns (thresholds tensor, predicted class shares).
    """
    import cv2
    from pathlib import Path
    import numpy as np
    confidences = [[] for _ in range(num_classes)]
    teacher.eval()
    with torch.no_grad():
        for name in image_files:
            image = cv2.cvtColor(cv2.imread(str(Path(image_dir) / name)), cv2.COLOR_BGR2RGB)
            x = transform(image=image)['image'].unsqueeze(0).to(device)
            confidence, label = torch.softmax(teacher(x), dim=1)[0].max(dim=0)
            for k in range(num_classes):
                confidences[k].append(confidence[label == k].float().cpu().numpy())
    counts = np.array([sum(len(c) for c in conf) for conf in confidences], dtype=float)
    thresholds = []
    for k in range(num_classes):
        values = np.concatenate(confidences[k]) if counts[k] else np.empty(0)
        # a class the Teacher never predicts gets no pseudo-labels
        thresholds.append(float(np.quantile(values, 1.0 - portion)) if values.size else float('inf'))
    return torch.tensor(thresholds, dtype=torch.float32, device=device), counts / counts.sum()

def freeze_encoder_if_requested(model, freeze: bool):
    if not freeze:
        return
    # Determine the encoder/backbone part based on architecture
    encoder = None
    if hasattr(model, 'encoder'):
        # SMP models
        encoder = model.encoder
    elif hasattr(model, 'down_conv') and hasattr(model, 'middle_conv'):
        # UNet_original (actual implementation)
        model.down_conv.requires_grad_(False)
        model.middle_conv.requires_grad_(False)
        logger.info("Froze UNet_original encoder layers (down_conv, middle_conv).")
        return
    elif hasattr(model, 'backbone'):
        # Original DeepLab wrappers may have backbone
        encoder = model.backbone
    elif hasattr(model, 'base') and hasattr(model.base, 'backbone'):
        # DeepLabV3_original wrapper
        encoder = model.base.backbone
        
    if encoder is not None:
        encoder.requires_grad_(False)
        logger.info("Froze encoder weights.")
    else:
        logger.warning("Could not identify encoder to freeze for this model.")

def enable_gradient_checkpointing(model):
    """Enable gradient checkpointing on supported encoder backbones (e.g. timm MaxViT).

    Recomputation trades compute for activation memory during backward. Skipped when the
    encoder is frozen, since recomputing frozen activations would only waste compute.
    """
    encoder = getattr(model, 'encoder', None)
    if encoder is None:
        encoder = getattr(model, 'backbone', None)
    if encoder is None:
        logger.info("Gradient checkpointing skipped: no encoder found for this model.")
        return False
    if not any(p.requires_grad for p in encoder.parameters()):
        logger.info("Gradient checkpointing skipped: encoder is frozen.")
        return False

    target = getattr(encoder, 'model', encoder)
    if hasattr(target, 'set_grad_checkpointing'):
        target.set_grad_checkpointing(True)
        logger.info("Enabled gradient checkpointing on %s.", type(target).__name__)
        return True

    logger.info("Gradient checkpointing skipped: %s does not support it.", type(target).__name__)
    return False

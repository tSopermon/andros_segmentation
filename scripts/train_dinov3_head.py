"""Train a DeepLabV3 (ASPP) head on DINOv3 ViT-L/16 SAT-493M features.

The backbone is frozen by default; --unfreeze-last N also trains its last N blocks
and final layer norm. The checkpoint with the best validation mIoU is evaluated on
the test split. Masks, class order and metric files match train.py / evaluate.py.

Example:
    python scripts/train_dinov3_head.py --dataset <root> --loss dicefocal \
        --class-weight log --out runs/dinov3_head
"""
import argparse
import logging
import os
import random
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

import albumentations as A
import cv2
import numpy as np
import torch
import torch.nn as nn
import yaml
from albumentations.pytorch import ToTensorV2
from segmentation_models_pytorch.base import SegmentationHead
from segmentation_models_pytorch.decoders.deeplabv3.decoder import DeepLabV3Decoder
from segmentation_models_pytorch.losses import FocalLoss as SmpFocalLoss
from torch.utils.data import DataLoader
from transformers import AutoModel

from evaluation.export_metrics import export_metrics
from evaluation.plots import plot_confusion_matrices
from training.class_weights import compute_class_weights
from training.losses import DiceFocalLoss
from training.metrics import SegmentationMetrics
from utils.dataset import SegmentationDataset, count_pixels

BACKBONE_ID = "facebook/dinov3-vitl16-pretrain-sat493m"
SAT_MEAN, SAT_STD = (0.430, 0.411, 0.296), (0.213, 0.156, 0.143)
CLASS_NAMES = ["Water", "Woodland", "Arable Land", "Frygana", "Other",
               "Artificial Land", "Perm. Cultivation", "Bareland"]
MODEL_NAME = "DINOv3_ASPP"
logger = logging.getLogger("dinov3_head")


def find_blocks(backbone):
    """Return the transformer block list and final norm of a Hugging Face ViT."""
    for root in (backbone, getattr(backbone, "model", None), getattr(backbone, "encoder", None)):
        for name in ("layer", "layers"):
            blocks = getattr(root, name, None)
            if isinstance(blocks, nn.ModuleList):
                return blocks, backbone.norm
    raise RuntimeError("Could not locate the transformer blocks of the backbone.")


class DINOv3DeepLabV3(nn.Module):
    """Same head as the notebook run: ASPP (6, 12, 18), 256 channels, 1x1 classifier."""

    def __init__(self, backbone, num_classes, unfreeze_last=0):
        super().__init__()
        self.backbone = backbone
        self.patch_start = 1 + backbone.embeddings.register_tokens.shape[1]
        hidden = backbone.config.hidden_size
        self.decoder = DeepLabV3Decoder(in_channels=hidden, out_channels=256, atrous_rates=(6, 12, 18),
                                        aspp_separable=False, aspp_dropout=0.5)
        self.seg_head = SegmentationHead(in_channels=256, out_channels=num_classes, kernel_size=1, upsampling=16)
        backbone.requires_grad_(False)
        self.trained_blocks = []
        if unfreeze_last:
            blocks, norm = find_blocks(backbone)
            self.trained_blocks = list(blocks[-unfreeze_last:]) + [norm]
            for module in self.trained_blocks:
                module.requires_grad_(True)

    def train(self, mode=True):
        super().train(mode)
        # Frozen parts (including position-embedding jitter) stay in eval mode.
        self.backbone.eval()
        for module in self.trained_blocks:
            module.train(mode)
        return self

    def forward(self, pixel_values):
        with torch.set_grad_enabled(bool(self.trained_blocks) and torch.is_grad_enabled()):
            tokens = self.backbone(pixel_values=pixel_values).last_hidden_state
        patches = tokens[:, self.patch_start:, :]
        side = int(patches.shape[1] ** 0.5)
        feats = patches.transpose(1, 2).reshape(pixel_values.shape[0], -1, side, side)
        return self.seg_head(self.decoder([feats]))


def checkpoint_state(model):
    """Only the trained weights: head plus any unfrozen backbone parts."""
    trained = {name for name, p in model.named_parameters() if p.requires_grad}
    return {k: v for k, v in model.state_dict().items()
            if k in trained or k.startswith(("decoder.", "seg_head."))}


def list_images(folder):
    return sorted(f for f in os.listdir(folder) if f.lower().endswith((".jpg", ".jpeg", ".png", ".tif", ".tiff")))


def run_epoch(model, loader, criterion, device, num_classes, optimizer=None, keep=False):
    train = optimizer is not None
    model.train(train)
    metrics = SegmentationMetrics(num_classes)
    total, preds, targets = 0.0, [], []
    for images, masks in loader:
        images, masks = images.to(device), masks.to(device)
        with torch.set_grad_enabled(train):
            with torch.autocast(device.type, dtype=torch.bfloat16, enabled=device.type == "cuda"):
                logits = model(images)
            logits = logits.float()
            loss = criterion(logits, masks)
        if train:
            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_([p for p in model.parameters() if p.requires_grad], 1.0)
            optimizer.step()
        total += loss.item() * images.size(0)
        metrics.update(logits.detach(), masks)
        if keep:
            preds.append(logits.argmax(1).cpu().numpy().astype(np.uint8))
            targets.append(masks.cpu().numpy().astype(np.uint8))
    result = metrics.compute_metrics()
    result["loss"] = total / len(loader.dataset)
    if keep:
        return result, np.concatenate(preds), np.concatenate(targets)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--loss", choices=["focal", "dicefocal"], default="dicefocal")
    parser.add_argument("--class-weight", choices=["none", "log", "sqrt"], default="none")
    parser.add_argument("--unfreeze-last", type=int, default=0)
    parser.add_argument("--lr-head", type=float, default=1e-4)
    parser.add_argument("--lr-backbone", type=float, default=1e-5)
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--patience", type=int, default=20)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--image-size", type=int, default=512)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--num-workers", type=int, default=2)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--limit", type=int, help="use only the first N images per split (smoke test)")
    args = parser.parse_args()

    out = args.out.resolve()
    if (out / "checkpoints").exists():
        raise SystemExit(f"{out} already holds a run; choose a new folder.")
    for sub in ("checkpoints", "outputs"):
        (out / sub).mkdir(parents=True)
    (out / "config.yaml").write_text(yaml.safe_dump(
        {k: (str(v) if isinstance(v, Path) else v) for k, v in vars(args).items()} | {"backbone": BACKBONE_ID},
        sort_keys=False))
    logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(message)s",
                        handlers=[logging.FileHandler(out / "train.log"), logging.StreamHandler()])

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    torch.cuda.manual_seed_all(args.seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    device = torch.device(args.device)

    dirs = {s: (args.dataset / s / "image", args.dataset / s / "mask") for s in ("train", "val", "test")}
    classes = set()
    for _, mask_dir in dirs.values():
        for name in list_images(mask_dir):
            classes.update(np.unique(cv2.imread(str(mask_dir / name), cv2.IMREAD_GRAYSCALE)).tolist())
    mapping = {value: i for i, value in enumerate(sorted(classes))}
    if len(mapping) != len(CLASS_NAMES):
        raise SystemExit(f"Expected {len(CLASS_NAMES)} classes, found {len(mapping)}")
    num_classes = len(mapping)

    transform = A.Compose([A.PadIfNeeded(min_height=args.image_size, min_width=args.image_size),
                           A.CenterCrop(args.image_size, args.image_size),
                           A.Normalize(mean=SAT_MEAN, std=SAT_STD), ToTensorV2()], is_check_shapes=False)
    loaders, files = {}, {}
    for split, (image_dir, mask_dir) in dirs.items():
        images, masks = list_images(image_dir)[:args.limit], list_images(mask_dir)[:args.limit]
        files[split] = images
        dataset = SegmentationDataset(image_dir, mask_dir, images, masks, transform, mapping)
        loaders[split] = DataLoader(dataset, batch_size=args.batch_size, shuffle=split == "train",
                                    drop_last=split == "train" and len(dataset) > args.batch_size,
                                    num_workers=args.num_workers, pin_memory=True,
                                    generator=torch.Generator().manual_seed(args.seed))
        logger.info("%s: %d images", split, len(dataset))

    weights = None
    if args.class_weight != "none":
        counts = count_pixels(dirs["train"][1], list_images(dirs["train"][1]), mapping)
        weights = torch.tensor(compute_class_weights(counts, args.class_weight), dtype=torch.float32, device=device)
        logger.info("class weights (%s): %s", args.class_weight, np.round(weights.cpu().numpy(), 4).tolist())
    if args.loss == "dicefocal":
        criterion = DiceFocalLoss(weight=weights)
    else:
        if weights is not None:
            raise SystemExit("--loss focal reproduces the unweighted notebook loss; use --class-weight none.")
        criterion = SmpFocalLoss(mode="multiclass", alpha=0.25, gamma=2.0)

    backbone = AutoModel.from_pretrained(BACKBONE_ID, token=os.environ.get("HF_TOKEN"))
    if args.unfreeze_last:
        backbone.gradient_checkpointing_enable()
    model = DINOv3DeepLabV3(backbone, num_classes, args.unfreeze_last).to(device)
    head = [p for n, p in model.named_parameters() if p.requires_grad and not n.startswith("backbone.")]
    body = [p for n, p in model.named_parameters() if p.requires_grad and n.startswith("backbone.")]
    logger.info("trainable parameters: head %d, backbone %d", sum(p.numel() for p in head), sum(p.numel() for p in body))
    groups = [{"params": head, "lr": args.lr_head}] + ([{"params": body, "lr": args.lr_backbone}] if body else [])
    optimizer = torch.optim.AdamW(groups, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs)

    keys = ("precision_mean", "recall_mean", "f1_mean", "iou_mean")
    history = {f"{p}_{k}": [] for p in ("train", "val") for k in keys} | {"train_loss": [], "val_loss": []}
    best, waited, best_path = -1.0, 0, out / "checkpoints" / f"{MODEL_NAME}_best.pth"
    for epoch in range(1, args.epochs + 1):
        train = run_epoch(model, loaders["train"], criterion, device, num_classes, optimizer)
        val = run_epoch(model, loaders["val"], criterion, device, num_classes)
        scheduler.step()
        for prefix, result in (("train", train), ("val", val)):
            history[f"{prefix}_loss"].append(result["loss"])
            for k in keys:
                history[f"{prefix}_{k}"].append(result[k])
        logger.info("epoch %d | train loss %.4f mIoU %.4f | val loss %.4f mIoU %.4f", epoch,
                    train["loss"], train["iou_mean"], val["loss"], val["iou_mean"])
        if val["iou_mean"] > best + 1e-4:
            best, waited = val["iou_mean"], 0
            torch.save(checkpoint_state(model), best_path)
        else:
            waited += 1
            if waited >= args.patience:
                logger.info("early stopping at epoch %d", epoch)
                break
    np.save(out / "outputs" / "training_history.npy", {MODEL_NAME: history})

    state = torch.load(best_path, map_location=device, weights_only=True)
    missing, unexpected = model.load_state_dict(state, strict=False)
    if unexpected or any(not k.startswith("backbone.") for k in missing):
        raise RuntimeError(f"Checkpoint mismatch: missing {missing[:5]}, unexpected {unexpected[:5]}")
    test, preds, targets = run_epoch(model, loaders["test"], criterion, device, num_classes, keep=True)
    logger.info("best val mIoU %.4f | test mIoU %.4f", best, test["iou_mean"])

    outputs = str(out / "outputs")
    export_metrics({MODEL_NAME: model}, {MODEL_NAME: test}, {MODEL_NAME: history}, num_classes,
                   class_names=CLASS_NAMES, output_dir=outputs)
    plot_confusion_matrices({MODEL_NAME: preds}, targets, mapping, class_names=CLASS_NAMES, output_dir=outputs)
    n = num_classes
    cms = np.stack([np.bincount((t.astype(np.int64) * n + p).ravel(), minlength=n * n).reshape(n, n)
                    for t, p in zip(targets, preds)])
    np.savez_compressed(out / "outputs" / "per_tile_cm.npz", cm=cms, tiles=np.array(files["test"]))
    np.savez_compressed(out / "outputs" / "test_predictions.npz", preds=preds, targets=targets,
                        tiles=np.array(files["test"]))


if __name__ == "__main__":
    main()

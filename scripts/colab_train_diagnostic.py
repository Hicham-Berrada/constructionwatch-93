"""Colab training script with diagnostics for report writing.

Features:
- reproducible split and run folder
- class statistics and weighted loss
- optional LR finder before training
- detailed epoch logs (loss, LR, grad norm, mIoU, F1, accuracy)
- checkpointing with best/last models
- plots and JSON artifacts for the report

Default model is SegFormer-B0, but U-Net can be selected with MODEL_KIND.
"""

import copy
import csv
import json
import math
import random
import shutil
import time
import zipfile
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.amp import GradScaler, autocast
from torch.utils.data import DataLoader, Dataset, WeightedRandomSampler
from torchvision import transforms

try:
    from transformers import SegformerForSemanticSegmentation
except Exception:  # pragma: no cover - Colab installs this at runtime.
    SegformerForSemanticSegmentation = None

from google.colab import drive


# =====================
# Config
# =====================

drive.mount("/content/drive")

DATASET_DIR = Path("/content/drive/MyDrive/const_illeg/dataset")
MODEL_KIND = "segformer"  # "segformer" or "unet"
PRETRAINED_MODEL = "nvidia/mit-b0"

IMG_SIZE = 256
NUM_CLASSES = 6
BATCH_SIZE = 4
GRAD_ACCUM_STEPS = 4
EPOCHS = 50
BASE_LR = 1e-4 if MODEL_KIND == "segformer" else 1e-3
WEIGHT_DECAY = 0.01 if MODEL_KIND == "segformer" else 0.0
NUM_WORKERS = 0
SEED = 42
USE_AMP = True
LOSS_KIND = "ce_dice"  # "weighted_ce" or "ce_dice"
DICE_WEIGHT = 1.0
SCHEDULER_KIND = "onecycle"  # "onecycle", "plateau", "cosine"
EARLY_STOP_PATIENCE = 10
GRAD_CLIP_NORM = 1.0
RUN_LR_FINDER = True
LR_FINDER_START = 1e-6
LR_FINDER_END = 1e-2
LR_FINDER_STEPS = 80
LR_FINDER_AUTO_APPLY = False
MAX_VALID_PREVIEW = 4

CLASS_NAMES = ["Fond", "Batiment", "Route", "Vegetation", "Eau", "Sport"]
TARGET_CLASS_ID = 1  # Batiment
TARGET_CLASS_WEIGHT_MULTIPLIER = 1.35
TARGET_SAMPLE_BOOST = 2.0


# =====================
# Utilities
# =====================


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


seed_everything(SEED)
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
PIN_MEMORY = DEVICE.type == "cuda"
AMP_ENABLED = USE_AMP and DEVICE.type == "cuda"

print("\n" + "=" * 70)
print(f"  Diagnostic training: {MODEL_KIND}")
print(f"  PyTorch: {torch.__version__} | CUDA: {torch.cuda.is_available()}")
print(f"  Device: {DEVICE}")
print("=" * 70 + "\n")


def get_next_run_id(models_dir: Path) -> int:
    existing = []
    if models_dir.exists():
        for p in models_dir.iterdir():
            if p.is_dir() and p.name.isdigit():
                existing.append(int(p.name))
    return max(existing) + 1 if existing else 1


def prepare_local_data(dataset_dir: Path):
    local_dataset = Path("/content/local_dataset")
    local_zip = local_dataset / "dataset.zip"
    zip_path = dataset_dir / "dataset.zip"

    local_img_dir = local_dataset / "images"
    local_msk_dir = local_dataset / "masks"
    if local_img_dir.exists() and local_msk_dir.exists():
        if any(local_img_dir.glob("*.png")) and any(local_msk_dir.glob("*.png")):
            print(f"[INFO] Data already extracted in {local_dataset}")
            return local_img_dir, local_msk_dir

    if not zip_path.exists():
        raise FileNotFoundError(
            f"dataset.zip not found: {zip_path}\n"
            f"Place your archive in {dataset_dir}"
        )

    local_dataset.mkdir(parents=True, exist_ok=True)
    if not local_zip.exists():
        print(f"[COPY] {zip_path.name} -> local disk")
        t0 = time.time()
        shutil.copy2(str(zip_path), str(local_zip))
        print(f"[COPY] done in {time.time() - t0:.1f}s")

    print(f"[EXTRACT] {local_zip.name}")
    t0 = time.time()
    with zipfile.ZipFile(local_zip, "r") as zf:
        zf.extractall(path=local_dataset)
    print(f"[EXTRACT] done in {time.time() - t0:.1f}s")
    local_zip.unlink(missing_ok=True)

    if not local_img_dir.exists() or not local_msk_dir.exists():
        for child in local_dataset.iterdir():
            if child.is_dir() and (child / "images").exists() and (child / "masks").exists():
                local_img_dir = child / "images"
                local_msk_dir = child / "masks"
                break

    if not local_img_dir.exists() or not local_msk_dir.exists():
        raise FileNotFoundError("Could not locate images/ and masks/ after extraction")

    return local_img_dir, local_msk_dir


def list_image_pairs(img_dir: Path, msk_dir: Path):
    names = sorted({p.name for p in img_dir.glob("*.png")} & {p.name for p in msk_dir.glob("*.png")})
    if not names:
        raise FileNotFoundError(f"No paired PNGs found in {img_dir} and {msk_dir}")
    return names


def split_names(names, train_ratio=0.8):
    names = list(names)
    rng = random.Random(SEED)
    rng.shuffle(names)
    split = int(train_ratio * len(names))
    return names[:split], names[split:]


def compute_class_counts(msk_dir: Path, filenames, n_classes: int):
    counts = np.zeros(n_classes, dtype=np.int64)
    for fname in filenames:
        mask = np.array(Image.open(msk_dir / fname).convert("L"), dtype=np.int64)
        counts += np.bincount(mask.reshape(-1), minlength=n_classes)[:n_classes]
    return counts


def compute_class_weights(counts: np.ndarray, boost_class_id: int | None = None, boost_multiplier: float = 1.0):
    freqs = counts / max(counts.sum(), 1)
    median_freq = np.median(freqs[freqs > 0]) if np.any(freqs > 0) else 1.0
    weights = median_freq / np.maximum(freqs, 1e-8)
    weights = np.clip(weights, 0.1, 50.0)
    if boost_class_id is not None and 0 <= boost_class_id < len(weights):
        weights[boost_class_id] *= boost_multiplier
    return torch.tensor(weights, dtype=torch.float32)


def compute_sample_weights(msk_dir: Path, filenames, target_class_id: int, target_boost: float):
    weights = []
    target_tiles = 0
    for fname in filenames:
        mask = np.array(Image.open(msk_dir / fname).convert("L"), dtype=np.int64)
        has_target = bool(np.any(mask == target_class_id))
        if has_target:
            target_tiles += 1
        weights.append(1.0 + (target_boost if has_target else 0.0))
    return np.asarray(weights, dtype=np.float64), target_tiles


def save_json(path: Path, data) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w") as f:
        json.dump(data, f, indent=2, ensure_ascii=False)


def save_csv(path: Path, rows, fieldnames) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def save_checkpoint(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(payload, path)


def ensure_size(logits: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    if logits.shape[-2:] != target.shape[-2:]:
        logits = F.interpolate(logits, size=target.shape[-2:], mode="bilinear", align_corners=False)
    return logits


def compute_confusion_matrix(preds: torch.Tensor, targets: torch.Tensor, n_classes: int):
    preds = preds.view(-1)
    targets = targets.view(-1)
    mask = (targets >= 0) & (targets < n_classes)
    preds = preds[mask]
    targets = targets[mask]
    flat = targets * n_classes + preds
    cm = torch.bincount(flat, minlength=n_classes * n_classes).reshape(n_classes, n_classes)
    return cm


def metrics_from_cm(cm: torch.Tensor):
    cm = cm.float()
    tp = cm.diag()
    fp = cm.sum(dim=0) - tp
    fn = cm.sum(dim=1) - tp
    support = cm.sum(dim=1)

    iou = tp / (tp + fp + fn + 1e-6)
    precision = tp / (tp + fp + 1e-6)
    recall = tp / (tp + fn + 1e-6)
    f1 = 2 * (precision * recall) / (precision + recall + 1e-6)

    metrics = {
        "iou": iou.cpu().numpy().tolist(),
        "precision": precision.cpu().numpy().tolist(),
        "recall": recall.cpu().numpy().tolist(),
        "f1": f1.cpu().numpy().tolist(),
        "support": support.cpu().numpy().tolist(),
        "mean_iou": float(iou.mean().item()),
        "mean_f1": float(f1.mean().item()),
        "mean_iou_fg": float(iou[1:].mean().item()) if len(iou) > 1 else float(iou.mean().item()),
        "mean_f1_fg": float(f1[1:].mean().item()) if len(f1) > 1 else float(f1.mean().item()),
        "overall_acc": float(cm.diag().sum().item() / max(cm.sum().item(), 1.0)),
        "cm": cm.cpu().numpy().astype(int).tolist(),
    }
    return metrics


def metric_diagnostics(metrics):
    iou = metrics.get("iou", [])
    support = metrics.get("support", [])
    fg_iou = iou[1:] if len(iou) > 1 else iou
    fg_support = support[1:] if len(support) > 1 else support

    worst_fg_class = None
    worst_fg_iou = None
    if fg_iou:
        worst_fg_class = int(np.argmin(fg_iou)) + 1
        worst_fg_iou = float(fg_iou[worst_fg_class - 1])

    rarest_fg_class = None
    rarest_fg_support = None
    if fg_support:
        rarest_fg_class = int(np.argmin(fg_support)) + 1
        rarest_fg_support = float(fg_support[rarest_fg_class - 1])

    return {
        "worst_fg_class": worst_fg_class,
        "worst_fg_iou": worst_fg_iou,
        "rarest_fg_class": rarest_fg_class,
        "rarest_fg_support": rarest_fg_support,
    }


def mask_to_color(mask: np.ndarray):
    palette = np.array(
        [
            [0, 0, 0],
            [255, 0, 0],
            [0, 255, 0],
            [0, 0, 255],
            [255, 255, 0],
            [255, 0, 255],
        ],
        dtype=np.uint8,
    )
    return palette[np.clip(mask, 0, len(palette) - 1)]


# =====================
# Dataset
# =====================


class SegDataset(Dataset):
    def __init__(self, img_dir, msk_dir, filenames, augment=False):
        self.img_dir = img_dir
        self.msk_dir = msk_dir
        self.filenames = filenames
        self.augment = augment
        self.norm = transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])

    def __len__(self):
        return len(self.filenames)

    def __getitem__(self, idx):
        fname = self.filenames[idx]
        img = Image.open(self.img_dir / fname).convert("RGB")
        msk = Image.open(self.msk_dir / fname).convert("L")

        img = img.resize((IMG_SIZE, IMG_SIZE), Image.BILINEAR)
        msk = msk.resize((IMG_SIZE, IMG_SIZE), Image.NEAREST)

        img = np.array(img, dtype=np.float32) / 255.0
        msk = np.array(msk, dtype=np.int64)
        img = torch.from_numpy(np.transpose(img, (2, 0, 1)))
        msk = torch.from_numpy(msk)

        if self.augment:
            if random.random() > 0.5:
                img = torch.flip(img, dims=[2])
                msk = torch.flip(msk, dims=[1])
            if random.random() > 0.5:
                img = torch.flip(img, dims=[1])
                msk = torch.flip(msk, dims=[0])
            k = random.choice([0, 1, 2, 3])
            if k:
                img = torch.rot90(img, k=k, dims=[1, 2])
                msk = torch.rot90(msk, k=k, dims=[0, 1])

        img = self.norm(img)
        return img, msk, fname


# =====================
# Models
# =====================


class DoubleConv(nn.Module):
    def __init__(self, in_ch, out_ch):
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv2d(in_ch, out_ch, 3, padding=1, bias=False),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_ch, out_ch, 3, padding=1, bias=False),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=True),
        )

    def forward(self, x):
        return self.conv(x)


class Down(nn.Module):
    def __init__(self, in_ch, out_ch):
        super().__init__()
        self.pool = nn.Sequential(nn.MaxPool2d(2), DoubleConv(in_ch, out_ch))

    def forward(self, x):
        return self.pool(x)


class Up(nn.Module):
    def __init__(self, in_ch, out_ch):
        super().__init__()
        self.up = nn.ConvTranspose2d(in_ch, in_ch // 2, 2, stride=2, bias=False)
        self.conv = DoubleConv(in_ch, out_ch)

    def forward(self, x1, x2):
        x1 = self.up(x1)
        dy = x2.size(2) - x1.size(2)
        dx = x2.size(3) - x1.size(3)
        x1 = F.pad(x1, [dx // 2, dx - dx // 2, dy // 2, dy - dy // 2])
        return self.conv(torch.cat([x2, x1], dim=1))


class UNet(nn.Module):
    def __init__(self, n_classes=NUM_CLASSES, base_channels=32):
        super().__init__()
        self.inconv = DoubleConv(3, base_channels)
        self.down1 = Down(base_channels, base_channels * 2)
        self.down2 = Down(base_channels * 2, base_channels * 4)
        self.down3 = Down(base_channels * 4, base_channels * 8)
        self.down4 = Down(base_channels * 8, base_channels * 16)
        self.up1 = Up(base_channels * 16, base_channels * 8)
        self.up2 = Up(base_channels * 8, base_channels * 4)
        self.up3 = Up(base_channels * 4, base_channels * 2)
        self.up4 = Up(base_channels * 2, base_channels)
        self.outc = nn.Conv2d(base_channels, n_classes, 1)

    def forward(self, x):
        x1 = self.inconv(x)
        x2 = self.down1(x1)
        x3 = self.down2(x2)
        x4 = self.down3(x3)
        x5 = self.down4(x4)
        x = self.up1(x5, x4)
        x = self.up2(x, x3)
        x = self.up3(x, x2)
        x = self.up4(x, x1)
        return self.outc(x)


def build_model():
    if MODEL_KIND == "segformer":
        if SegformerForSemanticSegmentation is None:
            raise ImportError("transformers is required for SegFormer training")
        print(f"[INFO] Loading pretrained backbone: {PRETRAINED_MODEL}")
        model = SegformerForSemanticSegmentation.from_pretrained(
            PRETRAINED_MODEL,
            num_labels=NUM_CLASSES,
            ignore_mismatched_sizes=True,
        )
        return model.to(DEVICE)
    if MODEL_KIND == "unet":
        return UNet(n_classes=NUM_CLASSES, base_channels=32).to(DEVICE)
    raise ValueError(f"Unsupported MODEL_KIND: {MODEL_KIND}")


def forward_logits(model, imgs):
    if MODEL_KIND == "segformer":
        return model(pixel_values=imgs).logits
    return model(imgs)


# =====================
# Losses
# =====================


def dice_loss_from_logits(logits, targets, num_classes=NUM_CLASSES, smooth=1e-6):
    probs = torch.softmax(logits, dim=1)
    targets_1h = F.one_hot(targets.long(), num_classes=num_classes).permute(0, 3, 1, 2).float()
    dims = (0, 2, 3)
    intersection = torch.sum(probs * targets_1h, dims)
    cardinality = torch.sum(probs + targets_1h, dims)
    dice = (2.0 * intersection + smooth) / (cardinality + smooth)
    return 1.0 - dice.mean()


def build_criterion(class_weights: torch.Tensor):
    ce = nn.CrossEntropyLoss(weight=class_weights.to(DEVICE))

    def loss_fn(logits, targets):
        ce_loss = ce(logits, targets)
        if LOSS_KIND == "ce_dice":
            dice = dice_loss_from_logits(logits, targets)
            return ce_loss + DICE_WEIGHT * dice, ce_loss.detach(), dice.detach()
        return ce_loss, ce_loss.detach(), torch.zeros((), device=logits.device)

    return loss_fn


# =====================
# Training and eval
# =====================


@torch.no_grad()
def evaluate(model, loader, loss_fn):
    model.eval()
    total_loss = 0.0
    total_ce = 0.0
    total_dice = 0.0
    cm = torch.zeros(NUM_CLASSES, NUM_CLASSES, dtype=torch.int64, device=DEVICE)

    for imgs, msks, _ in loader:
        imgs = imgs.to(DEVICE)
        msks = msks.to(DEVICE)

        with autocast(device_type=DEVICE.type, enabled=AMP_ENABLED):
            logits = forward_logits(model, imgs)
            logits = ensure_size(logits, msks)
            loss, ce_loss, dice_loss = loss_fn(logits, msks)

        preds = torch.argmax(logits, dim=1)
        cm += compute_confusion_matrix(preds, msks, NUM_CLASSES)
        total_loss += float(loss.item())
        total_ce += float(ce_loss.item())
        total_dice += float(dice_loss.item())

    metrics = metrics_from_cm(cm)
    n_batches = max(len(loader), 1)
    metrics.update(
        {
            "loss": total_loss / n_batches,
            "ce_loss": total_ce / n_batches,
            "dice_loss": total_dice / n_batches,
        }
    )
    return metrics


def grad_norm_from_model(model):
    total = 0.0
    for p in model.parameters():
        if p.grad is not None:
            param_norm = p.grad.detach().data.norm(2).item()
            total += param_norm * param_norm
    return math.sqrt(total)


def grads_are_finite(model):
    for p in model.parameters():
        if p.grad is not None and not torch.isfinite(p.grad).all():
            return False
    return True


def train_one_epoch(model, loader, optimizer, scaler, loss_fn, scheduler=None):
    model.train()
    optimizer.zero_grad(set_to_none=True)

    total_loss = 0.0
    total_ce = 0.0
    total_dice = 0.0
    cm = torch.zeros(NUM_CLASSES, NUM_CLASSES, dtype=torch.int64, device=DEVICE)
    grad_norms = []
    lr_values = []
    overflow_steps = 0
    optimizer_steps = 0

    for step, (imgs, msks, _) in enumerate(loader, start=1):
        imgs = imgs.to(DEVICE)
        msks = msks.to(DEVICE)

        with autocast(device_type=DEVICE.type, enabled=AMP_ENABLED):
            logits = forward_logits(model, imgs)
            logits = ensure_size(logits, msks)
            loss, ce_loss, dice_loss = loss_fn(logits, msks)
            loss = loss / GRAD_ACCUM_STEPS

        if AMP_ENABLED:
            scaler.scale(loss).backward()
        else:
            loss.backward()

        total_loss += float(loss.item()) * GRAD_ACCUM_STEPS
        total_ce += float(ce_loss.item())
        total_dice += float(dice_loss.item())
        preds = torch.argmax(logits, dim=1)
        cm += compute_confusion_matrix(preds, msks, NUM_CLASSES)

        if step % GRAD_ACCUM_STEPS == 0 or step == len(loader):
            if AMP_ENABLED:
                scaler.unscale_(optimizer)

            if not grads_are_finite(model):
                overflow_steps += 1
                optimizer.zero_grad(set_to_none=True)
                if AMP_ENABLED:
                    scaler.update()
                continue

            gn = grad_norm_from_model(model)
            if GRAD_CLIP_NORM is not None:
                gn = float(torch.nn.utils.clip_grad_norm_(model.parameters(), GRAD_CLIP_NORM))
            grad_norms.append(gn)

            if AMP_ENABLED:
                scaler.step(optimizer)
                scaler.update()
            else:
                optimizer.step()

            optimizer_steps += 1

            if scheduler is not None and SCHEDULER_KIND in {"onecycle", "cosine"}:
                scheduler.step()

            lr_values.append(optimizer.param_groups[0]["lr"])
            optimizer.zero_grad(set_to_none=True)

    metrics = metrics_from_cm(cm)
    n_batches = max(len(loader), 1)
    metrics.update(
        {
            "loss": total_loss / n_batches,
            "ce_loss": total_ce / n_batches,
            "dice_loss": total_dice / n_batches,
            "grad_norm": float(np.mean(grad_norms)) if grad_norms else 0.0,
            "lr": float(np.mean(lr_values)) if lr_values else optimizer.param_groups[0]["lr"],
            "overflow_steps": overflow_steps,
            "optimizer_steps": optimizer_steps,
        }
    )
    return metrics


def build_optimizer(model):
    if MODEL_KIND == "segformer":
        return torch.optim.AdamW(model.parameters(), lr=BASE_LR, weight_decay=WEIGHT_DECAY)
    return torch.optim.Adam(model.parameters(), lr=BASE_LR)


def build_scheduler(optimizer, train_loader, max_lr=None):
    steps_per_epoch = max(math.ceil(len(train_loader) / GRAD_ACCUM_STEPS), 1)
    if SCHEDULER_KIND == "plateau":
        return torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode="max", patience=5, factor=0.5)
    if SCHEDULER_KIND == "cosine":
        total_steps = max(steps_per_epoch * EPOCHS, 1)
        return torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=total_steps)
    if SCHEDULER_KIND == "onecycle":
        return torch.optim.lr_scheduler.OneCycleLR(
            optimizer,
            max_lr=max_lr if max_lr is not None else BASE_LR,
            epochs=EPOCHS,
            steps_per_epoch=steps_per_epoch,
            pct_start=0.1,
            div_factor=10.0,
            final_div_factor=100.0,
        )
    raise ValueError(f"Unsupported scheduler: {SCHEDULER_KIND}")


def recommend_lr_from_finder(lrs, losses):
    if not lrs or not losses:
        return None

    lrs = np.asarray(lrs, dtype=np.float64)
    losses = np.asarray(losses, dtype=np.float64)
    min_idx = int(np.argmin(losses))

    if len(losses) > 2:
        log_lrs = np.log10(lrs)
        log_losses = np.log10(np.maximum(losses, 1e-12))
        slopes = np.diff(log_losses) / np.diff(log_lrs)
        best_slope_idx = int(np.argmin(slopes)) + 1
    else:
        best_slope_idx = min_idx

    if min_idx >= len(lrs) - 3:
        recommended_max_lr = float(lrs[best_slope_idx] * 3.0)
    else:
        recommended_max_lr = float(lrs[min_idx])

    recommended_max_lr = float(np.clip(recommended_max_lr, lrs[0], lrs[-1]))
    if recommended_max_lr <= float(lrs[0] * 5.0):
        recommended_max_lr = float(lrs[-1])
    return {
        "recommended_max_lr": recommended_max_lr,
        "recommended_base_lr": float(recommended_max_lr / 10.0),
        "min_loss_lr": float(lrs[min_idx]),
        "min_loss": float(losses[min_idx]),
        "best_slope_lr": float(lrs[best_slope_idx]),
    }


def run_lr_finder(model, train_loader, loss_fn, run_dir: Path):
    if len(train_loader) == 0:
        return None

    print("[LR-FINDER] Starting short LR range test")
    model_state = copy.deepcopy(model.state_dict())
    opt = build_optimizer(model)
    opt_state = copy.deepcopy(opt.state_dict())
    scaler = GradScaler("cuda", enabled=AMP_ENABLED)

    start_lr = LR_FINDER_START
    end_lr = LR_FINDER_END
    lr_mult = (end_lr / start_lr) ** (1.0 / max(LR_FINDER_STEPS - 1, 1))
    for pg in opt.param_groups:
        pg["lr"] = start_lr

    lrs = []
    losses = []
    best_loss = float("inf")
    smooth_loss = None
    beta = 0.98
    suggestion = None

    model.train()
    for step, (imgs, msks, _) in enumerate(train_loader, start=1):
        if step > LR_FINDER_STEPS:
            break
        imgs = imgs.to(DEVICE)
        msks = msks.to(DEVICE)

        opt.zero_grad(set_to_none=True)
        with autocast(device_type=DEVICE.type, enabled=AMP_ENABLED):
            logits = forward_logits(model, imgs)
            logits = ensure_size(logits, msks)
            loss, _, _ = loss_fn(logits, msks)

        if AMP_ENABLED:
            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()
        else:
            loss.backward()
            opt.step()

        loss_val = float(loss.item())
        smooth_loss = loss_val if smooth_loss is None else beta * smooth_loss + (1 - beta) * loss_val
        bias_correction = 1 - beta ** step
        smooth = smooth_loss / max(bias_correction, 1e-8)
        best_loss = min(best_loss, smooth)

        lrs.append(opt.param_groups[0]["lr"])
        losses.append(smooth)

        for pg in opt.param_groups:
            pg["lr"] *= lr_mult

        if smooth > 4 * best_loss:
            break

    model.load_state_dict(model_state)
    opt.load_state_dict(opt_state)

    if losses:
        suggestion = recommend_lr_from_finder(lrs, losses)

        plt.figure(figsize=(10, 5))
        plt.plot(lrs, losses, linewidth=2)
        plt.xscale("log")
        plt.xlabel("Learning rate")
        plt.ylabel("Smoothed loss")
        plt.title("LR finder")
        plt.grid(True, alpha=0.3, which="both")
        plt.tight_layout()
        plt.savefig(run_dir / "lr_finder.png", dpi=150)
        plt.close()

        save_json(
            run_dir / "lr_finder.json",
            {
                "lrs": lrs,
                "losses": losses,
                "recommended_max_lr": suggestion["recommended_max_lr"],
                "recommended_base_lr": suggestion["recommended_base_lr"],
                "min_loss_lr": suggestion["min_loss_lr"],
                "min_loss": suggestion["min_loss"],
                "best_slope_lr": suggestion["best_slope_lr"],
                "start_lr": start_lr,
                "end_lr": end_lr,
                "steps": len(lrs),
            },
        )

        print(
            "[LR-FINDER] max_lr={:.2e} | base_lr={:.2e} | min_loss_lr={:.2e}".format(
                suggestion["recommended_max_lr"],
                suggestion["recommended_base_lr"],
                suggestion["min_loss_lr"],
            )
        )
    return suggestion


def plot_history(history, run_dir: Path):
    epochs = list(range(1, len(history["train_loss"]) + 1))
    best_idx = int(np.argmax(history["val_miou_fg"])) if history["val_miou_fg"] else None
    fig, axes = plt.subplots(2, 3, figsize=(18, 10))

    def mark_best(ax):
        if best_idx is not None:
            ax.axvline(best_idx + 1, color="tab:green", linestyle="--", alpha=0.25)

    axes[0, 0].plot(epochs, history["train_loss"], label="train")
    axes[0, 0].plot(epochs, history["val_loss"], label="val")
    axes[0, 0].set_title("Loss")
    axes[0, 0].grid(True, alpha=0.3)
    axes[0, 0].legend()
    mark_best(axes[0, 0])

    axes[0, 1].plot(epochs, history["train_miou_fg"], label="train fg")
    axes[0, 1].plot(epochs, history["val_miou_fg"], label="val fg")
    if best_idx is not None:
        axes[0, 1].scatter([best_idx + 1], [history["val_miou_fg"][best_idx]], color="tab:green", zorder=3)
    axes[0, 1].set_title("Foreground mIoU")
    axes[0, 1].grid(True, alpha=0.3)
    axes[0, 1].legend()
    mark_best(axes[0, 1])

    axes[1, 0].plot(epochs, history["lr"], label="lr")
    axes[1, 0].set_title("Learning rate")
    axes[1, 0].set_yscale("log")
    axes[1, 0].grid(True, alpha=0.3, which="both")
    mark_best(axes[1, 0])

    axes[1, 1].plot(epochs, history["grad_norm"], label="grad norm")
    axes[1, 1].set_title("Gradient norm")
    axes[1, 1].grid(True, alpha=0.3)
    mark_best(axes[1, 1])

    axes[0, 2].plot(epochs, history["val_acc"], label="val acc", color="tab:purple")
    axes[0, 2].set_title("Validation accuracy")
    axes[0, 2].grid(True, alpha=0.3)
    mark_best(axes[0, 2])

    axes[1, 2].plot(epochs, history["overflow_steps"], label="overflow steps", color="tab:red")
    axes[1, 2].set_title("AMP overflows")
    axes[1, 2].grid(True, alpha=0.3)
    mark_best(axes[1, 2])

    for ax in axes.flat:
        ax.set_xlabel("Epoch")

    plt.tight_layout()
    plt.savefig(run_dir / "training_curves.png", dpi=150)
    plt.close(fig)


@torch.no_grad()
def save_prediction_preview(model, loader, run_dir: Path):
    model.eval()
    batch = next(iter(loader), None)
    if batch is None:
        return

    imgs, msks, names = batch
    imgs = imgs.to(DEVICE)
    msks = msks.to(DEVICE)

    with autocast(device_type=DEVICE.type, enabled=AMP_ENABLED):
        logits = forward_logits(model, imgs)
        logits = ensure_size(logits, msks)
    preds = torch.argmax(logits, dim=1).cpu().numpy()
    imgs_np = imgs.cpu().numpy().transpose(0, 2, 3, 1)
    imgs_np = np.clip((imgs_np * np.array([0.229, 0.224, 0.225]) + np.array([0.485, 0.456, 0.406])), 0, 1)
    msks_np = msks.cpu().numpy()

    n_show = min(MAX_VALID_PREVIEW, len(names))
    fig, axes = plt.subplots(n_show, 3, figsize=(14, 4 * n_show))
    if n_show == 1:
        axes = np.expand_dims(axes, axis=0)

    for i in range(n_show):
        axes[i, 0].imshow(imgs_np[i])
        axes[i, 0].set_title(f"Image: {names[i]}")
        axes[i, 0].axis("off")

        axes[i, 1].imshow(mask_to_color(msks_np[i]))
        axes[i, 1].set_title("Ground truth")
        axes[i, 1].axis("off")

        axes[i, 2].imshow(mask_to_color(preds[i]))
        axes[i, 2].set_title("Prediction")
        axes[i, 2].axis("off")

    plt.tight_layout()
    plt.savefig(run_dir / "validation_preview.png", dpi=150)
    plt.close(fig)


# =====================
# Main
# =====================


def main():
    models_dir = DATASET_DIR / "models"
    models_dir.mkdir(parents=True, exist_ok=True)

    run_id = get_next_run_id(models_dir)
    run_dir = models_dir / str(run_id)
    run_dir.mkdir(parents=True, exist_ok=True)

    img_dir, msk_dir = prepare_local_data(DATASET_DIR)
    all_names = list_image_pairs(img_dir, msk_dir)
    train_names, val_names = split_names(all_names)

    counts = compute_class_counts(msk_dir, train_names, NUM_CLASSES)
    class_weights = compute_class_weights(
        counts,
        boost_class_id=TARGET_CLASS_ID,
        boost_multiplier=TARGET_CLASS_WEIGHT_MULTIPLIER,
    )
    sample_weights, target_tile_count = compute_sample_weights(
        msk_dir,
        train_names,
        TARGET_CLASS_ID,
        TARGET_SAMPLE_BOOST,
    )

    config_path = run_dir / "config.json"
    save_json(
        config_path,
        {
            "run_id": run_id,
            "model_kind": MODEL_KIND,
            "pretrained_model": PRETRAINED_MODEL if MODEL_KIND == "segformer" else None,
            "img_size": IMG_SIZE,
            "num_classes": NUM_CLASSES,
            "batch_size": BATCH_SIZE,
            "grad_accum_steps": GRAD_ACCUM_STEPS,
            "epochs": EPOCHS,
            "base_lr": BASE_LR,
            "weight_decay": WEIGHT_DECAY,
            "num_workers": NUM_WORKERS,
            "use_amp": USE_AMP,
            "loss_kind": LOSS_KIND,
            "dice_weight": DICE_WEIGHT,
            "scheduler_kind": SCHEDULER_KIND,
            "seed": SEED,
            "train_ratio": 0.8,
            "run_lr_finder": RUN_LR_FINDER,
            "target_class_id": TARGET_CLASS_ID,
            "target_class_name": CLASS_NAMES[TARGET_CLASS_ID],
            "target_class_weight_multiplier": TARGET_CLASS_WEIGHT_MULTIPLIER,
            "target_sample_boost": TARGET_SAMPLE_BOOST,
        },
    )

    save_json(run_dir / "split.json", {"train": train_names, "val": val_names})
    save_json(
        run_dir / "class_distribution.json",
        {
            "train_counts": counts.tolist(),
            "train_frequencies": (counts / max(counts.sum(), 1)).tolist(),
            "class_names": CLASS_NAMES,
            "class_weights": class_weights.tolist(),
            "target_class_id": TARGET_CLASS_ID,
            "target_class_name": CLASS_NAMES[TARGET_CLASS_ID],
            "target_tile_count": target_tile_count,
            "target_tile_ratio": float(target_tile_count / max(len(train_names), 1)),
            "target_sample_boost": TARGET_SAMPLE_BOOST,
        },
    )

    print(f"[INFO] Run folder: {run_dir}")
    print(f"[INFO] Split: {len(train_names)} train / {len(val_names)} val")
    print(
        f"[INFO] Target class: {CLASS_NAMES[TARGET_CLASS_ID]} | "
        f"tiles with target: {target_tile_count}/{len(train_names)} | "
        f"sample boost: {TARGET_SAMPLE_BOOST:.1f}x"
    )
    print(f"[INFO] Class weights: {class_weights.numpy().round(3)}")

    train_dataset = SegDataset(img_dir, msk_dir, train_names, augment=True)
    train_sampler = WeightedRandomSampler(
        weights=torch.as_tensor(sample_weights, dtype=torch.double),
        num_samples=len(train_names),
        replacement=True,
    )
    train_loader = DataLoader(
        train_dataset,
        batch_size=BATCH_SIZE,
        sampler=train_sampler,
        shuffle=False,
        num_workers=NUM_WORKERS,
        pin_memory=PIN_MEMORY,
    )
    val_loader = DataLoader(
        SegDataset(img_dir, msk_dir, val_names, augment=False),
        batch_size=BATCH_SIZE,
        shuffle=False,
        num_workers=NUM_WORKERS,
        pin_memory=PIN_MEMORY,
    )

    model = build_model()
    n_params = sum(p.numel() for p in model.parameters()) / 1e6
    print(f"[INFO] Model parameters: {n_params:.2f}M")

    loss_fn = build_criterion(class_weights)

    lr_recommendation = None
    if RUN_LR_FINDER:
        lr_recommendation = run_lr_finder(model, train_loader, loss_fn, run_dir)
        if lr_recommendation is not None:
            print(
                f"[INFO] LR finder suggests max_lr={lr_recommendation['recommended_max_lr']:.2e} "
                f"(base_lr={lr_recommendation['recommended_base_lr']:.2e})"
            )

    actual_max_lr = BASE_LR
    if LR_FINDER_AUTO_APPLY and lr_recommendation is not None and SCHEDULER_KIND == "onecycle":
        actual_max_lr = lr_recommendation["recommended_max_lr"]
        print(f"[INFO] Auto-applied max_lr from finder: {actual_max_lr:.2e}")

    optimizer = build_optimizer(model)
    for pg in optimizer.param_groups:
        pg["lr"] = actual_max_lr if SCHEDULER_KIND == "onecycle" else BASE_LR
    scheduler = build_scheduler(optimizer, train_loader, max_lr=actual_max_lr if SCHEDULER_KIND == "onecycle" else None)
    scaler = GradScaler("cuda", enabled=AMP_ENABLED)

    history = {
        "train_loss": [],
        "val_loss": [],
        "train_ce_loss": [],
        "val_ce_loss": [],
        "train_dice_loss": [],
        "val_dice_loss": [],
        "train_miou": [],
        "val_miou": [],
        "train_miou_fg": [],
        "val_miou_fg": [],
        "train_f1_fg": [],
        "val_f1_fg": [],
        "train_acc": [],
        "val_acc": [],
        "lr": [],
        "grad_norm": [],
        "overflow_steps": [],
        "optimizer_steps": [],
        "epoch_time_sec": [],
    }
    best_miou_fg = -1.0
    best_epoch = 0
    patience = 0

    ckpt_path = run_dir / "best_model.pth"
    last_ckpt_path = run_dir / "last_model.pth"

    for epoch in range(1, EPOCHS + 1):
        t0 = time.time()
        train_metrics = train_one_epoch(model, train_loader, optimizer, scaler, loss_fn, scheduler)
        val_metrics = evaluate(model, val_loader, loss_fn)

        if SCHEDULER_KIND == "plateau":
            scheduler.step(val_metrics["mean_iou_fg"])

        elapsed = time.time() - t0

        history["train_loss"].append(train_metrics["loss"])
        history["val_loss"].append(val_metrics["loss"])
        history["train_ce_loss"].append(train_metrics["ce_loss"])
        history["val_ce_loss"].append(val_metrics["ce_loss"])
        history["train_dice_loss"].append(train_metrics["dice_loss"])
        history["val_dice_loss"].append(val_metrics["dice_loss"])
        history["train_miou"].append(train_metrics["mean_iou"])
        history["val_miou"].append(val_metrics["mean_iou"])
        history["train_miou_fg"].append(train_metrics["mean_iou_fg"])
        history["val_miou_fg"].append(val_metrics["mean_iou_fg"])
        history["train_f1_fg"].append(train_metrics["mean_f1_fg"])
        history["val_f1_fg"].append(val_metrics["mean_f1_fg"])
        history["train_acc"].append(train_metrics["overall_acc"])
        history["val_acc"].append(val_metrics["overall_acc"])
        history["lr"].append(float(optimizer.param_groups[0]["lr"]))
        history["grad_norm"].append(train_metrics["grad_norm"])
        history["overflow_steps"].append(train_metrics["overflow_steps"])
        history["optimizer_steps"].append(train_metrics["optimizer_steps"])
        history["epoch_time_sec"].append(elapsed)

        epoch_summary = {
            "epoch": epoch,
            "train_loss": train_metrics["loss"],
            "val_loss": val_metrics["loss"],
            "train_miou_fg": train_metrics["mean_iou_fg"],
            "val_miou_fg": val_metrics["mean_iou_fg"],
            "train_miou": train_metrics["mean_iou"],
            "val_miou": val_metrics["mean_iou"],
            "train_acc": train_metrics["overall_acc"],
            "val_acc": val_metrics["overall_acc"],
            "lr": float(optimizer.param_groups[0]["lr"]),
            "grad_norm": train_metrics["grad_norm"],
            "overflow_steps": train_metrics["overflow_steps"],
            "optimizer_steps": train_metrics["optimizer_steps"],
            "epoch_time_sec": elapsed,
        }
        save_json(run_dir / f"epoch_{epoch:03d}.json", {**epoch_summary, "train_metrics": train_metrics, "val_metrics": val_metrics})
        save_json(run_dir / "history.json", history)
        save_csv(
            run_dir / "history.csv",
            [
                {
                    "epoch": i + 1,
                    **{k: history[k][i] for k in history},
                }
                for i in range(len(history["train_loss"]))
            ],
            ["epoch"] + list(history.keys()),
        )

        save_checkpoint(
            last_ckpt_path,
            {
                "epoch": epoch,
                "model_state_dict": model.state_dict(),
                "optimizer_state_dict": optimizer.state_dict(),
                "best_miou_fg": best_miou_fg,
                "history": history,
                "config": json.loads(config_path.read_text()),
            },
        )

        if val_metrics["mean_iou_fg"] > best_miou_fg:
            best_miou_fg = val_metrics["mean_iou_fg"]
            best_epoch = epoch
            patience = 0
            save_checkpoint(
                ckpt_path,
                {
                    "epoch": epoch,
                    "model_state_dict": model.state_dict(),
                    "optimizer_state_dict": optimizer.state_dict(),
                    "best_miou_fg": best_miou_fg,
                    "history": history,
                    "best_val_metrics": val_metrics,
                    "config": json.loads(config_path.read_text()),
                },
            )
        else:
            patience += 1

        print(
            f"Epoch {epoch:02d}/{EPOCHS} | "
            f"train_loss={train_metrics['loss']:.4f} val_loss={val_metrics['loss']:.4f} | "
            f"train_mIoU_fg={train_metrics['mean_iou_fg']:.4f} val_mIoU_fg={val_metrics['mean_iou_fg']:.4f} | "
            f"LR={optimizer.param_groups[0]['lr']:.2e} | "
            f"grad_norm={train_metrics['grad_norm']:.2f} | "
            f"overflow={train_metrics['overflow_steps']} | "
            f"time={elapsed:.1f}s"
        )

        if patience >= EARLY_STOP_PATIENCE:
            print(f"[EARLY STOP] No improvement for {EARLY_STOP_PATIENCE} epochs")
            break

    plot_history(history, run_dir)

    best_state = torch.load(ckpt_path, map_location=DEVICE)
    model.load_state_dict(best_state["model_state_dict"])
    best_metrics = evaluate(model, val_loader, loss_fn)
    save_prediction_preview(model, val_loader, run_dir)
    save_json(run_dir / "final_val_metrics.json", best_metrics)

    diag = metric_diagnostics(best_metrics)
    building_metrics = {
        "building_iou": float(best_metrics["iou"][TARGET_CLASS_ID]),
        "building_precision": float(best_metrics["precision"][TARGET_CLASS_ID]),
        "building_recall": float(best_metrics["recall"][TARGET_CLASS_ID]),
        "building_f1": float(best_metrics["f1"][TARGET_CLASS_ID]),
    }
    diagnostics = {
        "train_val_miou_fg_gap": float(history["train_miou_fg"][-1] - history["val_miou_fg"][-1]) if history["train_miou_fg"] else None,
        "best_epoch": best_epoch,
        "best_val_miou_fg": best_miou_fg,
        "final_val_miou_fg": best_metrics["mean_iou_fg"],
        "final_val_acc": best_metrics["overall_acc"],
        **building_metrics,
        "worst_fg_class": diag["worst_fg_class"],
        "worst_fg_iou": diag["worst_fg_iou"],
        "rarest_fg_class": diag["rarest_fg_class"],
        "rarest_fg_support": diag["rarest_fg_support"],
        "total_overflow_steps": int(sum(history["overflow_steps"])),
        "lr_recommendation": lr_recommendation,
        "notes": [
            "If overflow steps are non-zero, reduce LR or increase grad clipping.",
            "If the worst foreground IoU is very low, consider CE+Dice or focal loss.",
            "Report foreground metrics separately from overall metrics.",
        ],
    }
    if diagnostics["total_overflow_steps"] > 0:
        diagnostics["notes"].append(
            f"Observed {diagnostics['total_overflow_steps']} AMP overflow steps; lower max_lr or grad clip if stability worsens."
        )
    if best_epoch == len(history["val_miou_fg"]):
        diagnostics["notes"].append("Best validation foreground mIoU happened at the last epoch; consider training longer.")
    save_json(run_dir / "diagnostics.json", diagnostics)

    summary = {
        "run_id": run_id,
        "model_kind": MODEL_KIND,
        "loss_kind": LOSS_KIND,
        "scheduler_kind": SCHEDULER_KIND,
        "best_epoch": best_epoch,
        "best_miou_fg": best_miou_fg,
        "final_val_miou_fg": best_metrics["mean_iou_fg"],
        "final_val_miou": best_metrics["mean_iou"],
        "final_val_f1_fg": best_metrics["mean_f1_fg"],
        "final_val_acc": best_metrics["overall_acc"],
        "train_val_miou_fg_gap": diagnostics["train_val_miou_fg_gap"],
        "worst_fg_class": diagnostics["worst_fg_class"],
        "worst_fg_iou": diagnostics["worst_fg_iou"],
        "rarest_fg_class": diagnostics["rarest_fg_class"],
        "rarest_fg_support": diagnostics["rarest_fg_support"],
        "total_overflow_steps": diagnostics["total_overflow_steps"],
        **building_metrics,
        "lr_recommendation": lr_recommendation,
        "class_weights": class_weights.tolist(),
        "notes": [
            "Foreground mIoU is the primary score because background dominates the dataset.",
            "Building-aware training oversamples tiles containing buildings and boosts their loss weight.",
            "Use lr_finder.png and training_curves.png for the report.",
            "Check diagnostics.json for gradient overflow and rare-class warnings.",
        ],
    }
    save_json(run_dir / "summary.json", summary)

    report_lines = [
        f"Run {run_id}",
        f"Model: {MODEL_KIND}",
        f"Best epoch: {best_epoch}",
        f"Best foreground mIoU: {best_miou_fg:.4f}",
        f"Final foreground mIoU: {best_metrics['mean_iou_fg']:.4f}",
        f"Building IoU: {building_metrics['building_iou']:.4f}",
        f"Final foreground F1: {best_metrics['mean_f1_fg']:.4f}",
        f"Final accuracy: {best_metrics['overall_acc']:.4f}",
        f"Overflow steps: {diagnostics['total_overflow_steps']}",
        f"LR finder max_lr: {lr_recommendation['recommended_max_lr']:.2e}" if lr_recommendation is not None else "LR finder max_lr: n/a",
    ]
    (run_dir / "summary.txt").write_text("\n".join(report_lines), encoding="utf-8")

    print("\n[INFO] Training complete")
    print(f"[INFO] Best checkpoint: {ckpt_path}")
    print(f"[INFO] Best epoch: {best_epoch}")
    print(f"[INFO] Best foreground mIoU: {best_miou_fg:.4f}")
    print(f"[INFO] Final foreground mIoU: {best_metrics['mean_iou_fg']:.4f}")
    if lr_recommendation is not None:
        print(f"[INFO] LR finder max_lr: {lr_recommendation['recommended_max_lr']:.2e}")


if __name__ == "__main__":
    main()

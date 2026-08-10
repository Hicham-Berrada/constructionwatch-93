import random
import time
import json
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms

# ═══════════════════════════════════════════════════════════════════════
#  CONFIGURATION  —  Modifier les chemins ci-dessous pour votre machine
# ═══════════════════════════════════════════════════════════════════════

# ── Montage Google Drive (Colab) ──
from google.colab import drive
drive.mount('/content/drive')

# ─── Chemins ───
DATASET_DIR = Path("/content/drive/MyDrive/const_illeg/dataset")  # <- ADAPTER
MODEL_RUN_ID = 0
CKPT_PATH = DATASET_DIR / "models" / str(MODEL_RUN_ID) / "best_model.pth"

# ─── Paramètres modèle ───
IMG_SIZE = 256
NUM_CLASSES = 6
BATCH_SIZE = 4          # Augmentez si vous avez de la RAM (8, 16…)

# ─── Paramètres évaluation rapide ───
# MAX_SAMPLES = None  -> évalue tout le split val
# MAX_SAMPLES = 100   -> évalue les 100 premières images du val (très rapide)
MAX_SAMPLES = 100

# ─── Sortie ───
OUTPUT_DIR = DATASET_DIR / "models" / str(MODEL_RUN_ID) / "eval_results"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

# ─── Device ───
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
PIN_MEMORY = (DEVICE.type == "cuda")

# ─── Split ───
SPLIT = 0.8
SEED = 42

NAMES = [
    "Fond", "Classe 1", "Classe 2", "Classe 3", "Classe 4", "Classe 5"
]


# ═══════════════════════════════════════════════════════════════════════
#  DATASET
# ═══════════════════════════════════════════════════════════════════════

class SegDataset(Dataset):
    def __init__(self, img_dir, msk_dir, filenames):
        self.img_dir = img_dir
        self.msk_dir = msk_dir
        self.filenames = filenames
        self.norm = transforms.Normalize(
            mean=[0.485, 0.456, 0.406],
            std=[0.229, 0.224, 0.225]
        )

    def __len__(self):
        return len(self.filenames)

    def __getitem__(self, idx):
        fname = self.filenames[idx]
        img = Image.open(self.img_dir / fname).convert("RGB")
        msk = Image.open(self.msk_dir / fname).convert("L")
        img = np.array(img, dtype=np.float32) / 255.0
        msk = np.array(msk, dtype=np.int64)
        img = torch.from_numpy(np.transpose(img, (2, 0, 1)))
        img = self.norm(img)
        return img, torch.from_numpy(msk), fname


# ═══════════════════════════════════════════════════════════════════════
#  U-NET (copie exacte)
# ═══════════════════════════════════════════════════════════════════════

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
        self.pool = nn.Sequential(
            nn.MaxPool2d(2),
            DoubleConv(in_ch, out_ch)
        )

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
    def __init__(self, n_classes=NUM_CLASSES):
        super().__init__()
        self.inconv = DoubleConv(3, 16)
        self.down1 = Down(16, 32)
        self.down2 = Down(32, 64)
        self.down3 = Down(64, 128)
        self.down4 = Down(128, 256)
        self.up1 = Up(256, 128)
        self.up2 = Up(128, 64)
        self.up3 = Up(64, 32)
        self.up4 = Up(32, 16)
        self.outc = nn.Conv2d(16, n_classes, 1)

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


# ═══════════════════════════════════════════════════════════════════════
#  MÉTRIQUES
# ═══════════════════════════════════════════════════════════════════════

@torch.no_grad()
def compute_confusion_matrix(preds, targets, n_classes):
    preds = preds.view(-1)
    targets = targets.view(-1)
    mask = (targets >= 0) & (targets < n_classes)
    preds = preds[mask]
    targets = targets[mask]
    cm = torch.zeros(n_classes, n_classes, dtype=torch.int64, device=preds.device)
    for t, p in zip(targets, preds):
        cm[t, p] += 1
    return cm


def compute_metrics_from_cm(cm):
    cm = cm.float()
    tp = cm.diag()
    fp = cm.sum(dim=0) - tp
    fn = cm.sum(dim=1) - tp
    support = cm.sum(dim=1)

    iou = tp / (tp + fp + fn + 1e-6)
    precision = tp / (tp + fp + 1e-6)
    recall = tp / (tp + fn + 1e-6)
    f1 = 2 * (precision * recall) / (precision + recall + 1e-6)

    return {
        "iou": iou.cpu().numpy().tolist(),
        "precision": precision.cpu().numpy().tolist(),
        "recall": recall.cpu().numpy().tolist(),
        "f1": f1.cpu().numpy().tolist(),
        "support": support.cpu().numpy().tolist(),
    }


def evaluate_light(model, loader, device, n_classes, max_samples=None):
    """
    Évalue le modèle.  Si max_samples est un entier,
    s'arrête après max_samples images (très rapide).
    """
    model.eval()
    total_cm = torch.zeros(n_classes, n_classes, dtype=torch.int64, device=device)
    total_loss = 0.0
    criterion = nn.CrossEntropyLoss()
    processed = 0
    n_batches = len(loader)

    t_start = time.time()

    for batch_idx, (imgs, msks, _) in enumerate(loader):
        imgs, msks = imgs.to(device), msks.to(device)

        if device.type == "cuda":
            with torch.cuda.amp.autocast():
                out = model(imgs)
        else:
            out = model(imgs)

        loss = criterion(out, msks).item()
        total_loss += loss
        preds = torch.argmax(out, dim=1)
        total_cm += compute_confusion_matrix(preds, msks, n_classes)

        processed += imgs.size(0)

        # Affichage progressif toutes les 50 batches
        if (batch_idx + 1) % 50 == 0 or batch_idx == 0:
            elapsed = time.time() - t_start
            speed = processed / elapsed if elapsed > 0 else 0
            print(f"  [{batch_idx+1}/{n_batches}] {processed} images | "
                  f"{speed:.1f} img/s | elapsed {elapsed:.1f}s")

        if max_samples is not None and processed >= max_samples:
            break

    total_time = time.time() - t_start
    metrics = compute_metrics_from_cm(total_cm)
    metrics["loss"] = total_loss / len(loader)
    metrics["mean_iou"] = np.mean(metrics["iou"])
    metrics["mean_f1"] = np.mean(metrics["f1"])
    metrics["overall_acc"] = total_cm.diag().sum().item() / total_cm.sum().item()
    metrics["total_time_sec"] = total_time
    metrics["images_processed"] = processed
    return metrics


def print_report(metrics, class_names=None):
    if class_names is None:
        class_names = [f"Class {i}" for i in range(len(metrics["iou"]))]

    print("\n" + "=" * 80)
    print("RAPPORT D'ÉVALUATION (LÉGER)")
    print("=" * 80)
    print(f"{'Classe':<15} {'Support':>10} {'IoU':>10} {'Prec':>10} {'Rec':>10} {'F1':>10}")
    print("-" * 80)
    for i, name in enumerate(class_names):
        print(f"{name:<15} {int(metrics['support'][i]):>10} "
              f"{metrics['iou'][i]:>10.4f} {metrics['precision'][i]:>10.4f} "
              f"{metrics['recall'][i]:>10.4f} {metrics['f1'][i]:>10.4f}")
    print("-" * 80)
    print(f"{'mIoU / mF1':<15} {'':>10} {metrics['mean_iou']:>10.4f} {'':>10} "
          f"{'':>10} {metrics['mean_f1']:>10.4f}")
    print(f"{'Overall Acc':<15} {'':>10} {metrics['overall_acc']:>10.4f}")
    print(f"{'Loss':<15} {'':>10} {metrics['loss']:>10.4f}")
    print(f"{'Images':<15} {'':>10} {metrics['images_processed']:>10}")
    print(f"{'Temps (s)':<15} {'':>10} {metrics['total_time_sec']:>10.1f}")
    print("=" * 80)


# ═══════════════════════════════════════════════════════════════════════
#  MAIN
# ═══════════════════════════════════════════════════════════════════════

if __name__ == "__main__":
    print(f"\n{'='*60}")
    print(f"  eval_leger.py  —  Évaluation rapide U-Net")
    print(f"  Device : {DEVICE}")
    print(f"  Checkpoint : {CKPT_PATH}")
    print(f"{'='*60}\n")

    if DEVICE.type == "cpu":
        print("[INFO] Mode CPU : l'évaluation sera lente.")
        print("       Astuce : réduisez MAX_SAMPLES (ex: 50 ou 100) pour un test rapide.\n")

    # ── Recherche des données ──
    img_dir = DATASET_DIR / "images"
    msk_dir = DATASET_DIR / "masks"

    if not img_dir.exists() or not msk_dir.exists():
        candidates = [p for p in DATASET_DIR.iterdir() if p.is_dir()]
        for c in candidates:
            if (c / "images").exists() and (c / "masks").exists():
                img_dir = c / "images"
                msk_dir = c / "masks"
                break

    if not img_dir.exists() or not msk_dir.exists():
        raise FileNotFoundError(f"images/ et masks/ non trouvés dans {DATASET_DIR}")

    all_names = sorted({p.name for p in img_dir.glob("*.png")} &
                       {p.name for p in msk_dir.glob("*.png")})
    if len(all_names) == 0:
        raise FileNotFoundError(f"Aucune paire .png trouvée dans {img_dir} / {msk_dir}")

    random.seed(SEED)
    random.shuffle(all_names)
    split = int(SPLIT * len(all_names))
    val_names = all_names[split:]

    # Limiter si demandé
    if MAX_SAMPLES is not None and len(val_names) > MAX_SAMPLES:
        val_names = val_names[:MAX_SAMPLES]
        print(f"[INFO] Mode RAPIDE : évaluation sur {MAX_SAMPLES} images val.")
    else:
        print(f"[INFO] Évaluation sur {len(val_names)} images val (total dataset: {len(all_names)}).")

    val_loader = DataLoader(
        SegDataset(img_dir, msk_dir, val_names),
        batch_size=BATCH_SIZE,
        shuffle=False,
        num_workers=0,
        pin_memory=PIN_MEMORY,
    )

    # ── Modèle ──
    model = UNet(n_classes=NUM_CLASSES).to(DEVICE)
    if not CKPT_PATH.exists():
        raise FileNotFoundError(f"Checkpoint introuvable : {CKPT_PATH}")

    ckpt = torch.load(CKPT_PATH, map_location=DEVICE, weights_only=False)
    state_dict = ckpt["model_state_dict"]
    if any(k.startswith("_orig_mod.") for k in state_dict.keys()):
        state_dict = {k.replace("_orig_mod.", ""): v for k, v in state_dict.items()}
    model.load_state_dict(state_dict)
    print(f"[CKPT] Modèle chargé (epoch {ckpt.get('epoch', '?')}, "
          f"best_mIoU={ckpt.get('best_miou', 0):.4f})")

    # ── Évaluation ──
    print("\n--- Évaluation VAL ---")
    val_metrics = evaluate_light(
        model, val_loader, DEVICE, NUM_CLASSES,
        max_samples=None  # déjà limité au niveau du dataset
    )
    print_report(val_metrics, class_names=NAMES)

    # ── Sauvegarde JSON ──
    json_path = OUTPUT_DIR / "eval_leger_results.json"
    with open(json_path, "w") as f:
        json.dump(val_metrics, f, indent=2)
    print(f"\n📄 Résultats sauvegardés : {json_path}")

import contextlib
import json
import random
import shutil
import time
import zipfile
from pathlib import Path

import numpy as np
from PIL import Image

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
from torch.amp import autocast, GradScaler
from torchvision import transforms

# ── Montage Google Drive (Colab) ──
from google.colab import drive
drive.mount('/content/drive')

print(f"\n{'='*60}")
print(f"  Démarrage entraînement U-Net Segmentation")
print(f"  PyTorch : {torch.__version__} | GPU : {torch.cuda.is_available()}")
print(f"{'='*60}\n")

# ── Configuration ──
DATASET_DIR = Path('/content/drive/MyDrive/const_illeg/dataset')
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

IMG_SIZE = 256
NUM_CLASSES = 6
BATCH_SIZE = 4          # micro-batch
GRAD_ACCUM_STEPS = 4    # batch effectif = BATCH_SIZE * GRAD_ACCUM_STEPS
EPOCHS = 50
LR = 1e-3
NUM_WORKERS = 0
USE_AMP = True

# ── Dossier de run auto-incrémenté ──
MODELS_DIR = DATASET_DIR / "models"
MODELS_DIR.mkdir(parents=True, exist_ok=True)


def get_next_run_id():
    """Trouve le prochain ID numérique disponible dans dataset/models/."""
    existing = []
    for p in MODELS_DIR.iterdir():
        if p.is_dir() and p.name.isdigit():
            existing.append(int(p.name))
    return max(existing) + 1 if existing else 1


RUN_ID = get_next_run_id()
RUN_DIR = MODELS_DIR / str(RUN_ID)
RUN_DIR.mkdir(parents=True, exist_ok=True)
CKPT_PATH = RUN_DIR / "best_model.pth"

# Sauvegarde des hyperparamètres pour comparaison inter-run
config = {
    "run_id": RUN_ID,
    "img_size": IMG_SIZE,
    "num_classes": NUM_CLASSES,
    "batch_size": BATCH_SIZE,
    "grad_accum_steps": GRAD_ACCUM_STEPS,
    "epochs": EPOCHS,
    "lr": LR,
    "num_workers": NUM_WORKERS,
    "use_amp": USE_AMP,
}
with open(RUN_DIR / "config.json", "w") as f:
    json.dump(config, f, indent=2)

print(f"[INFO] Run ID : {RUN_ID} | Dossier : {RUN_DIR}")

# ── Local dataset (Colab SSD) ──
LOCAL_DATASET = Path('/content/local_dataset')
LOCAL_ZIP = LOCAL_DATASET / 'dataset.zip'
ZIP_PATH = DATASET_DIR / 'dataset.zip'


def prepare_local_data():
    """
    Copie dataset.zip depuis Google Drive vers le disque local Colab,
    puis extrait les dossiers images/ et masks/.
    """
    # Vérifier si déjà extrait
    local_img_dir = LOCAL_DATASET / 'images'
    local_msk_dir = LOCAL_DATASET / 'masks'
    if local_img_dir.exists() and local_msk_dir.exists():
        if any(local_img_dir.glob('*.png')) and any(local_msk_dir.glob('*.png')):
            print(f"[INFO] Données déjà extraites dans {LOCAL_DATASET}, copie sautée.")
            return local_img_dir, local_msk_dir

    if not ZIP_PATH.exists():
        raise FileNotFoundError(
            f"\n❌ Le zip n'existe pas sur Google Drive : {ZIP_PATH}\n"
            f"   Upload ton fichier 'dataset.zip' ici : {DATASET_DIR}\n"
            f"   Structure attendue : dataset.zip -> images/ et masks/\n"
            f"   Puis relance l'entraînement."
        )

    LOCAL_DATASET.mkdir(parents=True, exist_ok=True)

    # 1. Copie rapide (1 seul gros fichier)
    if not LOCAL_ZIP.exists():
        zip_size = ZIP_PATH.stat().st_size
        print(f"[COPY] Copie de {ZIP_PATH.name} ({zip_size/1e9:.2f} GB) vers disque local...")
        t0 = time.time()
        shutil.copy2(str(ZIP_PATH), str(LOCAL_ZIP))
        print(f"[COPY] Terminé en {time.time()-t0:.1f}s")

    # 2. Extraction rapide (SSD local)
    print(f"[EXTRACT] Extraction de {LOCAL_ZIP.name} dans {LOCAL_DATASET}...")
    t0 = time.time()
    with zipfile.ZipFile(LOCAL_ZIP, 'r') as z:
        z.extractall(path=LOCAL_DATASET)
    print(f"[EXTRACT] Terminé en {time.time()-t0:.1f}s")

    # 3. Nettoyage pour libérer l'espace
    LOCAL_ZIP.unlink()
    print(f"[CLEAN] Zip local supprimé pour libérer l'espace")

    # 4. Vérifier la structure
    if not local_img_dir.exists() or not local_msk_dir.exists():
        # Parfois le zip contient un sous-dossier racine
        candidates = [p for p in LOCAL_DATASET.iterdir() if p.is_dir()]
        for c in candidates:
            if (c / 'images').exists() and (c / 'masks').exists():
                local_img_dir = c / 'images'
                local_msk_dir = c / 'masks'
                break
        if not local_img_dir.exists() or not local_msk_dir.exists():
            raise FileNotFoundError(
                f"Structure inattendue après extraction.\n"
                f"Contenu de {LOCAL_DATASET} : {list(LOCAL_DATASET.iterdir())}\n"
                f"Le zip doit contenir directement 'images/' et 'masks/' (ou dans un sous-dossier)."
            )

    return local_img_dir, local_msk_dir


# ── Préparation des données ──
LOCAL_IMG_DIR, LOCAL_MSK_DIR = prepare_local_data()

# ── Dataset ──
class SegDataset(Dataset):
    def __init__(self, img_dir, msk_dir, filenames, augment=False):
        self.img_dir = img_dir
        self.msk_dir = msk_dir
        self.filenames = filenames
        self.augment = augment
        self.norm = transforms.Normalize(mean=[0.485, 0.456, 0.406],
                                         std=[0.229, 0.224, 0.225])

    def __len__(self):
        return len(self.filenames)

    def __getitem__(self, idx):
        fname = self.filenames[idx]
        img = Image.open(self.img_dir / fname).convert("RGB")
        msk = Image.open(self.msk_dir / fname).convert("L")
        img = np.array(img, dtype=np.float32) / 255.0
        msk = np.array(msk, dtype=np.int64)
        img = torch.from_numpy(np.transpose(img, (2, 0, 1)))
        msk = torch.from_numpy(msk)

        # --- Augmentations géométriques (image + mask) ---
        if self.augment:
            if random.random() > 0.5:
                img = torch.flip(img, dims=[2])
                msk = torch.flip(msk, dims=[1])
            if random.random() > 0.5:
                img = torch.flip(img, dims=[1])
                msk = torch.flip(msk, dims=[0])
            k = random.choice([0, 1, 2, 3])
            if k > 0:
                img = torch.rot90(img, k=k, dims=[1, 2])
                msk = torch.rot90(msk, k=k, dims=[0, 1])

        img = self.norm(img)
        return img, msk


# ── Train / Val split ──
all_names = sorted({p.name for p in LOCAL_IMG_DIR.glob("*.png")} &
                   {p.name for p in LOCAL_MSK_DIR.glob("*.png")})
if len(all_names) == 0:
    raise FileNotFoundError(
        f"Aucune paire image/mask trouvée dans {LOCAL_IMG_DIR} / {LOCAL_MSK_DIR}"
    )
random.seed(42)
random.shuffle(all_names)
split = int(0.8 * len(all_names))
train_names, val_names = all_names[:split], all_names[split:]


def compute_class_weights(msk_dir, filenames, n_classes):
    """Median frequency balancing pour segmentation déséquilibrée."""
    counts = np.zeros(n_classes, dtype=np.float64)
    for fname in filenames:
        msk = np.array(Image.open(msk_dir / fname).convert("L"), dtype=np.int64)
        for c in range(n_classes):
            counts[c] += (msk == c).sum()
    freqs = counts / counts.sum()
    median_freq = np.median(freqs)
    weights = median_freq / (freqs + 1e-8)
    # Clamp pour éviter d'exploser les gradients sur les classes quasi-absentes
    weights = np.clip(weights, 0.1, 50.0)
    return torch.tensor(weights, dtype=torch.float32)


class_weights = compute_class_weights(LOCAL_MSK_DIR, train_names, NUM_CLASSES)
print(f"[INFO] Poids des classes : {class_weights.numpy().round(2)}")

train_loader = DataLoader(
    SegDataset(LOCAL_IMG_DIR, LOCAL_MSK_DIR, train_names, augment=True),
    batch_size=BATCH_SIZE,
    shuffle=True,
    num_workers=NUM_WORKERS,
    pin_memory=True,
)
val_loader = DataLoader(
    SegDataset(LOCAL_IMG_DIR, LOCAL_MSK_DIR, val_names, augment=False),
    batch_size=BATCH_SIZE,
    shuffle=False,
    num_workers=NUM_WORKERS,
    pin_memory=True,
)

print(f"[INFO] Dataset : {len(train_names)} train / {len(val_names)} val | "
      f"{len(train_loader)} train batches / {len(val_loader)} val batches")
print(f"[INFO] Device : {DEVICE} | Micro-batch : {BATCH_SIZE} | "
      f"Accumulation : {GRAD_ACCUM_STEPS} | Batch effectif : {BATCH_SIZE * GRAD_ACCUM_STEPS} | "
      f"Epochs : {EPOCHS} | LR : {LR} | AMP : {USE_AMP}")


# ── U-Net simple ──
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
        self.inconv = DoubleConv(3, 32)
        self.down1 = Down(32, 64)
        self.down2 = Down(64, 128)
        self.down3 = Down(128, 256)
        self.down4 = Down(256, 512)
        self.up1 = Up(512, 256)
        self.up2 = Up(256, 128)
        self.up3 = Up(128, 64)
        self.up4 = Up(64, 32)
        self.outc = nn.Conv2d(32, n_classes, 1)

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


model = UNet().to(DEVICE)

# torch.compile() désactivé : incompatible avec PyTorch 2.11.0+cu128 sur Colab
# (AttributeError: module 'torch._dynamo' has no attribute 'utils')

print(f"[INFO] UNet initialisé : {sum(p.numel() for p in model.parameters())/1e6:.2f}M params")

criterion = nn.CrossEntropyLoss(weight=class_weights.to(DEVICE))
optimizer = torch.optim.Adam(model.parameters(), lr=LR)
scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
    optimizer, mode="max", patience=5, factor=0.5
)
scaler = GradScaler('cuda') if USE_AMP else None


# ── Checkpoint helpers ──
def save_checkpoint(epoch, model, optimizer, best_miou, history):
    torch.save({
        "epoch": epoch,
        "model_state_dict": model.state_dict(),
        "optimizer_state_dict": optimizer.state_dict(),
        "best_miou": best_miou,
        "history": history,
    }, CKPT_PATH)


def load_checkpoint():
    if CKPT_PATH.exists():
        ckpt = torch.load(CKPT_PATH, map_location=DEVICE)
        model.load_state_dict(ckpt["model_state_dict"])
        optimizer.load_state_dict(ckpt["optimizer_state_dict"])
        print(f"[CKPT] Reprise depuis l'époque {ckpt['epoch']} "
              f"(best_mIoU={ckpt['best_miou']:.4f})")
        return ckpt["epoch"], ckpt["best_miou"], ckpt.get(
            "history",
            {k: [] for k in ["train_loss", "val_loss", "train_miou", "val_miou"]}
        )
    return 0, 0.0, {k: [] for k in ["train_loss", "val_loss", "train_miou", "val_miou"]}


start_epoch, best_miou, history = load_checkpoint()


# ── Metrics ──
def compute_iou(preds, targets, n_classes=NUM_CLASSES, smooth=1e-6):
    preds = torch.argmax(preds, dim=1).view(-1)
    targets = targets.view(-1)
    ious = []
    for c in range(n_classes):
        inter = ((preds == c) & (targets == c)).sum().item()
        union = ((preds == c) | (targets == c)).sum().item()
        if union:
            ious.append((inter + smooth) / (union + smooth))
    return np.mean(ious) if ious else 0.0


# ── Train / Val ──
def train_epoch(model, loader, criterion, optimizer, scaler, accum_steps):
    model.train()
    total_loss = total_iou = 0.0
    n_batches = len(loader)
    t0 = time.time()
    optimizer.zero_grad()
    for batch_idx, (imgs, msks) in enumerate(loader, 1):
        imgs, msks = imgs.to(DEVICE), msks.to(DEVICE)

        with autocast(device_type='cuda') if USE_AMP else torch.no_grad():
            out = model(imgs)
            loss = criterion(out, msks) / accum_steps

        if USE_AMP:
            scaler.scale(loss).backward()
        else:
            loss.backward()

        total_loss += loss.item() * accum_steps
        total_iou += compute_iou(out, msks)

        if batch_idx % accum_steps == 0 or batch_idx == n_batches:
            if USE_AMP:
                scaler.step(optimizer)
                scaler.update()
            else:
                optimizer.step()
            optimizer.zero_grad()

        if batch_idx % 50 == 0 or batch_idx == n_batches:
            print(f"  [Train] batch {batch_idx}/{n_batches} | "
                  f"loss={loss.item() * accum_steps:.4f} | "
                  f"elapsed={time.time()-t0:.1f}s")
    return total_loss / n_batches, total_iou / n_batches


@torch.no_grad()
def val_epoch(model, loader, criterion):
    model.eval()
    total_loss = total_iou = 0.0
    n_batches = len(loader)
    t0 = time.time()
    for batch_idx, (imgs, msks) in enumerate(loader, 1):
        imgs, msks = imgs.to(DEVICE), msks.to(DEVICE)
        with autocast(device_type='cuda') if USE_AMP else torch.no_grad():
            out = model(imgs)
            loss = criterion(out, msks).item()
        total_loss += loss
        total_iou += compute_iou(out, msks)
        if batch_idx % 50 == 0 or batch_idx == n_batches:
            print(f"  [Val]   batch {batch_idx}/{n_batches} | "
                  f"loss={loss:.4f} | elapsed={time.time()-t0:.1f}s")
    return total_loss / n_batches, total_iou / n_batches


# ── Entraînement ──
for epoch in range(start_epoch + 1, EPOCHS + 1):
    tl, ti = train_epoch(model, train_loader, criterion, optimizer, scaler, GRAD_ACCUM_STEPS)
    vl, vi = val_epoch(model, val_loader, criterion)
    scheduler.step(vi)
    history["train_loss"].append(tl)
    history["val_loss"].append(vl)
    history["train_miou"].append(ti)
    history["val_miou"].append(vi)
    print(f"Epoch {epoch:02d}/{EPOCHS} — "
          f"train_loss={tl:.4f} train_mIoU={ti:.4f} | "
          f"val_loss={vl:.4f} val_mIoU={vi:.4f} | "
          f"LR={optimizer.param_groups[0]['lr']:.6f}")
    if vi > best_miou:
        best_miou = vi
        save_checkpoint(epoch, model, optimizer, best_miou, history)
        print(f"  💾 Nouveau meilleur modèle sauvegardé (mIoU={vi:.4f})")

print(f"\n✅ Entraînement terminé. Meilleur val_mIoU : {best_miou:.4f}")
print(f"📁 Checkpoint : {CKPT_PATH}")

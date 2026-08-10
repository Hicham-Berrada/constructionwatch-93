import random
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms

# ── Montage Google Drive (Colab) ──
from google.colab import drive
drive.mount('/content/drive')

# ── Configuration (doit correspondre à colab_train_unet.py) ──
IMG_SIZE = 256
NUM_CLASSES = 6
BATCH_SIZE = 4

# ─── Chemins (Colab / local) ───
DEFAULT_DATASET = Path("/content/drive/MyDrive/const_illeg/dataset")
LOCAL_DATASET = Path("/content/local_dataset")

# ⬇️ RENSEIGNE ICI LE NUMÉRO DU RUN À ÉVALUER
MODEL_RUN_ID = 0
DEFAULT_CKPT = DEFAULT_DATASET / "models" / str(MODEL_RUN_ID) / "best_model.pth"

# ⬇️ PARAMÈTRES D'ÉVALUATION
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
LOCAL = False          # True = utilise /content/local_dataset
SPLIT = 0.8
SEED = 42

# ─── Dataset ───
class SegDataset(Dataset):
    def __init__(self, img_dir, msk_dir, filenames):
        self.img_dir = img_dir
        self.msk_dir = msk_dir
        self.filenames = filenames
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
        img = self.norm(img)
        return img, torch.from_numpy(msk), fname


# ─── U-Net (copie exacte de colab_train_unet.py) ───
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


# ─── Métriques ───
@torch.no_grad()
def compute_confusion_matrix(preds, targets, n_classes):
    """Retourne une matrice de confusion [n_classes, n_classes]"""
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
    """Retourne IoU, Precision, Recall, F1, Support par classe."""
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
        "iou": iou.cpu().numpy(),
        "precision": precision.cpu().numpy(),
        "recall": recall.cpu().numpy(),
        "f1": f1.cpu().numpy(),
        "support": support.cpu().numpy(),
    }


def evaluate(model, loader, device, n_classes):
    model.eval()
    total_cm = torch.zeros(n_classes, n_classes, dtype=torch.int64, device=device)
    total_loss = 0.0
    all_preds = []
    all_targets = []
    criterion = nn.CrossEntropyLoss()

    for imgs, msks, _ in loader:
        imgs, msks = imgs.to(device), msks.to(device)
        if device.type == 'cuda':
            with torch.cuda.amp.autocast():
                out = model(imgs)
        else:
            out = model(imgs)
        loss = criterion(out, msks).item()
        total_loss += loss
        preds = torch.argmax(out, dim=1)
        total_cm += compute_confusion_matrix(preds, msks, n_classes)
        all_preds.append(preds.cpu().numpy())
        all_targets.append(msks.cpu().numpy())

    metrics = compute_metrics_from_cm(total_cm)
    metrics["loss"] = total_loss / len(loader)
    metrics["mean_iou"] = metrics["iou"].mean()
    metrics["mean_f1"] = metrics["f1"].mean()
    metrics["overall_acc"] = total_cm.diag().sum().item() / total_cm.sum().item()
    metrics["cm"] = total_cm.cpu().numpy()
    return metrics, all_preds, all_targets


def print_report(metrics, class_names=None):
    if class_names is None:
        class_names = [f"Class {i}" for i in range(len(metrics["iou"]))]

    print("\n" + "=" * 80)
    print("RAPPORT D'ÉVALUATION")
    print("=" * 80)
    print(f"{'Classe':<15} {'Support':>10} {'IoU':>10} {'Prec':>10} {'Rec':>10} {'F1':>10}")
    print("-" * 80)
    for i, name in enumerate(class_names):
        print(f"{name:<15} {metrics['support'][i]:>10} {metrics['iou'][i]:>10.4f} "
              f"{metrics['precision'][i]:>10.4f} {metrics['recall'][i]:>10.4f} {metrics['f1'][i]:>10.4f}")
    print("-" * 80)
    print(f"{'mIoU / mF1':<15} {'':>10} {metrics['mean_iou']:>10.4f} {'':>10} "
          f"{'':>10} {metrics['mean_f1']:>10.4f}")
    print(f"{'Overall Acc':<15} {'':>10} {metrics['overall_acc']:>10.4f}")
    print(f"{'Loss':<15} {'':>10} {metrics['loss']:>10.4f}")
    print("=" * 80)


def print_recommendations(metrics):
    iou = metrics["iou"]
    support = metrics["support"]
    mean_iou = metrics["mean_iou"]
    n_classes = len(iou)
    total_pixels = support.sum()

    # Détection des classes problématiques
    problematic_classes = []
    rare_classes = []
    for i in range(n_classes):
        freq = support[i] / total_pixels if total_pixels > 0 else 0
        if iou[i] < 0.5:
            problematic_classes.append((i, iou[i], freq))
        if freq < 0.05:
            rare_classes.append((i, iou[i], freq))

    print("\n" + "=" * 80)
    print("🔎 RECOMMANDATIONS POUR AMÉLIORER colab_train_unet.py")
    print("=" * 80)

    if mean_iou < 0.3:
        print("\n[1] 🚨 mIoU très faible (< 0.30) — Le modèle n'apprend presque rien.")
        print("   → Vérifiez que les masks contiennent bien les bonnes classes (0-5).")
        print("   → Vérifiez la correspondance exacte des noms de fichiers images/masks.")
        print("   → Essayez d'initialiser les poids avec un pretrained encoder (ResNet18).")
    elif mean_iou < 0.5:
        print("\n[1] ⚠️  mIoU faible (< 0.50) — Le modèle sous-apprend.")
        print("   → Augmentez le nombre de filtres (32→64→128→256→512 au lieu de 16→...).")
        print("   → Ajoutez Dropout dans les blocs DoubleConv pour limiter l'underfitting.")
    elif mean_iou < 0.7:
        print("\n[1] ℹ️  mIoU moyen (< 0.70) — Améliorations possibles.")
        print("   → Augmentez les epochs (25 → 50 ou 100 avec early stopping).")
        print("   → Augmentez les données avec augmentation (flip horizontal/vertical, rotation).")
    else:
        print("\n[1] ✅ mIoU déjà bon (> 0.70).")
        print("   → Affinez le learning rate (essayez 5e-4).")

    if problematic_classes:
        print("\n[2] 📉 Classes avec IoU < 0.50 :")
        for idx, score, freq in problematic_classes:
            print(f"   - Classe {idx}: IoU={score:.3f} | Fréq={freq:.2%}")
        print("   → Ces classes sont mal segmentées.")
        print("   → Utilisez des poids de classe dans CrossEntropyLoss :")
        print("     weight = total_pixels / (n_classes * support)  (inverse frequency)")
        print("   → Ou remplacez la loss par DiceLoss / FocalLoss.")

    if rare_classes:
        print("\n[3] 🪶 Classes rares (< 5% des pixels) :")
        for idx, score, freq in rare_classes:
            print(f"   - Classe {idx}: IoU={score:.3f} | Fréq={freq:.2%}")
        print("   → Augmentez artificiellement leur représentation (oversampling).")
        print("   → Utilisez une focal loss pour focaliser l'apprentissage sur les classes rares.")

    print("\n[4] 🔧 Modifications suggérées DANS colab_train_unet.py :")
    print("   a) Architecture : DoubleConv(3,32) au lieu de 16, et 32→64→128→256→512.")
    print("   b) Augmentation : Ajoutez des transforms.RandomHorizontalFlip() et RandomRotation().")
    print("   c) Loss : Remplacez CrossEntropyLoss par un combo CE + Dice :")
    print("      class DiceCELoss(nn.Module): ...")
    print("   d) Scheduler : Essayez CosineAnnealingLR ou OneCycleLR à la place de ReduceLROnPlateau.")
    print("   e) Optimizer : AdamW (weight decay) ou SGD avec momentum.")
    print("   f) Early Stopping : arrêtez si val_mIoU ne progresse plus pendant 5-7 epochs.")
    print("   g) TTA (Test Time Augmentation) : moyenne des prédictions sur flip/rotate à l'inférence.")
    print("=" * 80)


# ─── EXÉCUTION (modifie les variables en haut du fichier) ───
device = torch.device(DEVICE)
print(f"\nDevice : {device}")
print(f"Checkpoint : {DEFAULT_CKPT}")

# Recherche des données
if LOCAL and LOCAL_DATASET.exists():
    img_dir = LOCAL_DATASET / "images"
    msk_dir = LOCAL_DATASET / "masks"
else:
    img_dir = DEFAULT_DATASET / "images"
    msk_dir = DEFAULT_DATASET / "masks"

# Fallback si les dossiers ne sont pas directement là
if not img_dir.exists() or not msk_dir.exists():
    candidates = [p for p in DEFAULT_DATASET.iterdir() if p.is_dir()]
    for c in candidates:
        if (c / "images").exists() and (c / "masks").exists():
            img_dir = c / "images"
            msk_dir = c / "masks"
            break

if not img_dir.exists() or not msk_dir.exists():
    raise FileNotFoundError(f"images/ et masks/ non trouvés dans {DEFAULT_DATASET}")

all_names = sorted({p.name for p in img_dir.glob("*.png")} &
                   {p.name for p in msk_dir.glob("*.png")})
if len(all_names) == 0:
    raise FileNotFoundError(f"Aucune paire .png trouvée dans {img_dir} / {msk_dir}")

random.seed(SEED)
random.shuffle(all_names)
split = int(SPLIT * len(all_names))
train_names = all_names[:split]
val_names = all_names[split:]

print(f"Dataset : {len(train_names)} train / {len(val_names)} val")

pin_memory = (device.type == 'cuda')

# Évaluation sur validation ET train (pour diagnostiquer overfitting)
val_loader = DataLoader(
    SegDataset(img_dir, msk_dir, val_names),
    batch_size=BATCH_SIZE, shuffle=False, num_workers=0, pin_memory=pin_memory
)
train_loader = DataLoader(
    SegDataset(img_dir, msk_dir, train_names),
    batch_size=BATCH_SIZE, shuffle=False, num_workers=0, pin_memory=pin_memory
)

# Modèle
model = UNet(n_classes=NUM_CLASSES).to(device)
if DEFAULT_CKPT.exists():
    ckpt = torch.load(DEFAULT_CKPT, map_location=device, weights_only=False)
    state_dict = ckpt["model_state_dict"]
    if any(k.startswith("_orig_mod.") for k in state_dict.keys()):
        state_dict = {k.replace("_orig_mod.", ""): v for k, v in state_dict.items()}
    model.load_state_dict(state_dict)
    print(f"[CKPT] Modèle chargé (epoch {ckpt.get('epoch', '?')}, "
          f"best_mIoU={ckpt.get('best_miou', 0):.4f})")
else:
    raise FileNotFoundError(f"Checkpoint introuvable : {DEFAULT_CKPT}")

if device.type == 'cpu':
    print("\n[INFO] Mode CPU détecté. L'évaluation sera très lente.")
    print(f"       ~{len(train_loader)} batches train + {len(val_loader)} batches val à traiter.")
    print("       Astuce: réduisez SPLIT à 0.9 ou évaluez seulement val si c'est trop long.")

print("\n--- Évaluation TRAIN ---")
train_metrics, _, _ = evaluate(model, train_loader, device, NUM_CLASSES)
print_report(train_metrics)

print("\n--- Évaluation VAL ---")
val_metrics, _, _ = evaluate(model, val_loader, device, NUM_CLASSES)
print_report(val_metrics)

# Diagnostique overfitting
gap = train_metrics["mean_iou"] - val_metrics["mean_iou"]
print("\n--- DIAGNOSTIC OVERFITTING ---")
if gap > 0.15:
    print(f"🔴 Gros overfitting : train mIoU ({train_metrics['mean_iou']:.3f}) >> val mIoU ({val_metrics['mean_iou']:.3f})")
    print("   → Ajoutez du Dropout (p=0.3-0.5) dans DoubleConv.")
    print("   → Réduisez la capacité du modèle (filtres plus petits).")
    print("   → Augmentez les données (data augmentation).")
elif gap > 0.05:
    print(f"🟡 Overfitting modéré (gap={gap:.3f})")
    print("   → Augmentez la régularisation (weight decay, dropout).")
else:
    print(f"🟢 Pas d'overfitting significatif (gap={gap:.3f})")
    print("   → Le modèle généralise bien. Poussez les epochs ou la taille.")

print_recommendations(val_metrics)

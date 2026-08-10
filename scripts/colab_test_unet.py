import random
import time
from pathlib import Path

import numpy as np
from PIL import Image
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms

# ── Montage Google Drive (Colab) ──
from google.colab import drive
drive.mount('/content/drive')

print(f"\n{'='*60}")
print(f"  Test / Inference U-Net Segmentation")
print(f"  PyTorch : {torch.__version__} | GPU : {torch.cuda.is_available()}")
print(f"{'='*60}\n")

# ── Configuration ──
DATASET_DIR = Path('/content/drive/MyDrive/const_illeg/dataset')
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# ⬇️ RENSEIGNE ICI LE NUMÉRO DU RUN À TESTER
MODEL_RUN_ID = 0

CKPT_PATH = DATASET_DIR / "models" / str(MODEL_RUN_ID) / "best_model.pth"

# Dossier de test : soit un dossier 'test/' séparé, soit on re-utilise les données de validation
TEST_IMG_DIR = Path('/content/drive/MyDrive/const_illeg/test/images')   # optionnel
TEST_MSK_DIR = Path('/content/drive/MyDrive/const_illeg/test/masks')     # optionnel

# Si pas de dossier test séparé, on utilisera le zip du dataset et le split val
USE_LOCAL_ZIP = DATASET_DIR / 'dataset.zip'
LOCAL_DATASET = Path('/content/local_dataset_test')

IMG_SIZE = 256
NUM_CLASSES = 6
BATCH_SIZE = 4
NUM_WORKERS = 0

# Nombre d'échantillons à visualiser (None = tous)
MAX_SAMPLES = 20

# Dossier où sauvegarder les figures comparatives
OUTPUT_DIR = DATASET_DIR / "models" / str(MODEL_RUN_ID) / "test_results"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

# Palette de couleurs pour les 6 classes (RGB 0-255)
# 0: fond, 1..5: objets
PALETTE = np.array([
    [0, 0, 0],       # 0 - fond
    [255, 0, 0],     # 1 - rouge
    [0, 255, 0],     # 2 - vert
    [0, 0, 255],     # 3 - bleu
    [255, 255, 0],   # 4 - jaune
    [255, 0, 255],   # 5 - magenta
], dtype=np.uint8)

LABEL_NAMES = ["Fond", "Classe 1", "Classe 2", "Classe 3", "Classe 4", "Classe 5"]


def prepare_test_data():
    """
    Si TEST_IMG_DIR et TEST_MSK_DIR existent, les utilise directement.
    Sinon, extrait le zip local et retourne le split val.
    """
    if TEST_IMG_DIR.exists() and TEST_MSK_DIR.exists():
        print(f"[INFO] Utilisation du dossier de test séparé : {TEST_IMG_DIR}")
        return sorted({p.name for p in TEST_IMG_DIR.glob("*.png")} &
                      {p.name for p in TEST_MSK_DIR.glob("*.png")})

    print("[INFO] Aucun dossier test/ trouvé, utilisation du dataset.zip (split val)")
    import zipfile, shutil

    LOCAL_DATASET.mkdir(parents=True, exist_ok=True)
    local_zip = LOCAL_DATASET / 'dataset.zip'

    if not local_zip.exists():
        if not USE_LOCAL_ZIP.exists():
            raise FileNotFoundError(
                f"Zip introuvable : {USE_LOCAL_ZIP}\n"
                f"Place 'dataset.zip' dans {DATASET_DIR} ou crée un dossier test/images + test/masks."
            )
        print(f"[COPY] Copie du zip vers disque local...")
        t0 = time.time()
        shutil.copy2(str(USE_LOCAL_ZIP), str(local_zip))
        print(f"[COPY] Terminé en {time.time()-t0:.1f}s")

    # Extraction
    img_dir = LOCAL_DATASET / 'images'
    msk_dir = LOCAL_DATASET / 'masks'
    if not (img_dir.exists() and msk_dir.exists() and any(img_dir.glob('*.png'))):
        print(f"[EXTRACT] Extraction de {local_zip}...")
        t0 = time.time()
        with zipfile.ZipFile(local_zip, 'r') as z:
            z.extractall(path=LOCAL_DATASET)
        print(f"[EXTRACT] Terminé en {time.time()-t0:.1f}s")
        local_zip.unlink()

    # Vérification structure
    if not img_dir.exists() or not msk_dir.exists():
        candidates = [p for p in LOCAL_DATASET.iterdir() if p.is_dir()]
        for c in candidates:
            if (c / 'images').exists() and (c / 'masks').exists():
                img_dir = c / 'images'
                msk_dir = c / 'masks'
                break

    all_names = sorted({p.name for p in img_dir.glob("*.png")} &
                       {p.name for p in msk_dir.glob("*.png")})
    if len(all_names) == 0:
        raise FileNotFoundError("Aucune paire image/mask trouvée.")

    # Split identique à l'entraînement (seed 42, 80/20)
    random.seed(42)
    random.shuffle(all_names)
    split = int(0.8 * len(all_names))
    val_names = all_names[split:]
    print(f"[INFO] Dataset complet : {len(all_names)} | Split val : {len(val_names)}")
    return val_names, img_dir, msk_dir


test_names, test_img_dir, test_msk_dir = prepare_test_data()


# ── Dataset ──
class TestDataset(Dataset):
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
        img_np = np.array(img, dtype=np.float32) / 255.0
        msk_np = np.array(msk, dtype=np.int64)
        img_t = torch.from_numpy(np.transpose(img_np, (2, 0, 1)))
        img_t = self.norm(img_t)
        return img_t, torch.from_numpy(msk_np), fname, img_np  # img_np pour visu


test_loader = DataLoader(
    TestDataset(test_img_dir, test_msk_dir, test_names),
    batch_size=BATCH_SIZE,
    shuffle=False,
    num_workers=NUM_WORKERS,
    pin_memory=True,
)


# ── U-Net (identique au script d'entraînement) ──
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


model = UNet().to(DEVICE)

# ── Chargement du checkpoint ──
if not CKPT_PATH.exists():
    raise FileNotFoundError(f"Checkpoint introuvable : {CKPT_PATH}")

ckpt = torch.load(CKPT_PATH, map_location=DEVICE, weights_only=False)
state_dict = ckpt["model_state_dict"]

# Retire le préfixe '_orig_mod.' ajouté par torch.compile
if any(k.startswith("_orig_mod.") for k in state_dict.keys()):
    state_dict = {k.replace("_orig_mod.", ""): v for k, v in state_dict.items()}

model.load_state_dict(state_dict)
model.eval()

print(f"[CKPT] Modèle chargé depuis l'époque {ckpt['epoch']} | best_mIoU={ckpt['best_miou']:.4f}")
print(f"[INFO] Modèle : {sum(p.numel() for p in model.parameters())/1e6:.2f}M params")


# ── Helpers visualisation ──
def mask_to_color(mask):
    """Convertit un mask (H,W) int en image RGB (H,W,3)."""
    h, w = mask.shape
    color = np.zeros((h, w, 3), dtype=np.uint8)
    for c in range(NUM_CLASSES):
        color[mask == c] = PALETTE[c]
    return color


def compute_iou(preds, targets, n_classes=NUM_CLASSES, smooth=1e-6):
    if preds.dim() > 3:  # logits (B, C, H, W)
        preds = torch.argmax(preds, dim=1)
    preds = preds.view(-1)
    targets = targets.view(-1)
    ious = []
    for c in range(n_classes):
        inter = ((preds == c) & (targets == c)).sum().item()
        union = ((preds == c) | (targets == c)).sum().item()
        if union:
            ious.append((inter + smooth) / (union + smooth))
        else:
            ious.append(float('nan'))
    return ious  # liste de taille n_classes


# ── Inference + sauvegarde des figures ──
all_ious = [[] for _ in range(NUM_CLASSES)]
processed = 0

print(f"\n[INFO] Début de l'inférence sur {len(test_names)} images...")

with torch.no_grad():
    for imgs, msks, fnames, raw_imgs in test_loader:
        imgs = imgs.to(DEVICE)
        msks = msks.to(DEVICE)

        out = model(imgs)
        preds = torch.argmax(out, dim=1).cpu().numpy()
        msks_np = msks.cpu().numpy()

        for i in range(imgs.size(0)):
            if MAX_SAMPLES and processed >= MAX_SAMPLES:
                break

            fname = fnames[i]
            pred = preds[i]
            true = msks_np[i]
            raw = raw_imgs[i]

            # IoU par classe
            ious = compute_iou(torch.tensor(pred).unsqueeze(0), torch.tensor(true).unsqueeze(0))
            for c, iou in enumerate(ious):
                all_ious[c].append(iou)

            # Figure
            fig, axes = plt.subplots(1, 3, figsize=(14, 4))
            fig.suptitle(f"{fname} | mIoU={np.mean(ious):.3f}", fontsize=14)

            axes[0].imshow(raw)
            axes[0].set_title("Image")
            axes[0].axis('off')

            axes[1].imshow(mask_to_color(true))
            axes[1].set_title("Vérité terrain")
            axes[1].axis('off')

            axes[2].imshow(mask_to_color(pred))
            axes[2].set_title("Prédiction")
            axes[2].axis('off')

            # Légende
            patches = [mpatches.Patch(
                           color=PALETTE[c]/255.0,
                           label=f"{LABEL_NAMES[c]} ({ious[c]:.2f})" if not np.isnan(ious[c]) else f"{LABEL_NAMES[c]} (N/A)")
                       for c in range(NUM_CLASSES)]
            fig.legend(handles=patches, loc='lower center', ncol=NUM_CLASSES, bbox_to_anchor=(0.5, -0.05))

            plt.tight_layout()
            save_path = OUTPUT_DIR / f"{Path(fname).stem}_pred.png"
            plt.savefig(save_path, dpi=150, bbox_inches='tight')
            plt.close(fig)

            processed += 1
            if processed % 10 == 0:
                print(f"  {processed}/{len(test_names) if MAX_SAMPLES is None else min(MAX_SAMPLES, len(test_names))} images traitées...")

        if MAX_SAMPLES and processed >= MAX_SAMPLES:
            break

# ── Résumé des métriques ──
print(f"\n{'='*60}")
print(f"  Résultats sur {processed} images")
print(f"{'='*60}")

mean_ious = []
for c in range(NUM_CLASSES):
    if len(all_ious[c]) > 0:
        mean_iou = np.mean(all_ious[c])
        mean_ious.append(mean_iou)
        print(f"  {LABEL_NAMES[c]:12s} : mIoU = {mean_iou:.4f}")
    else:
        print(f"  {LABEL_NAMES[c]:12s} : mIoU = N/A")

if mean_ious:
    print(f"\n  {'GLOBAL':12s} : mIoU = {np.mean(mean_ious):.4f}")

print(f"\n📁 Figures sauvegardées dans : {OUTPUT_DIR}")
print(f"   {len(list(OUTPUT_DIR.glob('*.png')))} images comparatives générées.")

import random
import time
import zipfile
import shutil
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

from transformers import SegformerForSemanticSegmentation

# ── Montage Google Drive (Colab) ──
from google.colab import drive
drive.mount('/content/drive')

print(f"\n{'='*60}")
print(f"  Test / Inference SegFormer Segmentation")
print(f"  PyTorch : {torch.__version__} | GPU : {torch.cuda.is_available()}")
print(f"{'='*60}\n")

# ── Configuration ──
DATASET_DIR = Path('/content/drive/MyDrive/const_illeg/dataset')
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# ⬇️ RENSEIGNE ICI LE NUMÉRO DU RUN À TESTER
MODEL_RUN_ID = 0

CKPT_PATH = DATASET_DIR / "models" / str(MODEL_RUN_ID) / "best_model.pth"

# Dossier de test : zip spécifique contenant 20 paires
TEST_ZIP = DATASET_DIR / 'test_dataset.zip'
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
PALETTE = np.array([
    [0, 0, 0],       # 0 - fond
    [255, 0, 0],     # 1 - rouge
    [0, 255, 0],     # 2 - vert
    [0, 0, 255],     # 3 - bleu
    [255, 255, 0],   # 4 - jaune
    [255, 0, 255],   # 5 - magenta
], dtype=np.uint8)

LABEL_NAMES = ["Fond", "Classe 1", "Classe 2", "Classe 3", "Classe 4", "Classe 5"]

PRETRAINED_MODEL = "nvidia/mit-b0"  # doit correspondre au run d'entraînement


def prepare_test_data():
    """Extrait le zip de test et retourne les filenames + chemins."""
    if not TEST_ZIP.exists():
        raise FileNotFoundError(
            f"Zip de test introuvable : {TEST_ZIP}\n"
            f"Créez-le avec colab_create_test_zip.py ou placez-le dans {DATASET_DIR}"
        )

    LOCAL_DATASET.mkdir(parents=True, exist_ok=True)
    local_zip = LOCAL_DATASET / 'test_dataset.zip'

    if not local_zip.exists():
        print(f"[COPY] Copie du zip vers disque local...")
        t0 = time.time()
        shutil.copy2(str(TEST_ZIP), str(local_zip))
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
        raise FileNotFoundError("Aucune paire image/mask trouvée dans le zip.")

    print(f"[INFO] Dataset test : {len(all_names)} paires")
    return all_names, img_dir, msk_dir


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

        # Resize explicite comme dans l'entraînement SegFormer
        img = img.resize((IMG_SIZE, IMG_SIZE), Image.BILINEAR)
        msk = msk.resize((IMG_SIZE, IMG_SIZE), Image.NEAREST)

        img_np = np.array(img, dtype=np.float32) / 255.0
        msk_np = np.array(msk, dtype=np.int64)
        img_t = torch.from_numpy(np.transpose(img_np, (2, 0, 1)))
        img_t = self.norm(img_t)
        return img_t, torch.from_numpy(msk_np), fname, img_np


test_loader = DataLoader(
    TestDataset(test_img_dir, test_msk_dir, test_names),
    batch_size=BATCH_SIZE,
    shuffle=False,
    num_workers=NUM_WORKERS,
    pin_memory=True,
)


# ── Modèle SegFormer ──
print(f"[INFO] Chargement du modèle pré-entraîné : {PRETRAINED_MODEL}")
model = SegformerForSemanticSegmentation.from_pretrained(
    PRETRAINED_MODEL,
    num_labels=NUM_CLASSES,
    ignore_mismatched_sizes=True,
)
model = model.to(DEVICE)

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

print(f"[CKPT] Modèle chargé depuis l'époque {ckpt.get('epoch', '?')} | best_mIoU={ckpt.get('best_miou', 0):.4f}")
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

        # Forward SegFormer (inspiré de eval_segformer.py)
        if DEVICE.type == "cuda":
            with torch.cuda.amp.autocast():
                out = model(pixel_values=imgs).logits
                out = F.interpolate(out, size=msks.shape[-2:], mode='bilinear', align_corners=False)
        else:
            out = model(pixel_values=imgs).logits
            out = F.interpolate(out, size=msks.shape[-2:], mode='bilinear', align_corners=False)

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
            fig.suptitle(f"{fname} | mIoU={np.nanmean(ious):.3f}", fontsize=14)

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
        mean_iou = np.nanmean(all_ious[c])
        mean_ious.append(mean_iou)
        print(f"  {LABEL_NAMES[c]:12s} : mIoU = {mean_iou:.4f}")
    else:
        print(f"  {LABEL_NAMES[c]:12s} : mIoU = N/A")

if mean_ious:
    print(f"\n  {'GLOBAL':12s} : mIoU = {np.nanmean(mean_ious):.4f}")

print(f"\n📁 Figures sauvegardées dans : {OUTPUT_DIR}")
print(f"   {len(list(OUTPUT_DIR.glob('*.png')))} images comparatives générées.")

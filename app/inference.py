"""Code métier : chargement modèle SegFormer-B0, préprocessing, inférence,
détection du bâti non déclaré (prédit bâtiment mais absent du masque BDTOPO)."""
import json
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from transformers import SegformerConfig, SegformerForSemanticSegmentation

ROOT = Path(__file__).resolve().parent.parent
DATASET = ROOT / "dataset"
IMG_DIR = DATASET / "images"
MSK_DIR = DATASET / "masks"
MODELS = ROOT / "models"

IMG_SIZE = 256
NUM_CLASSES = 6
RESOLUTION_M = 0.15
PX_AREA_M2 = RESOLUTION_M * RESOLUTION_M

NAMES = ["fond", "batiment", "route", "vegetation", "eau", "sport"]
COLORS = np.array(
    [
        [0, 0, 0],        # fond       — noir
        [255, 0, 0],      # batiment   — rouge
        [128, 128, 128],  # route      — gris
        [0, 200, 0],      # vegetation — vert
        [0, 0, 255],      # eau        — bleu
        [255, 255, 0],    # sport      — jaune
    ],
    dtype=np.uint8,
)
ID2LABEL = {i: n for i, n in enumerate(NAMES)}
LABEL2ID = {n: i for i, n in enumerate(NAMES)}

_NORM_MEAN = torch.tensor([0.485, 0.456, 0.406]).view(3, 1, 1)
_NORM_STD = torch.tensor([0.229, 0.224, 0.225]).view(3, 1, 1)


def list_tiles():
    return sorted(p.name for p in IMG_DIR.glob("*.png"))


def load_model(ckpt_path=MODELS / "7" / "best_model.pth"):
    cfg = SegformerConfig.from_pretrained("nvidia/mit-b0")
    cfg.num_labels = NUM_CLASSES
    cfg.id2label = ID2LABEL
    cfg.label2id = LABEL2ID
    model = SegformerForSemanticSegmentation(cfg)
    model.eval()
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    sd = ckpt["model_state_dict"]
    if any(k.startswith("_orig_mod.") for k in sd):
        sd = {k.replace("_orig_mod.", ""): v for k, v in sd.items()}
    model.load_state_dict(sd, strict=True)
    torch.set_num_threads(2)
    return model


def load_tile(filename):
    img = Image.open(IMG_DIR / filename).convert("RGB")
    msk = Image.open(MSK_DIR / filename).convert("L")
    return img, msk


def preprocess(pil_img):
    pil_img = pil_img.resize((IMG_SIZE, IMG_SIZE), Image.BILINEAR)
    arr = np.array(pil_img, dtype=np.float32) / 255.0
    t = torch.from_numpy(arr.transpose(2, 0, 1))
    return ((t - _NORM_MEAN) / _NORM_STD).unsqueeze(0)


@torch.no_grad()
def predict(model, pil_img):
    x = preprocess(pil_img)
    logits = model(pixel_values=x).logits
    logits = F.interpolate(
        logits, size=(IMG_SIZE, IMG_SIZE), mode="bilinear", align_corners=False
    )
    return torch.argmax(logits, dim=1)[0].numpy().astype(np.int64)


def colorize(mask_arr):
    h, w = mask_arr.shape
    out = np.zeros((h, w, 3), dtype=np.uint8)
    for c in range(NUM_CLASSES):
        out[mask_arr == c] = COLORS[c]
    return out


def overlay_mask(pil_img, mask_arr, alpha=0.5):
    pil_img = pil_img.resize((IMG_SIZE, IMG_SIZE), Image.BILINEAR)
    base = np.array(pil_img, dtype=np.uint8)
    colored = colorize(mask_arr)
    return (alpha * base + (1 - alpha) * colored).astype(np.uint8)


def undeclared_building(pred, mask):
    pred_b = pred == 1
    mask_b = (np.array(mask.resize((IMG_SIZE, IMG_SIZE), Image.NEAREST), dtype=np.int64) == 1)
    undeclared = pred_b & ~mask_b
    n_px = int(undeclared.sum())
    return {
        "mask": undeclared,
        "pixels": n_px,
        "surface_m2": n_px * PX_AREA_M2,
        "pred_building_px": int(pred_b.sum()),
        "bdtopo_building_px": int(mask_b.sum()),
    }


def highlight_undeclared(pil_img, undeclared_mask):
    base = np.array(pil_img.resize((IMG_SIZE, IMG_SIZE), Image.BILINEAR), dtype=np.uint8)
    out = base.copy()
    out[undeclared_mask] = [255, 0, 255]
    return out


def load_metrics(run_id):
    d = MODELS / str(run_id)
    out = {}
    for fname in ["final_val_metrics.json", "summary.json", "config.json",
                  "class_distribution.json", "diagnostics.json"]:
        p = d / fname
        if p.exists():
            out[fname[:-5]] = json.loads(p.read_text())
    return out


def training_artifact(run_id, name):
    """Chemin vers un PNG d'entraînement (courbes, lr finder…) s'il existe."""
    p = MODELS / str(run_id) / name
    return str(p) if p.exists() else None


def _connected_components(binary):
    """Étiquetage 4-connexe d'un masque booléen 2D, sans dépendance externe.

    Itératif (pile explicite) pour rester léger en RAM sur une tuile 256×256.
    """
    h, w = binary.shape
    labels = np.zeros((h, w), dtype=np.int32)
    current = 0
    for i in range(h):
        for j in range(w):
            if binary[i, j] and labels[i, j] == 0:
                current += 1
                stack = [(i, j)]
                labels[i, j] = current
                while stack:
                    y, x = stack.pop()
                    for dy, dx in ((1, 0), (-1, 0), (0, 1), (0, -1)):
                        ny, nx = y + dy, x + dx
                        if 0 <= ny < h and 0 <= nx < w and binary[ny, nx] and labels[ny, nx] == 0:
                            labels[ny, nx] = current
                            stack.append((ny, nx))
    return labels, current


def simulate_removed_building(pred, mask, min_px=30):
    """Démo contrôlée : on retire le plus grand bâtiment *déclaré* du masque BDTOPO
    (comme s'il n'avait jamais été déclaré), puis on vérifie que le modèle le
    fait ressortir comme « non déclaré ».

    Retourne None si aucun bâtiment exploitable n'est présent sur la tuile.
    """
    mask_b = np.array(mask.resize((IMG_SIZE, IMG_SIZE), Image.NEAREST), dtype=np.int64) == 1
    labels, n = _connected_components(mask_b)
    if n == 0:
        return None
    sizes = np.bincount(labels.ravel())
    sizes[0] = 0  # ignore le fond
    target = int(np.argmax(sizes))
    if int(sizes[target]) < min_px:
        return None

    removed = labels == target
    simulated_mask_b = mask_b & ~removed   # référence amputée du bâtiment retiré
    pred_b = pred == 1
    undeclared = pred_b & ~simulated_mask_b
    detected = int((pred_b & removed).sum())
    removed_px = int(removed.sum())
    n_px = int(undeclared.sum())
    return {
        "mask": undeclared,
        "removed": removed,
        "removed_px": removed_px,
        "detected_px": detected,
        "detection_rate": (detected / removed_px) if removed_px else 0.0,
        "pixels": n_px,
        "surface_m2": n_px * PX_AREA_M2,
        "removed_surface_m2": removed_px * PX_AREA_M2,
    }


def outline_region(pil_img, region_mask, color=(0, 255, 255)):
    """Surligne une région (le bâtiment retiré) sur l'orthophoto pour la repérer."""
    base = np.array(pil_img.resize((IMG_SIZE, IMG_SIZE), Image.BILINEAR), dtype=np.uint8)
    out = base.copy()
    out[region_mask] = color
    return out


def class_stats_for_tile(mask_arr):
    vals, counts = np.unique(mask_arr, return_counts=True)
    total = int(counts.sum())
    return [
        {"classe": NAMES[int(v)], "pixels": int(c), "part": float(c) / total}
        for v, c in zip(vals, counts)
        if int(v) != 0
    ]

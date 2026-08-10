"""
Colab / Kaggle : Génération de dataset pour segmentation sémantique
Tuiles 500×500 à partir d'orthophotos IGN (.jp2) et BDTOPO (.shp).

Usage (Google Colab) :
  1. Uploade tes dossiers BDORTHO/ et BDTOPO/ sur Google Drive.
  2. Mount Drive : from google.colab import drive ; drive.mount('/content/drive')
  3. Régle BASE_DIR ci-dessous sur le chemin dans ton Drive.
  4. Exécute toutes les cellules.
"""

# ╔════════════════════════════════════════════════════════════════╗
# ║  0. INSTALL & IMPORTS                                          ║
# ╚════════════════════════════════════════════════════════════════╝
import subprocess, sys

# Décommente si nécessaire dans Colab/Kaggle
# !pip install -q rasterio geopandas shapely

from google.colab import drive
drive.mount('/content/drive')

import os, glob, json
from pathlib import Path
from collections import Counter

import pandas as pd

import numpy as np
from PIL import Image
import matplotlib.pyplot as plt

import rasterio
from rasterio import features
from rasterio.enums import Resampling

import geopandas as gpd
from shapely.geometry import box

# ╔════════════════════════════════════════════════════════════════╗
# ║  1. CONFIGURATION                                                ║
# ╚════════════════════════════════════════════════════════════════╝
# Adapter ces chemins à ton environnement (Colab Drive / Kaggle / local)
BASE_DIR = Path('/content/drive/MyDrive/const_illeg/Illegal_Construction_+93')   # <- MODIFIE ICI
OUTPUT_DIR = Path('/content/drive/MyDrive/const_illeg/dataset')
TILE_SIZE = (500, 500)
STRIDE = (500, 500)
TARGET_SIZE = (256, 256)        # Taille finale des tuiles enregistrées
MIN_LABEL_RATIO = 0.01          # 1% minimum de pixels annotés
N_DALLES_MAX = None             # None = toutes ; mettre 5 pour un test rapide

IMG_OUT_DIR = OUTPUT_DIR / 'images'
MSK_OUT_DIR = OUTPUT_DIR / 'masks'
IMG_OUT_DIR.mkdir(parents=True, exist_ok=True)
MSK_OUT_DIR.mkdir(parents=True, exist_ok=True)

# Classes de segmentation
CLASS_CONFIG = [
    {'id': 0, 'name': 'background',    'color': [0, 0, 0],       'shapes': []},
    {'id': 1, 'name': 'batiment',      'color': [255, 0, 0],     'shapes': ['BATI/BATIMENT.shp']},
    {'id': 2, 'name': 'route',         'color': [0, 255, 0],     'shapes': ['TRANSPORT/TRONCON_DE_ROUTE.shp']},
    {'id': 3, 'name': 'vegetation',    'color': [0, 128, 0],     'shapes': ['OCCUPATION_DU_SOL/ZONE_DE_VEGETATION.shp']},
    {'id': 4, 'name': 'eau',           'color': [0, 0, 255],     'shapes': ['HYDROGRAPHIE/SURFACE_HYDROGRAPHIQUE.shp']},
    {'id': 5, 'name': 'terrain_sport', 'color': [255, 255, 0],   'shapes': ['BATI/TERRAIN_DE_SPORT.shp']},
]

LABEL_COLORS = {c['id']: c['color'] for c in CLASS_CONFIG}

# Auto-détection des dossiers BDTOPO/BDORTHO
BDORTHO_DIR = next(BASE_DIR.rglob('BDORTHO'), None)
BDTOPO_DIR = next(BASE_DIR.rglob('BDTOPO'), None)

if BDORTHO_DIR is None or BDTOPO_DIR is None:
    raise FileNotFoundError(f"Dossiers BDORTHO/BDTOPO introuvables sous {BASE_DIR}")

# Auto-détection du dossier racine des shapefiles (le dossier contenant les thématiques)
BDTOPO_BASE = next(BDTOPO_DIR.rglob('*/BATI'), None)
if BDTOPO_BASE is not None:
    BDTOPO_BASE = BDTOPO_BASE.parent
else:
    raise FileNotFoundError("Dossier BDTOPO thématique introuvable.")

# ╔════════════════════════════════════════════════════════════════╗
# ║  2. UTILITAIRES                                                ║
# ╚════════════════════════════════════════════════════════════════╝

def find_jp2_images(base_dir: Path):
    """Liste toutes les orthophotos .jp2."""
    images = sorted(base_dir.rglob('**/*.jp2'))
    print(f"[INFO] {len(images)} orthophotos trouvées.")
    return images


def load_shapefiles_for_dalle(bounds, config=CLASS_CONFIG, bdtopo_base=BDTOPO_BASE):
    """
    Charge et filtre les shapefiles intersectant la bounding-box de la dalle.
    Retourne dict {class_id: GeoDataFrame}.
    """
    dalle_box = box(*bounds)
    result = {}
    for cls in config:
        cid = cls['id']
        if cid == 0:
            continue
        gdfs = []
        for shp_rel in cls['shapes']:
            shp_path = bdtopo_base / shp_rel
            if not shp_path.exists():
                continue
            try:
                gdf = gpd.read_file(shp_path, bbox=dalle_box)
                if len(gdf) > 0:
                    gdfs.append(gdf)
            except Exception as e:
                print(f"    [WARN] Erreur sur {shp_rel}: {e}")
        if gdfs:
            result[cid] = gpd.GeoDataFrame(pd.concat(gdfs, ignore_index=True))
    return result


def rasterize_gdf(gdf, out_shape, transform, fill=0, default_value=1, dtype=np.uint8):
    """Rasterise un GeoDataFrame en array numpy."""
    if gdf is None or len(gdf) == 0:
        return np.zeros(out_shape, dtype=dtype)
    shapes = ((geom, default_value)
              for geom in gdf.geometry if geom is not None and not geom.is_empty)
    return features.rasterize(
        shapes=shapes,
        out_shape=out_shape,
        transform=transform,
        fill=fill,
        all_touched=True,
        dtype=dtype
    )


def build_mask(class_gdfs, out_shape, transform):
    """Combine les masques de toutes les classes (dernière classe écrase)."""
    mask = np.zeros(out_shape, dtype=np.uint8)
    for cls_id, gdf in class_gdfs.items():
        cls_mask = rasterize_gdf(gdf, out_shape, transform, fill=0, default_value=cls_id)
        mask = np.maximum(mask, cls_mask)
    return mask


def split2tile(image, mask, tile_size=(500, 500), stride=(500, 500)):
    """Découpe image+mask en tuiles. Retourne (tiles_img, tiles_msk, coords)."""
    h, w = mask.shape
    th, tw = tile_size
    sh, sw = stride
    tiles_img, tiles_msk, coords = [], [], []
    for y in range(0, h - th + 1, sh):
        for x in range(0, w - tw + 1, sw):
            tiles_img.append(image[y:y + th, x:x + tw])
            tiles_msk.append(mask[y:y + th, x:x + tw])
            coords.append((y, x))
    return tiles_img, tiles_msk, coords


def save_tiles(tiles_img, tiles_msk, coords, dalle_name, min_ratio=MIN_LABEL_RATIO):
    """Sauvegarde les tuiles filtrées (redimensionnées à TARGET_SIZE). Retourne le nombre de tuiles écrites."""
    saved = 0
    for tim, tmk, (y, x) in zip(tiles_img, tiles_msk, coords):
        ratio = np.count_nonzero(tmk) / tmk.size
        if ratio >= min_ratio:
            fname = f"{dalle_name}_{y:04d}_{x:04d}.png"
            img_pil = Image.fromarray(tim).resize(TARGET_SIZE, Image.LANCZOS)
            msk_pil = Image.fromarray(tmk).resize(TARGET_SIZE, Image.NEAREST)
            img_pil.save(IMG_OUT_DIR / fname)
            msk_pil.save(MSK_OUT_DIR / fname)
            saved += 1
    return saved


def mask_to_color(mask_array):
    """Convertit un masque grayscale en image RGB pour visualisation."""
    h, w = mask_array.shape
    color = np.zeros((h, w, 3), dtype=np.uint8)
    for cls_id, col in LABEL_COLORS.items():
        color[mask_array == cls_id] = col
    return color


# ╔════════════════════════════════════════════════════════════════╗
# ║  3. PIPELINE PRINCIPAL                                         ║
# ╚════════════════════════════════════════════════════════════════╝

def main():
    image_paths = find_jp2_images(BDORTHO_DIR)

    if N_DALLES_MAX:
        image_paths = image_paths[:N_DALLES_MAX]
        print(f"[INFO] Mode TEST : limité à {N_DALLES_MAX} dalles.")

    total_tiles = 0
    class_counter = Counter()

    for idx, img_path in enumerate(image_paths, 1):
        print(f"\n[{idx}/{len(image_paths)}] Traitement de {img_path.name} ...")

        with rasterio.open(img_path) as src:
            # Lecture image complète
            img_array = np.transpose(src.read(), (1, 2, 0))   # (C,H,W) -> (H,W,C)
            bounds = src.bounds
            transform = src.transform
            crs = src.crs

            # Optimisation : rééchantillonner en uint8 si uint16
            if img_array.dtype == np.uint16:
                img_array = (img_array / 256).astype(np.uint8)

        # Charger shapefiles pertinents
        class_gdfs = load_shapefiles_for_dalle(bounds)
        present = list(class_gdfs.keys())
        print(f"  -> Classes présentes : {present}")

        # Construire le masque multi-classe
        h, w = img_array.shape[:2]
        mask = build_mask(class_gdfs, (h, w), transform)

        # Met à jour les stats globales de classes
        unique, counts = np.unique(mask, return_counts=True)
        for u, c in zip(unique, counts):
            class_counter[u] += c

        # Découper en tuiles
        tiles_img, tiles_msk, coords = split2tile(
            img_array, mask, tile_size=TILE_SIZE, stride=STRIDE
        )

        # Sauvegarder
        dalle_name = img_path.stem
        n_saved = save_tiles(tiles_img, tiles_msk, coords, dalle_name)
        total_tiles += n_saved
        print(f"  -> {n_saved} tuiles sauvegardées.")

    # ═══════════════════════════════════════════════════════════
    # 4. RÉCAP
    # ═══════════════════════════════════════════════════════════
    print("\n" + "=" * 60)
    print("PIPELINE TERMINÉ")
    print("=" * 60)
    print(f"Tuiles totales sauvegardées : {total_tiles}")
    print(f"Dossier images : {IMG_OUT_DIR}")
    print(f"Dossier masks  : {MSK_OUT_DIR}")

    print("\nDistribution des pixels par classe :")
    for cls in CLASS_CONFIG:
        cid = cls['id']
        cnt = class_counter.get(cid, 0)
        print(f"  {cid:2d} {cls['name']:15s} : {cnt:>15,} pixels")

    # Sauvegarde du JSON de configuration des classes
    config_path = OUTPUT_DIR / 'class_config.json'
    with open(config_path, 'w') as f:
        json.dump(CLASS_CONFIG, f, indent=2, ensure_ascii=False)
    print(f"\nConfig classes -> {config_path}")

    # ═══════════════════════════════════════════════════════════
    # 5. VISUALISATION RAPIDE (4 premières tuiles)
    # ═══════════════════════════════════════════════════════════
    saved_images = sorted(IMG_OUT_DIR.glob('*.png'))
    saved_masks = sorted(MSK_OUT_DIR.glob('*.png'))

    n_show = min(4, len(saved_images))
    if n_show > 0:
        fig, axes = plt.subplots(n_show, 2, figsize=(10, 5 * n_show))
        if n_show == 1:
            axes = np.array([axes])

        for i in range(n_show):
            im = np.array(Image.open(saved_images[i]))
            mk = np.array(Image.open(saved_masks[i]))
            axes[i, 0].imshow(im)
            axes[i, 0].set_title(f"Image : {saved_images[i].name}")
            axes[i, 0].axis('off')

            axes[i, 1].imshow(mask_to_color(mk))
            axes[i, 1].set_title(f"Mask : {saved_masks[i].name}")
            axes[i, 1].axis('off')

        plt.tight_layout()
        plt.savefig(OUTPUT_DIR / 'preview_tiles.png', dpi=150)
        plt.show()
        print(f"\nAperçu sauvegardé dans {OUTPUT_DIR / 'preview_tiles.png'}")


if __name__ == '__main__':
    main()

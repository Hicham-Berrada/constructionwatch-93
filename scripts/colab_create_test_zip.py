import random
import shutil
import time
import zipfile
from pathlib import Path

# ── Montage Google Drive (Colab) ──
from google.colab import drive
drive.mount('/content/drive')

print(f"\n{'='*60}")
print(f"  Création d'un zip de test (20 paires)")
print(f"{'='*60}\n")

# ── Configuration ──
DATASET_DIR = Path('/content/drive/MyDrive/const_illeg/dataset')
IMG_DIR = DATASET_DIR / 'images'
MSK_DIR = DATASET_DIR / 'masks'
OUTPUT_ZIP = DATASET_DIR / 'test_dataset.zip'

N_SAMPLES = 20
ALLOWED_EXTS = {'.png', '.jpg', '.jpeg'}

# Vérifier les dossiers
if not IMG_DIR.exists() or not MSK_DIR.exists():
    raise FileNotFoundError(
        f"images/ ou masks/ non trouvés dans {DATASET_DIR}\n"
        f"Vérifie que dataset/images et dataset/masks existent sur Drive."
    )

# Récupérer les fichiers avec extensions autorisées (insensible à la casse)
img_files = {p for p in IMG_DIR.iterdir() if p.is_file() and p.suffix.lower() in ALLOWED_EXTS}
msk_files = {p for p in MSK_DIR.iterdir() if p.is_file() and p.suffix.lower() in ALLOWED_EXTS}

# Vérifier correspondance par nom exact (avec extension)
img_names = {p.name for p in img_files}
msk_names = {p.name for p in msk_files}
all_names = sorted(img_names & msk_names)

if len(all_names) == 0:
    # Diagnostic intégré
    print(f"[ERREUR] Aucune paire trouvée avec les extensions {ALLOWED_EXTS}")
    print(f"  → {len(img_files)} fichier(s) dans images/")
    print(f"  → {len(msk_files)} fichier(s) dans masks/")
    if img_files:
        exts_img = sorted({p.suffix.lower() for p in img_files})
        print(f"  → Extensions dans images/ : {exts_img}")
        print(f"  → Exemples images/ : {[p.name for p in list(img_files)[:5]]}")
    if msk_files:
        exts_msk = sorted({p.suffix.lower() for p in msk_files})
        print(f"  → Extensions dans masks/ : {exts_msk}")
        print(f"  → Exemples masks/ : {[p.name for p in list(msk_files)[:5]]}")
    if img_files and msk_files:
        stems_img = {p.stem for p in img_files}
        stems_msk = {p.stem for p in msk_files}
        common_stems = stems_img & stems_msk
        print(f"  → Noms de base communs (sans extension) : {len(common_stems)}")
        if common_stems:
            print(f"     Conseil : les noms de base correspondent mais les extensions diffèrent.")
    raise FileNotFoundError("Aucune paire trouvée. Voir diagnostic ci-dessus.")

random.seed(42)
selected = random.sample(all_names, min(N_SAMPLES, len(all_names)))
print(f"[INFO] {len(selected)} paires sélectionnées sur {len(all_names)} disponibles")

# Créer le zip localement (plus rapide)
LOCAL_ZIP = Path('/content/test_dataset.zip')

print(f"[ZIP] Création de {LOCAL_ZIP}...")
t0 = time.time()
with zipfile.ZipFile(LOCAL_ZIP, 'w', zipfile.ZIP_DEFLATED) as zf:
    for fname in selected:
        zf.write(IMG_DIR / fname, arcname=f'images/{fname}')
        zf.write(MSK_DIR / fname, arcname=f'masks/{fname}')
print(f"[ZIP] Terminé en {time.time()-t0:.1f}s")

# Copier vers Google Drive
print(f"[COPY] Copie vers {OUTPUT_ZIP}...")
t0 = time.time()
shutil.copy2(str(LOCAL_ZIP), str(OUTPUT_ZIP))
print(f"[COPY] Terminé en {time.time()-t0:.1f}s")

# Nettoyage
LOCAL_ZIP.unlink()
print(f"\n✅ Zip de test créé : {OUTPUT_ZIP}")
print(f"   Contient : {len(selected)} paires images/masks")

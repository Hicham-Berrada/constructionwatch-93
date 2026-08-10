from pathlib import Path
from google.colab import drive
drive.mount('/content/drive')

DATASET_DIR = Path('/content/drive/MyDrive/const_illeg/dataset')
IMG_DIR = DATASET_DIR / 'images'
MSK_DIR = DATASET_DIR / 'masks'

print(f"=== DATASET_DIR : {DATASET_DIR}")
print(f"  Existe : {DATASET_DIR.exists()}")
if DATASET_DIR.exists():
    print(f"  Contenu : {[p.name for p in DATASET_DIR.iterdir()]}")

print(f"\n=== IMG_DIR : {IMG_DIR}")
print(f"  Existe : {IMG_DIR.exists()}")
if IMG_DIR.exists():
    imgs = list(IMG_DIR.iterdir())
    print(f"  Nb fichiers : {len(imgs)}")
    print(f"  Exemples : {[p.name for p in imgs[:10]]}")

print(f"\n=== MSK_DIR : {MSK_DIR}")
print(f"  Existe : {MSK_DIR.exists()}")
if MSK_DIR.exists():
    msks = list(MSK_DIR.iterdir())
    print(f"  Nb fichiers : {len(msks)}")
    print(f"  Exemples : {[p.name for p in msks[:10]]}")

if IMG_DIR.exists() and MSK_DIR.exists():
    img_exts = {p.suffix.lower() for p in IMG_DIR.iterdir() if p.is_file()}
    msk_exts = {p.suffix.lower() for p in MSK_DIR.iterdir() if p.is_file()}
    print(f"\n=== Extensions trouvées")
    print(f"  images : {img_exts}")
    print(f"  masks  : {msk_exts}")

    img_names = {p.stem for p in IMG_DIR.iterdir() if p.is_file()}
    msk_names = {p.stem for p in MSK_DIR.iterdir() if p.is_file()}
    common = img_names & msk_names
    print(f"\n=== Correspondance (sans extension)")
    print(f"  Noms images   : {len(img_names)}")
    print(f"  Noms masks    : {len(msk_names)}")
    print(f"  Communs       : {len(common)}")
    if len(common) == 0:
        print(f"  Ex img : {list(img_names)[:5]}")
        print(f"  Ex msk : {list(msk_names)[:5]}")

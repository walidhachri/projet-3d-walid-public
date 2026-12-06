from datetime import datetime
from pathlib import Path

import pycolmap
from PIL import Image, ImageOps
from pillow_heif import register_heif_opener

register_heif_opener()

source = Path("data/scene/photos")
extensions = {".heic", ".heif", ".jpg", ".jpeg", ".png"}
photos = sorted(
    p for p in source.iterdir()
    if p.is_file() and p.suffix.lower() in extensions
)

if not 50 <= len(photos) <= 100:
    raise SystemExit(f"{len(photos)} photos trouvees. Il en faut entre 50 et 100.")

horodatage = datetime.now().strftime("%Y%m%d_%H%M%S")
sortie = Path("runs") / f"basket_{horodatage}"
dossier_jpg = sortie / "images"
dossier_modeles = sortie / "sparse"
dossier_jpg.mkdir(parents=True)
dossier_modeles.mkdir()

print(f"Preparation de {len(photos)} images...", flush=True)

for numero, chemin in enumerate(photos, start=1):
    with Image.open(chemin) as originale:
        image = ImageOps.exif_transpose(originale).convert("RGB")
        image.thumbnail((1600, 1600), Image.Resampling.LANCZOS)
        image.save(dossier_jpg / f"{numero:03d}_{chemin.stem}.jpg", quality=95)

base = str(sortie / "database.db")

print("1/3 - Detection des points caracteristiques", flush=True)
pycolmap.extract_features(
    base,
    str(dossier_jpg),
    device=pycolmap.Device.cpu,
    sift_options=pycolmap.SiftExtractionOptions(
        num_threads=4, max_num_features=4096
    ),
)

print("2/3 - Recherche de correspondances entre les photos", flush=True)
pycolmap.match_exhaustive(
    base,
    device=pycolmap.Device.cpu,
    sift_options=pycolmap.SiftMatchingOptions(num_threads=4),
)

print("3/3 - Estimation des positions et des points 3D", flush=True)
modeles = pycolmap.incremental_mapping(
    base,
    str(dossier_jpg),
    str(dossier_modeles),
    options=pycolmap.IncrementalPipelineOptions(
        num_threads=4, min_model_size=6
    ),
)

if not modeles:
    raise SystemExit("COLMAP n'a trouve aucun modele. Garde le journal PowerShell.")

meilleur = max(modeles.values(), key=lambda modele: modele.num_reg_images())
dossier_final = sortie / "modele"
dossier_final.mkdir()
meilleur.write(str(dossier_final))
meilleur.export_PLY(str(sortie / "nuage_colmap.ply"))

print(f"Vues enregistrees : {meilleur.num_reg_images()}/{len(photos)}")
print(f"Points 3D : {meilleur.num_points3D()}")
print(f"Resultats : {sortie}")
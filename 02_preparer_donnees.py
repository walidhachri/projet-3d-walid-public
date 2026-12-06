from io import BytesIO
from pathlib import Path
from zipfile import ZipFile

import numpy as np
import trimesh

CATEGORIES = ("chair", "table", "sofa")
rng = np.random.default_rng(42)


def convertir(archive, nom):
    fichier_off = BytesIO(archive.read(nom))
    maillage = trimesh.load_mesh(fichier_off, file_type="off", process=False)
    graine = int(rng.integers(2**32))
    points, _ = trimesh.sample.sample_surface(maillage, count=1024, seed=graine)

    minimum = points.min(axis=0)
    maximum = points.max(axis=0)
    centre = (minimum + maximum) / 2
    taille = (maximum - minimum).max()

    if not np.isfinite(points).all() or taille <= 0:
        raise ValueError("Nuage de points invalide")

    return ((points - centre) * (1.8 / taille)).astype(np.float32)


def preparer_partition(archive, partition, nombre_par_categorie):
    nuages, etiquettes, fichiers = [], [], []

    for etiquette, categorie in enumerate(CATEGORIES):
        prefixe = f"ModelNet10/{categorie}/{partition}/"
        candidats = sorted(
            nom for nom in archive.namelist()
            if nom.startswith(prefixe) and nom.endswith(".off")
        )

        retenus = 0
        for nom in rng.permutation(candidats):
            try:
                nuage = convertir(archive, str(nom))
            except (ValueError, IndexError, TypeError) as erreur:
                print(f"Maillage ignoré : {nom} ({erreur})")
                continue

            nuages.append(nuage)
            etiquettes.append(etiquette)
            fichiers.append(nom)
            retenus += 1
            if retenus == nombre_par_categorie:
                break

        if retenus != nombre_par_categorie:
            raise RuntimeError(f"{categorie}/{partition} : {retenus} objets utilisables")

        print(f"{partition} | {categorie} | {retenus} objets", flush=True)

    return np.stack(nuages), np.array(etiquettes), np.array(fichiers)


with ZipFile("data/raw/ModelNet10.zip") as archive:
    X_train, y_train, fichiers_train = preparer_partition(archive, "train", 180)
    X_test, y_test, fichiers_test = preparer_partition(archive, "test", 40)

sortie = Path("data/processed")
sortie.mkdir(parents=True, exist_ok=True)

np.savez_compressed(
    sortie / "modelnet10_points.npz",
    X_train=X_train, y_train=y_train, fichiers_train=fichiers_train,
    X_test=X_test, y_test=y_test, fichiers_test=fichiers_test,
    categories=np.array(CATEGORIES),
)

print("Entrainement :", X_train.shape)
print("Test :", X_test.shape)
print("Fichier créé :", sortie / "modelnet10_points.npz")
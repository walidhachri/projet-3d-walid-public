from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

TAILLE_GRILLE = 20


def voxeliser(nuages):
    # Convertir les coordonnées normalisées en indices de 0 à 19.
    indices = ((nuages + 1) * TAILLE_GRILLE / 2).astype(int)
    indices = np.clip(indices, 0, TAILLE_GRILLE - 1)
    x, y, z = np.moveaxis(indices, -1, 0)

    grilles = np.zeros(
        (len(nuages), TAILLE_GRILLE, TAILLE_GRILLE, TAILLE_GRILLE),
        dtype=bool,
    )
    grilles[np.arange(len(nuages))[:, None], x, y, z] = True
    return grilles.reshape(len(nuages), -1)


def main():
    with np.load("data/processed/modelnet10_points.npz") as donnees:
        nuages = donnees["X_train"]
        etiquettes = donnees["y_train"]
        fichiers = donnees["fichiers_train"]
        categories = donnees["categories"]

    prototypes, fichiers_prototypes = [], []
    figure = plt.figure(figsize=(12, 4))

    for etiquette, categorie in enumerate(categories):
        selection = etiquettes == etiquette
        nuages_classe = nuages[selection]
        grilles = voxeliser(nuages_classe)

        moyenne = grilles.mean(axis=0, dtype=np.float32)
        distances = ((grilles - moyenne) ** 2).sum(axis=1)
        indice = int(distances.argmin())

        points = nuages_classe[indice]
        fichier = fichiers[selection][indice]
        prototypes.append(points)
        fichiers_prototypes.append(fichier)
        print(f"{categorie} -> {Path(fichier).name}")

        axe = figure.add_subplot(1, len(categories), etiquette + 1, projection="3d")
        axe.scatter(*points.T, s=3)
        axe.set(xlim=(-1, 1), ylim=(-1, 1), zlim=(-1, 1), title=str(categorie))
        axe.set_box_aspect((1, 1, 1))

    sortie = Path("results")
    sortie.mkdir(exist_ok=True)
    np.savez_compressed(
        sortie / "baseline_prototypes.npz",
        prototypes=np.stack(prototypes),
        categories=categories,
        fichiers=np.array(fichiers_prototypes),
    )
    figure.tight_layout()
    figure.savefig(sortie / "baseline_prototypes.png", dpi=150)
    plt.show()


if __name__ == "__main__":
    main()
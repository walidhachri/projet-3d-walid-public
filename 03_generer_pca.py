from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from baseline import TAILLE_GRILLE, voxeliser

NB_COMPOSANTES = 32
NB_FORMES = 30
NB_POINTS = 1024
TEMPERATURE = 0.8


def entrainer_pca(nuages):
    grilles = voxeliser(nuages).astype(np.float32)
    moyenne = grilles.mean(axis=0)
    centrees = grilles - moyenne

    # Les 32 plus grandes valeurs propres donnent les directions principales.
    _, vecteurs = np.linalg.eigh(centrees @ centrees.T)
    principaux = vecteurs[:, -NB_COMPOSANTES:]
    directions = (principaux.T @ centrees) / np.sqrt(len(nuages) - 1)

    # Reprendre le nombre médian de voxels occupés dans cette catégorie.
    nb_voxels = int(np.median(grilles.sum(axis=1)))
    return moyenne, directions, nb_voxels


def generer_forme(moyenne, directions, nb_voxels, rng):
    coefficients = rng.normal(0, TEMPERATURE, size=len(directions))
    scores = moyenne + coefficients @ directions

    indices = np.argpartition(scores, -nb_voxels)[-nb_voxels:]
    dimensions = (TAILLE_GRILLE,) * 3
    voxels = np.column_stack(np.unravel_index(indices, dimensions))

    selection = rng.choice(len(voxels), NB_POINTS, replace=NB_POINTS > len(voxels))
    positions = voxels[selection] + rng.uniform(0.15, 0.85, size=(NB_POINTS, 3))
    return (2 * positions / TAILLE_GRILLE - 1).astype(np.float32)


def main():
    rng = np.random.default_rng(42)
    sortie = Path("results")

    with np.load("data/processed/modelnet10_points.npz") as donnees:
        nuages = donnees["X_train"]
        etiquettes = donnees["y_train"]
        categories = donnees["categories"]

    with np.load(sortie / "baseline_prototypes.npz") as baseline:
        prototypes = baseline["prototypes"]

    resultats = []
    figure = plt.figure(figsize=(10, 9))

    for i, categorie in enumerate(categories):
        modele = entrainer_pca(nuages[etiquettes == i])
        formes = np.stack([generer_forme(*modele, rng) for _ in range(NB_FORMES)])
        resultats.append(formes)
        print(f"{categorie} : {len(formes)} variantes generees")

        exemples = (prototypes[i], formes[0], formes[1])
        titres = ("Prototype", "PCA - variante 1", "PCA - variante 2")
        for j, (points, titre) in enumerate(zip(exemples, titres)):
            axe = figure.add_subplot(len(categories), 3, 3 * i + j + 1,
                                     projection="3d")
            axe.scatter(*points.T, s=3, c="tab:blue" if j == 0 else "tab:orange")
            axe.set(xlim=(-1, 1), ylim=(-1, 1), zlim=(-1, 1),
                    title=f"{categorie} | {titre}")
            axe.set_box_aspect((1, 1, 1))
            axe.view_init(elev=23, azim=-59)
            axe.set_axis_off()

    formes_generees = np.stack(resultats)
    np.savez_compressed(sortie / "formes_pca.npz",
                        formes=formes_generees, categories=categories)
    figure.tight_layout()
    figure.savefig(sortie / "comparaison_pca.png", dpi=150)
    print("Dimensions des formes generees :", formes_generees.shape)
    plt.show()


if __name__ == "__main__":
    main()
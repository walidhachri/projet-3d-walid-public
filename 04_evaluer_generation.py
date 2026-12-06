import csv
from pathlib import Path

import numpy as np
from scipy.spatial import cKDTree


def matrice_chamfer(sorties, references):
    # Lignes = sorties. Colonnes = objets de test.
    arbres_sorties = [cKDTree(nuage) for nuage in sorties]
    arbres_test = [cKDTree(nuage) for nuage in references]
    distances = np.empty((len(sorties), len(references)))

    for i, sortie in enumerate(sorties):
        for j, reference in enumerate(references):
            aller = arbres_test[j].query(sortie)[0]
            retour = arbres_sorties[i].query(reference)[0]
            distances[i, j] = np.mean(aller ** 2) + np.mean(retour ** 2)

    return distances


with np.load("data/processed/modelnet10_points.npz") as donnees:
    nuages_test = donnees["X_test"]
    etiquettes_test = donnees["y_test"]
    categories = donnees["categories"]

with np.load("results/baseline_prototypes.npz") as baseline:
    prototypes = baseline["prototypes"]

with np.load("results/formes_pca.npz") as generation:
    formes_pca = generation["formes"]

chemin_csv = Path("results/evaluation_generation.csv")

with chemin_csv.open("w", newline="", encoding="utf-8") as fichier:
    champs = ["categorie", "methode", "nb_sorties_distinctes_evaluees",
              "nb_test", "chamfer_mmd", "objets_couverts", "couverture_pct"]
    tableau = csv.writer(fichier)
    tableau.writerow(champs)

    for i, categorie in enumerate(categories):
        references = nuages_test[etiquettes_test == i]
        methodes = (("prototype", prototypes[i:i + 1]), ("pca", formes_pca[i]))

        for methode, sorties in methodes:
            distances = matrice_chamfer(sorties, references)
            mmd = distances.min(axis=0).mean()
            objets_couverts = len(np.unique(distances.argmin(axis=1)))
            couverture = 100 * objets_couverts / len(references)

            tableau.writerow([categorie, methode, len(sorties), len(references),
                              f"{mmd:.6f}", objets_couverts, f"{couverture:.1f}"])
            print(f"{categorie:5} | {methode:9} | MMD = {mmd:.6f} | "
                  f"Couverture = {objets_couverts}/{len(references)} ({couverture:.1f} %)")

print("Resultats enregistres dans", chemin_csv)
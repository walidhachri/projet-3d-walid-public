"""Démo 3D interactive. Lancer avec le Python du projet Windows."""

import argparse
import os
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.backend_bases import MouseButton
from matplotlib.widgets import Button, RadioButtons, Slider
import numpy as np
from scipy.spatial.transform import Rotation

NIVEAUX = (100, 75, 50, 25)
PARAMETRES = ("centres", "log_echelles", "logit_opacite", "logit_couleurs")


def pose_orbite(pose, profondeur, lacet, tangage, zoom):
    """Déplace la caméra autour d'un point situé sur son axe optique."""
    rotation = pose[:, :3]
    position = -rotation.T @ pose[:, 3]
    avant = rotation[2]
    pivot = position + profondeur * avant

    horizontal = Rotation.from_rotvec(lacet * rotation[1])
    vertical = Rotation.from_rotvec(tangage * horizontal.apply(rotation[0]))
    orbite = vertical * horizontal
    nouvelle_rotation = orbite.apply(rotation)
    nouvelle_position = pivot - profondeur * zoom * orbite.apply(avant)
    return np.column_stack((nouvelle_rotation, -nouvelle_rotation @ nouvelle_position))


def profondeur_cible(centres, pose):
    camera = centres @ pose[:, :3].T + pose[:, 3]
    devant = camera[camera[:, 2] > 0.02]
    if not len(devant):
        raise ValueError("Aucune gaussienne devant la caméra sélectionnée.")
    angles = np.linalg.norm(devant[:, :2], axis=1) / devant[:, 2]
    proches_axe = devant[angles <= np.quantile(angles, 0.25), 2]
    return float(np.median(proches_axe))


def afficher(dossier):
    import torch
    from splatting_cpu import rendre

    torch.set_num_threads(2)
    with np.load(dossier / "scene_cpu.npz") as scene:
        poses = scene["poses"]
        intrinseques = torch.from_numpy(scene["K"])
        photos = [scene[f"image_{i:03d}"] for i in range(len(poses))]
        vues_test = set(map(int, scene["test"]))
        vue_initiale = sorted(vues_test)[len(vues_test) // 2] if vues_test else 0

    modeles = {}
    for niveau in NIVEAUX:
        chemin = dossier / "compression" / f"gaussiennes_{niveau:03d}.npz"
        with np.load(chemin) as fichier:
            modeles[niveau] = [torch.from_numpy(fichier[nom]) for nom in PARAMETRES]

    figure, (gauche, droite) = plt.subplots(1, 2, figsize=(12, 6))
    figure.subplots_adjust(left=0.04, right=0.81, bottom=0.21, top=0.86, wspace=0.12)
    figure.suptitle("Basket · Reconstruction par Gaussian Splatting", fontweight="bold")
    figure.text(
        0.45, 0.045,
        "Glisser sur le rendu pour tourner · Molette pour zoomer · R pour réinitialiser",
        ha="center", fontsize=9,
    )

    curseur = Slider(
        figure.add_axes([0.16, 0.12, 0.57, 0.035]),
        "Vue photo", 1, len(photos), valinit=vue_initiale + 1, valstep=1, valfmt="%d",
    )
    boutons = RadioButtons(
        figure.add_axes([0.84, 0.34, 0.13, 0.34]),
        tuple(f"{niveau} %" for niveau in NIVEAUX),
    )
    reset = Button(figure.add_axes([0.84, 0.22, 0.13, 0.065]), "Réinitialiser")

    for axe in (gauche, droite):
        axe.axis("off")

    photo_affichee = gauche.imshow(photos[vue_initiale])
    rendu_affiche = droite.imshow(np.zeros_like(photos[vue_initiale], dtype=np.float32))
    centres = modeles[100][0].numpy()

    vue = vue_initiale
    profondeur = profondeur_cible(centres, poses[vue])
    lacet = tangage = 0.0
    zoom = 1.0
    depart_souris = None

    @torch.no_grad()
    def actualiser(_=None):
        niveau = int(boutons.value_selected.split()[0])
        photo = photos[vue]
        pose = poses[vue]
        vue_libre = (lacet, tangage, zoom) != (0, 0, 1)
        if vue_libre:
            pose = pose_orbite(pose, profondeur, lacet, tangage, zoom).astype(pose.dtype)
        image = rendre(modeles[niveau], torch.from_numpy(pose), intrinseques[vue],
                       *photo.shape[:2]).clamp(0, 1).numpy()

        for axe, objet, tableau in (
            (gauche, photo_affichee, photo), (droite, rendu_affiche, image)
        ):
            hauteur, largeur = tableau.shape[:2]
            objet.set_data(tableau)
            objet.set_extent((-0.5, largeur - 0.5, hauteur - 0.5, -0.5))
            axe.set(xlim=(-0.5, largeur - 0.5), ylim=(hauteur - 0.5, -0.5))
        partition = "test" if vue in vues_test else "entraînement"
        gauche.set_title(f"Photo de référence · Vue {vue + 1} ({partition})")
        mode = "Angle libre" if vue_libre else "Même angle que la photo"
        droite.set_title(f"{mode} · {niveau} % ({len(modeles[niveau][0])})")
        figure.canvas.draw_idle()

    def recentrer(_=None):
        nonlocal lacet, tangage, zoom
        lacet = tangage = 0.0
        zoom = 1.0
        actualiser()

    def nouvelle_vue(valeur):
        nonlocal vue, profondeur
        vue = int(valeur) - 1
        profondeur = profondeur_cible(centres, poses[vue])
        recentrer()

    def commencer_glisser(evenement):
        nonlocal depart_souris
        barre = figure.canvas.toolbar
        if evenement.inaxes is droite and evenement.button == MouseButton.LEFT:
            if barre is None or not barre.mode:
                depart_souris = (evenement.x, evenement.y)

    def finir_glisser(evenement):
        nonlocal depart_souris, lacet, tangage
        if depart_souris is None:
            return
        x, y = depart_souris
        depart_souris = None
        if evenement.x is None or evenement.y is None:
            return
        dx, dy = evenement.x - x, evenement.y - y
        if max(abs(dx), abs(dy)) < 2:
            return
        lacet = (lacet - dx * 0.012 + np.pi) % (2 * np.pi) - np.pi
        tangage = float(np.clip(tangage - dy * 0.012, -1.40, 1.40))
        actualiser()

    def molette(evenement):
        nonlocal zoom
        if evenement.inaxes is droite:
            zoom = float(np.clip(zoom * 0.88 ** evenement.step, 0.40, 2.5))
            actualiser()

    def clavier(evenement):
        if evenement.key in ("r", "R"):
            recentrer()

    curseur.on_changed(nouvelle_vue)
    boutons.on_clicked(actualiser)
    reset.on_clicked(recentrer)
    figure.canvas.mpl_connect("button_press_event", commencer_glisser)
    figure.canvas.mpl_connect("button_release_event", finir_glisser)
    figure.canvas.mpl_connect("scroll_event", molette)
    figure.canvas.mpl_connect("key_press_event", clavier)
    actualiser()
    plt.show()


def main():
    analyseur = argparse.ArgumentParser(description=__doc__)
    analyseur.add_argument(
        "--capture", type=Path,
        default=Path(os.environ.get("BASKET_CAPTURE_DIR", "runs/basket_1024")),
        help="Dossier contenant scene_cpu.npz et compression/",
    )
    dossier = analyseur.parse_args().capture
    try:
        afficher(dossier)
    except (FileNotFoundError, KeyError, ValueError) as erreur:
        analyseur.exit(1, f"Impossible d'ouvrir la capture : {erreur}\n")


if __name__ == "__main__":
    main()

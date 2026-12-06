import matplotlib.pyplot as plt
from matplotlib.widgets import RadioButtons, Slider
import numpy as np
import torch

from splatting_cpu import CAPTURE, rendre

torch.set_num_threads(2)
noms_parametres = ("centres", "log_echelles", "logit_opacite", "logit_couleurs")
niveaux = ("100 %", "75 %", "50 %", "25 %")

with np.load(CAPTURE / "scene_cpu.npz") as scene:
    poses = torch.from_numpy(scene["poses"])
    intrinseques = torch.from_numpy(scene["K"])
    images = [scene[f"image_{i:03d}"] for i in range(len(poses))]
    noms_vues = scene["noms"]
    vues_test = set(scene["test"].tolist())
    vue_initiale = int(scene["test"][len(vues_test) // 2])

modeles = {}
for pourcentage, niveau in zip((100, 75, 50, 25), niveaux):
    chemin = CAPTURE / "compression" / f"gaussiennes_{pourcentage:03d}.npz"
    with np.load(chemin) as fichier:
        modeles[niveau] = [torch.from_numpy(fichier[nom]) for nom in noms_parametres]

figure, (gauche, droite) = plt.subplots(1, 2, figsize=(11, 5))
figure.subplots_adjust(left=0.05, right=0.80, bottom=0.21, top=0.83)
titre = figure.suptitle("Reconstruction 3D de la basket")

curseur = Slider(
    figure.add_axes([0.18, 0.09, 0.55, 0.04]),
    "Vue", 1, len(images), valinit=vue_initiale + 1, valstep=1, valfmt="%d",
)
boutons = RadioButtons(figure.add_axes([0.83, 0.33, 0.14, 0.33]), niveaux)


@torch.no_grad()
def actualiser(_=None):
    i = int(curseur.val) - 1
    niveau = boutons.value_selected
    photo = images[i]
    rendu = rendre(modeles[niveau], poses[i], intrinseques[i], *photo.shape[:2])

    gauche.clear()
    droite.clear()
    gauche.imshow(photo)
    droite.imshow(rendu.clamp(0, 1).numpy())

    partition = "test" if i in vues_test else "entrainement"
    gauche.set_title(f"Photo d'origine - {partition}")
    droite.set_title(f"Rendu CPU - {niveau}")
    titre.set_text(f"Basket 3D | {noms_vues[i]}")
    gauche.axis("off")
    droite.axis("off")
    figure.canvas.draw_idle()


curseur.on_changed(actualiser)
boutons.on_clicked(actualiser)
actualiser()
plt.show()
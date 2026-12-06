from os import environ
from pathlib import Path
from time import perf_counter

import matplotlib.pyplot as plt
import numpy as np
from scipy.spatial import cKDTree
import torch

CAPTURE = Path(environ.get("BASKET_CAPTURE_DIR", "runs/basket_20261206_151405"))
NB_GAUSSIENNES = 512
ITERATIONS = 300


def rendre(parametres, pose, K, hauteur, largeur):
    centres, log_echelles, logit_opacite, logit_couleurs = parametres

    # Passer du repere 3D de la scene au repere de la camera.
    rotation = pose[:, :3]
    camera = centres @ rotation.T + pose[:, 3]
    ordre = camera[:, 2].argsort()
    ordre = ordre[camera[ordre, 2] > 0.02]
    if ordre.numel() == 0:
        return (centres.sum() * 0).expand(hauteur, largeur, 3)

    x, y, z = camera[ordre].unbind(dim=1)
    fx, fy = K[0, 0], K[1, 1]
    u = fx * x / z + K[0, 2]
    v = fy * y / z + K[1, 2]

    # Projeter la taille de chaque gaussienne 3D en ellipse 2D.
    zero = torch.zeros_like(z)
    jacobienne = torch.stack(
        (fx / z, zero, -fx * x / z.square(),
         zero, fy / z, -fy * y / z.square()), dim=1
    ).reshape(-1, 2, 3)
    echelles = log_echelles[ordre].clamp(-7, -1).exp()
    projection = (jacobienne @ rotation) * echelles[:, None, :]
    covariance = projection @ projection.transpose(1, 2)
    a = covariance[:, 0, 0] + 0.3
    b = covariance[:, 0, 1]
    c = covariance[:, 1, 1] + 0.3
    determinant = (a * c - b.square()).clamp_min(1e-5)

    yy, xx = torch.meshgrid(
        torch.arange(hauteur, dtype=z.dtype) + 0.5,
        torch.arange(largeur, dtype=z.dtype) + 0.5,
        indexing="ij",
    )
    opacites = logit_opacite[ordre].sigmoid()
    couleurs = logit_couleurs[ordre].sigmoid()

    # Combiner les couleurs de l'avant vers l'arriere par blocs de pixels.
    blocs = []
    for px, py in zip(xx.flatten().split(1024), yy.flatten().split(1024)):
        dx = px - u[:, None]
        dy = py - v[:, None]
        distance = (c[:, None] * dx.square() - 2 * b[:, None] * dx * dy
                    + a[:, None] * dy.square()) / determinant[:, None]
        alpha = (opacites[:, None] * (-0.5 * distance.clamp_min(0)).exp()).clamp_max(0.995)
        cumul = torch.cumprod(1 - alpha, dim=0)
        transmittance = torch.cat((torch.ones_like(cumul[:1]), cumul[:-1]))
        blocs.append((alpha * transmittance).T @ couleurs)

    return torch.cat(blocs).reshape(hauteur, largeur, 3)


def initialiser(points, couleurs, rng):
    indices = rng.choice(len(points), min(NB_GAUSSIENNES, len(points)), replace=False)
    centres = points[indices]
    espacements = cKDTree(centres).query(centres, k=4)[0][:, 1:].mean(axis=1)
    echelles = np.repeat((0.8 * espacements).clip(0.006, 0.16)[:, None], 3, axis=1)

    return [
        torch.nn.Parameter(torch.tensor(centres, dtype=torch.float32)),
        torch.nn.Parameter(torch.tensor(np.log(echelles), dtype=torch.float32)),
        torch.nn.Parameter(torch.full((len(centres),), -1.2)),
        torch.nn.Parameter(torch.logit(torch.tensor(couleurs[indices]).clamp(0.01, 0.99))),
    ]


def main():
    torch.set_num_threads(2)
    rng = np.random.default_rng(42)
    with np.load(CAPTURE / "scene_cpu.npz") as donnees:
        train, test = donnees["train"], donnees["test"]
        poses = torch.from_numpy(donnees["poses"])
        intrinseques = torch.from_numpy(donnees["K"])
        images = [torch.from_numpy(donnees[f"image_{i:03d}"]).float() / 255
                  for i in range(len(poses))]
        parametres = initialiser(donnees["points"], donnees["couleurs"], rng)

    vitesses = (0.001, 0.008, 0.02, 0.02)
    optimiseur = torch.optim.Adam([
        {"params": [parametre], "lr": vitesse}
        for parametre, vitesse in zip(parametres, vitesses)
    ])

    debut = perf_counter()
    for etape in range(1, ITERATIONS + 1):
        i = int(rng.choice(train))
        cible = images[i]
        optimiseur.zero_grad(set_to_none=True)
        estimation = rendre(parametres, poses[i], intrinseques[i], *cible.shape[:2])
        perte = (estimation - cible).abs().mean()
        if not torch.isfinite(perte):
            raise RuntimeError(f"Perte non finie a l'iteration {etape}.")
        perte.backward()
        optimiseur.step()

        if etape == 1 or etape % 50 == 0 or etape == ITERATIONS:
            print(f"Iteration {etape}/{ITERATIONS} | MAE : {perte.item():.4f}", flush=True)

    noms = ("centres", "log_echelles", "logit_opacite", "logit_couleurs")
    fichier = CAPTURE / "gaussiennes_cpu.npz"
    np.savez(fichier, **{nom: valeur.detach().numpy() for nom, valeur in zip(noms, parametres)})
    print(f"Temps d'entrainement CPU : {perf_counter() - debut:.1f} s")
    print("Modele enregistre :", fichier)

    i = int(test[len(test) // 2])
    with torch.no_grad():
        rendu = rendre(parametres, poses[i], intrinseques[i], *images[i].shape[:2])

    figure, axes = plt.subplots(1, 2, figsize=(9, 4))
    for axe, image, titre in zip(axes, (images[i], rendu), ("Photo de test", "Rendu 3DGS CPU")):
        axe.imshow(image.clamp(0, 1).numpy())
        axe.set_title(titre)
        axe.axis("off")
    figure.tight_layout()
    apercu = CAPTURE / "apercu_gaussiennes_cpu.png"
    figure.savefig(apercu, dpi=150)
    print("Apercu :", apercu)
    plt.show()


if __name__ == "__main__":
    main()
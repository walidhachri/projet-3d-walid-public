import csv
from time import perf_counter

import matplotlib.pyplot as plt
import numpy as np
from skimage.metrics import peak_signal_noise_ratio, structural_similarity
import torch

from splatting_cpu import CAPTURE, rendre

NOMS = ("centres", "log_echelles", "logit_opacite", "logit_couleurs")


@torch.no_grad()
def main():
    torch.set_num_threads(2)
    sortie = CAPTURE / "compression"
    sortie.mkdir(exist_ok=True)

    with np.load(CAPTURE / "gaussiennes_cpu.npz") as fichier:
        modele = [torch.from_numpy(fichier[nom]) for nom in NOMS]

    with np.load(CAPTURE / "scene_cpu.npz") as scene:
        vues = [
            (torch.from_numpy(scene["poses"][i]),
             torch.from_numpy(scene["K"][i]),
             scene[f"image_{i:03d}"].astype(np.float32) / 255)
            for i in scene["test"].tolist()
        ]

    # Priorite aux gaussiennes opaques et de grande surface.
    echelles = modele[1].clamp(-7, -1).exp().sort(dim=1).values
    score = modele[2].sigmoid() * echelles[:, -2] * echelles[:, -1]
    ordre = score.argsort(descending=True)

    exemple = len(vues) // 2
    figure, axes = plt.subplots(1, 5, figsize=(15, 4))
    axes[0].imshow(vues[exemple][2])
    axes[0].set_title("Photo de test")
    axes[0].axis("off")

    lignes = []
    for colonne, pourcentage in enumerate((100, 75, 50, 25), start=1):
        nombre = max(1, round(len(ordre) * pourcentage / 100))
        indices = ordre[:nombre].sort().values
        variante = [parametre[indices] for parametre in modele]
        chemin = sortie / f"gaussiennes_{pourcentage:03d}.npz"
        np.savez(chemin, **{nom: p.numpy() for nom, p in zip(NOMS, variante)})

        psnr, ssim, temps_ms = [], [], []
        for j, (pose, K, photo) in enumerate(vues):
            arguments = (variante, pose, K, *photo.shape[:2])

            # Premier rendu hors chronometre, puis cinq rendus mesures.
            image = rendre(*arguments).clamp(0, 1).numpy()
            for _ in range(5):
                debut = perf_counter()
                rendre(*arguments)
                temps_ms.append((perf_counter() - debut) * 1000)

            psnr.append(peak_signal_noise_ratio(photo, image, data_range=1.0))
            ssim.append(structural_similarity(
                photo, image, channel_axis=-1, data_range=1.0
            ))

            if j == exemple:
                axes[colonne].imshow(image)
                axes[colonne].set_title(f"{pourcentage} %")
                axes[colonne].axis("off")

        taille = chemin.stat().st_size
        psnr_moyen = float(np.mean(psnr))
        ssim_moyen = float(np.mean(ssim))
        temps_median = float(np.median(temps_ms))
        lignes.append([pourcentage, nombre, taille, psnr_moyen, ssim_moyen, temps_median])

        print(f"{pourcentage:3}% | {nombre:3} gaussiennes | {taille} octets | "
              f"PSNR {psnr_moyen:.2f} dB | SSIM {ssim_moyen:.3f} | "
              f"{temps_median:.1f} ms", flush=True)

    with (sortie / "comparaison_compression.csv").open(
        "w", newline="", encoding="utf-8"
    ) as fichier:
        tableau = csv.writer(fichier)
        tableau.writerow(["gaussiennes_pct", "nombre", "octets", "psnr_db",
                          "ssim", "rendu_cpu_median_ms"])
        tableau.writerows(lignes)

    figure.tight_layout()
    figure.savefig(sortie / "comparaison_compression.png", dpi=150)
    print("Resultats :", sortie)
    plt.show()


if __name__ == "__main__":
    main()
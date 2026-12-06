from os import environ
from pathlib import Path

import numpy as np
import pycolmap
from PIL import Image

capture = Path(environ.get("BASKET_CAPTURE_DIR", "runs/basket_20261206_151405"))
corrigees = capture / "vues_corrigees"
scene = pycolmap.Reconstruction(str(corrigees / "sparse"))

vues = sorted(
    (scene.image(i) for i in scene.reg_image_ids()),
    key=lambda vue: vue.name,
)
test = np.arange(3, len(vues), 6)
train = np.setdiff1d(np.arange(len(vues)), test)

poses, intrinseques, images = [], [], {}
projections, pixels_train = {}, {}
indices_train = set(train.tolist())

for i, vue in enumerate(vues):
    pose = vue.cam_from_world().matrix()
    camera = scene.camera(vue.camera_id)
    matrice_k = camera.calibration_matrix()

    with Image.open(corrigees / "images" / vue.name) as fichier:
        image = fichier.convert("RGB")
        largeur, hauteur = image.size
        image.thumbnail((128, 128), Image.Resampling.LANCZOS)
        sx, sy = image.width / largeur, image.height / hauteur
        pixels = np.array(image)

    poses.append(pose)
    intrinseques.append(np.diag([sx, sy, 1.0]) @ matrice_k)
    images[f"image_{i:03d}"] = pixels

    if i in indices_train:
        projections[vue.image_id] = matrice_k @ pose
        pixels_train[vue.image_id] = (pixels, sx, sy)

# Recalculer les points de depart avec les observations d'entrainement.
points, couleurs = [], []
for point in scene.points3D.values():
    observations = [
        (obs.image_id, scene.image(obs.image_id).point2D(obs.point2D_idx).xy)
        for obs in point.track.elements
        if obs.image_id in projections
    ]
    if len(observations) < 2:
        continue

    equations = []
    for identifiant, (x, y) in observations:
        projection = projections[identifiant]
        equations.extend((x * projection[2] - projection[0],
                          y * projection[2] - projection[1]))

    _, _, vecteurs = np.linalg.svd(equations, full_matrices=False)
    coord = vecteurs[-1]
    if abs(coord[3]) < 1e-8:
        continue
    coord = coord / coord[3]

    valeurs = []
    for identifiant, xy in observations:
        projete = projections[identifiant] @ coord
        if projete[2] <= 0 or np.linalg.norm(projete[:2] / projete[2] - xy) > 4:
            continue

        pixels, sx, sy = pixels_train[identifiant]
        x, y = np.rint(xy * [sx, sy]).astype(int)
        if 0 <= y < pixels.shape[0] and 0 <= x < pixels.shape[1]:
            valeurs.append(pixels[y, x])

    if len(valeurs) >= 2:
        points.append(coord[:3])
        couleurs.append(np.median(valeurs, axis=0) / 255)

if len(points) < 100:
    raise SystemExit(f"Seulement {len(points)} points utilisables pour initialiser la scene.")

points = np.array(points)
couleurs = np.array(couleurs)
poses = np.stack(poses)

# Recentrer la scene et conserver une echelle stable pour le rendu.
centre = np.median(points, axis=0)
distances = np.linalg.norm(points - centre, axis=1)
echelle = np.quantile(distances, 0.90)
if echelle < 1e-8:
    raise SystemExit("Echelle de la scene invalide.")

garder = distances < 4 * echelle
poses[:, :, 3] = (poses[:, :, 3] + poses[:, :, :3] @ centre) / echelle

sortie = capture / "scene_cpu.npz"
np.savez_compressed(
    sortie,
    poses=poses.astype(np.float32),
    K=np.array(intrinseques, dtype=np.float32),
    points=((points[garder] - centre) / echelle).astype(np.float32),
    couleurs=couleurs[garder].astype(np.float32),
    train=train,
    test=test,
    noms=np.array([vue.name for vue in vues]),
    **images,
)

print(f"Vues : {len(vues)} | Entrainement : {len(train)} | Test : {len(test)}")
print("Vues de test :", [vues[i].name for i in test])
print("Points utilisables :", int(garder.sum()))
print("Fichier cree :", sortie)
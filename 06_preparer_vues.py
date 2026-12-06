from os import environ
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pycolmap

capture = Path(environ.get("BASKET_CAPTURE_DIR", "runs/basket_20261206_151405"))
sortie = capture / "vues_corrigees"

if not (sortie / "sparse" / "images.bin").is_file():
    pycolmap.undistort_images(
        str(sortie),
        str(capture / "modele"),
        str(capture / "images"),
        undistort_options=pycolmap.UndistortCameraOptions(max_image_size=720),
    )

scene = pycolmap.Reconstruction(str(sortie / "sparse"))
vues = sorted(
    (scene.image(i) for i in scene.reg_image_ids()),
    key=lambda vue: vue.name,
)

centres = np.stack([vue.projection_center() for vue in vues])
points = np.array([point.xyz for point in scene.points3D.values()])
numeros = [int(vue.name.split("_", 1)[0]) for vue in vues]

print(f"Vues corrigees : {len(vues)}")
print("Numeros des vues :", numeros)
print("Images et cameras :", sortie)

figure = plt.figure(figsize=(9, 7))
axe = figure.add_subplot(projection="3d")
axe.scatter(*points.T, s=1, color="gray", alpha=0.25, label="Points COLMAP")
axe.scatter(*centres.T, s=24, c=numeros, cmap="viridis", label="Positions du telephone")
axe.set_title("Basket - points 3D et positions du telephone")
axe.legend()
figure.tight_layout()
figure.savefig(capture / "positions_cameras.png", dpi=150)
plt.show()
from io import BytesIO
from zipfile import ZipFile

import matplotlib.pyplot as plt
import trimesh

with ZipFile("data/raw/ModelNet10.zip") as archive:
    fichier_off = archive.read("ModelNet10/chair/train/chair_0001.off")

chaise = trimesh.load_mesh(BytesIO(fichier_off), file_type="off", process=False)
points, _ = trimesh.sample.sample_surface(chaise, count=1024, seed=42)

print(f"Maillage : {len(chaise.vertices)} sommets, {len(chaise.faces)} faces")
print(f"Nuage de points : {points.shape}")

figure = plt.figure(figsize=(7, 6))
axe = figure.add_subplot(projection="3d")
axe.scatter(points[:, 0], points[:, 1], points[:, 2], s=4)
axe.set_box_aspect(points.max(axis=0) - points.min(axis=0))
axe.set_title("Chaise ModelNet10 - 1 024 points")
plt.show()
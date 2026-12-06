\# Projet 6 — Génération et reconstruction 3D



\*\*Auteur : Walid Hachri — EMSI\*\*



Ce projet génère des nuages de points 3D avec une PCA par catégorie et

reconstruit une basket photographiée avec un iPhone au moyen du Gaussian Splatting.



\## Installation sous Windows



Commandes à exécuter dans PowerShell, depuis le dossier du projet.



```powershell

py -3.11 -m venv .venv

.\\.venv\\Scripts\\python.exe -m pip install numpy scipy matplotlib trimesh Pillow pillow-heif scikit-image "pycolmap==3.12.6"

.\\.venv\\Scripts\\python.exe -m pip install torch==2.8.0 --index-url https://download.pytorch.org/whl/cpu

```



\## Générer et évaluer les formes 3D



Télécharger \[ModelNet10](https://modelnet.cs.princeton.edu/download.html).

Placer `ModelNet10.zip` dans `data/raw/`, puis lancer :



```powershell

.\\.venv\\Scripts\\python.exe .\\02\_preparer\_donnees.py

.\\.venv\\Scripts\\python.exe .\\baseline.py

.\\.venv\\Scripts\\python.exe .\\03\_generer\_pca.py

.\\.venv\\Scripts\\python.exe .\\04\_evaluer\_generation.py

```



Fermer chaque figure pour reprendre la main dans PowerShell.

Le jeu contient 540 objets d'entraînement et 120 objets de test.

La PCA a généré 30 variantes par catégorie. La couverture du test passe

de 2,5 % avec le prototype à 27,5 % pour les chaises et les tables,

et à 32,5 % pour les canapés.



\[Résultats de génération](results/evaluation\_generation.csv) ·

\[Comparaison visuelle](results/comparaison\_pca.png)



\## Reconstruire une scène et lancer la démo



Placer 50 à 100 photos de la même scène dans `data/scene/photos/`.

Lancer COLMAP, puis reprendre le dossier indiqué dans la ligne `Resultats`.



```powershell

.\\.venv\\Scripts\\python.exe .\\05\_calibrer\_scene.py

$env:BASKET\_CAPTURE\_DIR = 'runs\\basket\_AAAAMMJJ\_HHMMSS'

.\\.venv\\Scripts\\python.exe .\\06\_preparer\_vues.py

.\\.venv\\Scripts\\python.exe .\\07\_preparer\_scene\_cpu.py

.\\.venv\\Scripts\\python.exe .\\splatting\_cpu.py

.\\.venv\\Scripts\\python.exe .\\08\_evaluer\_splats.py

.\\.venv\\Scripts\\python.exe .\\09\_demo\_basket.py

```



Remplacer `runs\\basket\_AAAAMMJJ\_HHMMSS` par le chemin affiché par le script.

La démo compare la photo et son rendu pour plusieurs positions de caméra et

quatre niveaux d'élagage. Les photos personnelles se placent localement.



\## Résultats sur la basket



COLMAP a enregistré 45 vues sur 75. L'expérience utilise 38 vues d'entraînement

et 7 vues de test, avec des images de 128 pixels au maximum sur leur plus grand côté.



En gardant 384 des 512 gaussiennes, le fichier passe de 21 522 à 16 402 octets

et le temps médian de rendu sur CPU de 98,72 à 61,57 ms.

Le PSNR moyen passe de 19,15 à 18,80 dB et le SSIM moyen de 0,558 à 0,523.



\[Résultats de compression](results/comparaison\_compression.csv)



\## Vérification sur Google Colab



La génération de formes, l’entraînement des gaussiennes et l’évaluation

de la compression ont été reproduits sur Google Colab en mode CPU.

Le notebook utilise les vues de la basket déjà calibrées avec COLMAP sous Windows.

Les temps de rendu indiqués dans ce README ont été mesurés sur le PC Windows.



\[Notebook de vérification Colab](notebooks/Verification\_Projet6\_Walid\_Hachri.ipynb)


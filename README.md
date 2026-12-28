# Image denoising

Application locale de débruitage d’images avec Streamlit, NumPy et OpenCV.

## Installation

Python 3.12 recommandé.

```powershell
python -m venv .venv
.\.venv\Scripts\python -m pip install -r requirements.txt
.\.venv\Scripts\python -m streamlit run app.py
```

Sous Windows, `lancer.bat` effectue l’installation et démarre l’application.

## Utilisation

Choisir une image intégrée ou importer une image PNG/JPEG, sélectionner un bruit et comparer les filtres moyenneur, médian et gaussien. La taille du noyau, le sigma du filtre et la graine aléatoire sont réglables.

Le mode « Simuler un bruit » calcule MSE, PSNR et SSIM par rapport à l’image de référence. Le mode « Image déjà bruitée » applique les filtres sans ces métriques, puisqu’une référence propre n’est pas disponible.

L’export ZIP contient les images, les mesures CSV et les paramètres JSON. Les calculs s’effectuent localement. Après installation, les images intégrées fonctionnent sans connexion Internet.

## Images d’exemple

La provenance des images figure dans [assets/SOURCES.md](assets/SOURCES.md).

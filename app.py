import csv
import io
import json
import zipfile
from pathlib import Path
import numpy as np
import streamlit as st
from PIL import Image, ImageOps, UnidentifiedImageError
from core import NOISES, compare, add_noise, metrics

BASE_DIR = Path(__file__).resolve().parent

st.set_page_config(page_title="\u200b", page_icon="🔬", layout="wide")

def png(arr):
    buf = io.BytesIO()
    Image.fromarray(arr).save(buf, format="PNG")
    return buf.getvalue()

with st.sidebar:
    st.header("Expérience")
    mode = st.radio("Mode", ["Simuler un bruit", "Image déjà bruitée"])
    upload = st.file_uploader("Image personnelle (PNG ou JPEG)", type=["png", "jpg", "jpeg"])
    sample = st.selectbox("Exemple local", ["camera", "astronaut", "coins"])
    grayscale = st.checkbox("Niveaux de gris", value=False)
    kernel = st.select_slider("Taille du noyau", options=[3, 5, 7, 9], value=3)
    sigma = st.slider("σ du filtre gaussien", 0.2, 3.0, 1.0, 0.1)
    seed = st.number_input("Graine aléatoire", 0, 2147483647, 42)
    kind, strength = "Gaussien", 0.08
    if mode == "Simuler un bruit":
        kind = st.selectbox("Type de bruit", NOISES)
        if kind == "Sel et poivre":
            strength = st.slider("Proportion de pixels altérés", 0.0, 0.5, 0.08, 0.01)
        elif kind == "Poisson":
            strength = st.slider("Pic Poisson (plus faible = plus de bruit)", 5, 100, 30)
        else:
            strength = st.slider("Écart-type du bruit (échelle 0–1)", 0.0, 0.5, 0.08, 0.01)

try:
    source = upload if upload is not None else BASE_DIR / "assets" / f"{sample}.png"
    im = ImageOps.exif_transpose(Image.open(source)).convert("RGB")
    original_size = im.size
    im.thumbnail((1200, 1200))
    if im.size != original_size:
        st.info(f"Image réduite de {original_size} à {im.size} pour la démonstration. Les mesures portent sur l’image réduite.")
    if grayscale:
        im = im.convert("L")
    original = np.array(im)
    reference = original if mode == "Simuler un bruit" else None
    noisy = add_noise(original, kind, strength, int(seed)) if reference is not None else original
    outputs, rows = compare(noisy, reference, kernel, sigma)
except (ValueError, UnidentifiedImageError, OSError) as exc:
    st.error(f"Impossible de traiter cette image : {exc}")
    st.stop()

cols = st.columns(2 if reference is not None else 1)
if reference is not None:
    cols[0].image(reference, caption="Image de référence", width="stretch")
cols[-1].image(noisy, caption="Image bruitée — entrée commune des filtres", width="stretch")
for col, (name, out) in zip(st.columns(3), outputs.items()):
    col.image(out, caption=f"{name} · {kernel} × {kernel}", width="stretch")
    col.download_button(f"Télécharger : {name}", png(out), f"{name}.png", "image/png")

if reference is not None:
    rows.insert(0, {"Méthode": "Image bruitée", "Temps (ms)": 0.0, **metrics(reference, noisy)})
    best = max(rows[1:], key=lambda row: row["PSNR (dB)"])
    st.info(f"Meilleur PSNR parmi les trois filtres : {best['Méthode']} ({best['PSNR (dB)']:.2f} dB). Entrée bruitée : {rows[0]['PSNR (dB)']:.2f} dB. Le classement peut changer selon le SSIM et le contenu.")
    if best['PSNR (dB)'] < rows[0]['PSNR (dB)']:
        st.warning("Avec ces réglages, même le meilleur filtre réduit le PSNR : le lissage dégrade ici la fidélité à la référence.")
else:
    st.warning("Sans image propre de référence, MSE, PSNR et SSIM ne sont pas disponibles. La qualité se juge ici visuellement.")
st.dataframe(rows, hide_index=True, width="stretch")
st.caption("Temps d’un appel local, indicatif et variable. PSNR et SSIM plus élevés : plus grande proximité de la référence. Un lissage peut supprimer des détails.")

csv_buf = io.StringIO(newline="")
writer = csv.DictWriter(csv_buf, fieldnames=list(rows[0]))
writer.writeheader()
writer.writerows(rows)
config = {"mode": mode, "image": upload.name if upload else sample, "shape": original.shape,
          "grayscale": grayscale, "noise": kind if reference is not None else None,
          "strength": strength if reference is not None else None, "seed": int(seed),
          "kernel": kernel, "sigma_filter": sigma, "border": "replicate"}
buf = io.BytesIO()
with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as z:
    z.writestr("mesures.csv", csv_buf.getvalue().encode("utf-8-sig"))
    z.writestr("parametres.json", json.dumps(config, ensure_ascii=False, indent=2))
    z.writestr("entree.png", png(noisy))
    if reference is not None:
        z.writestr("reference.png", png(reference))
    for name, out in outputs.items():
        z.writestr(f"{name}.png", png(out))
st.download_button("Exporter l’expérience complète (.zip)", buf.getvalue(), "experience.zip", "application/zip")
with st.expander("Principes et limites"):
    st.markdown("""- **Moyenneur** : moyenne des intensités du voisinage ; sensible aux valeurs extrêmes.
- **Médian** : valeur centrale après tri ; robuste aux impulsions sel et poivre.
- **Gaussien** : moyenne pondérée par la distance ; le paramètre σ contrôle le lissage.
- Les bruits simulés sont des modèles simplifiés. Aucun filtre ne garantit de retrouver une image parfaite.
- Les images couleur sont filtrées canal par canal. Les bords utilisent une réplication identique pour les trois méthodes.
- Sources : [OpenCV](https://docs.opencv.org/4.x/d4/d13/tutorial_py_filtering.html) et [scikit-image](https://scikit-image.org/docs/stable/api/skimage.metrics.html).""")

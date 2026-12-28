"""Traitement reproductible d'images RGB uint8 ou grises uint8."""
from time import perf_counter
import cv2
import numpy as np
from skimage.metrics import structural_similarity

FILTERS = ("Moyenneur", "Médian", "Gaussien")
NOISES = ("Gaussien", "Sel et poivre", "Speckle", "Poisson")


def validate(image):
    if image.dtype != np.uint8 or image.ndim not in (2, 3):
        raise ValueError("Image uint8 grise ou RGB attendue.")
    if image.ndim == 3 and image.shape[2] != 3:
        raise ValueError("Trois canaux RGB attendus.")
    if min(image.shape[:2]) < 7:
        raise ValueError("L'image doit mesurer au moins 7 × 7 pixels.")


def add_noise(image, kind, strength, seed=42):
    validate(image)
    if kind not in NOISES or not np.isfinite(strength) or strength < 0:
        raise ValueError("Paramètres de bruit invalides.")
    if kind == "Sel et poivre" and strength > 1:
        raise ValueError("La proportion doit être entre 0 et 1.")
    if kind == "Poisson" and strength <= 0:
        raise ValueError("Le pic Poisson doit être positif.")
    rng = np.random.default_rng(seed)
    x = image.astype(np.float64) / 255
    if kind == "Gaussien":
        out = x + rng.normal(0, strength, x.shape)
    elif kind == "Sel et poivre":
        out = x.copy()
        mask = rng.random(x.shape[:2])
        out[mask < strength / 2] = 0
        out[(mask >= strength / 2) & (mask < strength)] = 1
    elif kind == "Speckle":
        out = x + x * rng.normal(0, strength, x.shape)
    else:
        out = rng.poisson(x * strength) / strength
    return np.rint(np.clip(out, 0, 1) * 255).astype(np.uint8)


def apply_filter(image, kind, kernel=3, sigma=1.0):
    validate(image)
    if kernel not in (3, 5, 7, 9) or kind not in FILTERS or not np.isfinite(sigma) or sigma <= 0:
        raise ValueError("Filtre, noyau impair ou sigma invalide.")
    r = kernel // 2
    padded = cv2.copyMakeBorder(image, r, r, r, r, cv2.BORDER_REPLICATE)
    if kind == "Moyenneur":
        out = cv2.blur(padded, (kernel, kernel))
    elif kind == "Médian":
        out = cv2.medianBlur(padded, kernel)
    else:
        out = cv2.GaussianBlur(padded, (kernel, kernel), sigmaX=sigma, sigmaY=sigma)
    return out[r:-r, r:-r].copy()


def metrics(reference, result):
    validate(reference)
    validate(result)
    if reference.shape != result.shape:
        raise ValueError("Dimensions différentes.")
    mse = float(np.mean((reference.astype(float) - result.astype(float)) ** 2))
    psnr = float('inf') if mse == 0 else float(10 * np.log10(255 ** 2 / mse))
    ssim = float(structural_similarity(reference, result, data_range=255,
                 channel_axis=-1 if reference.ndim == 3 else None))
    return {"MSE": mse, "PSNR (dB)": psnr, "SSIM": ssim}


def compare(noisy, reference=None, kernel=3, sigma=1.0):
    outputs, rows = {}, []
    for name in FILTERS:
        start = perf_counter()
        out = apply_filter(noisy, name, kernel, sigma)
        elapsed = (perf_counter() - start) * 1000
        outputs[name] = out
        row = {"Méthode": name, "Temps (ms)": elapsed}
        if reference is not None:
            row.update(metrics(reference, out))
        rows.append(row)
    return outputs, rows

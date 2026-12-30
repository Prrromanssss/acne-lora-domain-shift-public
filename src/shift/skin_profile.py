import csv
import os

import numpy as np
from PIL import Image
from scipy import ndimage as ndi
from scipy.signal import fftconvolve
from skimage import color
from skimage.filters import gabor_kernel
from skimage.util import view_as_windows

from src.shift import facekit as fk

W, STEP, K = 64, 32, 12

# wavelengths 4, 8, 16 px, 4 orientations each
GABOR = [(f, th) for f in (0.25, 0.125, 0.0625) for th in (0, 45, 90, 135)]
KERNELS = [np.real(gabor_kernel(f, theta=np.radians(th), sigma_x=1 / f, sigma_y=1 / f)) for f, th in GABOR]


def windows(a):
    return view_as_windows(np.ascontiguousarray(a), (W, W), STEP)


def radial_spectrum(p):
    hann = np.hanning(W)[:, None] * np.hanning(W)[None, :]
    F = np.abs(np.fft.fftshift(np.fft.fft2(p * hann))) ** 2
    y, x = np.indices(F.shape)
    r = np.hypot(y - W / 2, x - W / 2).astype(int)
    return np.log10(ndi.mean(F, r, index=np.arange(1, W // 2)) + 1e-9)


def find_patches(lab, skin, pad, seg, seg_frac):
    """K most uniform skin windows: close to skin in colour and with the smallest lightness spread."""
    cand = (windows(skin).mean(axis=(2, 3)) > 0.95) & (windows(pad).mean(axis=(2, 3)) == 0)
    if seg_frac > 0.10:
        cand &= windows(seg).mean(axis=(2, 3)) > 0.95
    if cand.sum() < 3:
        return None

    # drop windows far in colour from the median skin (hair, background)
    lab_w = np.stack([windows(lab[..., c]).mean(axis=(2, 3)) for c in range(3)], -1)
    center = np.median(lab_w[cand], axis=0)
    for _ in range(2):
        keep = cand & (np.linalg.norm(lab_w - center, axis=-1) < 15)
        if keep.sum() < 3:
            break
        cand = keep
        center = np.median(lab_w[cand], axis=0)

    score = np.where(cand, windows(lab[..., 0]).std(axis=(2, 3)), np.inf)
    idx = np.argsort(score, axis=None)[:K]
    return np.array(np.unravel_index(idx, score.shape)).T * STEP


def features(img_u8):
    img = img_u8.astype(np.float32) / 255
    pad = img_u8.max(axis=2) < 8
    lab = color.rgb2lab(img)
    hsv = color.rgb2hsv(img)
    hue = hsv[..., 0] * 360
    skin = ((hue < 50) | (hue > 340)) & (hsv[..., 1] > 0.12) & (hsv[..., 2] > 0.15) & ~pad
    seg = fk.skin_mask(img_u8)
    seg_frac = seg[~pad].mean()

    corners = find_patches(lab, skin, pad, seg, seg_frac)
    if corners is None:
        return None

    patches = [lab[i:i + W, j:j + W] for i, j in corners]
    L, a, b = np.mean([p.reshape(-1, 3).mean(0) for p in patches], axis=0)
    f = dict(L=L, a=a, b=b, ITA=np.degrees(np.arctan2(L - 50, b)))

    # texture: window lightness divided by its mean, so that it does not depend on skin tone
    gab = np.zeros(len(KERNELS))
    spec = np.zeros(W // 2 - 1)
    for p in patches:
        pn = p[..., 0] / (p[..., 0].mean() + 1e-6) - 1
        gab += [np.sqrt((fftconvolve(pn, k, mode="same") ** 2).mean()) for k in KERNELS]
        spec += radial_spectrum(pn)
    gab /= K
    spec /= K

    for (fr, th), g in zip(GABOR, gab):
        f[f"gabor_l{round(1 / fr)}_t{th}"] = g
    f["gabor_l4"], f["gabor_l8"], f["gabor_l16"] = gab[:4].mean(), gab[4:8].mean(), gab[8:].mean()
    r = np.arange(1, len(spec) + 1)
    f["spec_slope"] = np.polyfit(np.log10(r[1:]), spec[1:], 1)[0]
    for q in range(len(spec)):
        f[f"spec{q}"] = spec[q]

    bg = lab[~skin & ~pad]
    if len(bg) > 500:
        f.update(bg_L=bg[:, 0].mean(), bg_a=bg[:, 1].mean(), bg_b=bg[:, 2].mean(), bg_Lstd=bg[:, 0].std())
    f["seg_skin_frac"] = seg_frac

    try:
        f["face_found"] = int(fk.detect_face(img_u8) is not None)
    except Exception:
        f["face_found"] = 0
    return f


rows = list(csv.DictReader(open("private/data/manifest_norm.csv")))
out = []
for k, r in enumerate(rows):
    img = np.array(Image.open("data/" + r["path"]).convert("RGB"))
    f = features(img)
    if f is not None:
        out.append({"path": r["path"], "domain": r["domain"], "label": r["label"], "fst": r["fst"],
                    "country": r["country"], "below_1024": r["below_1024"], "scale": r["scale"],
                    **{c: float(v) for c, v in f.items()}})
    if k % 100 == 0:
        print(k, len(rows))

os.makedirs("private/results", exist_ok=True)
with open("private/results/skin_features.csv", "w", newline="") as fh:
    keys = list(dict.fromkeys(c for o in out for c in o))
    w = csv.DictWriter(fh, fieldnames=keys)
    w.writeheader()
    w.writerows(out)
print("done", len(out))

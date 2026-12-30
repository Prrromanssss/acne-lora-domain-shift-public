import csv
import os

import numpy as np
import torch
from PIL import Image
from skimage import color

from src.common import DEV, THR, box_precision, box_recall, load_boxes, load_model

model = load_model().to(DEV)


def darken(a, dL, db):
    """Shift skin L* and b* in Lab; black padding at the edges is left untouched."""
    pad = a.max(axis=2) == 0
    lab = color.rgb2lab(a)
    lab[..., 0] = np.clip(lab[..., 0] + dL, 0, 100)
    lab[..., 2] += db
    out = np.clip(color.lab2rgb(lab), 0, 1).astype(np.float32)
    out[pad] = 0
    return out


def lowres(a, k):
    im = Image.fromarray((a * 255).astype(np.uint8))
    im = im.resize((1024 // k, 1024 // k), Image.BILINEAR).resize((1024, 1024), Image.BILINEAR)
    return np.asarray(im, dtype=np.float32) / 255


# darkening with a step of 5 in L*, yellowness decreases together with lightness (db = dL / 5)
CONDITIONS = {"orig": lambda a: a}
for dL in (5, 10, 15, 20, 25, 30):
    CONDITIONS[f"tone_dL-{dL}"] = lambda a, dL=dL: darken(a, -dL, -dL / 5)
CONDITIONS["lowres_x2"] = lambda a: lowres(a, 2)
CONDITIONS["lowres_x4"] = lambda a: lowres(a, 4)

# 400 normalised ACNE04 photos from one camera (original >= 1024), grades 0-2
all_boxes = load_boxes()
rows = [r for r in csv.DictReader(open("private/data/manifest_norm.csv"))
        if r["path"] in all_boxes and r["below_1024"] == "0" and r["label"] in ("0", "1", "2")]
rng = np.random.default_rng(0)
rows = [rows[i] for i in sorted(rng.choice(len(rows), size=400, replace=False))]

out = []
for k, r in enumerate(rows):
    a = np.asarray(Image.open("data/" + r["path"]).convert("RGB"), dtype=np.float32) / 255
    boxes = all_boxes[r["path"]]

    for cond, change in CONDITIONS.items():
        x = torch.from_numpy(np.ascontiguousarray(change(a))).permute(2, 0, 1)[None].to(DEV)
        with torch.no_grad():
            p = model(x)[0, 0].cpu().numpy()

        out.append(dict(path=r["path"], label=r["label"], cond=cond, box_recall=box_recall(p, boxes),
                        pix_in_box=box_precision(p, boxes), area_frac=(p >= THR).mean()))

    if k % 50 == 0:
        print(k, len(rows))

os.makedirs("results", exist_ok=True)
with open("results/shift_experiment.csv", "w", newline="") as fh:
    w = csv.DictWriter(fh, fieldnames=list(out[0]))
    w.writeheader()
    w.writerows(out)
print("done", len(out))

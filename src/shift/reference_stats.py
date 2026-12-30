import csv
import glob
import os

import numpy as np
import torch
from PIL import Image, ImageOps

from src.common import DEV, THR, load_model
from src.shift import facekit as fk

model = load_model().to(DEV)

os.makedirs("preds/reference", exist_ok=True)
out = []
for path in sorted(glob.glob("photo/acne/*")):
    if not path.lower().endswith((".jpg", ".jpeg", ".png")):
        continue
    img = Image.open(path).convert("RGB")
    img = ImageOps.pad(img, (max(img.size), max(img.size)))
    # on some small images the detector fails inside ONNX, those are skipped
    try:
        box = fk.detect_face(np.array(img))
    except Exception:
        box = None
    if box is None:
        continue

    # regular model input: face crop resized to 1024
    face = img.crop(box).resize((1024, 1024), Image.BILINEAR)
    x = torch.from_numpy(np.asarray(face, dtype=np.float32) / 255).permute(2, 0, 1)[None].to(DEV)
    with torch.no_grad():
        p = model(x)[0, 0].cpu().numpy()

    name = os.path.splitext(os.path.basename(path))[0]
    face.save(f"preds/reference/{name}_face.jpg", quality=90)
    Image.fromarray((p * 255).astype(np.uint8)).save(f"preds/reference/{name}.png")
    out.append(dict(path=path, domain="reference", max_prob=p.max(), area_frac=(p >= THR).mean(),
                    img_side=img.size[0], face_w_orig=box[2] - box[0]))

os.makedirs("private/results", exist_ok=True)
with open("private/results/reference_stats.csv", "w", newline="") as fh:
    w = csv.DictWriter(fh, fieldnames=list(out[0]))
    w.writeheader()
    w.writerows(out)
print("done", len(out))

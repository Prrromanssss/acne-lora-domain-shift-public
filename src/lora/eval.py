import glob
import os
import sys

import numpy as np
import pandas as pd
import torch
from PIL import Image

from src.common import DEV, THR, box_precision, box_recall, load_boxes, load_model
from src.lora.lora import add_lora, darken

# python -m src.lora.eval <adapter name or base>
TAG = sys.argv[1]

model = load_model()
if TAG != "base":
    ckpt = torch.load(f"results/lora/{TAG}.pt")
    if ckpt["init"] != "full":
        add_lora(model, ckpt["rank"], ckpt["init"], ckpt["layers"])
    model.load_state_dict(ckpt["state"], strict=False)
model.to(DEV)

boxes = load_boxes()
split = pd.read_csv("private/results/lora_split.csv")
manifest = pd.read_csv("private/data/manifest_norm.csv")


def predict(path, dL=0):
    x = torch.from_numpy(np.array(Image.open(path).convert("RGB"))).permute(2, 0, 1)[None].to(DEV).float() / 255
    if dL:
        x = darken(x, torch.tensor([float(dL)], device=DEV))
    with torch.no_grad():
        return model(x)[0, 0].cpu().numpy()


def row(part, path, p, dL=0):
    r = dict(tag=TAG, part=part, path=path, dL=dL, max_prob=p.max(), area_frac=(p >= THR).mean())
    if path in boxes:
        r["box_recall"] = box_recall(p, boxes[path])
        r["pix_in_box"] = box_precision(p, boxes[path])
    return r


out = []
# held-out light ACNE04 photos darkened with a step of 5
for path in split[split.part == "test"].path:
    for dL in range(0, 40, 5):
        out.append(row("acne04_synthetic", path, predict("data/" + path, dL), dL))
# real dark skin of ACNE04, not used in training
for path in split[split.part == "dark"].path:
    out.append(row("acne04_dark", path, predict("data/" + path)))
# domains without lesion annotation
for r in manifest[manifest.domain != "acne04_clinic"].itertuples():
    out.append(row(r.domain, r.path, predict("data/" + r.path)))
for path in sorted(glob.glob("preds/reference/*_face.jpg")):
    out.append(row("reference", path, predict(path)))

os.makedirs("private/results/lora", exist_ok=True)
pd.DataFrame(out).to_csv(f"private/results/lora/{TAG}.csv", index=False)
print("done", TAG, len(out))

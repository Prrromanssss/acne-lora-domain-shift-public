import csv
import os

import numpy as np
import torch
from PIL import Image
from scipy import ndimage as ndi

from src.common import DEV, THR, box_precision, box_recall, load_boxes, load_model

model = load_model().to(DEV)
rows = list(csv.DictReader(open("private/data/manifest_norm.csv")))
boxes = load_boxes()

out = []
for k, r in enumerate(rows):
    img = Image.open("data/" + r["path"]).convert("RGB")
    x = torch.from_numpy(np.asarray(img, dtype=np.float32) / 255).permute(2, 0, 1)[None].to(DEV)
    with torch.no_grad():
        p = model(x)[0, 0].cpu().numpy()

    name = os.path.basename(r["path"])[:-4]
    os.makedirs("preds/" + r["domain"], exist_ok=True)
    Image.fromarray((p * 255).astype(np.uint8)).save(f"preds/{r['domain']}/{name}.png")

    # mask blob size in pixels: a check that the datasets have a similar scale after normalisation
    labels, n = ndi.label(p >= THR)
    blob = np.sqrt(np.median(np.bincount(labels.ravel())[1:])) if n else np.nan

    row = dict(path=r["path"], domain=r["domain"], label=r["label"], fst=r["fst"], country=r["country"],
               subject=r["subject"], below_1024=r["below_1024"], scale=r["scale"],
               max_prob=p.max(), area_frac=(p >= THR).mean(), n_comp=n, blob_px=blob)
    if r["path"] in boxes:
        row["n_boxes"] = len(boxes[r["path"]])
        row["box_recall"] = box_recall(p, boxes[r["path"]])
        row["pix_in_box"] = box_precision(p, boxes[r["path"]])
    out.append(row)

    if k % 100 == 0:
        print(k, len(rows))

os.makedirs("private/results", exist_ok=True)
with open("private/results/model_stats.csv", "w", newline="") as fh:
    fields = list(out[0]) + ["n_boxes", "box_recall", "pix_in_box"]
    w = csv.DictWriter(fh, fieldnames=list(dict.fromkeys(fields)))
    w.writeheader()
    w.writerows(out)
print("done", len(out))

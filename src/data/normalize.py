import csv
import re
from pathlib import Path

import numpy as np
from PIL import Image, ImageOps
from scipy import ndimage as ndi

from src.shift import facekit as fk

DATA = Path("data")
# tables that mix PASSION with the other datasets stay in private/, src/publish.py makes the public ones
PRIVATE = Path("private/data")
# the reference is the regular model input: the face fills the 1024 frame.
# A close-up (about half of the face width in the frame) is reduced to 512, an intermediate one to 704.
TARGET = {0.5: 512, 0.7: 704, 1.0: 1024}

RAW = {
    "acne04_clinic": DATA / "raw" / "acne04" / "Classification" / "JPEGImages",
    "dermacon_india": DATA / "raw" / "dermacon_in" / "acne",
    "passion_africa": DATA / "raw" / "passion_face",
}


def face_box(img):
    """Box of the largest skin mask blob in the 1024 frame."""
    labels, n = ndi.label(fk.skin_mask(img))
    if n == 0:
        return None
    biggest = np.argmax(np.bincount(labels.ravel())[1:]) + 1
    ys, xs = np.where(labels == biggest)
    return xs.min(), ys.min(), xs.max(), ys.max()


def read_boxes(name):
    text = open(DATA / "raw" / "acne04" / "Detection" / "VOC2007" / "Annotations" / f"{name}.xml").read()
    pattern = r"<xmin>(\d+)</xmin>\s*<ymin>(\d+)</ymin>\s*<xmax>(\d+)</xmax>\s*<ymax>(\d+)</ymax>"
    return [[int(v) for v in box] for box in re.findall(pattern, text)]


# the scale of close-ups was estimated by eye from previews: 0.5, 0.7, 1.0; 0 means the photo does not show the face
labels = {}
for table in (DATA / "scale_labels.csv", PRIVATE / "scale_labels.csv"):
    if table.exists():
        labels.update({r["path"]: float(r["scale"]) for r in csv.DictReader(open(table))})
subjects = {}
for domain in ("dermacon_india", "passion_africa"):
    if not (RAW[domain] / "meta.csv").exists():
        continue
    for r in csv.DictReader(open(RAW[domain] / "meta.csv")):
        subjects[r["file"]] = r["subject"]

manifest = []
boxes_out = []
for k, r in enumerate(csv.DictReader(open(PRIVATE / "manifest.csv"))):
    domain = r["domain"]
    if domain not in RAW:
        continue
    name = Path(r["path"]).name
    src = Image.open(RAW[domain] / name)
    src = ImageOps.exif_transpose(src).convert("RGB")
    dst = Path("norm") / domain / name
    (DATA / dst).parent.mkdir(parents=True, exist_ok=True)
    row = dict(path=str(dst), domain=domain, label=r["label"], fst=r["fst"], country=r["country"],
               subject=subjects.get(name, ""), below_1024=r["below_1024"])

    if domain == "acne04_clinic":
        # the whole face is in the frame: cut a square around the face with a 10 % margin and resize to 1024
        box = face_box(np.array(Image.open(DATA / r["path"]).convert("RGB")))
        if box is None or box[2] - box[0] + 1 < 300:
            continue
        w, h = int(r["orig_w"]), int(r["orig_h"])
        s = 1024 / max(w, h)
        ox, oy = (1024 - w * s) / 2, (1024 - h * s) / 2
        x0, y0, x1, y1 = [(v - o) / s for v, o in zip(box, (ox, oy, ox, oy))]
        # on dark skin the skin mask does not cover the whole face; ACNE04 faces are shot the same way,
        # so the box is not smaller than 0.75 of the longer side, otherwise the scale would depend on tone
        side = max(x1 - x0, y1 - y0, 0.75 * max(w, h)) * 1.1
        cx0, cy0 = (x0 + x1) / 2 - side / 2, (y0 + y1) / 2 - side / 2
        face = src.crop((round(cx0), round(cy0), round(cx0 + side), round(cy0 + side)))
        face.resize((1024, 1024), Image.LANCZOS).save(DATA / dst, quality=95)

        k_scale = 1024 / side
        for bx0, by0, bx1, by1 in read_boxes(name[:-4]):
            bx0, by0, bx1, by1 = [(v - o) * k_scale for v, o in zip((bx0, by0, bx1, by1), (cx0, cy0, cx0, cy0))]
            # lesions whose centre is outside the crop are not seen by the model
            if 0 <= (bx0 + bx1) / 2 < 1024 and 0 <= (by0 + by1) / 2 < 1024:
                boxes_out.append(dict(path=str(dst), x0=max(int(bx0), 0), y0=max(int(by0), 0),
                                      x1=min(int(np.ceil(bx1)), 1023), y1=min(int(np.ceil(by1)), 1023)))
        row.update(scale=1.0, size=1024, face_px=round(side / 1.1))
    else:
        scale = labels.get(r["path"], 0)
        if scale == 0:
            continue
        size = TARGET[scale]
        src.thumbnail((size, size), Image.LANCZOS)
        ImageOps.pad(src, (size, size), color=(0, 0, 0)).save(DATA / dst, quality=95)
        row.update(scale=scale, size=size, face_px="")

    manifest.append(row)
    if k % 200 == 0:
        print(k)

with open(PRIVATE / "manifest_norm.csv", "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=list(manifest[0]))
    w.writeheader()
    w.writerows(manifest)
with open(DATA / "norm" / "acne04_boxes.csv", "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=list(boxes_out[0]))
    w.writeheader()
    w.writerows(boxes_out)
print("done", len(manifest), "photos,", len(boxes_out), "boxes")

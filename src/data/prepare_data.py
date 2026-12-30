import csv
import io
import subprocess
import sys
from pathlib import Path

import requests
from PIL import Image, ImageOps

ROOT = Path("data")
PRIVATE = Path("private/data")
SIZE = 1024

ACNE04_GDRIVE = "18yJcHXhzOv7H89t-Lda6phheAicLqMuZ"
F17K_CSV = "https://raw.githubusercontent.com/mattgroh/fitzpatrick17k/main/fitzpatrick17k.csv"
# the DermaCon-IN (Harvard Dataverse) and PASSION (on request to the authors) archives are downloaded manually
DERMACON_SRC = ROOT / "dermacon_full"
PASSION_SRC = Path("PASSION_MICCAI_2024")


def download_acne04():
    out = ROOT / "raw" / "acne04"
    out.mkdir(parents=True, exist_ok=True)
    subprocess.run([sys.executable, "-m", "gdown", "--folder", "--id", ACNE04_GDRIVE, "-O", str(out)], check=True)


def download_f17k():
    out = ROOT / "raw" / "f17k_acne"
    out.mkdir(parents=True, exist_ok=True)
    rows = list(csv.DictReader(io.StringIO(requests.get(F17K_CSV).text)))

    meta = []
    for r in rows:
        if "acne" not in r["label"].lower():
            continue
        dst = out / f"{r['md5hash']}.jpg"
        if not dst.exists():
            # atlas sites serve the image only to a browser with their own Referer
            referer = "https://www.dermaamin.com/" if "dermaamin" in r["url"] else "http://atlasdermatologico.com.br/"
            headers = {"User-Agent": "Mozilla/5.0", "Referer": referer}
            try:
                resp = requests.get(r["url"], headers=headers, timeout=30)
                Image.open(io.BytesIO(resp.content)).convert("RGB").save(dst, quality=95)
            except Exception:
                continue
        meta.append({"file": dst.name, "label": r["label"], "fst": r["fitzpatrick_scale"]})

    with open(out / "meta.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["file", "label", "fst"])
        w.writeheader()
        w.writerows(meta)
    print("f17k:", len(meta))


def pick_dermacon():
    out = ROOT / "raw" / "dermacon_in" / "acne"
    out.mkdir(parents=True, exist_ok=True)
    files = {p.name: p for p in DERMACON_SRC.rglob("*.jpg")}
    meta_csv = next(DERMACON_SRC.rglob("Skin_Metadata-1.csv"))

    meta = []
    for r in csv.DictReader(open(meta_csv)):
        if "acne" not in r["Disease_label"].lower() or r["Image_name"] not in files:
            continue
        src = files[r["Image_name"]]
        (out / src.name).write_bytes(src.read_bytes())
        w, h = Image.open(src).size
        meta.append({"file": src.name, "label": r["Disease_label"], "fst": r["Fitzpatrick"].replace("FST ", ""),
                     "mst": r["Monk_skin_tone"].replace("MST ", ""), "body": r["Body_part"],
                     "subject": r["Subject_ID"], "w": w, "h": h})

    with open(out / "meta.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(meta[0]))
        w.writeheader()
        w.writerows(meta)
    print("dermacon:", len(meta))


def pick_passion():
    """Only patients photographed on the face alone: for the others it is unclear which photo shows the face."""
    if not PASSION_SRC.exists():
        print("passion: no archive, skipped")
        return
    out = ROOT / "raw" / "passion_face"
    out.mkdir(parents=True, exist_ok=True)
    files = sorted((PASSION_SRC / "images").glob("*.jpg"))

    meta = []
    for r in csv.DictReader(open(PASSION_SRC / "label.csv")):
        if r["body_loc"].strip() != "face":
            continue
        for src in files:
            if src.name.split("_")[0] != r["subject_id"]:
                continue
            (out / src.name).write_bytes(src.read_bytes())
            meta.append({"file": src.name, "label": r["conditions_PASSION"], "fst": r["fitzpatrick"],
                         "country": r["country"], "subject": r["subject_id"]})

    with open(out / "meta.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(meta[0]))
        w.writeheader()
        w.writerows(meta)
    print("passion:", len(meta))


def resize_all():
    """Longer side -> 1024, black padding to a square; the list of photos goes to private/data/manifest.csv."""
    domains = {
        "acne04_clinic": ROOT / "raw" / "acne04",
        "f17k_web": ROOT / "raw" / "f17k_acne",
        "dermacon_india": ROOT / "raw" / "dermacon_in" / "acne",
        "passion_africa": ROOT / "raw" / "passion_face",
    }
    manifest = []
    for domain, src in domains.items():
        meta = {}
        if (src / "meta.csv").exists():
            meta = {r["file"]: r for r in csv.DictReader(open(src / "meta.csv"))}
        dst_dir = ROOT / "1024" / domain
        dst_dir.mkdir(parents=True, exist_ok=True)

        for p in src.rglob("*"):
            if p.suffix.lower() not in (".jpg", ".jpeg", ".png"):
                continue
            im = Image.open(p)
            w, h = im.size
            dst = dst_dir / (p.stem + ".jpg")
            if not dst.exists():
                im = ImageOps.exif_transpose(im).convert("RGB")
                im.thumbnail((SIZE, SIZE), Image.LANCZOS)
                ImageOps.pad(im, (SIZE, SIZE), color=(0, 0, 0)).save(dst, quality=95)

            m = meta.get(p.name, {})
            # in ACNE04 the severity is in the file name: levle2_041.jpg -> 2
            label = m.get("label") or (p.stem.split("_")[0].replace("levle", "") if p.stem.startswith("levle") else "")
            manifest.append({"path": str(dst.relative_to(ROOT)), "source": domain.split("_")[0], "domain": domain,
                             "label": label, "fst": m.get("fst", ""), "country": m.get("country", ""),
                             "orig_w": w, "orig_h": h,
                             "below_1024": int(max(w, h) < SIZE)})

    PRIVATE.mkdir(parents=True, exist_ok=True)
    with open(PRIVATE / "manifest.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(manifest[0]))
        w.writeheader()
        w.writerows(manifest)
    print("manifest:", len(manifest))


if __name__ == "__main__":
    download_acne04()
    download_f17k()
    pick_dermacon()
    pick_passion()
    resize_all()

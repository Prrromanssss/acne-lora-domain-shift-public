"""Public tables from private/: PASSION is given on request, so its photos and patients appear only as group statistics.

python -m src.publish          rebuild the public tables in data/ and results/
python -m src.publish --check  fail if a tracked file contains PASSION rows or patient ids
"""
import re
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd

PRIVATE = Path("private")
OUT = Path("results/passion")
DOMAIN = "passion_africa"
# groups with fewer patients are merged or left out
MIN_PATIENTS = 10
ITA_BINS = np.arange(-90, 95, 5)
LEAK = re.compile(r"passion_africa/|,passion_africa,|passion_face/|\bAA\d{8}\b|\bP\d{3}_\d+\.jpg")


def reference_names():
    """The reference photos have arbitrary file names, in the public tables they are numbered."""
    table = PRIVATE / "results/reference_stats.csv"
    names = {}
    for k, path in enumerate(pd.read_csv(table).path if table.exists() else [], 1):
        names[path] = f"photo/acne/ref_{k:02d}{Path(path).suffix}"
        names[f"preds/reference/{Path(path).stem}_face"] = f"preds/reference/ref_{k:02d}_face"
    return names


def publish_tables():
    """Rows are filtered as text, so the numbers of the other datasets are not reformatted."""
    names = reference_names()
    for src in sorted(PRIVATE.rglob("*.csv")):
        dst = src.relative_to(PRIVATE)
        with open(src, newline="") as f:
            lines = f.readlines()
        dst.parent.mkdir(parents=True, exist_ok=True)
        text = "".join(line for line in lines if DOMAIN not in line)
        for name, public in names.items():
            text = text.replace(name, public)
        with open(dst, "w", newline="") as f:
            f.write(text)


def save(table, name):
    table.to_csv(OUT / f"{name}.csv", index=False, float_format="%.6g")


def describe(group):
    """Model output for a group: median over patients, share of patients with any detection."""
    p = group.groupby("subject")[["max_prob", "area_frac"]].median()
    return pd.Series({"patients": len(p), "max_prob": p.max_prob.median(), "area_frac": p.area_frac.median(),
                      "any_mask": (p.max_prob >= 0.5).mean()})


def by_group(d, keys):
    t = pd.DataFrame([{**dict(zip(keys, k)), **describe(g)} for k, g in d.groupby(keys)])
    t = t[t.patients >= MIN_PATIENTS]
    return t.astype({"patients": int})


def summarise_passion():
    manifest = pd.read_csv(PRIVATE / "data/manifest_norm.csv")
    manifest = manifest[manifest.domain == DOMAIN][["path", "subject", "country", "fst"]]
    patients = manifest.groupby("country").subject.nunique()
    small = sorted(patients[patients < MIN_PATIENTS].index)
    manifest["country"] = manifest.country.where(~manifest.country.isin(small), " + ".join(small))

    model = pd.read_csv(PRIVATE / "results/model_stats.csv")[["path", "scale", "max_prob", "area_frac", "blob_px"]]
    model = manifest.merge(model, on="path")
    skin = pd.read_csv(PRIVATE / "results/skin_features.csv")
    skin = skin[skin.domain == DOMAIN].drop(columns=["country", "fst"]).merge(manifest, on="path")

    OUT.mkdir(parents=True, exist_ok=True)
    save(model.groupby("scale").agg(photos=("path", "size"), blob_px=("blob_px", "median")).reset_index(), "scale")
    save(by_group(model, ["country"]), "model_by_country")
    save(by_group(model, ["fst"]), "model_by_fst")

    colour = skin[["L", "a", "b", "ITA", "bg_a", "bg_b"]].agg(["mean", "std"]).T
    save(colour.rename_axis("feature").reset_index(), "skin_colour")
    texture = [c for c in skin if c.startswith(("gabor", "spec"))]
    save(skin[skin.below_1024 == 0][texture].mean().rename("mean").rename_axis("feature").reset_index(), "skin_texture")
    segmenter = skin.seg_skin_frac.quantile([0.05, 0.25, 0.5, 0.75, 0.95]).rename_axis("quantile")
    save(segmenter.reset_index(), "skin_segmenter")
    save(pd.DataFrame([{"found": skin.face_found.sum(), "photos": len(skin)}]).astype(int), "face_detector")

    country = skin.groupby("country")
    save(country.agg(patients=("subject", "nunique"), photos=("path", "size"),
                     **{c: (c, "median") for c in ("ITA", "L", "a", "b")},
                     a_mean=("a", "mean"), a_std=("a", "std"), b_mean=("b", "mean"), b_std=("b", "std")).reset_index(),
         "skin_by_country")
    hist = [pd.DataFrame({"country": name, "ITA_from": ITA_BINS[:-1], "photos": np.histogram(x, ITA_BINS)[0]})
            for name, x in [("all", skin.ITA)] + [(name, g.ITA) for name, g in country]]
    save(pd.concat(hist), "ita_histogram")
    classes = pd.cut(skin.ITA, [-90, -30, 10, 28, 41, 90], labels=["<-30", "-30…10", "10…28", "28…41", ">41"])
    save(classes.value_counts(sort=False).rename_axis("ITA_class").reset_index(name="photos"), "ita_classes")

    # neg_test is the half of the patients that was not used as negative examples in training
    split = pd.read_csv(PRIVATE / "results/lora_split.csv")
    runs = pd.concat([pd.read_csv(f) for f in sorted((PRIVATE / "results/lora").glob("*.csv"))])
    runs = runs[runs.part == DOMAIN].merge(manifest, on="path")
    parts = [("all", runs), ("neg_test", runs[runs.path.isin(split[split.part == "neg_test"].path)])]
    total = [d.groupby("tag").agg(photos=("path", "size"), detection_share=("max_prob", lambda s: (s >= 0.5).mean()),
                                  area_frac=("area_frac", "median")).reset_index().assign(part=part) for part, d in parts]
    save(pd.concat(total)[["part", "tag", "photos", "detection_share", "area_frac"]], "lora")
    save(pd.concat([by_group(d.assign(part=part), ["part", "tag", "fst"]) for part, d in parts]), "lora_by_fst")


def check():
    files = subprocess.run(["git", "ls-files", "-z"], capture_output=True, text=True, check=True).stdout.split("\0")
    leaks = [f for f in files if f and f != "src/publish.py" and LEAK.search(Path(f).read_bytes().decode("utf-8", "ignore"))]
    leaks += [f for f in files if f.startswith(("private", "PASSION"))]
    if leaks:
        sys.exit("PASSION data in tracked files: " + ", ".join(leaks))
    print("no PASSION rows or patient ids in", len(files) - 1, "tracked files")


if __name__ == "__main__":
    if "--check" in sys.argv:
        check()
    else:
        publish_tables()
        summarise_passion()
        print("done", len(list(OUT.glob("*.csv"))), "summary tables")

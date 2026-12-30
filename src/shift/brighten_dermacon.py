import numpy as np
import pandas as pd
import torch
from PIL import Image
from skimage import color

from src.common import DEV, THR, load_model

model = load_model().to(DEV)

stats = pd.read_csv("private/results/model_stats.csv")
skin = pd.read_csv("private/results/skin_features.csv")[["path", "L"]]

d = stats[stats.domain == "dermacon_india"].merge(skin, on="path")

out = []
for r in d.itertuples():
    a = np.asarray(Image.open("data/" + r.path).convert("RGB"), dtype=np.float32) / 255
    pad = a.max(axis=2) == 0

    # raise skin L* to the ACNE04 level (~63), but by no more than 30
    lab = color.rgb2lab(a)
    lab[..., 0] = np.clip(lab[..., 0] + np.clip(63 - r.L, 0, 30), 0, 100)
    b = np.clip(color.lab2rgb(lab), 0, 1).astype(np.float32)
    b[pad] = 0

    with torch.no_grad():
        p = model(torch.from_numpy(b).permute(2, 0, 1)[None].to(DEV))[0, 0].cpu().numpy()
    out.append(dict(path=r.path, fst=r.fst, max_before=r.max_prob, max_after=p.max(),
                    area_before=r.area_frac, area_after=(p >= THR).mean()))

out = pd.DataFrame(out)
out.to_csv("results/dermacon_brightened.csv", index=False)
print(out.groupby("fst").median(numeric_only=True).round(4))

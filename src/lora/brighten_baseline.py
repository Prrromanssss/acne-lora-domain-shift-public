import numpy as np
import pandas as pd
import torch
from PIL import Image

from src.common import DEV, box_recall, load_boxes, load_model
from src.lora.lora import darken

model = load_model().to(DEV)
split = pd.read_csv("private/results/lora_split.csv")
dark = split[split.part == "dark"]
boxes = load_boxes()

# real dark skin of ACNE04: instead of fine-tuning, the photo itself is brightened before the model
out = []
for r in dark.itertuples():
    x = torch.from_numpy(np.array(Image.open("data/" + r.path).convert("RGB"))).permute(2, 0, 1)[None].to(DEV).float() / 255
    for dL in range(0, 35, 5):
        with torch.no_grad():
            p = model(darken(x, torch.tensor([-float(dL)], device=DEV)) if dL else x)[0, 0].cpu().numpy()
        out.append(dict(path=r.path, ITA=r.ITA, brighten=dL, box_recall=box_recall(p, boxes[r.path])))

out = pd.DataFrame(out)
out.to_csv("results/dark_brightened.csv", index=False)
print(out.groupby("brighten").box_recall.mean().round(3))

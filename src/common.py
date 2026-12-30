import numpy as np
import pandas as pd
import torch

MODEL = "model/model_33_0.955756.4_loss_0.028898.4.pt"
DEV = "mps" if torch.backends.mps.is_available() else "cpu"
THR = 0.5


def load_model():
    return torch.load(MODEL, map_location="cpu", weights_only=False).eval()


def load_boxes():
    """Lesion boxes of the normalised ACNE04 photos: path -> array of x0, y0, x1, y1."""
    boxes = pd.read_csv("data/norm/acne04_boxes.csv")
    return {path: g[["x0", "y0", "x1", "y1"]].values for path, g in boxes.groupby("path")}


def box_recall(p, boxes):
    """Share of lesion boxes where the mask reaches THR."""
    return np.mean([p[y0:y1 + 1, x0:x1 + 1].max() >= THR for x0, y0, x1, y1 in boxes])


def box_precision(p, boxes):
    """Share of the mask that lies inside the lesion boxes."""
    mask = p >= THR
    inside = np.zeros_like(mask)
    for x0, y0, x1, y1 in boxes:
        inside[y0:y1 + 1, x0:x1 + 1] = True
    return (mask & inside).sum() / max(mask.sum(), 1)

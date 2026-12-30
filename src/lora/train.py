import os
import sys
import time

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from PIL import Image

from src.common import DEV, box_recall, load_boxes, load_model
from src.lora.lora import add_lora, darken

# python -m src.lora.train <name> <rank> <random|pissa|soma|full> <dL from> <dL to> [epochs] [negative examples weight]
TAG, RANK, INIT = sys.argv[1], int(sys.argv[2]), sys.argv[3]
DL_MIN, DL_MAX = float(sys.argv[4]), float(sys.argv[5])
EPOCHS = int(sys.argv[6]) if len(sys.argv) > 6 else 4
NEG_WEIGHT = float(sys.argv[7]) if len(sys.argv) > 7 else 0
LAYERS = ("encoder.layer2", "encoder.layer3", "encoder.layer4", "decoder")
BATCH = 2
# full means fine-tuning all weights without LoRA, it needs a smaller learning rate
LR = 1e-4 if INIT == "full" else 1e-3
torch.manual_seed(0)

# training uses only light ACNE04 skin; dark photos (ITA < 10) are kept for testing
split = pd.read_csv("private/results/lora_split.csv")
train = split[split.part == "train"].path.tolist()
negatives = split[split.part == "neg_train"].path.tolist()
val_light = split[split.part == "test"].path.tolist()[:50]
val_dark = split[split.part == "dark"].path.tolist()
boxes = load_boxes()


def load(path):
    return torch.from_numpy(np.array(Image.open("data/" + path).convert("RGB"))).permute(2, 0, 1)


def recall(paths, dL=0):
    """Share of lesion boxes found on validation photos; dL is the darkening."""
    values = []
    for path in paths:
        x = load(path)[None].to(DEV).float() / 255
        if dL:
            x = darken(x, torch.tensor([float(dL)], device=DEV))
        with torch.no_grad():
            p = student(x)[0, 0].cpu().numpy()
        values.append(box_recall(p, boxes[path]))
    return float(np.mean(values))


teacher = load_model().to(DEV)
student = load_model()
params = list(student.parameters()) if INIT == "full" else add_lora(student, RANK, INIT, LAYERS)
student.to(DEV)
print(TAG, "trainable parameters:", sum(p.numel() for p in params))

X = torch.stack([load(p) for p in train])
# the student target on a darkened photo is the base model mask on the same photo without darkening
with torch.no_grad():
    T = torch.cat([teacher(X[i:i + 4].to(DEV).float() / 255).half().cpu() for i in range(0, len(X), 4)])
del teacher

opt = torch.optim.AdamW(params, lr=LR, weight_decay=0)
steps = EPOCHS * (len(X) // BATCH)
sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, steps)
t0, k = time.time(), 0
history = []
for epoch in range(EPOCHS):
    t_epoch = time.time()
    perm = torch.randperm(len(X))
    for i in range(0, len(X) - BATCH + 1, BATCH):
        j = perm[i:i + BATCH]
        x = X[j].to(DEV).float() / 255
        y = T[j].to(DEV).float()
        x = darken(x, DL_MIN + (DL_MAX - DL_MIN) * torch.rand(BATCH, device=DEV))
        if torch.rand(1).item() < 0.5:
            x, y = x.flip(-1), y.flip(-1)

        p = student(x).clamp(1e-6, 1 - 1e-6)
        dice = 1 - (2 * (p * y).sum((1, 2, 3)) + 1) / ((p + y).sum((1, 2, 3)) + 1)
        loss = 10 * F.binary_cross_entropy(p, y) + dice.mean()

        if NEG_WEIGHT:
            # photo without acne: the correct answer is an empty mask
            neg = load(negatives[torch.randint(len(negatives), (1,)).item()])[None].to(DEV).float() / 255
            q = student(neg).clamp(1e-6, 1 - 1e-6)
            loss = loss + NEG_WEIGHT * 10 * F.binary_cross_entropy(q, torch.zeros_like(q))
        opt.zero_grad()
        loss.backward()
        opt.step()
        sched.step()
        k += 1
        if k % 100 == 0:
            print(f"step {k}/{steps} loss {loss.item():.3f} {time.time() - t0:.0f}s", flush=True)

    seconds = time.time() - t_epoch
    history.append(dict(tag=TAG, epoch=epoch + 1, seconds=round(seconds), recall_dark_real=recall(val_dark),
                        recall_dL20=recall(val_light, 20), recall_dL0=recall(val_light)))
    print(history[-1], flush=True)

os.makedirs("results/lora", exist_ok=True)
state = {n: p.detach().cpu() for n, p in student.named_parameters() if p.requires_grad}
torch.save(dict(rank=RANK, init=INIT, layers=LAYERS, dl=(DL_MIN, DL_MAX), state=state), f"results/lora/{TAG}.pt")
os.makedirs("results/lora_epochs", exist_ok=True)
pd.DataFrame(history).to_csv(f"results/lora_epochs/{TAG}.csv", index=False)
print("done", TAG)

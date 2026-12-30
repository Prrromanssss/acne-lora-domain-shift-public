import os
import time

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from PIL import Image

from src.common import DEV, load_model
from src.lora.lora import add_lora, darken, merge_lora

LAYERS = ("encoder.layer2", "encoder.layer3", "encoder.layer4", "decoder")
BATCH = 2
STEPS = 30
EPOCH_STEPS = 200
RUNS = [("full", "full", 0), ("lora_r4", "random", 4), ("lora_r8", "random", 8), ("lora_r16", "random", 16),
        ("pissa_r8", "pissa", 8), ("soma_r8", "soma", 8)]

split = pd.read_csv("private/results/lora_split.csv")
paths = split[split.part == "train"].path.tolist()[:20]
X = torch.stack([torch.from_numpy(np.array(Image.open("data/" + p).convert("RGB"))).permute(2, 0, 1) for p in paths])


def sync():
    if DEV == "mps":
        torch.mps.synchronize()


def inference_time(model):
    x = X[:1].to(DEV).float() / 255
    with torch.no_grad():
        model(x)
        sync()
        t = time.time()
        for _ in range(10):
            model(x)
        sync()
    return (time.time() - t) / 10


base = load_model().to(DEV)
with torch.no_grad():
    T = torch.cat([base(X[i:i + 4].to(DEV).float() / 255).cpu() for i in range(0, len(X), 4)])
total = sum(p.numel() for p in base.parameters())
base_inference = inference_time(base)
del base

out = []
for name, init, rank in RUNS:
    if DEV == "mps":
        torch.mps.empty_cache()
    model = load_model()
    t = time.time()
    params = list(model.parameters()) if init == "full" else add_lora(model, rank, init, LAYERS)
    init_seconds = time.time() - t
    model.to(DEV)
    opt = torch.optim.AdamW(params, lr=1e-4 if init == "full" else 1e-3, weight_decay=0)

    # the first 5 steps are not timed: they are warm-up
    for k in range(STEPS + 5):
        if k == 5:
            sync()
            t = time.time()
        j = torch.randint(len(X), (BATCH,))
        x = darken(X[j].to(DEV).float() / 255, 36 * torch.rand(BATCH, device=DEV))
        y = T[j].to(DEV)
        p = model(x).clamp(1e-6, 1 - 1e-6)
        dice = 1 - (2 * (p * y).sum((1, 2, 3)) + 1) / ((p + y).sum((1, 2, 3)) + 1)
        loss = 10 * F.binary_cross_entropy(p, y) + dice.mean()
        opt.zero_grad()
        loss.backward()
        opt.step()
    sync()
    step_seconds = (time.time() - t) / STEPS
    memory = torch.mps.driver_allocated_memory() / 2 ** 30 if DEV == "mps" else float("nan")

    torch.save({n: p.detach().cpu() for n, p in model.named_parameters() if p.requires_grad}, "results/tmp.pt")
    file_mb = os.path.getsize("results/tmp.pt") / 2 ** 20
    os.remove("results/tmp.pt")

    trainable = sum(p.numel() for p in params)
    del opt, loss, p
    inference = inference_time(model)
    merged = inference if init == "full" else inference_time(merge_lora(model))
    out.append(dict(run=name, trainable=trainable, share=trainable / total, init_seconds=init_seconds,
                    step_seconds=step_seconds, epoch_minutes=step_seconds * EPOCH_STEPS / 60, memory_gb=memory,
                    file_mb=file_mb, inference_ms=inference * 1000, inference_merged_ms=merged * 1000,
                    inference_base_ms=base_inference * 1000))
    print(out[-1], flush=True)
    del model

pd.DataFrame(out).to_csv("results/lora_cost.csv", index=False)
print("done")

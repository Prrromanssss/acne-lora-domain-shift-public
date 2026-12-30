import copy
import csv
import os

import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision import datasets

from src.lora.lora import add_lora

DEV = "mps" if torch.backends.mps.is_available() else "cpu"
N_ADAPT = 1000


class Net(nn.Module):
    def __init__(self):
        super().__init__()
        self.conv1 = nn.Conv2d(3, 32, 3, padding=1)
        self.conv2 = nn.Conv2d(32, 64, 3, padding=1)
        self.fc1 = nn.Linear(64 * 7 * 7, 128)
        self.fc2 = nn.Linear(128, 10)

    def forward(self, x):
        x = F.max_pool2d(F.relu(self.conv1(x)), 2)
        x = F.max_pool2d(F.relu(self.conv2(x)), 2)
        return self.fc2(F.relu(self.fc1(x.flatten(1))))


def to_target(x, seed):
    """Domain shift: a coloured digit on a coloured noisy background (like MNIST-M)."""
    g = torch.Generator().manual_seed(seed)
    n = len(x)
    bg = torch.rand(n, 3, 1, 1, generator=g) * 0.7 + torch.randn(n, 3, 28, 28, generator=g) * 0.15
    fg = torch.rand(n, 3, 1, 1, generator=g) * 0.7 + 0.3
    return (bg * (1 - x) + fg * x).clamp(0, 1)


def load(train):
    d = datasets.MNIST("data/mnist", train=train, download=True)
    x = d.data.float()[:, None] / 255
    return x, d.targets


def fit(model, params, x, y, epochs, lr=1e-3):
    opt = torch.optim.Adam(params, lr=lr)
    for _ in range(epochs):
        perm = torch.randperm(len(x))
        for i in range(0, len(x), 64):
            j = perm[i:i + 64]
            loss = F.cross_entropy(model(x[j].to(DEV)), y[j].to(DEV))
            opt.zero_grad()
            loss.backward()
            opt.step()


@torch.no_grad()
def accuracy(model, x, y):
    hits = 0
    for i in range(0, len(x), 1000):
        hits += (model(x[i:i + 1000].to(DEV)).argmax(1).cpu() == y[i:i + 1000]).sum().item()
    return hits / len(x)


x_train, y_train = load(True)
x_test, y_test = load(False)
src_train, src_test = x_train.repeat(1, 3, 1, 1), x_test.repeat(1, 3, 1, 1)
tgt_train, tgt_test = to_target(x_train, 0), to_target(x_test, 1)

out = []
for seed in (0, 1, 2):
    torch.manual_seed(seed)
    base = Net().to(DEV)
    fit(base, base.parameters(), src_train, y_train, epochs=3)
    idx = torch.randperm(len(tgt_train))[:N_ADAPT]
    x_ad, y_ad = tgt_train[idx], y_train[idx]

    def record(method, init, rank, model, n_params):
        out.append(dict(seed=seed, method=method, init=init, rank=rank, params=n_params,
                        target_acc=accuracy(model, tgt_test, y_test), source_acc=accuracy(model, src_test, y_test)))
        print(out[-1])

    record("base", "", "", base, 0)

    full = copy.deepcopy(base)
    fit(full, full.parameters(), x_ad, y_ad, epochs=20)
    record("full", "", "", full, sum(p.numel() for p in full.parameters()))

    for init in ("random", "pissa", "soma"):
        for rank in (4, 8, 16):
            torch.manual_seed(seed)
            model = copy.deepcopy(base)
            params = add_lora(model, rank, init, ("conv1", "conv2", "fc1"))
            fit(model, params, x_ad, y_ad, epochs=20)
            record("lora", init, rank, model, sum(p.numel() for p in params))

os.makedirs("results", exist_ok=True)
with open("results/mnist_lora.csv", "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=list(out[0]))
    w.writeheader()
    w.writerows(out)

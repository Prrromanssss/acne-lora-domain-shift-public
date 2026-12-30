import os
import time

import pandas as pd
import torch

from src.common import load_model
from src.svd.svd import singular_components

LAYERS = ["encoder.layer2.0.conv1", "encoder.layer3.0.conv2", "encoder.layer4.1.conv1", "decoder.blocks.0.conv1.0"]
R = 8
REPEATS = 5

model = load_model()
modules = dict(model.named_modules())


def weight_matrix(name):
    w = modules[name].weight.data
    return w.reshape(w.shape[0], -1).double()


def best_time(f):
    times = []
    for _ in range(REPEATS):
        t = time.perf_counter()
        f()
        times.append(time.perf_counter() - t)
    return min(times)


def subspace_sine(U1, U2):
    # sine of the largest angle between the column spaces of U1 and U2
    return torch.linalg.matrix_norm(U2 - U1 @ (U1.T @ U2), ord=2).item()


rows = []
for name in LAYERS:
    A = weight_matrix(name)
    U_lib, s_lib, _ = torch.linalg.svd(A, full_matrices=False)
    lib_seconds = best_time(lambda: torch.linalg.svd(A, full_matrices=False))
    for which in ("top", "bottom"):
        U, s, _ = singular_components(A, R, which)
        idx = slice(0, R) if which == "top" else slice(-R, None)
        ref_s, ref_U = s_lib[idx], U_lib[:, idx]
        order = torch.argsort(s, descending=True)
        rows.append(dict(layer=name, rows=A.shape[0], cols=A.shape[1], which=which,
                         own_seconds=best_time(lambda: singular_components(A, R, which)),
                         library_seconds=lib_seconds,
                         sigma_rel_error=((s[order] - ref_s).abs() / ref_s).max().item(),
                         subspace_sine=subspace_sine(ref_U, U)))
        print(rows[-1], flush=True)

os.makedirs("results/svd", exist_ok=True)
pd.DataFrame(rows).to_csv("results/svd/library.csv", index=False)
print("done")

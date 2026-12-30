import os
import time

import pandas as pd
import torch

from src.common import load_model
from src.svd.svd import cholesky, jacobi_eigen, orthonormalize, singular_components, solve_cholesky

LAYERS = ["encoder.layer2.0.conv1", "encoder.layer3.0.conv2", "encoder.layer4.1.conv1", "decoder.blocks.0.conv1.0"]
R = 8

model = load_model()
modules = dict(model.named_modules())


def weight_matrix(name):
    w = modules[name].weight.data
    return w.reshape(w.shape[0], -1).double()


def residual(A, U, s, Vt):
    left = (A.T @ U - Vt.T * s).norm()
    right = (A @ Vt.T - U * s).norm()
    return ((left + right) / A.norm()).item()


def subspace_distance(U1, U2):
    # sine of the largest angle between subspaces
    D = U2 - U1 @ (U1.T @ U2)
    return singular_components(D, 1, "top", extra=4)[1].item()


spectrum, convergence, accuracy, stability = [], [], [], []
oversampling, timing, blocks = [], [], []
for name in LAYERS:
    A = weight_matrix(name)
    print(name, tuple(A.shape))

    # edges of the spectrum: 24 largest and 24 smallest singular values
    for which in ("top", "bottom"):
        s = singular_components(A, 24, which, iters=1000)[1]
        for i, v in enumerate(s.tolist()):
            spectrum.append(dict(layer=name, which=which, index=i, sigma=v))

    for which in ("top", "bottom"):
        # convergence: residual after k iterations, with and without spare columns
        for extra in (0, 8):
            for iters in (2, 5, 10, 20, 50, 100, 200, 400, 800):
                U, s, Vt = singular_components(A, R, which, extra=extra, iters=iters, tol=0)
                convergence.append(dict(layer=name, which=which, extra=extra, iters=iters, residual=residual(A, U, s, Vt)))

        U, s, Vt = singular_components(A, R, which, iters=800)
        eye = torch.eye(R, dtype=torch.float64)
        accuracy.append(dict(layer=name, which=which, residual=residual(A, U, s, Vt),
                             orthogonality_U=(U.T @ U - eye).abs().max().item(),
                             orthogonality_V=(Vt @ Vt.T - eye).abs().max().item(),
                             sigma_max=s.max().item(), sigma_min=s.min().item()))

        # stability: how much the found subspace rotates when the matrix is perturbed
        g = torch.Generator().manual_seed(1)
        noise = torch.randn(A.shape, dtype=torch.float64, generator=g)
        noise *= A.norm() / noise.norm()
        for eps in (1e-6, 1e-4, 1e-2):
            U2 = singular_components(A + eps * noise, R, which, iters=800)[0]
            stability.append(dict(layer=name, which=which, kind="perturbation", eps=eps, distance=subspace_distance(U, U2)))
        # the same when the weights are rounded to half precision
        U2 = singular_components(A.to(torch.float16).double(), R, which, iters=800)[0]
        stability.append(dict(layer=name, which=which, kind="float16", eps=0, distance=subspace_distance(U, U2)))

        # number of spare columns: residual after 200 iterations
        for extra in (0, 2, 4, 8, 16):
            U2, s2, Vt2 = singular_components(A, R, which, extra=extra, iters=200, tol=0)
            oversampling.append(dict(layer=name, which=which, extra=extra, residual=residual(A, U2, s2, Vt2)))

        # running time with the default settings
        t = time.time()
        singular_components(A, R, which)
        timing.append(dict(layer=name, which=which, seconds=time.time() - t))

    # accuracy of the building blocks on the Gram matrix of the layer
    G = A @ A.T
    L = cholesky(G)
    Q = orthonormalize(torch.randn(len(G), 16, dtype=torch.float64, generator=torch.Generator().manual_seed(0)))
    H = Q.T @ G @ Q
    lam, V = jacobi_eigen(H)
    eye = torch.eye(16, dtype=torch.float64)
    blocks.append(dict(layer=name, cholesky=((L @ L.T - G).norm() / G.norm()).item(),
                       solve=((G @ solve_cholesky(L, Q) - Q).norm() / Q.norm()).item(),
                       gram_schmidt=(Q.T @ Q - eye).abs().max().item(),
                       jacobi=(((V * lam) @ V.T - H).norm() / H.norm()).item()))

os.makedirs("results/svd", exist_ok=True)
pd.DataFrame(spectrum).to_csv("results/svd/spectrum.csv", index=False)
pd.DataFrame(convergence).to_csv("results/svd/convergence.csv", index=False)
pd.DataFrame(accuracy).to_csv("results/svd/accuracy.csv", index=False)
pd.DataFrame(stability).to_csv("results/svd/stability.csv", index=False)
pd.DataFrame(oversampling).to_csv("results/svd/oversampling.csv", index=False)
pd.DataFrame(timing).to_csv("results/svd/timing.csv", index=False)
pd.DataFrame(blocks).to_csv("results/svd/blocks.csv", index=False)
print("done")

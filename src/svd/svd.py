import torch


def orthonormalize(Q):
    # Gram-Schmidt, two passes
    Q = Q.clone()
    for _ in range(2):
        for j in range(Q.shape[1]):
            for i in range(j):
                Q[:, j] -= (Q[:, i] @ Q[:, j]) * Q[:, i]
            Q[:, j] /= Q[:, j].norm()
    return Q


def cholesky(G):
    n = len(G)
    L = torch.zeros_like(G)
    for j in range(n):
        L[j, j] = (G[j, j] - L[j, :j] @ L[j, :j]).sqrt()
        L[j + 1:, j] = (G[j + 1:, j] - L[j + 1:, :j] @ L[j, :j]) / L[j, j]
    return L


def solve_cholesky(L, B):
    # forward and back substitution
    n = len(L)
    Y = torch.zeros_like(B)
    for i in range(n):
        Y[i] = (B[i] - L[i, :i] @ Y[:i]) / L[i, i]
    X = torch.zeros_like(B)
    for i in range(n - 1, -1, -1):
        X[i] = (Y[i] - L[i + 1:, i] @ X[i + 1:]) / L[i, i]
    return X


def jacobi_eigen(H, sweeps=30):
    # Jacobi rotation method
    H = H.clone()
    n = len(H)
    V = torch.eye(n, dtype=H.dtype)
    for _ in range(sweeps):
        if (H - torch.diag(H.diag())).abs().max() < 1e-14 * H.abs().max():
            break
        for p in range(n - 1):
            for q in range(p + 1, n):
                if H[p, q].abs() < 1e-300:
                    continue
                theta = 0.5 * torch.atan2(2 * H[p, q], H[q, q] - H[p, p])
                c, s = torch.cos(theta), torch.sin(theta)
                R = torch.eye(n, dtype=H.dtype)
                R[p, p], R[q, q], R[p, q], R[q, p] = c, c, s, -s
                H = R.T @ H @ R
                V = V @ R
    return H.diag(), V


def singular_components(A, r, which="top", extra=8, iters=300, tol=1e-10):
    """r top or bottom singular components of matrix A.

    top uses the block power method, bottom uses inverse iteration. extra is the number of spare columns in the block.
    """
    A = A.double()
    if A.shape[0] > A.shape[1]:
        V, s, Ut = singular_components(A.T, r, which, extra, iters, tol)
        return Ut.T, s, V.T

    G = A @ A.T
    scale = G.diag().sum()
    if which == "bottom":
        # small shift on the diagonal: a singular matrix has no Cholesky factorisation
        L = cholesky(G + 1e-12 * scale * torch.eye(len(G), dtype=G.dtype))

    k = min(r + extra, len(G))
    U = orthonormalize(torch.randn(len(G), k, dtype=torch.float64, generator=torch.Generator().manual_seed(0)))
    for _ in range(iters):
        U = orthonormalize(G @ U if which == "top" else solve_cholesky(L, U))
        if (G @ U - U @ (U.T @ G @ U)).norm() / scale < tol:
            break

    # individual components are extracted from the found subspace
    lam, R = jacobi_eigen(U.T @ G @ U)
    order = lam.argsort(descending=True)
    order = order[:r] if which == "top" else order[-r:]
    U = U @ R[:, order]
    Vt = U.T @ A
    s = Vt.norm(dim=1)
    return U, s, Vt / s.clamp(min=1e-300)[:, None]

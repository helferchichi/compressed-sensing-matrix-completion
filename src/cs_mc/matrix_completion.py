"""Low-rank matrix completion via nuclear-norm SDP and Soft-Impute SVT."""

from dataclasses import dataclass

import numpy as np


@dataclass
class CompletionResult:
    """Recovered matrix and optimization trajectory metrics."""

    recovered: np.ndarray
    train_rel_errors: np.ndarray
    true_rel_errors: np.ndarray | None
    effective_ranks: np.ndarray
    objective_name: str


def truncated_svd(matrix: np.ndarray, rank: int) -> np.ndarray:
    """Compute the optimal rank-``r`` Frobenius approximation via SVD."""
    if rank < 0:
        raise ValueError("rank must be non-negative")
    matrix = np.asarray(matrix, dtype=float)
    U, s, Vt = np.linalg.svd(matrix, full_matrices=False)
    r = min(rank, len(s))
    return (U[:, :r] * s[:r]) @ Vt[:r, :]


def spectral_soft_threshold(
    matrix: np.ndarray,
    threshold: float,
    zero_tol: float = 1e-9,
) -> tuple[np.ndarray, np.ndarray]:
    """Proximal operator of ``threshold * ||.||_*`` (singular-value soft thresholding)."""
    if threshold < 0.0:
        raise ValueError("threshold must be non-negative")
    matrix = np.asarray(matrix, dtype=float)
    U, s, Vt = np.linalg.svd(matrix, full_matrices=False)
    shrunk = np.maximum(s - threshold, 0.0)
    active = shrunk > zero_tol
    if not np.any(active):
        return np.zeros_like(matrix), shrunk
    reconstructed = (U[:, active] * shrunk[active]) @ Vt[active, :]
    return reconstructed, shrunk


def synthetic_low_rank_matrix(
    rows: int,
    cols: int,
    rank: int,
    noise_std: float = 0.0,
    rng: np.random.Generator | None = None,
) -> np.ndarray:
    """Generate a planted rank-``r`` matrix ``U V^T`` with optional Gaussian noise."""
    rng = rng or np.random.default_rng()
    U = rng.normal(size=(rows, rank))
    V = rng.normal(size=(cols, rank))
    mat = U @ V.T
    if noise_std > 0.0:
        mat = mat + noise_std * rng.normal(size=(rows, cols))
    return mat


def structured_smooth_matrix(rows: int = 96, cols: int = 96, rank: int = 8) -> np.ndarray:
    """Construct a deterministic approximately low-rank 2D harmonic intensity pattern.

    Models image-like spatial coherence whose singular values decay rapidly without
    relying on external datasets or downloads.
    """
    y = np.linspace(-1.0, 1.0, rows)[:, None]
    x = np.linspace(-1.0, 1.0, cols)[None, :]
    img = (
        1.2 * np.exp(-2.2 * (x**2 + 0.6 * y**2))
        + 0.7 * np.cos(2.5 * x) * np.sin(2.0 * y)
        + 0.4 * np.cos(5.0 * x + 1.5 * y)
        + 0.25 * (x - 0.5 * y**2)
    )
    if rank is not None and rank < min(rows, cols):
        return truncated_svd(img, rank=rank)
    return img


def sample_observation_mask(
    shape: tuple[int, int],
    observe_prob: float = 0.35,
    rng: np.random.Generator | None = None,
) -> np.ndarray:
    """Sample an i.i.d. Bernoulli observation mask of booleans."""
    if not (0.0 < observe_prob <= 1.0):
        raise ValueError("observe_prob must lie in (0, 1]")
    rng = rng or np.random.default_rng()
    return rng.random(size=shape) < observe_prob


def split_train_val_mask(
    mask: np.ndarray,
    val_fraction: float = 0.2,
    rng: np.random.Generator | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Partition observed entries of ``mask`` into disjoint train and validation masks."""
    if not (0.0 < val_fraction < 1.0):
        raise ValueError("val_fraction must lie in (0, 1)")
    mask = np.asarray(mask, dtype=bool)
    rng = rng or np.random.default_rng()

    obs_coords = np.argwhere(mask)
    n_obs = len(obs_coords)
    if n_obs < 2:
        raise ValueError("Need at least 2 observed entries to split train and validation")

    n_val = max(1, min(n_obs - 1, int(round(val_fraction * n_obs))))
    perm = rng.permutation(n_obs)
    val_coords = obs_coords[perm[:n_val]]
    train_coords = obs_coords[perm[n_val:]]

    mask_train = np.zeros_like(mask, dtype=bool)
    mask_val = np.zeros_like(mask, dtype=bool)
    mask_train[train_coords[:, 0], train_coords[:, 1]] = True
    mask_val[val_coords[:, 0], val_coords[:, 1]] = True
    return mask_train, mask_val


def solve_nuclear_norm_sdp(
    observed: np.ndarray,
    mask: np.ndarray,
    solver: str = "SCS",
) -> np.ndarray:
    """Solve exact equality-constrained nuclear norm minimization via CVXPY."""
    import cvxpy as cp

    observed = np.asarray(observed, dtype=float)
    mask = np.asarray(mask, dtype=float)
    rows, cols = observed.shape

    A = cp.Variable((rows, cols))
    obj = cp.Minimize(cp.normNuc(A))
    constraints = [cp.multiply(mask, A) == mask * observed]
    prob = cp.Problem(obj, constraints)
    prob.solve(solver=solver)
    if prob.status not in (cp.OPTIMAL, cp.OPTIMAL_INACCURATE) or A.value is None:
        raise RuntimeError(f"Nuclear-norm SDP failed with status {prob.status!r}")
    return np.asarray(A.value, dtype=float)


def solve_soft_impute(
    observed: np.ndarray,
    mask: np.ndarray,
    threshold: float,
    n_iter: int = 200,
    tol: float = 1e-6,
    true_matrix: np.ndarray | None = None,
) -> CompletionResult:
    """Solve nuclear-norm regularized completion via proximal gradient (Soft-Impute).

    Iterates ``A^{k+1} = S_threshold(P_{Omega^c}(A^k) + P_Omega(observed))``.
    """
    observed = np.asarray(observed, dtype=float)
    mask_bool = np.asarray(mask, dtype=bool)
    obs_masked = np.where(mask_bool, observed, 0.0)
    obs_norm = max(1e-12, float(np.linalg.norm(obs_masked, "fro")))
    true_norm = (
        max(1e-12, float(np.linalg.norm(true_matrix, "fro")))
        if true_matrix is not None
        else None
    )

    A = np.zeros_like(observed, dtype=float)
    train_errs = []
    true_errs = [] if true_matrix is not None else None
    ranks = []

    for _ in range(n_iter):
        target = np.where(mask_bool, obs_masked, A)
        A_next, singular_vals = spectral_soft_threshold(target, threshold)

        train_err = float(np.linalg.norm(np.where(mask_bool, A_next - obs_masked, 0.0), "fro")) / obs_norm
        train_errs.append(train_err)
        if true_errs is not None and true_norm is not None:
            true_errs.append(float(np.linalg.norm(A_next - true_matrix, "fro")) / true_norm)
        ranks.append(int(np.count_nonzero(singular_vals > 1e-6)))

        diff = np.linalg.norm(A_next - A, "fro")
        A = A_next
        if diff <= tol * max(1.0, float(np.linalg.norm(A, "fro"))):
            break

    return CompletionResult(
        recovered=A,
        train_rel_errors=np.asarray(train_errs, dtype=float),
        true_rel_errors=np.asarray(true_errs, dtype=float) if true_errs is not None else None,
        effective_ranks=np.asarray(ranks, dtype=int),
        objective_name=f"Soft-Impute (tau={threshold:.3g})",
    )


def cross_validate_threshold(
    observed: np.ndarray,
    mask: np.ndarray,
    thresholds: np.ndarray,
    n_folds: int = 5,
    val_fraction: float = 0.2,
    n_iter: int = 150,
    seed: int = 0,
) -> dict[str, np.ndarray | float]:
    """Select the SVT threshold using repeated random holdouts.

    Each of the ``n_folds`` repeats draws a fresh validation mask from the
    observed entries. The same splits are used for all thresholds. Masks are
    disjoint from their own training masks and may overlap across repeats."""
    rng = np.random.default_rng(seed)
    thresholds = np.asarray(thresholds, dtype=float)
    splits = [split_train_val_mask(mask, val_fraction=val_fraction, rng=rng) for _ in range(n_folds)]

    val_rmse_mean = np.zeros(len(thresholds), dtype=float)
    val_rmse_std = np.zeros(len(thresholds), dtype=float)
    rank_mean = np.zeros(len(thresholds), dtype=float)

    for idx, tau in enumerate(thresholds):
        fold_rmses = []
        fold_ranks = []
        for mask_train, mask_val in splits:
            res = solve_soft_impute(observed, mask_train, threshold=float(tau), n_iter=n_iter)
            rmse = float(np.sqrt(np.mean((res.recovered[mask_val] - observed[mask_val]) ** 2)))
            fold_rmses.append(rmse)
            fold_ranks.append(int(res.effective_ranks[-1]))
        val_rmse_mean[idx] = float(np.mean(fold_rmses))
        val_rmse_std[idx] = float(np.std(fold_rmses))
        rank_mean[idx] = float(np.mean(fold_ranks))

    best_idx = int(np.argmin(val_rmse_mean))
    return {
        "thresholds": thresholds,
        "val_rmse_mean": val_rmse_mean,
        "val_rmse_std": val_rmse_std,
        "rank_mean": rank_mean,
        "best_threshold": float(thresholds[best_idx]),
        "best_rmse": float(val_rmse_mean[best_idx]),
    }

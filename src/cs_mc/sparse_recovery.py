"""Sparse recovery solvers and phase transition experiments for compressed sensing."""

from dataclasses import dataclass

import numpy as np
from scipy.optimize import linprog


@dataclass
class PhaseTransitionResult:
    """Empirical phase transition grid and 50% recovery frontier."""

    n_dim: int
    m_grid: np.ndarray
    s_grid: np.ndarray
    success_rates: np.ndarray
    frontier_m: np.ndarray
    design: str
    param: float


def sample_sparse_signal(
    n_dim: int,
    sparsity: int,
    rng: np.random.Generator | None = None,
) -> np.ndarray:
    """Sample an ``s``-sparse Gaussian vector in ``R^n``."""
    if not (0 <= sparsity <= n_dim):
        raise ValueError(f"sparsity={sparsity} must lie in [0, {n_dim}]")
    rng = rng or np.random.default_rng()
    x = np.zeros(n_dim, dtype=float)
    if sparsity > 0:
        support = rng.choice(n_dim, size=sparsity, replace=False)
        x[support] = rng.normal(size=sparsity)
    return x


def sample_sensing_matrix(
    n_meas: int,
    n_dim: int,
    design: str = "gaussian",
    param: float = 1.0,
    normalize_cols: bool = False,
    rng: np.random.Generator | None = None,
) -> np.ndarray:
    """Sample a random sensing matrix ``A`` of shape ``(n_meas, n_dim)``.

    Supported designs:
    - ``"gaussian"``: i.i.d. ``N(0, 1)`` entries (scaled by ``1/sqrt(n_meas)`` if normalized).
    - ``"power_gaussian"``: heavy-tailed ``sign(g) * |g|^param`` for standard normal ``g``.
    - ``"student"``: i.i.d. Student-t entries with ``df=param``.
    - ``"correlated"``: adjacent column pairs correlated with coefficient ``param``.
    """
    rng = rng or np.random.default_rng()
    if design == "gaussian":
        A = rng.normal(size=(n_meas, n_dim))
    elif design == "power_gaussian":
        raw = rng.normal(size=(n_meas, n_dim))
        A = np.sign(raw) * (np.abs(raw) ** param)
    elif design == "student":
        if param <= 0.0:
            raise ValueError("Student-t degrees of freedom must be positive")
        A = rng.standard_t(df=param, size=(n_meas, n_dim))
    elif design == "correlated":
        rho = float(param)
        if not (-1.0 < rho < 1.0):
            raise ValueError("Correlation parameter must lie in (-1, 1)")
        A = rng.normal(size=(n_meas, n_dim))
        scale = np.sqrt(1.0 - rho**2)
        for j in range(1, n_dim, 2):
            A[:, j] = rho * A[:, j - 1] + scale * rng.normal(size=n_meas)
    else:
        raise ValueError(f"Unknown sensing matrix design: {design!r}")

    if normalize_cols:
        A = A / np.sqrt(max(n_meas, 1))
    return A


def solve_basis_pursuit_lp(A: np.ndarray, y: np.ndarray) -> np.ndarray:
    """Solve Basis Pursuit ``min ||x||_1 s.t. A x = y`` via linear programming.

    Uses the standard positive/negative split ``x = z^+ - z^-`` with ``z^+, z^- >= 0``
    and solves ``min 1^T (z^+ + z^-)`` subject to ``[A | -A] [z^+; z^-] = y`` via HiGHS.
    """
    A = np.asarray(A, dtype=float)
    y = np.asarray(y, dtype=float)
    _, n_dim = A.shape

    c = np.ones(2 * n_dim, dtype=float)
    A_eq = np.hstack([A, -A])
    res = linprog(c, A_eq=A_eq, b_eq=y, bounds=(0.0, None), method="highs")
    if not res.success or res.x is None:
        raise RuntimeError(f"Basis Pursuit LP failed: {res.message}")
    z = res.x
    return z[:n_dim] - z[n_dim:]


def solve_ista_lasso(
    A: np.ndarray,
    y: np.ndarray,
    lam: float = 0.02,
    n_iter: int = 500,
    tol: float = 1e-8,
) -> np.ndarray:
    """Solve LASSO ``0.5 ||A x - y||_2^2 + lam ||x||_1`` via ISTA."""
    A = np.asarray(A, dtype=float)
    y = np.asarray(y, dtype=float)
    lipschitz = float(np.linalg.eigvalsh(A.T @ A).max())
    if lipschitz <= 1e-12:
        return np.zeros(A.shape[1], dtype=float)

    step = 1.0 / lipschitz
    thresh = lam * step
    x = np.zeros(A.shape[1], dtype=float)
    for _ in range(n_iter):
        grad = A.T @ (A @ x - y)
        z = x - step * grad
        x_next = np.sign(z) * np.maximum(np.abs(z) - thresh, 0.0)
        if np.linalg.norm(x_next - x) <= tol * max(1.0, np.linalg.norm(x)):
            x = x_next
            break
        x = x_next
    return x


def solve_omp(
    A: np.ndarray,
    y: np.ndarray,
    max_sparsity: int | None = None,
    residual_tol: float = 1e-8,
) -> np.ndarray:
    """Recover a sparse signal via Orthogonal Matching Pursuit (OMP)."""
    A = np.asarray(A, dtype=float)
    y = np.asarray(y, dtype=float)
    n_meas, n_dim = A.shape
    max_k = n_meas if max_sparsity is None else min(max_sparsity, n_meas, n_dim)

    col_norms = np.linalg.norm(A, axis=0)
    safe_norms = np.where(col_norms > 1e-12, col_norms, 1.0)
    A_norm = A / safe_norms

    support: list[int] = []
    residual = y.copy()
    x_hat = np.zeros(n_dim, dtype=float)

    for _ in range(max_k):
        if np.linalg.norm(residual) <= residual_tol:
            break
        correlations = np.abs(A_norm.T @ residual)
        if support:
            correlations[support] = -1.0
        next_idx = int(np.argmax(correlations))
        if correlations[next_idx] <= 0.0:
            break
        support.append(next_idx)
        coeffs, *_ = np.linalg.lstsq(A[:, support], y, rcond=None)
        residual = y - A[:, support] @ coeffs
        x_hat.fill(0.0)
        x_hat[support] = coeffs

    return x_hat


def sample_exact_cover_3sets(
    n_cols: int,
    n_rows: int,
    planted_cover: bool = True,
    shuffle: bool = True,
    rng: np.random.Generator | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray | None]:
    """Build a 0-1 Cover-by-3-Sets incidence matrix ``A`` and target ``y = ones``.

    When ``planted_cover=True``, ``n_rows`` must be divisible by 3 and ``n_cols >= n_rows // 3``;
    the first ``n_rows // 3`` sets (before optional column permutation) form an exact
    partition of ``{0, ..., n_rows - 1}``, yielding an exact l0 solution with ``nnz = n_rows / 3``.
    """
    if n_rows < 3 or n_rows % 3 != 0:
        raise ValueError("n_rows must be a positive multiple of 3")
    n_cover = n_rows // 3
    if planted_cover and n_cols < n_cover:
        raise ValueError(f"n_cols={n_cols} must be at least n_rows/3={n_cover}")

    rng = rng or np.random.default_rng()
    A = np.zeros((n_rows, n_cols), dtype=float)
    x_cover = None

    if planted_cover:
        row_perm = rng.permutation(n_rows)
        col_perm = rng.permutation(n_cols) if shuffle else np.arange(n_cols)
        x_cover = np.zeros(n_cols, dtype=float)
        for k in range(n_cover):
            rows = row_perm[3 * k : 3 * k + 3]
            col = int(col_perm[k])
            A[rows, col] = 1.0
            x_cover[col] = 1.0
        for col in col_perm[n_cover:]:
            rows = rng.choice(n_rows, size=3, replace=False)
            A[rows, int(col)] = 1.0
    else:
        for col in range(n_cols):
            # Omit final coordinate so no subset can ever cover all rows
            rows = rng.choice(n_rows - 1, size=3, replace=False)
            A[rows, col] = 1.0

    y = np.ones(n_rows, dtype=float)
    return A, y, x_cover


def extract_phase_frontier(
    success_rates: np.ndarray,
    m_grid: np.ndarray,
    threshold: float = 0.5,
) -> np.ndarray:
    """Compute the smallest measurement count ``m`` achieving >= ``threshold`` recovery."""
    _, n_s = success_rates.shape
    frontier = np.empty(n_s, dtype=float)
    for j in range(n_s):
        idx = np.where(success_rates[:, j] >= threshold)[0]
        frontier[j] = float(m_grid[idx[0]]) if idx.size > 0 else float(m_grid[-1])
    return frontier


def compute_phase_transition_grid(
    n_dim: int,
    m_grid: np.ndarray | None = None,
    s_grid: np.ndarray | None = None,
    n_trials: int = 12,
    design: str = "gaussian",
    param: float = 1.0,
    rel_tol: float = 1e-3,
    seed: int = 0,
) -> PhaseTransitionResult:
    """Sweep ``(m, s)`` pairs and measure Basis Pursuit LP exact recovery rate."""
    rng = np.random.default_rng(seed)
    m_grid = np.asarray(
        np.linspace(4, n_dim, 16, dtype=int) if m_grid is None else m_grid, dtype=int
    )
    s_grid = np.asarray(
        np.linspace(1, max(2, n_dim // 2), 12, dtype=int) if s_grid is None else s_grid,
        dtype=int,
    )

    rates = np.zeros((len(m_grid), len(s_grid)), dtype=float)
    for i, m in enumerate(m_grid):
        A = sample_sensing_matrix(int(m), n_dim, design=design, param=param, rng=rng)
        for j, s in enumerate(s_grid):
            if s > m:
                rates[i, j] = 0.0
                continue
            ok = 0
            for _ in range(n_trials):
                x = sample_sparse_signal(n_dim, int(s), rng=rng)
                y = A @ x
                x_hat = solve_basis_pursuit_lp(A, y)
                rel_err = np.linalg.norm(x_hat - x) / max(1e-12, np.linalg.norm(x))
                if rel_err <= rel_tol:
                    ok += 1
            rates[i, j] = ok / n_trials

    frontier = extract_phase_frontier(rates, m_grid, threshold=0.5)
    return PhaseTransitionResult(
        n_dim=n_dim,
        m_grid=m_grid,
        s_grid=s_grid,
        success_rates=rates,
        frontier_m=frontier,
        design=design,
        param=param,
    )

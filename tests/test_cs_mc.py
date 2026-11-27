"""Unit tests for compressed sensing and matrix completion modules."""

import numpy as np

from cs_mc import (
    compute_phase_transition_grid,
    cross_validate_threshold,
    sample_exact_cover_3sets,
    sample_observation_mask,
    sample_sensing_matrix,
    sample_sparse_signal,
    solve_basis_pursuit_lp,
    solve_ista_lasso,
    solve_nuclear_norm_sdp,
    solve_omp,
    solve_soft_impute,
    split_train_val_mask,
    synthetic_low_rank_matrix,
    truncated_svd,
)


def test_basis_pursuit_and_omp_exact_recovery() -> None:
    rng = np.random.default_rng(42)
    n_dim, n_meas, sparsity = 80, 40, 6
    A = sample_sensing_matrix(n_meas, n_dim, design="gaussian", normalize_cols=True, rng=rng)
    x = sample_sparse_signal(n_dim, sparsity, rng=rng)
    y = A @ x

    x_bp = solve_basis_pursuit_lp(A, y)
    x_omp = solve_omp(A, y, max_sparsity=sparsity + 2)
    x_ista = solve_ista_lasso(A, y, lam=0.005, n_iter=1500)

    assert np.linalg.norm(x_bp - x) / np.linalg.norm(x) < 1e-6
    assert np.linalg.norm(x_omp - x) / np.linalg.norm(x) < 1e-6
    assert np.linalg.norm(x_ista - x) / np.linalg.norm(x) < 0.05


def test_phase_transition_monotonicity_and_cover_by_3sets() -> None:
    pt = compute_phase_transition_grid(
        n_dim=36,
        m_grid=np.array([8, 16, 26, 34]),
        s_grid=np.array([2, 6, 12]),
        n_trials=6,
        design="gaussian",
        seed=7,
    )
    assert pt.success_rates[-1, 0] > pt.success_rates[0, -1]
    assert pt.success_rates[-1, 0] == 1.0

    rng = np.random.default_rng(12)
    A, y, x_cover = sample_exact_cover_3sets(n_cols=120, n_rows=27, planted_cover=True, rng=rng)
    assert x_cover is not None
    assert int(np.count_nonzero(x_cover)) == 9
    assert np.allclose(A @ x_cover, y)

    # Basis pursuit finds min-l1 continuous solution (may have > 9 nonzeros / fractional entries)
    x_bp = solve_basis_pursuit_lp(A, y)
    assert np.allclose(A @ x_bp, y, atol=1e-6)


def test_truncated_svd_and_disjoint_mask_split() -> None:
    rng = np.random.default_rng(9)
    M = synthetic_low_rank_matrix(24, 30, rank=5, noise_std=0.05, rng=rng)
    M_r = truncated_svd(M, rank=4)
    _, s, _ = np.linalg.svd(M_r, full_matrices=False)
    assert np.allclose(s[4:], 0.0, atol=1e-10)
    assert M_r.shape == M.shape

    mask = sample_observation_mask((20, 25), observe_prob=0.4, rng=rng)
    m_tr, m_val = split_train_val_mask(mask, val_fraction=0.25, rng=rng)
    assert not np.any(m_tr & m_val)
    assert np.array_equal(m_tr | m_val, mask)


def test_nuclear_norm_sdp_soft_impute_and_cv() -> None:
    rng = np.random.default_rng(101)
    M_true = synthetic_low_rank_matrix(28, 28, rank=2, noise_std=0.0, rng=rng)
    mask = sample_observation_mask(M_true.shape, observe_prob=0.65, rng=rng)
    obs = np.where(mask, M_true, 0.0)

    X_sdp = solve_nuclear_norm_sdp(obs, mask)
    rel_sdp = np.linalg.norm(X_sdp - M_true, "fro") / np.linalg.norm(M_true, "fro")
    assert rel_sdp < 0.05

    res_si = solve_soft_impute(obs, mask, threshold=0.2, n_iter=300, true_matrix=M_true)
    assert res_si.true_rel_errors is not None
    assert res_si.true_rel_errors[-1] < 0.15

    cv = cross_validate_threshold(
        obs,
        mask,
        thresholds=np.array([0.1, 0.4, 1.5, 5.0]),
        n_folds=3,
        val_fraction=0.2,
        n_iter=150,
        seed=5,
    )
    assert cv["best_threshold"] in (0.1, 0.4)

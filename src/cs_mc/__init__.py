"""Compressed Sensing and Low-Rank Matrix Completion solvers and benchmarks."""

from .matrix_completion import (
    CompletionResult,
    cross_validate_threshold,
    sample_observation_mask,
    solve_nuclear_norm_sdp,
    solve_soft_impute,
    spectral_soft_threshold,
    split_train_val_mask,
    structured_smooth_matrix,
    synthetic_low_rank_matrix,
    truncated_svd,
)
from .sparse_recovery import (
    PhaseTransitionResult,
    compute_phase_transition_grid,
    extract_phase_frontier,
    sample_exact_cover_3sets,
    sample_sensing_matrix,
    sample_sparse_signal,
    solve_basis_pursuit_lp,
    solve_ista_lasso,
    solve_omp,
)

__all__ = [
    "CompletionResult",
    "PhaseTransitionResult",
    "compute_phase_transition_grid",
    "cross_validate_threshold",
    "extract_phase_frontier",
    "sample_exact_cover_3sets",
    "sample_observation_mask",
    "sample_sensing_matrix",
    "sample_sparse_signal",
    "solve_basis_pursuit_lp",
    "solve_ista_lasso",
    "solve_nuclear_norm_sdp",
    "solve_omp",
    "solve_soft_impute",
    "spectral_soft_threshold",
    "split_train_val_mask",
    "structured_smooth_matrix",
    "synthetic_low_rank_matrix",
    "truncated_svd",
]

# Compressed Sensing & Low-Rank Matrix Completion

Clean, tested Python implementation and reproducible numerical benchmarks from M1 Compressed Sensing & Matrix Completion coursework (`2019–2020`, ENSAE / Université Paris-Saclay).

## Highlights

- **Sparse Recovery & Phase Transitions (`cs_mc.sparse_recovery`)**:
  - Exact $\ell_1$ **Basis Pursuit** via positive/negative LP reformulation (`scipy.optimize.linprog` with HiGHS).
  - First-order **ISTA (LASSO)** and greedy **Orthogonal Matching Pursuit (OMP)** baselines.
  - **Donoho–Tanner phase transition diagrams** comparing Gaussian, heavy-tailed power-Gaussian ($\operatorname{sign}(g)|g|^p$), and Student-$t$ sensing ensembles.
  - **NP-Hardness Reduction**: 0–1 **Cover-by-3-Sets** incidence matrices illustrating where continuous $\ell_1$ relaxation diverges from combinatorial $\ell_0$ recovery.
- **Low-Rank Matrix Completion (`cs_mc.matrix_completion`)**:
  - Exact **Nuclear-Norm Minimization** via CVXPY (`SCS`).
  - **Soft-Impute / Proximal Gradient** with spectral soft-thresholding (`SVT`).
  - **Repeated random holdout** for tuning the spectral regularization threshold $\mu$ using the same splits for all candidates.

## Repository Structure

```text
compressed-sensing-matrix-completion/
├── notebooks/
│   ├── 01_compressed_sensing_phase_transitions.ipynb  # BP LP vs ISTA/OMP, heavy-tailed phase diagrams, 3-set cover
│   └── 02_matrix_completion_nuclear_norm.ipynb        # SVD decay, CVXPY nuclear-norm vs Soft-Impute & CV
├── src/cs_mc/
│   ├── matrix_completion.py  # SVD, SVT, CVXPY nuclear-norm SDP, Soft-Impute, mask CV
│   └── sparse_recovery.py    # Basis Pursuit LP, ISTA, OMP, phase transition & 3-set cover generators
├── tests/
│   └── test_cs_mc.py         # Exact recovery, SVD truncation, disjoint CV split, SDP & Soft-Impute tests
├── pyproject.toml
└── requirements.txt
```

## Quickstart

```bash
python -m venv .venv
source .venv/bin/activate
pip install -e . -r requirements.txt
pytest -v
```

```python
import numpy as np
from cs_mc import compute_phase_transition_grid, synthetic_low_rank_matrix, sample_observation_mask, solve_soft_impute

pt = compute_phase_transition_grid(n_dim=40, n_trials=8, design="gaussian", seed=0)
print("50% transition frontier:", pt.frontier_m)

M = synthetic_low_rank_matrix(40, 40, rank=3)
mask = sample_observation_mask(M.shape, observe_prob=0.5)
res = solve_soft_impute(np.where(mask, M, 0.0), mask, threshold=0.3, true_matrix=M)
print("Final relative error:", round(res.true_rel_errors[-1], 4))
```

## Notebooks

1. [**Compressed Sensing Phase Transitions** (`01_compressed_sensing_phase_transitions.ipynb`)](notebooks/01_compressed_sensing_phase_transitions.ipynb) — Compares Basis Pursuit LP, ISTA, and OMP recovery; contrasts Gaussian vs power-Gaussian vs Student-$t$ phase transition curves; and inspects the 0–1 Cover-by-3-Sets hardness construction.
2. [**Matrix Completion via Nuclear Norm Minimization** (`02_matrix_completion_nuclear_norm.ipynb`)](notebooks/02_matrix_completion_nuclear_norm.ipynb) — Demonstrates singular-value compressibility, compares CVXPY Nuclear-Norm SDP against Soft-Impute SVT, and selects the regularization threshold $\mu$ by mean validation RMSE across five random holdouts.

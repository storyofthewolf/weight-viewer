"""Scalar statistics for a weight matrix and tidy comparison tables."""

from __future__ import annotations

import numpy as np
import pandas as pd
import torch


def _as_numpy(W) -> np.ndarray:
    if isinstance(W, torch.Tensor):
        return W.detach().cpu().to(torch.float32).numpy()
    return np.asarray(W)


def weight_stats(W) -> dict:
    """Per-matrix scalar statistics, including spectral norm and effective rank."""
    W = _as_numpy(W)
    flat = W.ravel()
    if W.ndim == 1:
        W2 = W[None, :]
    else:
        W2 = W
    s = torch.linalg.svdvals(torch.from_numpy(W2).to(torch.float32)).cpu().numpy()
    s_max = float(s.max()) if s.size else 0.0
    eff_rank = int(np.sum(s > 0.01 * s_max)) if s_max > 0 else 0
    return {
        "mean": float(flat.mean()),
        "std": float(flat.std()),
        "min": float(flat.min()),
        "max": float(flat.max()),
        "l2_norm": float(np.linalg.norm(flat)),
        "frobenius_norm": float(np.linalg.norm(W2)),
        "spectral_norm": s_max,
        "effective_rank_1pct": eff_rank,
    }


def compare_matrices(matrices: dict[str, np.ndarray]) -> pd.DataFrame:
    """Apply ``weight_stats`` to each matrix and return a tidy DataFrame."""
    rows = []
    for name, W in matrices.items():
        row = {"name": name, **weight_stats(W)}
        rows.append(row)
    return pd.DataFrame(rows).set_index("name")

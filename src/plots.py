"""Matplotlib plotting primitives for a single weight matrix.

Each plotting function takes ``(W, title, ax=None)`` where ``W`` is a numpy
array (or torch tensor — converted internally) and returns the axis used.
"""

from __future__ import annotations

import matplotlib.pyplot as plt
import numpy as np
import torch


def _as_numpy(W) -> np.ndarray:
    if isinstance(W, torch.Tensor):
        return W.detach().cpu().to(torch.float32).numpy()
    return np.asarray(W)


def _block_average(W: np.ndarray, max_size: int) -> np.ndarray:
    """Downsample a 2D matrix by block-averaging to at most ``max_size`` per dim."""
    h, w = W.shape
    bh = max(1, int(np.ceil(h / max_size)))
    bw = max(1, int(np.ceil(w / max_size)))
    if bh == 1 and bw == 1:
        return W
    new_h = (h // bh) * bh
    new_w = (w // bw) * bw
    cropped = W[:new_h, :new_w]
    return cropped.reshape(new_h // bh, bh, new_w // bw, bw).mean(axis=(1, 3))


def plot_weight_heatmap(W, title: str, ax=None, max_size: int = 256):
    """Heatmap of W (block-averaged for display). Diverging colormap centered at 0."""
    W = _as_numpy(W)
    if W.ndim == 1:
        W = W[None, :]
    if ax is None:
        _, ax = plt.subplots(figsize=(6, 5))
    disp = _block_average(W, max_size)
    vmax = float(np.max(np.abs(disp))) if disp.size else 1.0
    if vmax == 0:
        vmax = 1.0
    im = ax.imshow(
        disp, cmap="RdBu_r", vmin=-vmax, vmax=vmax, aspect="auto",
        interpolation="nearest",
    )
    ax.set_title(f"{title}\nheatmap ({W.shape[0]}x{W.shape[1]}, shown {disp.shape[0]}x{disp.shape[1]})")
    ax.set_xlabel("out_features (block-avg)")
    ax.set_ylabel("in_features (block-avg)")
    plt.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    return ax


def plot_weight_histogram(W, title: str, ax=None, bins: int = 200):
    """Histogram of flattened values on log y-axis, with stats annotated."""
    W = _as_numpy(W)
    flat = W.ravel()
    if ax is None:
        _, ax = plt.subplots(figsize=(6, 4))
    ax.hist(flat, bins=bins, color="steelblue", edgecolor="none")
    ax.set_yscale("log")
    ax.set_title(f"{title}\nhistogram")
    ax.set_xlabel("weight value")
    ax.set_ylabel("count (log)")
    txt = (
        f"mean = {flat.mean():+.3e}\n"
        f"std  = {flat.std():.3e}\n"
        f"min  = {flat.min():+.3e}\n"
        f"max  = {flat.max():+.3e}"
    )
    ax.text(
        0.98, 0.98, txt, transform=ax.transAxes,
        ha="right", va="top", family="monospace", fontsize=8,
        bbox=dict(facecolor="white", alpha=0.8, edgecolor="lightgray"),
    )
    return ax


def plot_svd_spectrum(W, title: str, ax=None, normalize: bool = True):
    """Singular-value spectrum on log y-axis. Uses ``torch.linalg.svdvals``."""
    W_np = _as_numpy(W)
    if W_np.ndim == 1:
        W_np = W_np[None, :]
    t = torch.from_numpy(W_np).to(torch.float32)
    s = torch.linalg.svdvals(t).cpu().numpy()
    s_sorted = np.sort(s)[::-1]
    s_max = s_sorted[0] if s_sorted.size else 1.0
    eff_rank = int(np.sum(s_sorted > 0.01 * s_max))
    y = s_sorted / s_max if normalize else s_sorted
    if ax is None:
        _, ax = plt.subplots(figsize=(6, 4))
    ax.plot(np.arange(1, len(y) + 1), y, lw=1.2, color="black")
    ax.set_yscale("log")
    ax.set_title(f"{title}\nSVD spectrum")
    ax.set_xlabel("index")
    ax.set_ylabel("singular value" + (" / σ_max" if normalize else ""))
    ax.axhline(0.01 if normalize else 0.01 * s_max, color="red", lw=0.6, ls="--")
    ax.text(
        0.98, 0.98,
        f"σ_max = {s_max:.3e}\neff. rank (>1% σ_max) = {eff_rank} / {len(s_sorted)}",
        transform=ax.transAxes, ha="right", va="top",
        family="monospace", fontsize=8,
        bbox=dict(facecolor="white", alpha=0.8, edgecolor="lightgray"),
    )
    return ax


def inspect_matrix(W, title: str):
    """Convenience: 1x3 figure with heatmap + histogram + SVD spectrum."""
    fig, axes = plt.subplots(1, 3, figsize=(18, 5))
    plot_weight_heatmap(W, title, ax=axes[0])
    plot_weight_histogram(W, title, ax=axes[1])
    plot_svd_spectrum(W, title, ax=axes[2])
    fig.tight_layout()
    return fig

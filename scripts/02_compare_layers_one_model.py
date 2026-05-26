"""Overlay SVD spectra across all layers of GPT-2 small, for several kinds."""

import os
import sys

import matplotlib.pyplot as plt
import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, ROOT)

from src.loading import load_gpt2, get_matrix, model_info


MODEL_SIZE = "small"
KINDS = ("W_QKV", "W_O", "W_in")


def svdvals(W: np.ndarray) -> np.ndarray:
    t = torch.from_numpy(W).to(torch.float32)
    return torch.linalg.svdvals(t).cpu().numpy()


def plot_spectra_by_depth(model, kind: str, n_layers: int, out_path: str):
    fig, ax = plt.subplots(figsize=(8, 6))
    cmap = plt.get_cmap("viridis")
    for L in range(n_layers):
        W = get_matrix(model, kind, L)
        s = np.sort(svdvals(W))[::-1]
        s = s / s[0]
        color = cmap(L / max(1, n_layers - 1))
        ax.plot(np.arange(1, len(s) + 1), s, lw=1.0, color=color, label=f"L{L}")
    ax.set_yscale("log")
    ax.set_xlabel("index")
    ax.set_ylabel("σ / σ_max")
    ax.set_title(f"gpt2-{MODEL_SIZE}  {kind}  SVD spectra across {n_layers} layers")
    sm = plt.cm.ScalarMappable(
        cmap=cmap, norm=plt.Normalize(vmin=0, vmax=n_layers - 1),
    )
    sm.set_array([])
    cbar = plt.colorbar(sm, ax=ax)
    cbar.set_label("layer depth")
    fig.tight_layout()
    fig.savefig(out_path, dpi=120, bbox_inches="tight")
    plt.close(fig)
    print(f"saved {out_path}")


def main():
    print(f"loading gpt2-{MODEL_SIZE} ...")
    model = load_gpt2(MODEL_SIZE)
    info = model_info(model)
    n_layers = info["n_layers"]
    print("model_info:", info)

    out_dir = os.path.join(ROOT, "figures")
    os.makedirs(out_dir, exist_ok=True)

    for kind in KINDS:
        out_path = os.path.join(out_dir, f"02_gpt2small_svd_by_depth_{kind}.png")
        plot_spectra_by_depth(model, kind, n_layers, out_path)


if __name__ == "__main__":
    main()

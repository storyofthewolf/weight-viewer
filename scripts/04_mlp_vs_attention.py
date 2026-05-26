"""GPT-2 small: are attention and MLP weight distributions different?

Left panel: overlaid histograms of W_QKV vs W_in pooled across all layers.
Right panel: mean spectral norm across layers for W_QKV, W_O, W_in, W_out
(error bars = 1 std).
"""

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
KINDS_FOR_BARS = ("W_QKV", "W_O", "W_in", "W_out")


def spectral_norm(W: np.ndarray) -> float:
    t = torch.from_numpy(W).to(torch.float32)
    s = torch.linalg.svdvals(t).cpu().numpy()
    return float(s.max())


def main():
    print(f"loading gpt2-{MODEL_SIZE} ...")
    model = load_gpt2(MODEL_SIZE)
    info = model_info(model)
    n_layers = info["n_layers"]
    print("model_info:", info)

    qkv_vals = []
    in_vals = []
    for L in range(n_layers):
        qkv_vals.append(get_matrix(model, "W_QKV", L).ravel())
        in_vals.append(get_matrix(model, "W_in", L).ravel())
    qkv_flat = np.concatenate(qkv_vals)
    in_flat = np.concatenate(in_vals)

    spec_by_kind: dict[str, list[float]] = {k: [] for k in KINDS_FOR_BARS}
    for L in range(n_layers):
        for kind in KINDS_FOR_BARS:
            W = get_matrix(model, kind, L)
            spec_by_kind[kind].append(spectral_norm(W))

    fig, (ax_l, ax_r) = plt.subplots(1, 2, figsize=(14, 5))

    lo = min(qkv_flat.min(), in_flat.min())
    hi = max(qkv_flat.max(), in_flat.max())
    bins = np.linspace(lo, hi, 200)
    ax_l.hist(qkv_flat, bins=bins, alpha=0.55, label=f"W_QKV  n={qkv_flat.size:,}", color="tab:blue")
    ax_l.hist(in_flat, bins=bins, alpha=0.55, label=f"W_in   n={in_flat.size:,}", color="tab:orange")
    ax_l.set_yscale("log")
    ax_l.set_xlabel("weight value")
    ax_l.set_ylabel("count (log)")
    ax_l.set_title(f"gpt2-{MODEL_SIZE}: W_QKV vs W_in, pooled across {n_layers} layers")
    ax_l.legend()
    txt_l = (
        f"W_QKV: mean={qkv_flat.mean():+.2e} std={qkv_flat.std():.2e}\n"
        f"W_in : mean={in_flat.mean():+.2e} std={in_flat.std():.2e}"
    )
    ax_l.text(
        0.02, 0.98, txt_l, transform=ax_l.transAxes,
        ha="left", va="top", family="monospace", fontsize=8,
        bbox=dict(facecolor="white", alpha=0.85, edgecolor="lightgray"),
    )

    means = [np.mean(spec_by_kind[k]) for k in KINDS_FOR_BARS]
    stds = [np.std(spec_by_kind[k]) for k in KINDS_FOR_BARS]
    x = np.arange(len(KINDS_FOR_BARS))
    ax_r.bar(x, means, yerr=stds, capsize=5, color="slategray", edgecolor="black")
    ax_r.set_xticks(x)
    ax_r.set_xticklabels(KINDS_FOR_BARS)
    ax_r.set_ylabel("spectral norm (σ_max)")
    ax_r.set_title(f"gpt2-{MODEL_SIZE}: mean spectral norm across layers (±1σ)")

    fig.tight_layout()

    out_dir = os.path.join(ROOT, "figures")
    os.makedirs(out_dir, exist_ok=True)
    out_path = os.path.join(out_dir, "04_mlp_vs_attention.png")
    fig.savefig(out_path, dpi=120, bbox_inches="tight")
    plt.close(fig)
    print(f"saved {out_path}")


if __name__ == "__main__":
    main()

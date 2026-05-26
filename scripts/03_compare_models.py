"""Compare normalized SVD spectra of W_in (mid layer) across all four sizes."""

import os
import sys

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, ROOT)

from src.loading import load_gpt2, get_matrix, model_info


SIZES = ("small", "medium", "large", "xl")
KIND = "W_in"


def svdvals(W: np.ndarray) -> np.ndarray:
    t = torch.from_numpy(W).to(torch.float32)
    return torch.linalg.svdvals(t).cpu().numpy()


def main():
    fig, ax = plt.subplots(figsize=(8, 6))
    colors = plt.get_cmap("plasma")(np.linspace(0.1, 0.85, len(SIZES)))
    rows = []
    for size, color in zip(SIZES, colors):
        print(f"loading gpt2-{size} ...")
        model = load_gpt2(size)
        info = model_info(model)
        mid_layer = info["n_layers"] // 2
        print(f"  using layer {mid_layer} of {info['n_layers']}")
        W = get_matrix(model, KIND, mid_layer)
        s = np.sort(svdvals(W))[::-1]
        s_max = s[0]
        eff_rank = int(np.sum(s > 0.01 * s_max))
        ax.plot(
            np.arange(1, len(s) + 1), s / s_max,
            lw=1.4, color=color,
            label=f"gpt2-{size}  d_model={info['d_model']}  eff_rank={eff_rank}",
        )
        rows.append({
            "model": f"gpt2-{size}",
            "d_model": info["d_model"],
            "n_layers": info["n_layers"],
            "n_heads": info["n_heads"],
            "total_params": info["total_params"],
            "mid_layer": mid_layer,
            "effective_rank_1pct": eff_rank,
            "spectral_norm": float(s_max),
        })
        del model

    ax.set_yscale("log")
    ax.set_xlabel("index")
    ax.set_ylabel("σ / σ_max")
    ax.set_title(f"{KIND} normalized SVD spectra across GPT-2 sizes (mid layer)")
    ax.axhline(0.01, color="black", lw=0.5, ls="--", alpha=0.5)
    ax.legend(loc="lower left", fontsize=8)
    fig.tight_layout()

    out_dir = os.path.join(ROOT, "figures")
    os.makedirs(out_dir, exist_ok=True)
    fig_path = os.path.join(out_dir, f"03_svd_across_scales_{KIND}.png")
    fig.savefig(fig_path, dpi=120, bbox_inches="tight")
    plt.close(fig)
    print(f"saved {fig_path}")

    df = pd.DataFrame(rows)
    print(df.to_string(index=False))
    csv_path = os.path.join(out_dir, "03_model_summary.csv")
    df.to_csv(csv_path, index=False)
    print(f"saved {csv_path}")


if __name__ == "__main__":
    main()

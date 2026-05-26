"""Inspect a single weight matrix end-to-end (heatmap + histogram + SVD).

This is the workhorse exploratory driver — edit the constants below to pick a
different matrix and re-run.
"""

import os
import sys

import matplotlib.pyplot as plt

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, ROOT)

from src.loading import load_gpt2, get_matrix, model_info
from src.plots import inspect_matrix


MODEL_SIZE = "small"
KIND = "W_in"
LAYER = 6


def main():
    print(f"loading gpt2-{MODEL_SIZE} ...")
    model = load_gpt2(MODEL_SIZE)
    info = model_info(model)
    print("model_info:", info)

    print(f"extracting {KIND} at layer {LAYER} ...")
    W = get_matrix(model, KIND, LAYER)
    print(f"shape: {W.shape}, dtype: {W.dtype}")

    title = f"gpt2-{MODEL_SIZE}  {KIND}  layer {LAYER}"
    fig = inspect_matrix(W, title)

    out_dir = os.path.join(ROOT, "figures")
    os.makedirs(out_dir, exist_ok=True)
    out_path = os.path.join(out_dir, f"01_{MODEL_SIZE}_{KIND}_L{LAYER}.png")
    fig.savefig(out_path, dpi=120, bbox_inches="tight")
    plt.close(fig)
    print(f"saved {out_path}")


if __name__ == "__main__":
    main()

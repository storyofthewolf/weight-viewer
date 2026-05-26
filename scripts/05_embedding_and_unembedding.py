"""Inspect W_E (= W_U) and W_pos for GPT-2 small. Verify weight tying explicitly."""

import os
import sys

import matplotlib.pyplot as plt

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, ROOT)

from src.loading import load_gpt2, get_matrix, model_info
from src.plots import inspect_matrix


MODEL_SIZE = "small"


def main():
    print(f"loading gpt2-{MODEL_SIZE} ...")
    model = load_gpt2(MODEL_SIZE)
    print("model_info:", model_info(model))

    wte_ptr = model.transformer.wte.weight.data_ptr()
    lm_head_ptr = model.lm_head.weight.data_ptr()
    tied = wte_ptr == lm_head_ptr
    print(
        f"weight tying check: lm_head.weight.data_ptr() == wte.weight.data_ptr() -> {tied}"
    )
    print(f"  wte    .data_ptr() = {wte_ptr}")
    print(f"  lm_head.data_ptr() = {lm_head_ptr}")

    out_dir = os.path.join(ROOT, "figures")
    os.makedirs(out_dir, exist_ok=True)

    W_E = get_matrix(model, "W_E")
    fig_E = inspect_matrix(W_E, f"gpt2-{MODEL_SIZE}  W_E (= W_U, tied)  shape {W_E.shape}")
    p_E = os.path.join(out_dir, "05_W_E.png")
    fig_E.savefig(p_E, dpi=120, bbox_inches="tight")
    plt.close(fig_E)
    print(f"saved {p_E}")

    W_pos = get_matrix(model, "W_pos")
    fig_pos = inspect_matrix(W_pos, f"gpt2-{MODEL_SIZE}  W_pos  shape {W_pos.shape}")
    p_pos = os.path.join(out_dir, "05_W_pos.png")
    fig_pos.savefig(p_pos, dpi=120, bbox_inches="tight")
    plt.close(fig_pos)
    print(f"saved {p_pos}")


if __name__ == "__main__":
    main()

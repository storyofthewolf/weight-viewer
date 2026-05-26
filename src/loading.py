"""Model loading and the universal weight-matrix accessor.

GPT-2 in HuggingFace uses ``Conv1D``, not ``nn.Linear``. ``Conv1D`` stores its
weight as ``(in_features, out_features)`` — transposed relative to
``nn.Linear``'s ``(out, in)``. ``get_matrix`` un-transposes so that every
returned matrix is in the mathematically natural ``(in_features, out_features)``
orientation and ``output = input @ W`` works directly.
"""

from __future__ import annotations

import numpy as np
import torch
from transformers import GPT2LMHeadModel


_SIZE_TO_HF_NAME = {
    "small": "gpt2",
    "medium": "gpt2-medium",
    "large": "gpt2-large",
    "xl": "gpt2-xl",
}


def load_gpt2(size: str) -> GPT2LMHeadModel:
    """Load a pretrained GPT-2 model from the local HuggingFace cache.

    Parameters
    ----------
    size : str
        One of ``"small"``, ``"medium"``, ``"large"``, ``"xl"``.
    """
    if size not in _SIZE_TO_HF_NAME:
        raise ValueError(
            f"unknown size {size!r}; expected one of {list(_SIZE_TO_HF_NAME)}"
        )
    name = _SIZE_TO_HF_NAME[size]
    model = GPT2LMHeadModel.from_pretrained(name)
    model.eval()
    return model


def enumerate_matrices(model: GPT2LMHeadModel) -> list[tuple[str, tuple[int, ...]]]:
    """List every 2D parameter as ``(name, shape)``. Useful for discovery."""
    out: list[tuple[str, tuple[int, ...]]] = []
    for name, p in model.named_parameters():
        if p.ndim == 2:
            out.append((name, tuple(p.shape)))
    return out


def model_info(model: GPT2LMHeadModel) -> dict:
    """Return a small dict of architectural facts about ``model``."""
    cfg = model.config
    d_model = cfg.n_embd
    n_heads = cfg.n_head
    return {
        "d_model": d_model,
        "n_layers": cfg.n_layer,
        "n_heads": n_heads,
        "d_head": d_model // n_heads,
        "vocab_size": cfg.vocab_size,
        "total_params": sum(p.numel() for p in model.parameters()),
    }


_VALID_KINDS = (
    "W_E", "W_pos", "W_U",
    "W_QKV", "W_Q", "W_K", "W_V", "W_O",
    "W_in", "W_out",
    "ln1_gamma", "ln2_gamma",
)

_EMBEDDING_KINDS = {"W_E", "W_pos", "W_U"}
_LAYERED_KINDS = set(_VALID_KINDS) - _EMBEDDING_KINDS


def get_matrix(model: GPT2LMHeadModel, kind: str, layer: int | None = None) -> np.ndarray:
    """Universal weight-matrix accessor.

    Returns a numpy array in the *mathematically natural*
    ``(in_features, out_features)`` orientation, so that

        output = input @ W

    holds for the corresponding sub-layer. HuggingFace's GPT-2 uses
    ``Conv1D``, which already stores weights in that orientation, so for QKV /
    output / MLP weights we read ``.weight`` directly (no transpose). For
    layernorm gains and embeddings, the parameter is 1D or already in the
    natural shape.

    Supported ``kind`` values
    -------------------------
    Embeddings (``layer`` ignored)
        - ``"W_E"``   token embedding, ``transformer.wte.weight``, shape
          ``(vocab, d_model)``
        - ``"W_pos"`` positional embedding, ``transformer.wpe.weight``, shape
          ``(n_ctx, d_model)``
        - ``"W_U"``   unembedding. **In GPT-2 the unembedding is tied to
          the token embedding**: ``lm_head.weight`` and
          ``transformer.wte.weight`` share storage, so this returns the same
          underlying tensor as ``"W_E"``. Shape ``(vocab, d_model)``.

    Attention (``layer`` required)
        - ``"W_QKV"`` fused QKV matrix, shape ``(d_model, 3 * d_model)``
        - ``"W_Q"``   first third of W_QKV,  shape ``(d_model, d_model)``
        - ``"W_K"``   middle third,          shape ``(d_model, d_model)``
        - ``"W_V"``   last third,            shape ``(d_model, d_model)``
        - ``"W_O"``   attention output projection,
          shape ``(d_model, d_model)``

    MLP (``layer`` required)
        - ``"W_in"``  MLP expansion,    shape ``(d_model, 4 * d_model)``
        - ``"W_out"`` MLP contraction,  shape ``(4 * d_model, d_model)``

    LayerNorm (``layer`` required)
        - ``"ln1_gamma"`` LN gain before attention, shape ``(d_model,)``
        - ``"ln2_gamma"`` LN gain before MLP,       shape ``(d_model,)``
    """
    if kind not in _VALID_KINDS:
        raise ValueError(
            f"unknown kind {kind!r}; expected one of {list(_VALID_KINDS)}"
        )
    if kind in _LAYERED_KINDS and layer is None:
        raise ValueError(f"kind {kind!r} requires a layer index")

    transformer = model.transformer

    if kind == "W_E":
        W = transformer.wte.weight
    elif kind == "W_pos":
        W = transformer.wpe.weight
    elif kind == "W_U":
        W = model.lm_head.weight  # tied to wte.weight in GPT-2
    else:
        block = transformer.h[layer]
        if kind == "W_QKV":
            W = block.attn.c_attn.weight
        elif kind in ("W_Q", "W_K", "W_V"):
            d = block.attn.c_attn.weight.shape[0]
            qkv = block.attn.c_attn.weight
            i = {"W_Q": 0, "W_K": 1, "W_V": 2}[kind]
            W = qkv[:, i * d:(i + 1) * d]
        elif kind == "W_O":
            W = block.attn.c_proj.weight
        elif kind == "W_in":
            W = block.mlp.c_fc.weight
        elif kind == "W_out":
            W = block.mlp.c_proj.weight
        elif kind == "ln1_gamma":
            W = block.ln_1.weight
        elif kind == "ln2_gamma":
            W = block.ln_2.weight
        else:  # pragma: no cover — guarded by _VALID_KINDS
            raise ValueError(f"unhandled kind {kind!r}")

    return W.detach().cpu().to(torch.float32).numpy()

# gpt2_weight_inspection

## Purpose

A small pedagogical toolkit for inspecting and visualizing the weights of
pretrained GPT-2 models (small, medium, large, XL) for mechanistic
interpretability self-study. The aim is to see, statistically and visually,
what trained transformer weights actually look like, how attention and MLP
weights differ, and how those properties change with scale.

## Central API: `get_matrix(model, kind, layer)`

`src/loading.py` exposes `get_matrix` as the single accessor for every weight
matrix in the model. It returns a numpy array in the *mathematically natural*
`(in_features, out_features)` orientation, so

```
output = input @ W
```

works without any extra transposes.

Supported `kind` values:

- Embeddings (layer ignored): `"W_E"`, `"W_pos"`, `"W_U"`
- Attention (layer required): `"W_QKV"`, `"W_Q"`, `"W_K"`, `"W_V"`, `"W_O"`
- MLP (layer required): `"W_in"`, `"W_out"`
- LayerNorm (layer required): `"ln1_gamma"`, `"ln2_gamma"`

## HuggingFace's Conv1D transpose convention

GPT-2 in HuggingFace `transformers` does NOT use `nn.Linear` for its
projections; it uses `Conv1D`, which stores weights as
`(in_features, out_features)` — already transposed relative to `nn.Linear`'s
`(out, in)`. `get_matrix` reads `.weight` directly and does not need to
transpose. The important thing is that the returned matrix follows the
`output = input @ W` convention end-to-end, regardless of how the underlying
module happens to lay things out.

## W_E and W_U are tied weights

GPT-2 ties the unembedding to the token embedding: `model.lm_head.weight` and
`model.transformer.wte.weight` share the same underlying storage. So
`get_matrix(model, "W_E")` and `get_matrix(model, "W_U")` return arrays that
came from the same tensor — they are the same numbers, just used in different
roles (lookup vs. logit projection). Script 05 prints
`data_ptr()` equality to make this explicit and visible.

## Scripts are edit-in-place exploratory drivers

There is no CLI. Each script in `scripts/` has hardcoded parameters near the
top — edit them in place and re-run:

- `01_inspect_any_matrix.py` — the workhorse: heatmap + histogram + SVD for
  any single `(MODEL_SIZE, KIND, LAYER)`.
- `02_compare_layers_one_model.py` — SVD spectra across depth, several kinds.
- `03_compare_models.py` — W_in SVD across the four model scales.
- `04_mlp_vs_attention.py` — histogram and spectral-norm comparison.
- `05_embedding_and_unembedding.py` — W_E (= W_U) and W_pos, plus the
  weight-tying check.

Figures are written to `figures/` with descriptive filenames.

## What's deliberately not here

No tests, no linting/type-checking/pre-commit config, no CLI framework, no
config files, no logging library beyond `print()`. The codebase is meant to
be small enough to read in one sitting.

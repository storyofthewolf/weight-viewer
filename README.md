# gpt2_weight_inspection

A small toolkit for inspecting and visualizing the weights of pretrained GPT-2
models (small, medium, large, XL). The goal is pedagogical: to develop an
intuition for what trained transformer weights actually look like, how they
differ between attention and MLP, and how those statistics change with model
scale.

## Quick start

```bash
pip install -r requirements.txt
python scripts/01_inspect_any_matrix.py
```

The first script is the workhorse: edit the constants at the top
(`MODEL_SIZE`, `KIND`, `LAYER`) to pick a weight matrix, run it, and look at
the figure that lands in `figures/`.

## Layout

- `src/loading.py` — model loading and the universal `get_matrix` accessor.
- `src/plots.py` — `plot_weight_heatmap`, `plot_weight_histogram`,
  `plot_svd_spectrum`, `inspect_matrix`.
- `src/stats.py` — `weight_stats`, `compare_matrices`.
- `scripts/` — edit-in-place driver scripts (`01`..`05`).
- `figures/` — output figures.

See `CLAUDE.md` for the pedagogical notes and a description of the API.

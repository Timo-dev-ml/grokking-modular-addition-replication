# Modular Addition: Hello World for Mech-Interp Libraries

Paper: Nanda et al. 2023, *Progress measures for grokking via mechanistic interpretability*
(arXiv:2301.05217).

**Setup:** A 1-layer transformer (4 attention heads, d_model=128, ReLU MLP with d_mlp=512,
no LayerNorm) learns `(a + b) mod 113` from 30% of all pairs. It first memorizes, then
generalizes much later (grokking).

**Goal here:** Not novel research. Use the model as a small, fully understood sandbox and try
the standard libraries on it: TransformerLens, CircuitsVis, nnsight, SAELens.

## Setup

```bash
uv sync
uv run python scripts/01_train.py     # train it yourself, a few minutes on GPU
```

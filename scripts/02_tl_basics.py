"""TransformerLens basics: run_with_cache, hook names, shapes, and checking the cache by hand.

    uv run python scripts/02_tl_basics.py
"""

from pathlib import Path

import torch

from modadd.model import P, accuracy, make_dataset, make_model, train_test_split

ART = Path(__file__).resolve().parent.parent / "artifacts"


def load_model(device: str):
    """model_final.pt only holds weights, so build the architecture first, then fill it."""
    model = make_model(device)
    model.load_state_dict(torch.load(ART / "model_final.pt", map_location=device))
    return model


def check(name: str, actual: torch.Tensor, expected: torch.Tensor, atol: float = 1e-3):
    """Compare two tensors up to float rounding errors and print the largest difference."""
    max_diff = (actual - expected).abs().max().item()
    assert torch.allclose(actual, expected, atol=atol), f"{name}: max diff {max_diff:.2e}"
    print(f"  ok  {name}  (max diff {max_diff:.1e})")


def main():
    torch.set_grad_enabled(False)  # analysis only, no training
    device = "cuda" if torch.cuda.is_available() else "cpu"

    model = load_model(device)
    tokens, labels = make_dataset(device)

    print("1. Did the model grok?")
    # Test pairs only: a model that just memorized would still get ~31% on all pairs.
    _, _, test_tokens, test_labels = train_test_split(tokens, labels)
    test_acc = accuracy(model(test_tokens), test_labels)
    print(f"  test accuracy: {test_acc:.4f}")
    if test_acc < 0.99:
        print("  WARNING: not grokked, run scripts/01_train.py with more epochs")

    print("\n2. All cached activations, in the order they are computed")
    logits, cache = model.run_with_cache(tokens)
    for name, act in cache.items():
        print(f"  {name:32s} {tuple(act.shape)}")
    not_cached = [name for name in model.hook_dict if name not in cache]
    print(f"  Hooks that exist but are off by default: {not_cached}")

    print("\n3. Recompute the cache by hand")
    pattern = cache["pattern", 0]  # short for cache["blocks.0.attn.hook_pattern"]
    check("pattern rows sum to 1", pattern.sum(-1), torch.ones_like(pattern.sum(-1)))
    check("embed + pos_embed = resid_pre (residual stream before layer 0)",
          cache["hook_embed"] + cache["hook_pos_embed"], cache["resid_pre", 0])
    check("z @ W_O, summed over heads = attn_out",
          torch.einsum("nphd,hdm->npm", cache["z", 0], model.W_O[0]), cache["attn_out", 0])
    check("relu(pre) = post", cache["pre", 0].relu(), cache["post", 0])
    check("resid_pre + attn_out + mlp_out = resid_post",
          cache["resid_pre", 0] + cache["attn_out", 0] + cache["mlp_out", 0], cache["resid_post", 0])
    # Works without extra terms because there is no LayerNorm and b_U is zero.
    check("resid_post @ W_U = logits", cache["resid_post", 0] @ model.W_U, logits)

    print("\n4. One example")
    a, b = 100, 20
    i = a * P + b  # row of the pair (a, b) in the full dataset
    print(f"  tokens {tokens[i].tolist()} -> predicted {logits[i, -1].argmax().item()}, correct {labels[i].item()}")
    print("  head 0 pattern (row = query, column = key, order a, b, =):")
    for row in pattern[i, 0].tolist():
        print("   ", "  ".join(f"{x:.3f}" for x in row))

    print("\n5. Where does '=' attend? (mean and std over all pairs)")
    from_eq = pattern[:, :, -1]  # [pair, head, key]
    mean, std = from_eq.mean(0), from_eq.std(0)
    print("  head        a              b              =")
    for head in range(model.cfg.n_heads):
        cells = "  ".join(f"{m:.3f} ± {s:.3f}" for m, s in zip(mean[head].tolist(), std[head].tolist()))
        print(f"  {head}     {cells}")


if __name__ == "__main__":
    main()

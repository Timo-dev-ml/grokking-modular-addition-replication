"""CircuitsVis: interactive attention patterns. Where does the "=" token attend?

    uv run python scripts/03_circuitsvis.py
    xdg-open artifacts/attention_patterns.html
"""

from pathlib import Path

import torch
from circuitsvis.attention import attention_heads

from modadd.model import P, load_model, make_dataset

ART = Path(__file__).resolve().parent.parent / "artifacts"

# (100, 20) and (20, 100) have the same answer: does the pattern swap along with the inputs?
# (50, 50): with identical inputs, only the positional embedding can tell a and b apart.
EXAMPLES = [(100, 20), (20, 100), (50, 50), (5, 7)]


def plot_heads(pattern: torch.Tensor, tokens: list[str]) -> str:
    """HTML for one pattern of shape [head, query, key]. Rows = query, columns = key."""
    plot = attention_heads(
        attention=pattern.cpu(),
        tokens=tokens,
        attention_head_names=[f"Head {h}" for h in range(len(pattern))],
        # Same color scale in every plot, so that they can be compared
        min_value=0.0,
        max_value=1.0,
        mask_upper_tri=True,  # causal attention: a token cannot look ahead
    )
    # local_src has the JavaScript inlined, so the page also works offline.
    # str(plot) would load it from a CDN instead.
    return plot.local_src


def print_eq_row(pattern: torch.Tensor):
    """Print the "=" row of each head. Only this row can influence the answer."""
    print("  head    a      b      =")
    for head, row in enumerate(pattern[:, -1].tolist()):
        print(f"  {head}     " + "  ".join(f"{x:.3f}" for x in row))


def main():
    torch.set_grad_enabled(False)  # analysis only, no training
    device = "cuda" if torch.cuda.is_available() else "cpu"

    model = load_model(ART / "model_final.pt", device)
    tokens, _ = make_dataset(device)

    # Only the pattern is needed here, so do not cache anything else.
    logits, cache = model.run_with_cache(tokens, names_filter="blocks.0.attn.hook_pattern")
    pattern = cache["pattern", 0]  # [pair, head, query, key]

    # Each section is (title, pattern [head, query, key], token labels)
    sections = [("Mean over all pairs", pattern.mean(0), ["a", "b", "="])]
    for a, b in EXAMPLES:
        i = a * P + b  # row of the pair (a, b) in the full dataset
        pred = logits[i, -1].argmax().item()
        # The position in the label keeps the tokens apart when a == b
        sections.append((f"{a} + {b} = {pred} (model prediction)", pattern[i], [f"a={a}", f"b={b}", "="]))

    html = [
        "<!DOCTYPE html><html><head><meta charset='utf-8'><title>Attention patterns</title></head>",
        "<body style='font-family: sans-serif; max-width: 900px; margin: 2em auto'>",
        "<h1>Attention patterns</h1>",
        "<p>Row = query (who is looking), column = key (what it looks at). "
        "Hover or click a head to enlarge it. Only the bottom row (<code>=</code>) matters for the answer.</p>",
    ]
    print("Where does '=' attend?")
    for title, pat, labels in sections:
        print(f"\n{title}")
        print_eq_row(pat)
        html.append(f"<section><h2>{title}</h2>{plot_heads(pat, labels)}</section>")
    html.append("</body></html>")

    # The mean looks like a boring 50/50 split, but single pairs are far from it.
    share_a = pattern[:, :, -1, 0]  # [pair, head]: attention from "=" to a
    print("\nAttention from '=' to a, range over all pairs")
    for head in range(model.cfg.n_heads):
        print(f"  head {head}: {share_a[:, head].min().item():.3f} to {share_a[:, head].max().item():.3f}")

    out = ART / "attention_patterns.html"
    out.write_text("\n".join(html), encoding="utf-8")
    print(f"\nSaved to {out}")


if __name__ == "__main__":
    main()

"""Model, data, and loss for the modular addition setup from Nanda et al. 2023,
"Progress measures for grokking via mechanistic interpretability" (arXiv:2301.05217).

Task: input tokens [a, b, =], predict (a + b) mod p at the last position.
"""

import torch
from transformer_lens import HookedTransformer, HookedTransformerConfig

P = 113  # prime modulus, as in the paper
EQ_TOKEN = P  # the "=" token gets id p, so the vocabulary has p + 1 entries


def make_config(device: str = "cpu", seed: int = 999) -> HookedTransformerConfig:
    """1 layer, 4 heads, ReLU MLP, no LayerNorm: the paper's architecture."""
    return HookedTransformerConfig(
        n_layers=1,
        n_heads=4,
        d_model=128,
        d_head=32,
        d_mlp=512,
        act_fn="relu",
        normalization_type=None,  # no LayerNorm -> easier to interpret
        d_vocab=P + 1,
        d_vocab_out=P,
        n_ctx=3,
        init_weights=True,
        device=device,
        seed=seed,
    )


def make_model(device: str = "cpu", seed: int = 999) -> HookedTransformer:
    model = HookedTransformer(make_config(device, seed))
    # The paper does not use biases. Freeze them at zero.
    for name, param in model.named_parameters():
        if "b_" in name:
            param.requires_grad = False
    return model


def load_model(path, device: str = "cpu") -> HookedTransformer:
    """The checkpoint only holds weights, so build the architecture first, then fill it."""
    model = make_model(device)
    model.load_state_dict(torch.load(path, map_location=device))
    return model


def make_dataset(device: str = "cpu"):
    """All p^2 pairs (a, b). Returns tokens [p^2, 3] and labels [p^2]."""
    a = torch.arange(P).repeat_interleave(P)
    b = torch.arange(P).repeat(P)
    eq = torch.full_like(a, EQ_TOKEN)
    tokens = torch.stack([a, b, eq], dim=1).to(device)
    labels = ((a + b) % P).to(device)
    return tokens, labels


def train_test_split(tokens, labels, frac_train: float = 0.3, seed: int = 598):
    gen = torch.Generator().manual_seed(seed)
    perm = torch.randperm(len(tokens), generator=gen).to(tokens.device)
    n_train = int(frac_train * len(tokens))
    train_idx, test_idx = perm[:n_train], perm[n_train:]
    return tokens[train_idx], labels[train_idx], tokens[test_idx], labels[test_idx]


def loss_fn(logits: torch.Tensor, labels: torch.Tensor) -> torch.Tensor:
    """Cross-entropy at the last position only.

    float64 for log_softmax: with float32, the loss runs into numerical problems
    late in training ("slingshots"). The paper does the same.
    """
    logits = logits[:, -1, :].to(torch.float64)
    log_probs = logits.log_softmax(dim=-1)
    # The label is also the column index: pick the log prob of the correct answer per row.
    rows = torch.arange(len(labels), device=labels.device)
    return -log_probs[rows, labels].mean()


def accuracy(logits: torch.Tensor, labels: torch.Tensor) -> float:
    return (logits[:, -1, :].argmax(-1) == labels).float().mean().item()

"""Train the grokking transformer (full batch, AdamW with strong weight decay).

What to watch for: train loss drops quickly (memorization), test loss stays high
for a long time, then suddenly falls (grokking, roughly between epochs 8k and 15k).

    uv run python scripts/01_train.py            # ~25k epochs, a few minutes on GPU
    uv run python scripts/01_train.py --epochs 2000   # quick smoke test
"""

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import torch
from tqdm import tqdm

from modadd.model import accuracy, loss_fn, make_dataset, make_model, train_test_split

ART = Path(__file__).resolve().parent.parent / "artifacts"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--epochs", type=int, default=25_000)
    ap.add_argument("--ckpt-every", type=int, default=250)
    args = ap.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    ART.mkdir(exist_ok=True)

    model = make_model(device)
    tokens, labels = make_dataset(device)
    train_tokens, train_labels, test_tokens, test_labels = train_test_split(tokens, labels)

    opt = torch.optim.AdamW(
        [p for p in model.parameters() if p.requires_grad],
        lr=1e-3, weight_decay=1.0, betas=(0.9, 0.98),
    )
    # Short linear warmup, as in the paper
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda step: min(step / 10, 1))

    hist = {"epoch": [], "train_loss": [], "test_loss": [], "train_acc": [], "test_acc": []}
    checkpoints = []

    for epoch in tqdm(range(args.epochs)):
        logits = model(train_tokens)
        train_loss = loss_fn(logits, train_labels)
        train_loss.backward()
        opt.step()
        sched.step()
        opt.zero_grad()

        if epoch % 100 == 0:
            with torch.inference_mode():
                test_logits = model(test_tokens)
                hist["epoch"].append(epoch)
                hist["train_loss"].append(train_loss.item())
                hist["test_loss"].append(loss_fn(test_logits, test_labels).item())
                hist["train_acc"].append(accuracy(logits, train_labels))
                hist["test_acc"].append(accuracy(test_logits, test_labels))
        if epoch % args.ckpt_every == 0:
            checkpoints.append({k: v.detach().cpu().clone() for k, v in model.state_dict().items()})
        if epoch % 2500 == 0:
            tqdm.write(
                f"ep {epoch:6d} | train {hist['train_loss'][-1]:.2e} | test {hist['test_loss'][-1]:.2e}"
                f" | test acc {hist['test_acc'][-1]:.3f}"
            )

    torch.save(model.state_dict(), ART / "model_final.pt")
    torch.save(
        {"checkpoints": checkpoints, "ckpt_every": args.ckpt_every, "hist": hist},
        ART / "training_run.pt",
    )

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4))
    ax1.semilogy(hist["epoch"], hist["train_loss"], label="train")
    ax1.semilogy(hist["epoch"], hist["test_loss"], label="test")
    ax1.set(xlabel="epoch", ylabel="loss (log)", title="Loss")
    ax1.legend()
    ax2.plot(hist["epoch"], hist["train_acc"], label="train")
    ax2.plot(hist["epoch"], hist["test_acc"], label="test")
    ax2.set(xlabel="epoch", ylabel="accuracy", title="Accuracy")
    ax2.legend()
    fig.tight_layout()
    fig.savefig(ART / "training_curves.png", dpi=120)
    print(f"Saved to {ART}")


if __name__ == "__main__":
    main()

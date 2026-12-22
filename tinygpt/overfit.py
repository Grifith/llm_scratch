"""Sanity check: a correct model + training loop can memorize one fixed batch.

If loss on a single repeated batch does not fall to near zero, something is
broken (masking, target shift, gradients, learning rate...). This measures the
ability to memorize, NOT to generalize, so it says nothing about validation
quality.

    python -m tinygpt.overfit
"""

from __future__ import annotations

import os

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")

import argparse
import math
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import tensorflow as tf

from tinygpt.data import make_train_dataset, train_val_split
from tinygpt.model import GPTConfig, build_model
from tinygpt.paths import PROJECT_ROOT
from tinygpt.tokenizer import CharTokenizer
from tinygpt.training import make_optimizer, make_train_step, set_seed

DEFAULT_DATA = PROJECT_ROOT / "data" / "tiny_fables.txt"


def best_achievable_accuracy(x: np.ndarray, y: np.ndarray) -> float:
    """Highest next-token accuracy any causal model could reach on this batch.

    Position t of a window sees only the prefix x[:t+1]. If the same prefix
    appears more than once with different next tokens (common at t=0, where
    the prefix is a single character), no model can get all of them right.
    """
    groups: dict[tuple, Counter] = defaultdict(Counter)
    for b in range(x.shape[0]):
        for t in range(x.shape[1]):
            groups[tuple(x[b, : t + 1])][int(y[b, t])] += 1
    return sum(max(c.values()) for c in groups.values()) / y.size


def run_overfit(
    text: str,
    context_length: int = 32,
    batch_size: int = 8,
    d_model: int = 64,
    n_heads: int = 4,
    n_layers: int = 2,
    steps: int = 300,
    learning_rate: float = 3e-3,
    seed: int = 0,
    log_every: int = 50,
    verbose: bool = True,
) -> dict:
    set_seed(seed)
    train_text, _ = train_val_split(text, 0.1)
    tok = CharTokenizer.fit(train_text)
    ds = make_train_dataset(tok.encode(train_text), context_length, batch_size, shuffle=True, repeat=False, seed=seed)
    x, y = next(iter(ds))  # the one fixed batch: (batch_size, context_length)

    cfg = GPTConfig(tok.vocab_size, context_length, d_model, n_heads, n_layers, dropout=0.0)
    model = build_model(cfg)
    # No warmup, no weight decay, no clipping: nothing should stop memorization.
    optimizer, _ = make_optimizer(learning_rate, steps, warmup_steps=0, weight_decay=0.0, grad_clip=0.0)
    train_step = make_train_step(model, optimizer, tok.pad_id)

    history = []
    initial_loss = None
    for step in range(1, steps + 1):
        loss = float(train_step(x, y)[0])
        if initial_loss is None:
            initial_loss = loss
        if step % log_every == 0 or step == 1:
            history.append((step, loss))
            if verbose:
                print(f"  step {step:4d}: batch loss {loss:.4f}")

    logits = model(x, training=False)
    final_loss = float(tf.reduce_mean(
        tf.nn.sparse_softmax_cross_entropy_with_logits(labels=y, logits=logits)))
    accuracy = float(tf.reduce_mean(tf.cast(tf.equal(tf.argmax(logits, -1, output_type=tf.int32), y), tf.float32)))
    return {
        "vocab_size": tok.vocab_size,
        "batch_tokens": int(tf.size(y)),
        "parameters": model.count_params(),
        "uniform_loss": math.log(tok.vocab_size),
        "first_step_loss": initial_loss,
        "final_loss": final_loss,
        "final_token_accuracy": accuracy,
        "best_achievable_accuracy": best_achievable_accuracy(x.numpy(), y.numpy()),
        "history": history,
    }


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description="Overfit one fixed batch as a training sanity check.")
    p.add_argument("--data", type=Path, default=DEFAULT_DATA)
    p.add_argument("--steps", type=int, default=300)
    p.add_argument("--context-length", type=int, default=32)
    p.add_argument("--batch-size", type=int, default=8)
    p.add_argument("--learning-rate", type=float, default=3e-3)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--max-final-loss", type=float, default=0.05, help="pass threshold")
    args = p.parse_args(argv)

    print("Overfitting a single fixed batch (dropout=0). Memorization check only, not validation.")
    r = run_overfit(
        args.data.read_text(encoding="utf-8"), args.context_length, args.batch_size,
        steps=args.steps, learning_rate=args.learning_rate, seed=args.seed,
    )
    print(f"params={r['parameters']:,}  batch_tokens={r['batch_tokens']}  vocab={r['vocab_size']}")
    print(f"uniform-guess loss ln(V) = {r['uniform_loss']:.4f}")
    print(f"first step loss          = {r['first_step_loss']:.4f}")
    print(f"final loss (eval mode)   = {r['final_loss']:.4f}")
    print(f"final token accuracy     = {r['final_token_accuracy']:.4f}  "
          f"(best achievable on this batch: {r['best_achievable_accuracy']:.4f})")
    passed = (r["final_loss"] <= args.max_final_loss
              and r["final_token_accuracy"] >= r["best_achievable_accuracy"] - 1e-9)
    print("RESULT: " + ("PASS" if passed else "FAIL")
          + f" (final loss <= {args.max_final_loss} and accuracy == best achievable)")
    return 0 if passed else 1


if __name__ == "__main__":
    raise SystemExit(main())

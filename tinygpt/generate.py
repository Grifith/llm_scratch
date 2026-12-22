"""Load a checkpoint and continue a prompt.

    python -m tinygpt.generate --checkpoint runs/tiny --prompt "The fox " --strategy greedy
    python -m tinygpt.generate --checkpoint runs/tiny --prompt "The fox " --strategy sample \
        --temperature 0.8 --top-k 10 --seed 7
"""

from __future__ import annotations

import os

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")

import argparse
from pathlib import Path

import numpy as np
import tensorflow as tf

from tinygpt.checkpoint import load_checkpoint
from tinygpt.model import GPTModel
from tinygpt.tokenizer import CharTokenizer


def next_token_logits(model: GPTModel, ids: list[int]) -> np.ndarray:
    """Logits (V,) for the token after `ids`, using at most the last context_length tokens."""
    window = ids[-model.cfg.context_length :]                    # crop: positions only go up to C-1
    logits = model(tf.constant([window], dtype=tf.int32), training=False)  # (1, T, V)
    return logits[0, -1].numpy().astype(np.float64)              # only the last position predicts the next token


def choose_token(
    logits: np.ndarray, strategy: str, temperature: float, top_k: int, rng: np.random.Generator
) -> int:
    if strategy == "greedy":
        return int(np.argmax(logits))
    # Sampling: temperature < 1 sharpens the distribution, > 1 flattens it.
    logits = logits / temperature
    if top_k > 0:
        # Keep only the k highest logits; the rest become impossible.
        kth = np.sort(logits)[-min(top_k, len(logits))]
        logits = np.where(logits < kth, -np.inf, logits)
    probs = np.exp(logits - np.max(logits))
    probs /= probs.sum()
    return int(rng.choice(len(probs), p=probs))


def generate(
    model: GPTModel,
    tokenizer: CharTokenizer,
    prompt: str,
    max_new_tokens: int,
    strategy: str = "greedy",
    temperature: float = 1.0,
    top_k: int = 0,
    seed: int = 0,
    stop: str | None = None,
) -> str:
    """Autoregressive decoding: predict one token, append it, repeat.
    Stops early once the generated continuation ends with `stop` (which is then removed)."""
    if strategy not in ("greedy", "sample"):
        raise ValueError("strategy must be 'greedy' or 'sample'")
    if temperature <= 0:
        raise ValueError("temperature must be > 0")
    ids = tokenizer.encode(prompt)
    if not ids:
        raise ValueError("prompt must contain at least one character")
    rng = np.random.default_rng(seed)
    n_prompt = len(ids)
    for _ in range(max_new_tokens):
        logits = next_token_logits(model, ids)
        logits[[tokenizer.pad_id, tokenizer.unk_id]] = -np.inf  # never emit special tokens
        ids.append(choose_token(logits, strategy, temperature, top_k, rng))
        if stop and tokenizer.decode(ids[n_prompt:]).endswith(stop):
            return tokenizer.decode(ids)[: -len(stop)]
    return tokenizer.decode(ids)


def main(argv: list[str] | None = None) -> str:
    p = argparse.ArgumentParser(description="Generate text from a trained tinygpt checkpoint.")
    p.add_argument("--checkpoint", type=Path, default=Path("runs/tiny"))
    p.add_argument("--prompt", default="The ")
    p.add_argument("--max-new-tokens", type=int, default=200)
    p.add_argument("--strategy", choices=["greedy", "sample"], default="greedy")
    p.add_argument("--temperature", type=float, default=1.0, help="sampling only")
    p.add_argument("--top-k", type=int, default=0, help="sampling only; 0 = full vocabulary")
    p.add_argument("--seed", type=int, default=0, help="sampling only; same seed -> same text")
    p.add_argument("--stop", default=None, help=r"stop when the output ends with this string; '\n' = newline")
    args = p.parse_args(argv)
    # Let shells pass escapes literally: --prompt 'Repeat; the fox\nAnswer; '
    args.prompt = args.prompt.replace("\\n", "\n")
    if args.stop is not None:
        args.stop = args.stop.replace("\\n", "\n")

    model, tokenizer, meta = load_checkpoint(args.checkpoint)
    unknown = tokenizer.count_unknown(args.prompt)
    if unknown:
        print(f"warning: {unknown} prompt character(s) are not in the vocabulary and map to <unk>")
    text = generate(
        model, tokenizer, args.prompt, args.max_new_tokens,
        args.strategy, args.temperature, args.top_k, args.seed, args.stop,
    )
    ckpt = meta.get("training", {}).get("checkpoint", {})
    print(f"checkpoint: {args.checkpoint}  (params={model.count_params():,}, "
          f"step={ckpt.get('step', '?')}, val_ppl={ckpt.get('val_perplexity', float('nan')):.2f})")
    settings = f"strategy={args.strategy}"
    if args.strategy == "sample":
        settings += f" temperature={args.temperature} top_k={args.top_k} seed={args.seed}"
    print(settings)
    print("-" * 60)
    print(text)
    print("-" * 60)
    return text


if __name__ == "__main__":
    main()

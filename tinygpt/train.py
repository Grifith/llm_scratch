"""Train a tiny GPT from randomly initialized weights.

    python -m tinygpt.train --out-dir runs/tiny
    python -m tinygpt.train --data my_text.txt --max-steps 3000 --d-model 192 --n-layers 6
"""

from __future__ import annotations

import os

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")  # hide TF C++ info logs; must precede the TF import

import argparse
import json
import math
import time
from pathlib import Path

import tensorflow as tf

from tinygpt.checkpoint import CONFIG_FILE, save_checkpoint, update_metadata
from tinygpt.data import prepare_data
from tinygpt.model import GPTConfig, build_model, parameter_breakdown
from tinygpt.paths import PROJECT_ROOT, to_portable
from tinygpt.training import evaluate, make_eval_step, make_optimizer, make_train_step, set_seed

DEFAULT_DATA = PROJECT_ROOT / "data" / "tiny_fables.txt"


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Train a tiny character-level GPT from scratch.")
    g = p.add_argument_group("data")
    g.add_argument("--data", type=Path, default=DEFAULT_DATA, help="UTF-8 text file to train on")
    g.add_argument("--val-fraction", type=float, default=0.1, help="tail fraction of the text held out")
    g.add_argument("--stride", type=int, default=1, help="step between training windows (1 = max overlap)")
    g = p.add_argument_group("model")
    g.add_argument("--context-length", type=int, default=64)
    g.add_argument("--d-model", type=int, default=128)
    g.add_argument("--n-heads", type=int, default=4)
    g.add_argument("--n-layers", type=int, default=4)
    g.add_argument("--d-ff", type=int, default=0, help="feed-forward width (0 = 4 * d_model)")
    g.add_argument("--dropout", type=float, default=0.1)
    g = p.add_argument_group("optimization")
    g.add_argument("--batch-size", type=int, default=32)
    g.add_argument("--learning-rate", type=float, default=1e-3, help="peak learning rate")
    g.add_argument("--warmup-steps", type=int, default=100)
    g.add_argument("--weight-decay", type=float, default=0.1)
    g.add_argument("--grad-clip", type=float, default=1.0, help="clip gradient norm (0 = off)")
    g.add_argument("--max-steps", type=int, default=1500)
    g = p.add_argument_group("run")
    g.add_argument("--seed", type=int, default=42)
    g.add_argument("--deterministic", action="store_true", help="force deterministic TF ops (slower)")
    g.add_argument("--eval-interval", type=int, default=100)
    g.add_argument("--eval-batches", type=int, default=0, help="limit validation batches (0 = full set)")
    g.add_argument("--out-dir", type=Path, default=Path("runs/tiny"))
    g.add_argument("--save", choices=["best", "final"], default="best",
                   help="best: keep the weights with the lowest validation loss; final: weights after the last step")
    g.add_argument("--overwrite", action="store_true", help="replace an existing checkpoint in --out-dir")
    args = p.parse_args(argv)
    if args.max_steps < 1 or args.eval_interval < 1:
        p.error("--max-steps and --eval-interval must be >= 1")
    return args


def main(argv: list[str] | None = None) -> dict:
    args = parse_args(argv)
    if (args.out_dir / CONFIG_FILE).exists() and not args.overwrite:
        raise SystemExit(f"{args.out_dir} already holds a checkpoint; pass --overwrite or pick another --out-dir")

    set_seed(args.seed, args.deterministic)
    text = args.data.read_text(encoding="utf-8")
    data = prepare_data(
        text, args.val_fraction, args.context_length, args.batch_size, stride=args.stride, seed=args.seed
    )
    tok = data.tokenizer
    print(f"data: {args.data}")
    print("  " + ", ".join(f"{k}={v}" for k, v in data.stats.items()))

    cfg = GPTConfig(
        vocab_size=tok.vocab_size,
        context_length=args.context_length,
        d_model=args.d_model,
        n_heads=args.n_heads,
        n_layers=args.n_layers,
        d_ff=args.d_ff,
        dropout=args.dropout,
    )
    model = build_model(cfg)
    params = parameter_breakdown(model)
    print(f"model: {cfg}")
    print("  parameters: " + ", ".join(f"{k}={v:,}" for k, v in params.items()))

    optimizer, schedule = make_optimizer(
        args.learning_rate, args.max_steps, args.warmup_steps, args.weight_decay, args.grad_clip
    )
    train_step = make_train_step(model, optimizer, tok.pad_id)
    eval_step = make_eval_step(model, tok.pad_id)
    eval_batches = args.eval_batches or None

    args.out_dir.mkdir(parents=True, exist_ok=True)
    metrics_path = args.out_dir / "metrics.jsonl"
    metrics_file = metrics_path.open("w", encoding="utf-8")

    def log(record: dict) -> None:
        metrics_file.write(json.dumps(record) + "\n")
        metrics_file.flush()

    # Step 0: an untrained model should score about ln(vocab_size).
    val = evaluate(eval_step, data.val_ds, eval_batches)
    print(f"step 0: val_loss {val['loss']:.4f}  val_ppl {val['perplexity']:.2f}  "
          f"(uniform guess: loss {math.log(tok.vocab_size):.4f}, ppl {tok.vocab_size})")
    log({"step": 0, "val_loss": val["loss"], "val_perplexity": val["perplexity"]})

    # Paths inside the project are stored relative to it, so checkpoints survive moving the folder.
    train_args = {k: to_portable(v) if isinstance(v, Path) else v for k, v in vars(args).items()}

    def save(step: int, val: dict) -> None:
        save_checkpoint(args.out_dir, model, tok, {"training": {
            "args": train_args, "data": data.stats,
            "checkpoint": {"step": step, "val_loss": val["loss"], "val_perplexity": val["perplexity"]},
        }})

    best = {"step": 0, "val_loss": float("inf")}
    tokens_per_step = args.batch_size * args.context_length
    interval_losses: list[float] = []
    interval_time = 0.0
    train_time = 0.0
    run_start = time.perf_counter()
    batches = iter(data.train_ds)
    for step in range(1, args.max_steps + 1):
        x, y = next(batches)
        t0 = time.perf_counter()
        loss, grad_norm = train_step(x, y)
        loss = float(loss)  # forces the step to finish, so timing is accurate
        dt = time.perf_counter() - t0
        interval_time += dt
        train_time += dt
        interval_losses.append(loss)
        if not math.isfinite(loss):
            raise SystemExit(f"loss became {loss} at step {step}; try a lower --learning-rate")

        if step % args.eval_interval == 0 or step == args.max_steps:
            val = evaluate(eval_step, data.val_ds, eval_batches)
            # Same weights, same eval mode (dropout off) as validation, so the two are comparable.
            train_eval = evaluate(eval_step, data.train_eval_ds, eval_batches)
            train_loss = sum(interval_losses) / len(interval_losses)  # running mean, dropout on
            tps = tokens_per_step * len(interval_losses) / interval_time
            lr = float(schedule(step - 1))
            marker = ""
            if val["loss"] < best["val_loss"]:
                best = {"step": step, "val_loss": val["loss"], "val_perplexity": val["perplexity"],
                        "train_eval_loss": train_eval["loss"]}
                if args.save == "best":
                    save(step, val)
                    marker = "  * saved (best val)"
            print(f"step {step:5d}: train_loss {train_eval['loss']:.4f} (running {train_loss:.4f})  "
                  f"val_loss {val['loss']:.4f}  val_ppl {val['perplexity']:7.2f}  lr {lr:.2e}  "
                  f"grad_norm {float(grad_norm):.2f}  {tps:,.0f} tok/s{marker}")
            log({"step": step, "train_loss": train_eval["loss"], "train_loss_running": train_loss,
                 "val_loss": val["loss"],
                 "val_perplexity": val["perplexity"], "learning_rate": lr,
                 "grad_norm": float(grad_norm), "tokens_per_sec": tps})
            interval_losses, interval_time = [], 0.0
    metrics_file.close()

    wall = time.perf_counter() - run_start
    if args.save == "final":
        save(args.max_steps, val)
    summary = {
        "steps": args.max_steps,
        "final_train_loss": train_eval["loss"],
        "final_train_loss_running": train_loss,
        "best_train_loss": best["train_eval_loss"],
        "final_val_loss": val["loss"],
        "final_val_perplexity": val["perplexity"],
        "best_step": best["step"],
        "best_val_loss": best["val_loss"],
        "best_val_perplexity": best["val_perplexity"],
        "saved_checkpoint": args.save,
        "val_tokens": val["tokens"],
        "parameters": params["total"],
        "train_tokens_seen": tokens_per_step * args.max_steps,
        "mean_tokens_per_sec": tokens_per_step * args.max_steps / train_time,
        "wall_time_sec": wall,
        "tensorflow_version": tf.__version__,
    }
    meta = json.loads((args.out_dir / CONFIG_FILE).read_text(encoding="utf-8"))
    meta["training"]["summary"] = summary
    update_metadata(args.out_dir, {"training": meta["training"]})
    which = f"best, step {best['step']}" if args.save == "best" else f"final, step {args.max_steps}"
    print(f"checkpoint ({which}) in {args.out_dir}/: model.weights.h5, config.json, tokenizer.json; "
          f"curves in metrics.jsonl")
    print("summary: " + json.dumps(summary, indent=2))
    return summary


if __name__ == "__main__":
    main()

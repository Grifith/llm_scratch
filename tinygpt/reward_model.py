"""Train a reward model on preference pairs (the "R" in RLHF).

    python -m tinygpt.reward_model --init runs/rl/sft --out-dir runs/rl/rm

Each training example is (prompt, chosen, rejected). The model outputs one
score per (prompt, answer). The Bradley-Terry loss pushes
score(chosen) above score(rejected):

    loss = -log sigmoid(r_chosen - r_rejected)

The scores have no absolute meaning; only differences matter. That's fine
for GRPO, which normalizes rewards within each group anyway.

Reported metrics:
    pairwise accuracy   fraction of held-out pairs where r_chosen > r_rejected (by corruption type)
    margin              mean r_chosen - r_rejected
"""

from __future__ import annotations

import os

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")

import argparse
import json
import time
from pathlib import Path

import numpy as np
import tensorflow as tf

from tinygpt.checkpoint import load_checkpoint
from tinygpt.paths import to_portable
from tinygpt.rewards import (bradley_terry_loss, build_reward_model, encode_for_scoring, make_preference_pairs,
                             save_reward_model)
from tinygpt.rl import split_examples, task_from_sft
from tinygpt.training import make_optimizer, set_seed


def pair_arrays(tok, pairs, C):
    prompts = [p["prompt"] for p in pairs]
    xc, lc = encode_for_scoring(tok, prompts, [p["chosen"] for p in pairs], C)
    xr, lr = encode_for_scoring(tok, prompts, [p["rejected"] for p in pairs], C)
    return xc, lc, xr, lr


def pairwise_eval(rm, tok, pairs, C) -> dict:
    xc, lc, xr, lr = pair_arrays(tok, pairs, C)
    sc = rm(tf.constant(xc), tf.constant(lc)).numpy()
    sr = rm(tf.constant(xr), tf.constant(lr)).numpy()
    win = sc > sr
    out = {"pairwise_accuracy": float(win.mean()), "margin": float((sc - sr).mean())}
    for kind in sorted({p["kind"] for p in pairs}):
        idx = [i for i, p in enumerate(pairs) if p["kind"] == kind]
        out[f"accuracy/{kind}"] = float(win[idx].mean())
    return out


def run(argv=None) -> dict:
    p = argparse.ArgumentParser(description="Train a Bradley-Terry reward model.")
    p.add_argument("--init", type=Path, default=Path("runs/rl/sft"), help="LM checkpoint to start the backbone from")
    p.add_argument("--pairs-per-example", type=int, default=2)
    p.add_argument("--steps", type=int, default=300)
    p.add_argument("--batch-size", type=int, default=32)
    p.add_argument("--learning-rate", type=float, default=3e-4)
    p.add_argument("--eval-interval", type=int, default=100)
    p.add_argument("--source-data", type=Path, default=None)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--out-dir", type=Path, default=Path("runs/rl/rm"))
    p.add_argument("--quiet", action="store_true")
    args = p.parse_args(argv)
    log = (lambda *a: None) if args.quiet else print
    set_seed(args.seed)

    init, tok, meta = load_checkpoint(args.init)
    C = init.cfg.context_length
    task = task_from_sft(meta, args.source_data)
    _, source_text = task["make_source_eval"](tok, C, 64)
    words, train_ex, val_ex = split_examples(task, source_text)
    train_pairs = make_preference_pairs(train_ex, words, seed=args.seed, per_example=args.pairs_per_example, max_len=C + 1)
    val_pairs = make_preference_pairs(val_ex, words, seed=args.seed + 1, per_example=4, max_len=C + 1)

    rm = build_reward_model(init.cfg, init_from=init)
    optimizer, _ = make_optimizer(args.learning_rate, args.steps, 20, 0.0, 1.0)
    xc, lc, xr, lr = (tf.constant(a) for a in pair_arrays(tok, train_pairs, C))
    ds = (tf.data.Dataset.from_tensor_slices((xc, lc, xr, lr)).shuffle(len(train_pairs), seed=args.seed)
          .repeat().batch(args.batch_size, drop_remainder=True))

    @tf.function
    def step_fn(xc, lc, xr, lr):
        with tf.GradientTape() as tape:
            loss = bradley_terry_loss(rm(xc, lc, training=True), rm(xr, lr, training=True))
        grads = tape.gradient(loss, rm.trainable_variables)
        optimizer.apply_gradients(zip(grads, rm.trainable_variables))
        return loss

    log(f"reward model: {rm.count_params():,} params; {len(train_pairs)} train pairs, {len(val_pairs)} val pairs")
    start = pairwise_eval(rm, tok, val_pairs, C)
    log(f"step    0: val pairwise accuracy {start['pairwise_accuracy']:.3f} (chance 0.5)")
    losses, t0, history = [], time.perf_counter(), []
    for step, batch in enumerate(ds.take(args.steps), start=1):
        losses.append(float(step_fn(*batch)))
        if step % args.eval_interval == 0 or step == args.steps:
            r = pairwise_eval(rm, tok, val_pairs, C)
            r.update(step=step, train_loss=float(np.mean(losses)))
            losses = []
            history.append(r)
            log(f"step {step:4d}: train BT loss {r['train_loss']:.4f}  val pairwise accuracy "
                f"{r['pairwise_accuracy']:.3f}  margin {r['margin']:.2f}")
    final = history[-1]
    log("  by corruption: " + ", ".join(f"{k.split('/')[1]} {v:.2f}" for k, v in final.items() if k.startswith("accuracy/")))
    save_reward_model(args.out_dir, rm, tok, {"init": to_portable(args.init), "finetune": meta["finetune"],
                                              "val": final, "train_time_sec": time.perf_counter() - t0})
    (args.out_dir / "rm_summary.json").write_text(json.dumps({"before": start, "history": history}, indent=2))
    log(f"saved reward model to {args.out_dir}/")
    return {"before": start, "after": final}


def main(argv=None):
    run(argv)


if __name__ == "__main__":
    main()

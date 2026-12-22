"""DPO: Direct Preference Optimization (Rafailov et al., 2023, arXiv:2305.18290).

    python -m tinygpt.dpo --sft runs/rl/sft --out-dir runs/rl/dpo

RLHF in one supervised loss. There is no sampling, no reward model and no
RL loop. DPO shows that the policy itself defines an implicit reward,

    r(x, y) = beta * (log pi(y|x) - log pi_ref(y|x))

and trains it with the same Bradley-Terry loss a reward model would use:

    loss = -log sigmoid( r(x, chosen) - r(x, rejected) )

So the policy raises the probability of the chosen answer, relative to the
reference, more than it raises the rejected one. beta plays the role of the
KL coefficient: small beta lets the policy move further from the reference.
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

from tinygpt.checkpoint import load_checkpoint, save_checkpoint
from tinygpt.instruct import encode_example
from tinygpt.paths import to_portable
from tinygpt.peft import ADAPTER_METHODS, ALL_TARGETS, AdapterConfig, build_finetune_model, count_trainable, merge_adapters
from tinygpt.rewards import make_preference_pairs
from tinygpt.rl import evaluate_policy, fmt_eval, make_logprob_fn, split_examples, task_from_sft
from tinygpt.training import make_eval_step, make_optimizer, set_seed


def encode_pairs(tok, pairs, C):
    """-> x, y, mask for chosen and for rejected; mask selects answer tokens (+ newline)."""
    out = {}
    for side in ("chosen", "rejected"):
        xs, ys = zip(*[encode_example(tok, p["prompt"], p[side], C, mask_prompt=True) for p in pairs])
        y = np.stack(ys)
        out[side] = (np.stack(xs), y, (y != tok.pad_id).astype(np.float32))
    return out


def sequence_logprob(token_logp, mask):
    return tf.reduce_sum(token_logp * mask, axis=1)  # log pi(answer | prompt)


def run(argv=None) -> dict:
    p = argparse.ArgumentParser(description="DPO on the instruction task.")
    p.add_argument("--sft", type=Path, default=Path("runs/rl/sft"))
    p.add_argument("--beta", type=float, default=0.1)
    p.add_argument("--method", choices=["full", "lora", "dora"], default="lora")
    p.add_argument("--rank", type=int, default=8)
    p.add_argument("--alpha", type=float, default=16.0)
    p.add_argument("--pairs-per-example", type=int, default=2)
    p.add_argument("--steps", type=int, default=300)
    p.add_argument("--batch-size", type=int, default=32)
    p.add_argument("--learning-rate", type=float, default=3e-4)
    p.add_argument("--sft-weight", type=float, default=0.0,
                   help="add this x NLL(chosen) to the loss (RPO, Pang et al. 2024); 0 = plain DPO")
    p.add_argument("--eval-interval", type=int, default=100)
    p.add_argument("--source-data", type=Path, default=None)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--out-dir", type=Path, default=Path("runs/rl/dpo"))
    p.add_argument("--quiet", action="store_true")
    args = p.parse_args(argv)
    log = (lambda *a: None) if args.quiet else print
    set_seed(args.seed)

    ref, tok, sft_meta = load_checkpoint(args.sft)
    C = ref.cfg.context_length
    task = task_from_sft(sft_meta, args.source_data)
    source_val_ds, source_text = task["make_source_eval"](tok, C, 64)
    words, train_ex, val_ex = split_examples(task, source_text)
    pairs = make_preference_pairs(train_ex, words, seed=args.seed, per_example=args.pairs_per_example, max_len=C + 1)

    adapter = (AdapterConfig(method=args.method, rank=args.rank, alpha=args.alpha, targets=ALL_TARGETS)
               if args.method in ADAPTER_METHODS else None)
    policy = build_finetune_model(ref, args.method, adapter, dropout=0.0)
    ref_logp_fn, policy_logp = make_logprob_fn(ref), make_logprob_fn(policy)

    enc = encode_pairs(tok, pairs, C)
    # The reference never changes, so its log-probs are computed once up front.
    ref_c = np.concatenate([sequence_logprob(ref_logp_fn(enc["chosen"][0][i:i + 256], enc["chosen"][1][i:i + 256]),
                                             enc["chosen"][2][i:i + 256]).numpy() for i in range(0, len(pairs), 256)])
    ref_r = np.concatenate([sequence_logprob(ref_logp_fn(enc["rejected"][0][i:i + 256], enc["rejected"][1][i:i + 256]),
                                             enc["rejected"][2][i:i + 256]).numpy() for i in range(0, len(pairs), 256)])
    ds = (tf.data.Dataset.from_tensor_slices((*enc["chosen"], *enc["rejected"], ref_c, ref_r))
          .shuffle(len(pairs), seed=args.seed).repeat().batch(args.batch_size, drop_remainder=True))

    optimizer, _ = make_optimizer(args.learning_rate, args.steps, 20, 0.0, 1.0)
    beta, sft_weight = args.beta, args.sft_weight

    @tf.function
    def step_fn(xc, yc, mc, xr, yr, mr, ref_c, ref_r):
        with tf.GradientTape() as tape:
            pc = sequence_logprob(-tf.nn.sparse_softmax_cross_entropy_with_logits(labels=yc, logits=policy(xc)), mc)
            pr = sequence_logprob(-tf.nn.sparse_softmax_cross_entropy_with_logits(labels=yr, logits=policy(xr)), mr)
            reward_c = beta * (pc - ref_c)              # implicit rewards
            reward_r = beta * (pr - ref_r)
            loss = tf.reduce_mean(tf.nn.softplus(-(reward_c - reward_r)))
            if sft_weight > 0:
                # RPO-style anchor: per-token NLL of the chosen answer, so its own probability can't fall.
                loss += sft_weight * tf.reduce_mean(-pc / tf.reduce_sum(mc, 1))
        grads = tape.gradient(loss, policy.trainable_variables)
        optimizer.apply_gradients(zip(grads, policy.trainable_variables))
        acc = tf.reduce_mean(tf.cast(reward_c > reward_r, tf.float32))
        return loss, acc, tf.reduce_mean(reward_c), tf.reduce_mean(reward_r)

    eval_step = make_eval_step(policy, tok.pad_id)
    evaluate = lambda: evaluate_policy(policy, ref, tok, val_ex, source_val_ds, eval_step, policy_logp,
                                       ref_logp_fn, seed=args.seed)
    log(f"DPO beta={beta} method={args.method} lr={args.learning_rate:g}; {len(pairs)} preference pairs; "
        f"trainable {count_trainable(policy):,} params")
    start = evaluate()
    log(fmt_eval(0, start) + "   <- SFT policy")
    args.out_dir.mkdir(parents=True, exist_ok=True)
    metrics = (args.out_dir / "metrics.jsonl").open("w", encoding="utf-8")
    hist, t0 = [], time.perf_counter()
    for step, batch in enumerate(ds.take(args.steps), start=1):
        hist.append([float(v) for v in step_fn(*batch)])
        if step % args.eval_interval == 0 or step == args.steps:
            loss, acc, rc, rr = np.mean(hist, axis=0)
            hist = []
            r = evaluate()
            log(fmt_eval(step, r) + f"   | DPO loss {loss:.4f}, pref acc {acc:.3f}, "
                f"implicit reward chosen {rc:+.3f} / rejected {rr:+.3f}")
            metrics.write(json.dumps({"step": step, "dpo_loss": loss, "pref_accuracy": acc, "reward_chosen": rc,
                                      "reward_rejected": rr, **{k: v for k, v in r.items() if k != "samples"}}) + "\n")
            end = r
    metrics.close()
    t_train = time.perf_counter() - t0
    save_checkpoint(args.out_dir, merge_adapters(policy) if adapter else policy, tok, {
        "training": {"checkpoint": {"step": args.steps}}, "finetune": sft_meta["finetune"],
        "rl": {"algorithm": "dpo", "sft": to_portable(args.sft), "beta": beta}})
    summary = {"algorithm": "dpo", "before": start, "after": end, "trainable_params": count_trainable(policy),
               "train_time_sec": t_train, "pairs": len(pairs)}
    (args.out_dir / "rl_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    log(f"exact match {start['exact_match']:.3f} -> {end['exact_match']:.3f}; saved to {args.out_dir}/")
    return summary


def main(argv=None):
    run(argv)


if __name__ == "__main__":
    main()

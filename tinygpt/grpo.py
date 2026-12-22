"""GRPO: Group Relative Policy Optimization (Shao et al., 2024, DeepSeekMath, arXiv:2402.03300).

    python -m tinygpt.grpo --sft runs/rl/sft --reward rule --out-dir runs/rl/grpo_rule
    python -m tinygpt.grpo --sft runs/rl/sft --reward model --reward-model runs/rl/rm --out-dir runs/rl/grpo_rm

One step:
  1. Rollout. Take P prompts and sample G answers for each from the current
     policy: P*G answers.
  2. Reward. Score every answer (rule-based or learned reward model).
  3. Advantage. Within each prompt's group,
         A_i = (r_i - mean(r_group)) / std(r_group)
     A better-than-its-siblings answer gets A > 0, a worse one A < 0. Every
     token of answer i gets the same A_i (outcome supervision). The group
     itself is the baseline, so PPO's value network isn't needed.
  4. Update. Maximize (Eq. 3), averaged over each answer's tokens, then over answers:
         min(rho * A, clip(rho, 1 - eps, 1 + eps) * A)  -  beta * KL(pi || pi_ref)
     rho = pi(token) / pi_old(token) is the probability ratio against the
     policy that generated the samples. Clipping stops one batch from moving
     the policy too far. The KL term (Eq. 4, k3 estimator)
         pi_ref/pi - log(pi_ref/pi) - 1
     keeps the policy near the frozen SFT reference. The update repeats for
     `--ppo-epochs` (mu) passes over the same rollouts; with mu = 1, rho is
     exactly 1 and clipping never triggers.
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

from tinygpt.checkpoint import CONFIG_FILE, load_checkpoint, save_checkpoint
from tinygpt.instruct import batched_decode
from tinygpt.paths import to_portable
from tinygpt.peft import ADAPTER_METHODS, ALL_TARGETS, AdapterConfig, build_finetune_model, count_trainable, merge_adapters
from tinygpt.rewards import load_reward_model, rule_reward
from tinygpt.rl import build_rl_batch, evaluate_policy, fmt_eval, make_logprob_fn, split_examples, task_from_sft
from tinygpt.training import make_eval_step, make_optimizer, set_seed


def parse_args(argv=None):
    p = argparse.ArgumentParser(description="GRPO on the instruction task.")
    p.add_argument("--sft", type=Path, default=Path("runs/rl/sft"), help="instruction-tuned starting checkpoint")
    p.add_argument("--reward", choices=["rule", "model"], default="rule")
    p.add_argument("--reward-model", type=Path, default=Path("runs/rl/rm"))
    p.add_argument("--method", choices=["full", "lora", "dora"], default="lora")
    p.add_argument("--rank", type=int, default=8)
    p.add_argument("--alpha", type=float, default=16.0)
    p.add_argument("--targets", default="all")
    p.add_argument("--group-size", type=int, default=8, help="G: answers sampled per prompt")
    p.add_argument("--prompts-per-step", type=int, default=8, help="P: prompts per rollout")
    p.add_argument("--steps", type=int, default=150)
    p.add_argument("--ppo-epochs", type=int, default=2, help="mu: update passes per rollout")
    p.add_argument("--learning-rate", type=float, default=1e-3)
    p.add_argument("--beta", type=float, default=0.04, help="KL coefficient (DeepSeekMath uses 0.04)")
    p.add_argument("--clip-eps", type=float, default=0.2)
    p.add_argument("--temperature", type=float, default=1.0, help="rollout sampling temperature")
    p.add_argument("--max-new-tokens", type=int, default=24)
    p.add_argument("--eval-interval", type=int, default=25)
    p.add_argument("--source-data", type=Path, default=None)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--out-dir", type=Path, default=Path("runs/rl/grpo"))
    p.add_argument("--overwrite", action="store_true")
    p.add_argument("--quiet", action="store_true")
    a = p.parse_args(argv)
    a.targets = ALL_TARGETS if a.targets == "all" else tuple(t.strip() for t in a.targets.split(","))
    return a


def group_advantages(rewards: np.ndarray, group_size: int) -> np.ndarray:
    """(P*G,) rewards -> (P*G,) advantages normalized within each consecutive group of G.
    A group whose answers all score the same carries no signal: advantage 0."""
    r = rewards.reshape(-1, group_size)
    std = r.std(axis=1, keepdims=True)
    adv = np.where(std > 1e-8, (r - r.mean(axis=1, keepdims=True)) / (std + 1e-8), 0.0)
    return adv.reshape(-1).astype(np.float32)


def make_grpo_update(policy, optimizer, beta: float, clip_eps: float):
    @tf.function
    def update(x, y, mask, adv, old_logp, ref_logp):
        with tf.GradientTape() as tape:
            logits = policy(x, training=False)                                       # (N, C, V)
            logp = -tf.nn.sparse_softmax_cross_entropy_with_logits(labels=y, logits=logits)  # (N, C)
            ratio = tf.exp(logp - old_logp)                                          # rho
            a = adv[:, None]                                                         # same A for every token
            surrogate = tf.minimum(ratio * a, tf.clip_by_value(ratio, 1 - clip_eps, 1 + clip_eps) * a)
            d = ref_logp - logp
            kl = tf.exp(d) - d - 1.0                                                 # k3, per token, >= 0
            per_token = -(surrogate - beta * kl)                                     # minimize the negative
            n = tf.maximum(tf.reduce_sum(mask, 1), 1.0)
            loss = tf.reduce_mean(tf.reduce_sum(per_token * mask, 1) / n)            # 1/|o_i| then 1/G
        grads = tape.gradient(loss, policy.trainable_variables)
        optimizer.apply_gradients(zip(grads, policy.trainable_variables))
        total = tf.reduce_sum(mask)
        clipped = tf.cast(tf.abs(ratio - 1.0) > clip_eps, tf.float32)
        return loss, tf.reduce_sum(kl * mask) / total, tf.reduce_sum(clipped * mask) / total

    return update


def run(argv=None) -> dict:
    args = parse_args(argv)
    log = (lambda *a: None) if args.quiet else print
    if (args.out_dir / CONFIG_FILE).exists() and not args.overwrite:
        raise SystemExit(f"{args.out_dir} already holds a checkpoint; pass --overwrite")
    set_seed(args.seed)
    rng = np.random.default_rng(args.seed)

    ref, tok, sft_meta = load_checkpoint(args.sft)           # frozen reference = the SFT policy
    C = ref.cfg.context_length
    task = task_from_sft(sft_meta, args.source_data)
    source_val_ds, source_text = task["make_source_eval"](tok, C, 64)
    words, train_ex, val_ex = split_examples(task, source_text)

    adapter = None
    if args.method in ADAPTER_METHODS:
        adapter = AdapterConfig(method=args.method, rank=args.rank, alpha=args.alpha, targets=args.targets)
    policy = build_finetune_model(ref, args.method, adapter, dropout=0.0)  # dropout off: stable ratios
    log(f"GRPO reward={args.reward} method={args.method} G={args.group_size} P={args.prompts_per_step} "
        f"beta={args.beta} eps={args.clip_eps} mu={args.ppo_epochs} lr={args.learning_rate:g}; "
        f"trainable {count_trainable(policy):,} params")

    if args.reward == "model":
        rm, _, _ = load_reward_model(args.reward_model)
        score = lambda prompts, texts, stopped, exp: rm.score(tok, prompts, texts)
    else:
        score = lambda prompts, texts, stopped, exp: np.array(
            [rule_reward(t, e, s) for t, e, s in zip(texts, exp, stopped)], dtype=np.float32)

    optimizer, _ = make_optimizer(args.learning_rate, args.steps * args.ppo_epochs, 0, 0.0, 1.0)
    update = make_grpo_update(policy, optimizer, args.beta, args.clip_eps)
    policy_logp, ref_logp_fn = make_logprob_fn(policy), make_logprob_fn(ref)
    eval_step = make_eval_step(policy, tok.pad_id)
    evaluate = lambda: evaluate_policy(policy, ref, tok, val_ex, source_val_ds, eval_step,
                                       policy_logp, ref_logp_fn, seed=args.seed)

    args.out_dir.mkdir(parents=True, exist_ok=True)
    metrics = (args.out_dir / "metrics.jsonl").open("w", encoding="utf-8")
    start = evaluate()
    log(fmt_eval(0, start) + "   <- SFT policy before RL")
    metrics.write(json.dumps({"step": 0, **{k: v for k, v in start.items() if k != "samples"}}) + "\n")

    G, P = args.group_size, args.prompts_per_step
    history, t_train = [], 0.0
    for step in range(1, args.steps + 1):
        t0 = time.perf_counter()
        batch = [train_ex[i] for i in rng.choice(len(train_ex), P, replace=False)]
        prompts = [e["prompt"] for e in batch for _ in range(G)]           # each prompt G times
        expected = [e["response"] for e in batch for _ in range(G)]
        texts, ids, stopped = batched_decode(policy, tok, prompts, args.max_new_tokens,
                                             temperature=args.temperature, rng=rng)
        rewards = np.asarray(score(prompts, texts, stopped, expected), dtype=np.float32)
        true_rewards = np.array([rule_reward(t, e, s) for t, e, s in zip(texts, expected, stopped)])
        adv = group_advantages(rewards, G)
        x, y, mask = build_rl_batch(tok, prompts, ids, stopped, C)
        x, y, mask = tf.constant(x), tf.constant(y), tf.constant(mask)
        old_logp = policy_logp(x, y)                                        # pi_old: frozen for this rollout
        ref_logp = ref_logp_fn(x, y)
        for _ in range(args.ppo_epochs):
            loss, kl, clip_frac = update(x, y, mask, tf.constant(adv), old_logp, ref_logp)
        t_train += time.perf_counter() - t0
        history.append({"reward": float(rewards.mean()), "true_reward": float(true_rewards.mean()),
                        "exact": float(np.mean([t == e for t, e in zip(texts, expected)])),
                        "kl": float(kl), "clip_frac": float(clip_frac),
                        "zero_signal_groups": float((rewards.reshape(-1, G).std(1) < 1e-8).mean())})

        if step % args.eval_interval == 0 or step == args.steps:
            h = {k: float(np.mean([r[k] for r in history])) for k in history[0]}
            history = []
            r = evaluate()
            log(fmt_eval(step, r) + f"   | rollout reward {h['reward']:.3f} (rule {h['true_reward']:.3f}), "
                f"exact {h['exact']:.2f}, clip {h['clip_frac']:.3f}")
            metrics.write(json.dumps({"step": step, **{k: v for k, v in r.items() if k != "samples"},
                                      **{f"rollout_{k}": v for k, v in h.items()}}) + "\n")
            end = r
    metrics.close()

    save_checkpoint(args.out_dir, merge_adapters(policy) if adapter else policy, tok, {
        "training": {"checkpoint": {"step": args.steps}},
        "finetune": sft_meta["finetune"],  # keeps the task split + base pointer for later stages
        "rl": {"algorithm": "grpo", "sft": to_portable(args.sft),
               "args": {k: (to_portable(v) if isinstance(v, Path) else (list(v) if isinstance(v, tuple) else v))
                        for k, v in vars(args).items()}},
    })
    summary = {"algorithm": "grpo", "reward": args.reward, "before": start, "after": end,
               "trainable_params": count_trainable(policy), "train_time_sec": t_train,
               "rollouts": args.steps * P * G}
    (args.out_dir / "rl_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    log(f"exact match {start['exact_match']:.3f} -> {end['exact_match']:.3f}; KL to SFT {end['kl_to_ref']:.4f}; "
        f"{summary['rollouts']:,} sampled answers in {t_train:.0f}s; saved to {args.out_dir}/")
    return summary


def main(argv=None):
    run(argv)


if __name__ == "__main__":
    main()

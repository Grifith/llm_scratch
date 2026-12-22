"""Shared pieces for reward-based training (GRPO, DPO, reward model).

Vocabulary of RL for language models:
    policy      the model being trained; it "acts" by generating an answer
    reference   a frozen copy of the starting (SFT) policy; a KL penalty keeps
                the policy close to it so it can't drift into gibberish that
                happens to score well
    rollout     prompts -> sampled answers -> rewards
    advantage   how much better an answer is than expected (GRPO: than the
                other answers in its group)

Log-probabilities. An answer's probability under a model is the product of
its token probabilities, so its log-probability is a sum:
    log pi(answer | prompt) = sum over answer tokens t of log p(token_t | prompt, tokens_<t)
One teacher-forced forward pass gives every token's log p at once, and the
same right-padding + mask trick as instruction tuning selects the answer tokens.
"""

from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
import tensorflow as tf

from tinygpt.checkpoint import CONFIG_FILE
from tinygpt.instruct import END, batched_decode, make_examples, word_list
from tinygpt.paths import resolve_stored
from tinygpt.rewards import rule_reward
from tinygpt.training import evaluate


def task_from_sft(sft_meta: dict, source_data: Path | None = None) -> dict:
    """Rebuild the exact instruction split the SFT model was trained on, so the
    validation phrases stay unseen through every later stage."""
    from tinygpt.finetune import _source_eval_dataset  # local import: finetune imports a lot

    ft = sft_meta.get("finetune")
    if not ft or ft.get("task") != "instruct":
        raise SystemExit("RL stages need an instruction-tuned (SFT) checkpoint from `tinygpt.finetune --task instruct`")
    a = ft["args"]
    base_meta = json.loads((resolve_stored(ft["base"]) / CONFIG_FILE).read_text(encoding="utf-8"))
    return {"args": a, "base_meta": base_meta, "source_data": source_data,
            "make_source_eval": lambda tok, C, bs: _source_eval_dataset(base_meta, tok, C, bs, source_data)}


def split_examples(task: dict, source_text: str):
    a = task["args"]
    words = word_list(source_text)
    train_ex, val_ex = make_examples(words, a["n_train"], a["n_val"], seed=a["seed"])
    return words, train_ex, val_ex


def build_rl_batch(tok, prompts: list[str], response_ids: list[list[int]], stopped, context_length: int):
    """Teacher-forcing inputs for prompt + answer (+ newline if it stopped).

    Returns x, y (N, C) int32 and mask (N, C) float32, where mask is 1 exactly
    on the targets that are answer tokens. These are the only tokens whose
    log-probabilities RL changes; the prompt is given.
    """
    C, n = context_length, len(prompts)
    x = np.full((n, C), tok.pad_id, np.int32)
    y = np.full((n, C), tok.pad_id, np.int32)
    mask = np.zeros((n, C), np.float32)
    newline = tok.stoi[END]
    for i, (p, r) in enumerate(zip(prompts, response_ids)):
        p_ids = tok.encode(p)
        ids = (p_ids + list(r) + ([newline] if stopped[i] else []))[: C + 1]
        m = len(ids) - 1
        x[i, :m] = ids[:-1]
        y[i, :m] = ids[1:]
        mask[i, len(p_ids) - 1 : m] = 1.0  # y[t] = ids[t+1]; answer starts at ids[P]
    return x, y, mask


def make_logprob_fn(model):
    """(x, y) -> log p(y_t | x_<=t) for every position, shape (N, C)."""

    @tf.function(reduce_retracing=True)
    def token_logprobs(x, y):
        logits = model(x, training=False)
        return -tf.nn.sparse_softmax_cross_entropy_with_logits(labels=y, logits=logits)

    return token_logprobs


def kl_estimate(logp: np.ndarray, ref_logp: np.ndarray, mask: np.ndarray) -> float:
    """Mean per-token KL(policy || ref) with the k3 estimator used by GRPO (DeepSeekMath Eq. 4):
    ref/pi - log(ref/pi) - 1, which is always >= 0. Inputs must come from policy samples."""
    d = ref_logp - logp
    k3 = np.exp(d) - d - 1.0
    return float((k3 * mask).sum() / max(mask.sum(), 1.0))


def evaluate_policy(policy, ref, tok, val_ex: list[dict], source_val_ds, eval_step,
                    policy_logp, ref_logp_fn, seed: int = 0) -> dict:
    """Held-out metrics for any RL stage.

    exact_match / reward: greedy answers on unseen phrases, scored by the rule reward
    kl_to_ref:            k3 estimate on *sampled* answers (temperature 1, fixed seed)
    source_val_ppl:       perplexity on the base model's fables (forgetting)
    """
    C = policy.cfg.context_length
    prompts = [e["prompt"] for e in val_ex]
    texts, ids, stopped = batched_decode(policy, tok, prompts, 30)
    rewards = [rule_reward(t, e["response"], s) for t, e, s in zip(texts, val_ex, stopped)]
    by_task: dict[str, list[bool]] = {}
    for t, e in zip(texts, val_ex):
        by_task.setdefault(e["task"], []).append(t == e["response"])

    s_texts, s_ids, s_stop = batched_decode(policy, tok, prompts, 30, temperature=1.0,
                                            rng=np.random.default_rng(seed))
    x, y, mask = build_rl_batch(tok, prompts, s_ids, s_stop, C)
    kl = kl_estimate(policy_logp(x, y).numpy(), ref_logp_fn(x, y).numpy(), mask)

    src = evaluate(eval_step, source_val_ds)
    return {
        "exact_match": float(np.mean([ok for v in by_task.values() for ok in v])),
        **{f"exact_match/{k}": float(np.mean(v)) for k, v in sorted(by_task.items())},
        "val_reward": float(np.mean(rewards)),
        "stop_rate": float(np.mean(stopped)),
        "mean_answer_len": float(np.mean([len(t) for t in texts])),
        "kl_to_ref": kl,
        "source_val_ppl": math.exp(src["loss"]),
        "samples": [{"prompt": e["prompt"], "expected": e["response"], "got": t}
                    for e, t in list(zip(val_ex, texts))[:3]],
    }


def fmt_eval(step: int, r: dict) -> str:
    return (f"step {step:4d}: exact_match {r['exact_match']:.3f}  val_reward {r['val_reward']:.3f}  "
            f"kl_to_ref {r['kl_to_ref']:.4f}  stop_rate {r['stop_rate']:.2f}  "
            f"answer_len {r['mean_answer_len']:.1f}  fables_ppl {r['source_val_ppl']:.2f}")

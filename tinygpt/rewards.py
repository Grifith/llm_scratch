"""The rewarding system: rule-based rewards, preference pairs, and a learned reward model.

Reinforcement learning needs a number that says how good an answer is. This
module provides two kinds of reward for the instruction task.

1. Rule-based (verifiable) reward: compute the answer's quality directly.
       1.0                        exact match
       0.5 * similarity           partial credit for near misses (difflib ratio, 0..1)
       -0.2                       extra penalty if the answer never stopped (no newline)
   Partial credit makes the reward "dense": a 70%-correct answer scores
   higher than a 10%-correct one, so learning has a gradient even before any
   answer is exactly right.

2. Learned reward model (as in RLHF): when no rule exists, people compare
   two answers and say which is better. A model is trained to agree with
   those preferences, using the Bradley-Terry loss
       loss = -log sigmoid(r(prompt, chosen) - r(prompt, rejected))
   Here the "human" labels are synthetic: the chosen answer is correct and
   the rejected one is a realistic corruption (missing word, typo, wrong
   word...). The reward model is a transformer backbone plus a Dense(C -> 1)
   head on the hidden state of the last real token.
"""

from __future__ import annotations

import json
import random
from difflib import SequenceMatcher
from pathlib import Path

import keras
import numpy as np
import tensorflow as tf
from keras import layers

from tinygpt.instruct import END
from tinygpt.model import GPTConfig, GPTModel
from tinygpt.tokenizer import CharTokenizer

# ---------------------------------------------------------------- rule-based reward

EXACT_REWARD = 1.0
PARTIAL_WEIGHT = 0.5
NO_STOP_PENALTY = 0.2


def similarity(a: str, b: str) -> float:
    return SequenceMatcher(None, a, b).ratio()


def rule_reward(response: str, expected: str, stopped: bool = True) -> float:
    r = EXACT_REWARD if response == expected else PARTIAL_WEIGHT * similarity(response, expected)
    if not stopped:
        r -= NO_STOP_PENALTY
    return r


# ---------------------------------------------------------------- preference pairs

CORRUPTIONS = ("drop_word", "extra_word", "wrong_word", "typo", "doubled", "truncated")


def corrupt(answer: str, words: list[str], rng: random.Random, kind: str | None = None) -> tuple[str, str]:
    """A plausible wrong answer and the corruption used. Never returns the original."""
    kinds = list(CORRUPTIONS) if kind is None else [kind]
    for _ in range(20):
        k = rng.choice(kinds)
        ws = answer.split()
        if k == "drop_word" and len(ws) > 1:
            ws.pop(rng.randrange(len(ws)))
            out = " ".join(ws)
        elif k == "extra_word":
            ws.insert(rng.randrange(len(ws) + 1), rng.choice(words))
            out = " ".join(ws)
        elif k == "wrong_word":
            ws[rng.randrange(len(ws))] = rng.choice(words)
            out = " ".join(ws)
        elif k == "typo" and len(answer) > 1:
            i = rng.randrange(len(answer))
            c = rng.choice("abcdefghijklmnopqrstuvwxyz")
            out = answer[:i] + c + answer[i + 1:]
        elif k == "doubled":
            out = answer + " " + answer
        elif k == "truncated" and len(answer) > 2:
            out = answer[: rng.randrange(1, len(answer))]
        else:
            continue
        if out != answer and out.strip():
            return out, k
    return answer + " " + rng.choice(words), "extra_word"


def make_preference_pairs(examples: list[dict], words: list[str], seed: int = 0, per_example: int = 1,
                          max_len: int | None = 65) -> list[dict]:
    """max_len: prompt + answer + newline must fit in context_length + 1 characters (= tokens)."""
    rng = random.Random(seed)
    pairs = []
    for e in examples:
        for _ in range(per_example):
            for _attempt in range(10):
                rejected, kind = corrupt(e["response"], words, rng)
                if max_len is None or len(e["prompt"] + rejected + END) <= max_len:
                    pairs.append({"prompt": e["prompt"], "chosen": e["response"], "rejected": rejected,
                                  "kind": kind, "task": e["task"]})
                    break
    return pairs


# ---------------------------------------------------------------- learned reward model

def encode_for_scoring(tok: CharTokenizer, prompts: list[str], responses: list[str], context_length: int):
    """prompt + response + newline, right-padded -> ids (N, C) and index of the last real token (N,)."""
    ids = np.full((len(prompts), context_length), tok.pad_id, dtype=np.int32)
    last = np.zeros(len(prompts), dtype=np.int32)
    for i, (p, r) in enumerate(zip(prompts, responses)):
        seq = tok.encode(p + r + END)[:context_length]
        ids[i, : len(seq)] = seq
        last[i] = len(seq) - 1
    return ids, last


class RewardModel(keras.Model):
    """Transformer backbone + scalar head: (prompt, response) -> one reward number."""

    def __init__(self, cfg: GPTConfig, **kwargs):
        super().__init__(name="reward_model", **kwargs)
        self.cfg = cfg
        self.backbone = GPTModel(cfg)
        self.value_head = layers.Dense(1, kernel_initializer=keras.initializers.RandomNormal(stddev=0.02),
                                       name="value_head")

    def call(self, token_ids, last_index, training=False):
        _, hidden = self.backbone(token_ids, training=training, return_hidden=True)  # (N, C_len, d_model)
        h_last = tf.gather(hidden, last_index, axis=1, batch_dims=1)               # (N, d_model)
        return tf.squeeze(self.value_head(h_last), -1)                              # (N,)

    def score(self, tok, prompts, responses) -> np.ndarray:
        ids, last = encode_for_scoring(tok, prompts, responses, self.cfg.context_length)
        return self(tf.constant(ids), tf.constant(last), training=False).numpy()


def build_reward_model(cfg: GPTConfig, init_from: GPTModel | None = None) -> RewardModel:
    rm = RewardModel(cfg)
    rm(tf.zeros((1, cfg.context_length), tf.int32), tf.zeros((1,), tf.int32))
    if init_from is not None:  # start from a pretrained/SFT language model, as in RLHF
        src, dst = init_from.weights, rm.backbone.weights
        if len(src) != len(dst):
            raise ValueError("reward-model backbone and init model differ in structure")
        for s, d in zip(src, dst):  # same architecture -> same variable order
            if s.shape != d.shape or s.path.split("/")[-2:] != d.path.split("/")[-2:]:
                raise ValueError(f"variable mismatch: {s.path} vs {d.path}")
            d.assign(s)
    rm.backbone.lm_head.trainable = False  # the score comes from the hidden state, not the vocab logits
    return rm


RM_WEIGHTS, RM_CONFIG = "reward_model.weights.h5", "reward_config.json"


def save_reward_model(directory: str | Path, rm: RewardModel, tok: CharTokenizer, meta: dict) -> None:
    d = Path(directory)
    d.mkdir(parents=True, exist_ok=True)
    rm.save_weights(d / RM_WEIGHTS)
    tok.save(d / "tokenizer.json")
    (d / RM_CONFIG).write_text(json.dumps({"model": rm.cfg.to_dict(), **meta}, indent=2), encoding="utf-8")


def load_reward_model(directory: str | Path) -> tuple[RewardModel, CharTokenizer, dict]:
    d = Path(directory)
    meta = json.loads((d / RM_CONFIG).read_text(encoding="utf-8"))
    rm = build_reward_model(GPTConfig.from_dict(meta["model"]))
    rm.load_weights(d / RM_WEIGHTS)
    return rm, CharTokenizer.load(d / "tokenizer.json"), meta


def bradley_terry_loss(chosen: tf.Tensor, rejected: tf.Tensor) -> tf.Tensor:
    """-log sigmoid(r_chosen - r_rejected), averaged: the RLHF reward-model loss."""
    return tf.reduce_mean(tf.nn.softplus(-(chosen - rejected)))  # softplus(-x) = -log sigmoid(x)

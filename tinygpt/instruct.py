r"""Instruction fine-tuning on a tiny synthetic task, with loss masking on the prompt.

Each example is one prompt followed by its response:

    Repeat; the old fox\nAnswer; the old fox\n
    Last word; the old fox\nAnswer; fox\n
    \________ prompt __________/\_response_/

The model is a character-level LM trained on fables, so the tasks are chosen
to be learnable at that scale: copying words from the prompt. Phrases are
random word combinations, and validation phrases never appear in training, so
exact-match accuracy measures whether the model learned the *instruction*
rather than memorizing answers.

Loss masking. The targets for prompt positions are replaced by the pad id,
which masked_token_loss already ignores. That's the same role -100 plays in
PyTorch's cross_entropy(ignore_index=-100). The model is graded only on what
it should say, not on predicting the user's text:

    ids:     R  e  p  ...  ;  ␣  t  h  e  \n
    x:       R  e  p  ...  ;  ␣  t  h  e
    y:       e  p  e  ...  ␣  t  h  e  \n
    loss?:   -  -  -  ...  -  ✓  ✓  ✓  ✓        (- = masked prompt target)
"""

from __future__ import annotations

import random
import re

import numpy as np
import tensorflow as tf

from tinygpt.tokenizer import CharTokenizer

TASKS = {
    "Repeat": lambda words: " ".join(words),
    "Last word": lambda words: words[-1],
}
RESPONSE_PREFIX = "\nAnswer; "
END = "\n"


def format_prompt(task: str, phrase: str) -> str:
    return f"{task}; {phrase}{RESPONSE_PREFIX}"


def word_list(text: str, max_len: int = 6) -> list[str]:
    """Lowercase words from a text: keeps every character inside the base vocabulary."""
    return sorted({w for w in re.findall(r"[a-z]+", text) if 2 <= len(w) <= max_len})


def make_examples(words: list[str], n_train: int, n_val: int, seed: int = 0) -> tuple[list, list]:
    """Random 2-3 word phrases, split so no validation phrase appears in training."""
    rng = random.Random(seed)
    phrases: set[tuple[str, ...]] = set()
    while len(phrases) < n_train + n_val:
        phrases.add(tuple(rng.sample(words, rng.choice([2, 3]))))
    phrases_list = sorted(phrases)
    rng.shuffle(phrases_list)
    tasks = sorted(TASKS)

    def build(ps):
        out = []
        for i, p in enumerate(ps):
            task = tasks[i % len(tasks)]
            out.append({"task": task, "prompt": format_prompt(task, " ".join(p)), "response": TASKS[task](list(p))})
        return out

    return build(phrases_list[:n_train]), build(phrases_list[n_train:])


def encode_example(tok: CharTokenizer, prompt: str, response: str, context_length: int,
                   mask_prompt: bool = True) -> tuple[np.ndarray, np.ndarray]:
    """-> x, y of shape (context_length,), right-padded; y masks prompt and padding with pad_id."""
    p_ids = tok.encode(prompt)
    ids = p_ids + tok.encode(response + END)
    if len(ids) > context_length + 1:
        raise ValueError(f"example longer than context_length+1: {prompt!r}")
    x = np.full(context_length, tok.pad_id, dtype=np.int32)
    y = np.full(context_length, tok.pad_id, dtype=np.int32)
    x[: len(ids) - 1] = ids[:-1]
    y[: len(ids) - 1] = ids[1:]
    if mask_prompt:
        y[: len(p_ids) - 1] = tok.pad_id  # y[t] = ids[t+1]: t <= P-2 are prompt tokens
    return x, y


def make_instruct_dataset(tok, examples, context_length, batch_size, mask_prompt=True,
                          shuffle=False, repeat=False, seed=None) -> tf.data.Dataset:
    pairs = [encode_example(tok, e["prompt"], e["response"], context_length, mask_prompt) for e in examples]
    x = np.stack([p[0] for p in pairs])
    y = np.stack([p[1] for p in pairs])
    ds = tf.data.Dataset.from_tensor_slices((x, y))
    if shuffle:
        ds = ds.shuffle(len(pairs), seed=seed, reshuffle_each_iteration=True)
    if repeat:
        ds = ds.repeat()
    return ds.batch(batch_size, drop_remainder=repeat).prefetch(tf.data.AUTOTUNE)


def make_response_eval_dataset(tok, examples, context_length, batch_size) -> tf.data.Dataset:
    """Validation loss on response tokens only, comparable across masked/unmasked training."""
    return make_instruct_dataset(tok, examples, context_length, batch_size, mask_prompt=True)


def batched_greedy_complete(model, tok: CharTokenizer, prompts: list[str], max_new_tokens: int = 30) -> list[str]:
    """Greedy-decode many prompts at once; returns the answers without the final newline."""
    return batched_decode(model, tok, prompts, max_new_tokens)[0]


def batched_decode(model, tok: CharTokenizer, prompts: list[str], max_new_tokens: int = 30,
                   temperature: float = 0.0, rng: np.random.Generator | None = None):
    """Decode many prompts at once with a fixed (N, context_length) input.

    temperature 0 = greedy; > 0 = sample from softmax(logits / temperature) with `rng`.
    Each row is right-padded. Because of the causal mask, the logits at a
    row's last real position don't depend on the padding after it, so a
    single traced shape serves every step and every prompt length.

    Returns (texts, token_ids, stopped): stopped[i] is True if row i ended
    with the newline terminator rather than running out of tokens.
    """
    if temperature > 0 and rng is None:
        raise ValueError("sampling needs an rng")
    C = model.cfg.context_length
    n = len(prompts)
    buf = np.full((n, C), tok.pad_id, dtype=np.int32)
    lengths = np.zeros(n, dtype=np.int64)
    for i, p in enumerate(prompts):
        ids = tok.encode(p)
        if len(ids) >= C:
            raise ValueError(f"prompt of {len(ids)} tokens leaves no room in context_length={C}")
        buf[i, : len(ids)] = ids
        lengths[i] = len(ids)
    done = np.zeros(n, dtype=bool)
    stopped = np.zeros(n, dtype=bool)
    out = [[] for _ in range(n)]
    newline = tok.stoi[END]
    forward = _forward_fn(model)
    for _ in range(max_new_tokens):
        logits = forward(tf.constant(buf)).numpy().astype(np.float64)  # (N, C, V)
        last = logits[np.arange(n), np.minimum(lengths, C) - 1]       # (N, V): each row's last real position
        last[:, [tok.pad_id, tok.unk_id]] = -np.inf
        if temperature > 0:
            z = last / temperature
            p = np.exp(z - z.max(-1, keepdims=True))
            p /= p.sum(-1, keepdims=True)
            nxt = np.array([rng.choice(p.shape[1], p=row) for row in p])
        else:
            nxt = last.argmax(-1)
        for i in range(n):
            if done[i]:
                continue
            if nxt[i] == newline:
                done[i] = stopped[i] = True
                continue
            if lengths[i] >= C:
                done[i] = True
                continue
            out[i].append(int(nxt[i]))
            buf[i, lengths[i]] = nxt[i]
            lengths[i] += 1
        if done.all():
            break
    return [tok.decode(o) for o in out], out, stopped


def _forward_fn(model):
    """One traced inference function per model, reused across decode calls."""
    fn = getattr(model, "_tinygpt_forward", None)
    if fn is None:
        fn = tf.function(lambda t: model(t, training=False), reduce_retracing=True)
        model._tinygpt_forward = fn
    return fn


def exact_match(model, tok, examples, max_new_tokens: int = 30) -> dict:
    preds = batched_greedy_complete(model, tok, [e["prompt"] for e in examples], max_new_tokens)
    per_task: dict[str, list[bool]] = {}
    for e, p in zip(examples, preds):
        per_task.setdefault(e["task"], []).append(p == e["response"])
    overall = [ok for v in per_task.values() for ok in v]
    return {
        "exact_match": float(np.mean(overall)),
        **{f"exact_match/{t}": float(np.mean(v)) for t, v in sorted(per_task.items())},
        "samples": [{"prompt": e["prompt"], "expected": e["response"], "got": p}
                    for e, p in list(zip(examples, preds))[:4]],
    }

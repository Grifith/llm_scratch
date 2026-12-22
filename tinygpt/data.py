"""From raw text to batches of (input, target) token windows.

Order of operations (it matters):

    raw text --split--> train text / val text      <- split FIRST, on raw characters
    train text --fit--> tokenizer                  <- vocabulary sees training text only
    each split --encode--> token ids
    token ids --window--> (x, y) pairs with y shifted one position left

Splitting before windowing guarantees no validation character ever appears
inside a training window. Overlapping windows (stride < context_length) would
otherwise leak text across the split boundary.

Next-token windows, with context_length = 4 and stride = 1:

    ids:     [ T  h  e     c  a  t ]
    window0: [ T  h  e     c ]          -> x = [T h e _],  y = [h e _ c]
    window1:    [ h  e     c  a ]       -> x = [h e _ c],  y = [e _ c a]

Each window holds context_length + 1 tokens; x drops the last token and y
drops the first, so y[t] is the token that follows x[0..t].
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import tensorflow as tf

from tinygpt.tokenizer import CharTokenizer


def train_val_split(text: str, val_fraction: float) -> tuple[str, str]:
    """Contiguous split: the first (1 - val_fraction) of the text trains, the tail validates."""
    if not 0.0 < val_fraction < 1.0:
        raise ValueError("val_fraction must be strictly between 0 and 1")
    n_val = int(round(len(text) * val_fraction))
    split = len(text) - n_val
    if split <= 0 or n_val <= 0:
        raise ValueError("text is too short for the requested split")
    return text[:split], text[split:]


def split_input_target(window: tf.Tensor) -> tuple[tf.Tensor, tf.Tensor]:
    """(context_length + 1,) -> x: (context_length,), y: (context_length,)."""
    return window[:-1], window[1:]


def num_train_windows(num_tokens: int, context_length: int, stride: int) -> int:
    if num_tokens < context_length + 1:
        return 0
    return (num_tokens - (context_length + 1)) // stride + 1


def make_train_dataset(
    ids: list[int] | np.ndarray,
    context_length: int,
    batch_size: int,
    stride: int = 1,
    shuffle: bool = True,
    repeat: bool = True,
    seed: int | None = None,
) -> tf.data.Dataset:
    """Overlapping windows for training. Yields x, y of shape (batch_size, context_length)."""
    if stride < 1:
        raise ValueError("stride must be >= 1")
    ids_t = tf.constant(np.asarray(ids, dtype=np.int32))
    n_windows = num_train_windows(len(ids), context_length, stride)
    if n_windows < batch_size:
        raise ValueError(
            f"training split yields {n_windows} windows, fewer than batch_size={batch_size}; "
            "use more text, a smaller context_length, a smaller stride or a smaller batch"
        )

    window_len = context_length + 1

    def window_at(i: tf.Tensor) -> tf.Tensor:
        start = tf.cast(i, tf.int32) * stride
        return ids_t[start : start + window_len]

    ds = tf.data.Dataset.range(n_windows)          # window index 0 .. n_windows-1
    if shuffle:
        ds = ds.shuffle(n_windows, seed=seed, reshuffle_each_iteration=True)
    ds = ds.map(window_at, num_parallel_calls=tf.data.AUTOTUNE)
    ds = ds.map(split_input_target, num_parallel_calls=tf.data.AUTOTUNE)
    if repeat:
        ds = ds.repeat()
    # drop_remainder keeps every batch the same shape, so tf.function traces once.
    return ds.batch(batch_size, drop_remainder=True).prefetch(tf.data.AUTOTUNE)


def make_eval_windows(ids: list[int] | np.ndarray, context_length: int, pad_id: int) -> np.ndarray:
    """Non-overlapping windows so every validation token is predicted exactly once.

    Window k covers ids[k*C : k*C + C + 1]. The final window is usually short;
    it is right-padded with pad_id, and those positions are masked out of the
    loss. Right padding is safe here because the causal mask means the real
    positions never attend to the padding that follows them.

    Returns an int32 array of shape (num_windows, context_length + 1).
    """
    ids = np.asarray(ids, dtype=np.int32)
    if len(ids) < 2:
        raise ValueError("validation split needs at least 2 tokens")
    windows = []
    for start in range(0, len(ids) - 1, context_length):  # start <= len-2 => >=1 target
        w = ids[start : start + context_length + 1]
        if len(w) < context_length + 1:
            w = np.concatenate([w, np.full(context_length + 1 - len(w), pad_id, dtype=np.int32)])
        windows.append(w)
    return np.stack(windows)


def make_eval_dataset(
    ids: list[int] | np.ndarray, context_length: int, batch_size: int, pad_id: int
) -> tf.data.Dataset:
    windows = make_eval_windows(ids, context_length, pad_id)
    ds = tf.data.Dataset.from_tensor_slices(windows)
    ds = ds.map(split_input_target, num_parallel_calls=tf.data.AUTOTUNE)
    return ds.batch(batch_size).cache().prefetch(tf.data.AUTOTUNE)


@dataclass
class PreparedData:
    tokenizer: CharTokenizer
    train_ds: tf.data.Dataset
    val_ds: tf.data.Dataset
    stats: dict
    train_eval_ds: tf.data.Dataset  # training text as non-overlapping windows, for dropout-off train loss


def prepare_data(
    text: str,
    val_fraction: float,
    context_length: int,
    batch_size: int,
    stride: int = 1,
    seed: int | None = None,
) -> PreparedData:
    """Run the full raw-text -> tf.data pipeline in the correct order."""
    train_text, val_text = train_val_split(text, val_fraction)
    tokenizer = CharTokenizer.fit(train_text)
    train_ids = tokenizer.encode(train_text)
    val_ids = tokenizer.encode(val_text)

    train_ds = make_train_dataset(
        train_ids, context_length, batch_size, stride=stride, shuffle=True, repeat=True, seed=seed
    )
    val_ds = make_eval_dataset(val_ids, context_length, batch_size, tokenizer.pad_id)
    train_eval_ds = make_eval_dataset(train_ids, context_length, batch_size, tokenizer.pad_id)

    stats = {
        "total_chars": len(text),
        "train_chars": len(train_text),
        "val_chars": len(val_text),
        "vocab_size": tokenizer.vocab_size,
        "train_windows": num_train_windows(len(train_ids), context_length, stride),
        "val_windows": int(make_eval_windows(val_ids, context_length, tokenizer.pad_id).shape[0]),
        "val_target_tokens": len(val_ids) - 1,
        "val_unknown_chars": tokenizer.count_unknown(val_text),
    }
    return PreparedData(tokenizer, train_ds, val_ds, stats, train_eval_ds)

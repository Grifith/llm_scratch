"""A small GPT-style decoder-only transformer in TensorFlow/Keras.

Shape legend used in comments throughout:
    B = batch size
    T = sequence length (<= context_length)
    C = d_model (embedding width)
    H = n_heads
    D = head_dim = C // H
    F = d_ff (feed-forward hidden width)
    V = vocab_size

Data flow:
    token ids (B, T)
      -> token embedding (B, T, C) + position embedding (T, C) -> (B, T, C)
      -> n_layers x TransformerBlock (B, T, C)
      -> final LayerNorm (B, T, C)
      -> lm_head Dense -> logits (B, T, V)

Each block uses the "pre-norm" layout from GPT-2:
    x = x + Attention(LayerNorm(x))
    x = x + FeedForward(LayerNorm(x))
"""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass, fields

import keras
import tensorflow as tf
from keras import layers


@dataclass
class GPTConfig:
    vocab_size: int
    context_length: int = 64
    d_model: int = 128
    n_heads: int = 4
    n_layers: int = 4
    d_ff: int = 0  # 0 means 4 * d_model
    dropout: float = 0.1

    def __post_init__(self) -> None:
        if self.d_ff == 0:
            self.d_ff = 4 * self.d_model
        if self.d_model % self.n_heads != 0:
            raise ValueError(f"d_model={self.d_model} must be divisible by n_heads={self.n_heads}")
        for name in ("vocab_size", "context_length", "d_model", "n_heads", "n_layers", "d_ff"):
            if getattr(self, name) < 1:
                raise ValueError(f"{name} must be >= 1")
        if not 0.0 <= self.dropout < 1.0:
            raise ValueError("dropout must be in [0, 1)")

    @property
    def head_dim(self) -> int:
        return self.d_model // self.n_heads

    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, d: dict) -> "GPTConfig":
        known = {f.name for f in fields(cls)}
        return cls(**{k: v for k, v in d.items() if k in known})


def _init() -> keras.initializers.Initializer:
    # GPT-2 initializes weights from N(0, 0.02). Unseeded Keras initializers
    # draw from the global seed set by keras.utils.set_random_seed.
    return keras.initializers.RandomNormal(mean=0.0, stddev=0.02)


def _linear(units: int, name: str, adapter=None, **kwargs) -> layers.Dense:
    """A Dense layer, or an AdapterDense (LoRA / Delta-LoRA / DoRA) when this
    layer's name is one of the adapter's targets. With adapter=None the model
    is a plain pretraining model."""
    kwargs.setdefault("kernel_initializer", _init())
    if adapter is not None and name in adapter.targets:
        from tinygpt.peft import AdapterDense  # local import avoids a module cycle

        return AdapterDense(units, adapter=adapter, name=name, **kwargs)
    return layers.Dense(units, name=name, **kwargs)


def causal_mask(T: tf.Tensor | int) -> tf.Tensor:
    """(T, T) boolean lower-triangular matrix. mask[i, j] is True when j <= i.

    Row i is the query at position i; it may only look at keys 0..i.
        T=4:  [[1 0 0 0]
               [1 1 0 0]
               [1 1 1 0]
               [1 1 1 1]]
    """
    ones = tf.ones((T, T), dtype=tf.float32)
    return tf.cast(tf.linalg.band_part(ones, -1, 0), tf.bool)


class CausalSelfAttention(layers.Layer):
    """Multi-head scaled dot-product self-attention with a causal mask, written out step by step."""

    def __init__(self, d_model: int, n_heads: int, dropout: float, adapter=None, **kwargs):
        super().__init__(**kwargs)
        self.d_model = d_model
        self.n_heads = n_heads
        self.head_dim = d_model // n_heads
        self.scale = 1.0 / math.sqrt(self.head_dim)
        # One (C -> C) projection each for queries, keys and values. The H heads
        # are slices of the C output features, so there are not H separate layers.
        self.query = _linear(d_model, "query", adapter)
        self.key = _linear(d_model, "key", adapter)
        self.value = _linear(d_model, "value", adapter)
        self.out_proj = _linear(d_model, "out_proj", adapter)
        self.attn_dropout = layers.Dropout(dropout)
        self.resid_dropout = layers.Dropout(dropout)

    def _split_heads(self, x: tf.Tensor, B: tf.Tensor, T: tf.Tensor) -> tf.Tensor:
        # (B, T, C) -> (B, T, H, D) -> (B, H, T, D)
        x = tf.reshape(x, (B, T, self.n_heads, self.head_dim))
        return tf.transpose(x, perm=[0, 2, 1, 3])

    def call(self, x: tf.Tensor, training: bool = False, return_attention: bool = False):
        B, T = tf.shape(x)[0], tf.shape(x)[1]

        q = self._split_heads(self.query(x), B, T)  # (B, H, T, D)
        k = self._split_heads(self.key(x), B, T)    # (B, H, T, D)
        v = self._split_heads(self.value(x), B, T)  # (B, H, T, D)

        # Similarity of every query with every key, per head.
        # (B, H, T, D) @ (B, H, D, T) -> (B, H, T, T); scores[b, h, i, j] = q_i . k_j / sqrt(D)
        scores = tf.matmul(q, k, transpose_b=True) * self.scale

        # Causal mask: position i must not see positions j > i (the future).
        # Masked scores become a large negative number, so softmax gives them ~0 weight.
        mask = causal_mask(T)[tf.newaxis, tf.newaxis, :, :]  # (1, 1, T, T), broadcasts over B and H
        scores = tf.where(mask, scores, tf.constant(-1e9, dtype=scores.dtype))

        # Each row becomes a probability distribution over the allowed keys.
        weights = tf.nn.softmax(scores, axis=-1)            # (B, H, T, T), rows sum to 1
        weights = self.attn_dropout(weights, training=training)

        # Weighted sum of values: (B, H, T, T) @ (B, H, T, D) -> (B, H, T, D)
        context = tf.matmul(weights, v)

        # Merge heads back: (B, H, T, D) -> (B, T, H, D) -> (B, T, C)
        context = tf.transpose(context, perm=[0, 2, 1, 3])
        context = tf.reshape(context, (B, T, self.d_model))

        out = self.resid_dropout(self.out_proj(context), training=training)  # (B, T, C)
        if return_attention:
            return out, weights
        return out


class FeedForward(layers.Layer):
    """Position-wise MLP: (B, T, C) -> (B, T, F) -> GELU -> (B, T, C)."""

    def __init__(self, d_model: int, d_ff: int, dropout: float, adapter=None, **kwargs):
        super().__init__(**kwargs)
        self.fc_in = _linear(d_ff, "fc_in", adapter, activation="gelu")
        self.fc_out = _linear(d_model, "fc_out", adapter)
        self.dropout = layers.Dropout(dropout)

    def call(self, x: tf.Tensor, training: bool = False) -> tf.Tensor:
        return self.dropout(self.fc_out(self.fc_in(x)), training=training)


class TransformerBlock(layers.Layer):
    """Pre-norm transformer block with two residual connections."""

    def __init__(self, cfg: GPTConfig, adapter=None, **kwargs):
        super().__init__(**kwargs)
        self.ln_1 = layers.LayerNormalization(epsilon=1e-5, name="ln_1")
        self.attn = CausalSelfAttention(cfg.d_model, cfg.n_heads, cfg.dropout, adapter, name="attn")
        self.ln_2 = layers.LayerNormalization(epsilon=1e-5, name="ln_2")
        self.ffn = FeedForward(cfg.d_model, cfg.d_ff, cfg.dropout, adapter, name="ffn")

    def call(self, x: tf.Tensor, training: bool = False, return_attention: bool = False):
        attn_out, weights = self.attn(self.ln_1(x), training=training, return_attention=True)
        x = x + attn_out                                   # residual 1: (B, T, C)
        x = x + self.ffn(self.ln_2(x), training=training)  # residual 2: (B, T, C)
        if return_attention:
            return x, weights
        return x


class GPTModel(keras.Model):
    """Decoder-only language model: token ids (B, T) -> next-token logits (B, T, V)."""

    def __init__(self, cfg: GPTConfig, adapter=None, **kwargs):
        super().__init__(name=kwargs.pop("name", "tiny_gpt"), **kwargs)
        self.cfg = cfg
        self.adapter = adapter  # tinygpt.peft.AdapterConfig or None
        self.token_embedding = layers.Embedding(
            cfg.vocab_size, cfg.d_model, embeddings_initializer=_init(), name="token_embedding"
        )
        # Learned absolute positions: one vector per index 0..context_length-1.
        self.position_embedding = layers.Embedding(
            cfg.context_length, cfg.d_model, embeddings_initializer=_init(), name="position_embedding"
        )
        self.embed_dropout = layers.Dropout(cfg.dropout)
        self.blocks = [TransformerBlock(cfg, adapter, name=f"block_{i}") for i in range(cfg.n_layers)]
        self.final_norm = layers.LayerNormalization(epsilon=1e-5, name="final_norm")
        self.lm_head = layers.Dense(
            cfg.vocab_size, use_bias=False, kernel_initializer=_init(), name="lm_head"
        )

    def call(self, token_ids: tf.Tensor, training: bool = False, return_attention: bool = False,
             return_hidden: bool = False):
        T = tf.shape(token_ids)[1]
        tf.debugging.assert_less_equal(
            T, self.cfg.context_length, message="sequence longer than context_length"
        )
        tok = self.token_embedding(token_ids)          # (B, T, C)
        pos = self.position_embedding(tf.range(T))     # (T, C), broadcast over B
        x = self.embed_dropout(tok + pos, training=training)

        attentions = []
        for block in self.blocks:
            x, w = block(x, training=training, return_attention=True)
            attentions.append(w)                       # each (B, H, T, T)

        hidden = self.final_norm(x)                    # (B, T, C)
        logits = self.lm_head(hidden)                  # (B, T, V)
        if return_hidden:                              # used by the reward model's scalar head
            return logits, hidden
        if return_attention:
            return logits, attentions
        return logits


def build_model(cfg: GPTConfig, adapter=None) -> GPTModel:
    """Create the model and run one dummy forward pass so all weights exist."""
    model = GPTModel(cfg, adapter)
    model(tf.zeros((1, cfg.context_length), dtype=tf.int32), training=False)
    return model


def linear_layers(model: GPTModel):
    """Yield (path_prefix, layer) for every projection inside the transformer blocks."""
    for i, b in enumerate(model.blocks):
        for name in ("query", "key", "value", "out_proj"):
            yield f"block_{i}/attn/{name}", getattr(b.attn, name)
        for name in ("fc_in", "fc_out"):
            yield f"block_{i}/ffn/{name}", getattr(b.ffn, name)


def parameter_breakdown(model: GPTModel) -> dict[str, int]:
    """Parameter count per top-level component (model must be built)."""
    parts = {
        "token_embedding": model.token_embedding.count_params(),
        "position_embedding": model.position_embedding.count_params(),
        "transformer_blocks": sum(b.count_params() for b in model.blocks),
        "final_norm": model.final_norm.count_params(),
        "lm_head": model.lm_head.count_params(),
    }
    parts["total"] = sum(parts.values())
    assert parts["total"] == model.count_params()
    return parts

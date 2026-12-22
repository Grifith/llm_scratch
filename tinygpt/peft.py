"""Parameter-efficient fine-tuning: LoRA, Delta-LoRA and DoRA, written out by hand.

Keras 3 Dense stores its weight as kernel W with shape (in, out) and computes
y = x @ W + b. Every method below keeps the pretrained W and adds a rank-r
update built from two small matrices:

    A: (in, r)   initialized with He/Kaiming uniform
    B: (r, out)  initialized with zeros, so A @ B = 0 and training starts
                 from exactly the pretrained model
    scale = alpha / r

LoRA (Hu et al., 2021, arXiv:2106.09685)
    y = x @ W + scale * (dropout(x) @ A @ B) + b
    W frozen; only A and B are trained: r * (in + out) parameters instead of in * out.

Delta-LoRA (Zi et al., 2023, arXiv:2309.02411, Algorithm 1)
    Same forward pass as LoRA but with no dropout in the low-rank branch.
    After each optimizer step t > K, the frozen W also moves:
        W <- W + ratio * scale * (A_new @ B_new - A_old @ B_old)
    W gets no gradient and no optimizer state, so memory matches LoRA. The
    paper removes dropout so that the gradient of A @ B matches the gradient W
    would have had, which makes this delta a reasonable update for W.

DoRA (Liu et al., 2024, arXiv:2402.09353, Eq. 5)
    Split the weight into a magnitude and a direction, and use LoRA for the direction:
        V' = W + scale * (A @ B)
        W' = m * V' / ||V'||          (one norm per output unit)
        y  = x @ W' + b
    m (out,) starts at ||W|| so W' = W at step 0. Following the paper (sec. 4.3),
    ||V'|| is treated as a constant in backprop to save memory. The paper calls
    the norm "column-wise". The official NVlabs code and HF PEFT take one norm
    per output unit; with a Keras (in, out) kernel that is axis 0.

All three merge back into a single plain kernel after training, so inference
costs nothing extra.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass

import keras
import numpy as np
import tensorflow as tf
from keras import layers, ops

METHODS = ("full", "freeze", "lora", "delta_lora", "dora")
ADAPTER_METHODS = ("lora", "delta_lora", "dora")
ALL_TARGETS = ("query", "key", "value", "out_proj", "fc_in", "fc_out")
ADAPTER_VAR_NAMES = ("lora_A", "lora_B", "magnitude")


@dataclass
class AdapterConfig:
    method: str = "lora"
    rank: int = 4
    alpha: float = 8.0
    dropout: float = 0.0
    targets: tuple = ("query", "value")
    delta_ratio: float = 2.0       # Delta-LoRA lambda (paper uses 2 or 0.5)
    delta_start_step: int = 0      # Delta-LoRA K: update W only for steps t > K

    def __post_init__(self) -> None:
        self.targets = tuple(self.targets)
        if self.method not in ADAPTER_METHODS:
            raise ValueError(f"adapter method must be one of {ADAPTER_METHODS}")
        if self.rank < 1:
            raise ValueError("rank must be >= 1")
        unknown = set(self.targets) - set(ALL_TARGETS)
        if unknown or not self.targets:
            raise ValueError(f"targets must be a non-empty subset of {ALL_TARGETS}, got {self.targets}")
        if self.method == "delta_lora" and self.dropout > 0:
            raise ValueError("Delta-LoRA removes dropout from the low-rank branch; use dropout=0")
        if self.method == "dora" and self.dropout > 0:
            raise ValueError("this DoRA implementation merges the weight before the matmul, so it has no input dropout")

    @property
    def scale(self) -> float:
        return self.alpha / self.rank

    def to_dict(self) -> dict:
        return asdict(self) | {"targets": list(self.targets)}


class AdapterDense(layers.Dense):
    """A Dense layer with a frozen pretrained kernel plus a trainable low-rank adapter.

    Variable paths for kernel/bias stay the same as in a plain Dense layer
    (".../attn/query/kernel"), so pretrained weights copy over by path.
    """

    def __init__(self, units: int, adapter: AdapterConfig, **kwargs):
        super().__init__(units, **kwargs)
        self.adapter = adapter
        self.lora_dropout = layers.Dropout(adapter.dropout)

    def build(self, input_shape) -> None:
        super().build(input_shape)               # creates kernel (in, out) and bias (out,)
        in_dim, r = int(input_shape[-1]), self.adapter.rank
        self.lora_A = self.add_weight(name="lora_A", shape=(in_dim, r),
                                      initializer=keras.initializers.HeUniform())
        self.lora_B = self.add_weight(name="lora_B", shape=(r, self.units), initializer="zeros")
        if self.adapter.method == "dora":
            # Overwritten with ||W|| by init_from_pretrained() once the real weights are loaded.
            self.magnitude = self.add_weight(name="magnitude", shape=(self.units,), initializer="ones")

    def delta_kernel(self) -> tf.Tensor:
        """scale * A @ B: (in, r) @ (r, out) -> (in, out), the low-rank weight update."""
        return self.adapter.scale * ops.matmul(self.lora_A, self.lora_B)

    def merged_kernel(self) -> tf.Tensor:
        """The single (in, out) kernel this layer is equivalent to."""
        v = self.kernel + self.delta_kernel()
        if self.adapter.method != "dora":
            return v
        norm = ops.stop_gradient(ops.norm(v, axis=0, keepdims=True))  # (1, out): per output unit
        return self.magnitude * (v / norm)

    def init_from_pretrained(self) -> None:
        if self.adapter.method == "dora":
            self.magnitude.assign(ops.norm(self.kernel, axis=0))

    def call(self, inputs, training=None):
        if self.adapter.method == "dora":
            z = ops.matmul(inputs, self.merged_kernel())                   # (B, T, out)
        else:
            z = ops.matmul(inputs, self.kernel)                            # frozen path (B, T, out)
            x = self.lora_dropout(inputs, training=training)
            low_rank = ops.matmul(ops.matmul(x, self.lora_A), self.lora_B)  # (B,T,in)->(B,T,r)->(B,T,out)
            z = z + self.adapter.scale * low_rank
        if self.use_bias:
            z = z + self.bias
        return self.activation(z)  # pre-activation update: matters for fc_in (GELU)


def adapter_layers(model) -> list[AdapterDense]:
    from tinygpt.model import linear_layers

    return [layer for _, layer in linear_layers(model) if isinstance(layer, AdapterDense)]


def copy_pretrained_weights(base, target) -> None:
    """Copy every base variable into the variable with the same path in target."""
    dst = {v.path: v for v in target.weights}
    for v in base.weights:
        if v.path not in dst:
            raise KeyError(f"fine-tuning model has no variable {v.path}")
        dst[v.path].assign(v)
    for layer in adapter_layers(target):
        layer.init_from_pretrained()


def configure_trainable(model, method: str, trainable_blocks: int = 1) -> None:
    """Choose which variables the optimizer may update.

    full       everything
    freeze     the last `trainable_blocks` blocks + final_norm + lm_head; embeddings and earlier blocks frozen
    adapters   only lora_A / lora_B / magnitude; every pretrained weight frozen
    """
    if method not in METHODS:
        raise ValueError(f"method must be one of {METHODS}")
    n = model.cfg.n_layers
    keep_blocks = {f"block_{i}" for i in range(max(0, n - trainable_blocks), n)}
    for v in model.weights:
        parts = v.path.split("/")
        if method == "full":
            v.trainable = True
        elif method == "freeze":
            v.trainable = parts[1] in keep_blocks | {"final_norm", "lm_head"}
        else:
            v.trainable = parts[-1] in ADAPTER_VAR_NAMES


def build_finetune_model(base, method: str, adapter: AdapterConfig | None = None,
                         trainable_blocks: int = 1, dropout: float | None = None):
    """Rebuild the base architecture (with adapters if needed), copy pretrained weights, freeze."""
    from dataclasses import replace

    from tinygpt.model import build_model

    if method in ADAPTER_METHODS:
        if adapter is None or adapter.method != method:
            raise ValueError("adapter methods need a matching AdapterConfig")
    else:
        adapter = None
    cfg = base.cfg if dropout is None else replace(base.cfg, dropout=dropout)
    model = build_model(cfg, adapter)
    copy_pretrained_weights(base, model)
    configure_trainable(model, method, trainable_blocks)
    return model


def merge_adapters(model):
    """Return a plain GPTModel whose kernels include the adapters: identical outputs, no adapters."""
    from tinygpt.model import build_model

    merged = {layer.kernel.path: layer.merged_kernel() for layer in adapter_layers(model)}
    plain = build_model(model.cfg)
    src = {v.path: v for v in model.weights}
    for v in plain.weights:
        v.assign(merged.get(v.path, src[v.path]))
    return plain


class DeltaLoRAUpdate:
    """Delta-LoRA's extra step: after the optimizer updates A and B, move W by the change in A @ B."""

    def __init__(self, model):
        self.layers = [l for l in adapter_layers(model) if l.adapter.method == "delta_lora"]
        if not self.layers:
            raise ValueError("model has no delta_lora layers")
        cfg = self.layers[0].adapter
        self.factor = cfg.delta_ratio * cfg.scale  # lambda * alpha / r
        self.start_step = cfg.delta_start_step

    def before(self) -> list[tf.Tensor]:
        return [ops.matmul(l.lora_A, l.lora_B) for l in self.layers]  # A_t @ B_t

    def after(self, old_products: list[tf.Tensor], step: tf.Tensor) -> None:
        gate = tf.cast(step > self.start_step, tf.float32)  # Algorithm 1: "if t > K"
        for layer, old in zip(self.layers, old_products):
            new = ops.matmul(layer.lora_A, layer.lora_B)    # A_{t+1} @ B_{t+1}
            layer.kernel.assign_add(gate * self.factor * (new - old))


def changed_variables(base, tuned) -> dict[str, np.ndarray]:
    """Variables that differ from the pretrained model: what you must store to ship the fine-tune."""
    base_vals = {v.path: v.numpy() for v in base.weights}
    out = {}
    for v in tuned.weights:
        val = v.numpy()
        if v.path not in base_vals or not np.array_equal(val, base_vals[v.path]):
            out[v.path] = val
    return out


def count_trainable(model) -> int:
    return int(sum(np.prod(v.shape) for v in model.trainable_variables))

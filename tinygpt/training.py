"""Loss, optimization step and evaluation shared by the train and overfit commands."""

from __future__ import annotations

import math

import keras
import tensorflow as tf


def set_seed(seed: int, deterministic: bool = False) -> None:
    """Seed Python, NumPy, TensorFlow and Keras. `deterministic` also forces
    deterministic TF kernels (slower, but makes reruns match bit-for-bit)."""
    keras.utils.set_random_seed(seed)
    if deterministic:
        tf.config.experimental.enable_op_determinism()


def masked_token_loss(targets: tf.Tensor, logits: tf.Tensor, pad_id: int) -> tuple[tf.Tensor, tf.Tensor]:
    """Sum of per-token cross-entropy over non-padding targets, and how many there were.

    targets: (B, T) int ids
    logits:  (B, T, V) unnormalized scores
    returns: (loss_sum scalar, token_count scalar)

    Returning the sum and count, not a mean, lets evaluation compute an exact
    token-weighted mean across batches of different sizes or padding amounts.
    """
    per_token = tf.nn.sparse_softmax_cross_entropy_with_logits(labels=targets, logits=logits)  # (B, T)
    mask = tf.cast(tf.not_equal(targets, pad_id), per_token.dtype)                            # (B, T)
    return tf.reduce_sum(per_token * mask), tf.reduce_sum(mask)


def make_train_step(model: keras.Model, optimizer: keras.optimizers.Optimizer, pad_id: int,
                    post_update=None):
    """One gradient update on a batch. Returns the mean token loss and the gradient norm.

    Only model.trainable_variables get gradients, so freezing a variable
    (variable.trainable = False) is all that partial fine-tuning or LoRA needs.
    `post_update` (e.g. peft.DeltaLoRAUpdate) can change weights after the
    optimizer step, outside of backprop.
    """

    @tf.function
    def train_step(x: tf.Tensor, y: tf.Tensor) -> tuple[tf.Tensor, tf.Tensor]:
        step = tf.identity(optimizer.iterations)            # index t of this update (0-based)
        before = post_update.before() if post_update is not None else None
        with tf.GradientTape() as tape:
            logits = model(x, training=True)                 # (B, T, V)
            loss_sum, n = masked_token_loss(y, logits, pad_id)
            loss = loss_sum / n
        grads = tape.gradient(loss, model.trainable_variables)
        grad_norm = tf.linalg.global_norm(grads)  # norm before clipping, for monitoring
        optimizer.apply_gradients(zip(grads, model.trainable_variables))
        if post_update is not None:
            post_update.after(before, step)
        return loss, grad_norm

    return train_step


def make_eval_step(model: keras.Model, pad_id: int):
    @tf.function(reduce_retracing=True)
    def eval_step(x: tf.Tensor, y: tf.Tensor) -> tuple[tf.Tensor, tf.Tensor]:
        logits = model(x, training=False)
        return masked_token_loss(y, logits, pad_id)

    return eval_step


def evaluate(eval_step, dataset: tf.data.Dataset, max_batches: int | None = None) -> dict:
    """Mean cross-entropy over all non-padding target tokens, and perplexity = exp(that mean).

    Perplexity reads as "the model is as unsure as a uniform choice among this
    many tokens". A model that knows nothing scores about vocab_size.
    """
    total_loss, total_tokens = 0.0, 0.0
    for i, (x, y) in enumerate(dataset):
        if max_batches is not None and i >= max_batches:
            break
        loss_sum, n = eval_step(x, y)
        total_loss += float(loss_sum)
        total_tokens += float(n)
    if total_tokens == 0:
        raise ValueError("evaluation saw no target tokens")
    mean_loss = total_loss / total_tokens
    return {"loss": mean_loss, "perplexity": math.exp(mean_loss), "tokens": int(total_tokens)}


def make_optimizer(
    learning_rate: float, max_steps: int, warmup_steps: int, weight_decay: float, grad_clip: float
) -> tuple[keras.optimizers.Optimizer, keras.optimizers.schedules.LearningRateSchedule]:
    """AdamW with linear warmup then cosine decay to 10% of the peak learning rate."""
    warmup_steps = max(0, min(warmup_steps, max_steps - 1))
    decay_steps = max(1, max_steps - warmup_steps)
    if warmup_steps > 0:
        schedule = keras.optimizers.schedules.CosineDecay(
            initial_learning_rate=0.0,
            decay_steps=decay_steps,
            alpha=0.1,
            warmup_target=learning_rate,
            warmup_steps=warmup_steps,
        )
    else:
        schedule = keras.optimizers.schedules.CosineDecay(
            initial_learning_rate=learning_rate, decay_steps=decay_steps, alpha=0.1
        )
    optimizer = keras.optimizers.AdamW(
        learning_rate=schedule,
        weight_decay=weight_decay,
        beta_1=0.9,
        beta_2=0.95,
        clipnorm=grad_clip if grad_clip > 0 else None,
    )
    # Common practice: no weight decay on LayerNorm parameters, biases or embeddings.
    optimizer.exclude_from_weight_decay(var_names=["gamma", "beta", "bias", "embeddings", "magnitude"])
    return optimizer, schedule

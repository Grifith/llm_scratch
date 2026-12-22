import numpy as np
import tensorflow as tf

from tinygpt.model import GPTConfig, build_model, causal_mask, parameter_breakdown
from tinygpt.training import masked_token_loss

CFG = GPTConfig(vocab_size=20, context_length=12, d_model=32, n_heads=4, n_layers=2, dropout=0.0)


def test_output_and_attention_shapes():
    model = build_model(CFG)
    x = tf.random.uniform((3, 10), 0, CFG.vocab_size, dtype=tf.int32)
    logits, attentions = model(x, return_attention=True)
    assert logits.shape == (3, 10, CFG.vocab_size)             # (B, T, V)
    assert len(attentions) == CFG.n_layers
    assert attentions[0].shape == (3, CFG.n_heads, 10, 10)     # (B, H, T, T)


def test_causal_mask_matrix():
    m = causal_mask(4).numpy()
    np.testing.assert_array_equal(m, np.tril(np.ones((4, 4), dtype=bool)))


def test_attention_weights_are_zero_on_future_positions():
    model = build_model(CFG)
    x = tf.random.uniform((2, CFG.context_length), 0, CFG.vocab_size, dtype=tf.int32)
    _, attentions = model(x, return_attention=True)
    T = CFG.context_length
    future = ~np.tril(np.ones((T, T), dtype=bool))
    for w in attentions:
        w = w.numpy()
        assert np.all(w[..., future] < 1e-6)                 # nothing flows from the future
        np.testing.assert_allclose(w.sum(-1), 1.0, atol=1e-5)  # rows are distributions


def test_changing_future_tokens_does_not_change_past_logits():
    model = build_model(CFG)
    rng = np.random.default_rng(0)
    a = rng.integers(2, CFG.vocab_size, size=(1, CFG.context_length)).astype(np.int32)
    b = a.copy()
    cut = 5
    b[0, cut:] = rng.integers(2, CFG.vocab_size, size=CFG.context_length - cut)  # rewrite the future
    la, lb = model(a).numpy(), model(b).numpy()
    np.testing.assert_allclose(la[0, :cut], lb[0, :cut], atol=1e-5)  # positions < cut unchanged
    assert not np.allclose(la[0, cut:], lb[0, cut:])                 # later positions do change


def test_parameter_count_matches_formula():
    model = build_model(CFG)
    C, V, F, L, T = CFG.d_model, CFG.vocab_size, CFG.d_ff, CFG.n_layers, CFG.context_length
    per_block = 4 * (C * C + C) + (C * F + F) + (F * C + C) + 2 * 2 * C  # attn, ffn, 2 layernorms
    expected = V * C + T * C + L * per_block + 2 * C + C * V
    assert parameter_breakdown(model)["total"] == expected == model.count_params()


def test_masked_loss_ignores_padding():
    logits = tf.random.normal((1, 4, 6))
    y_full = tf.constant([[2, 3, 4, 5]])
    y_pad = tf.constant([[2, 3, 0, 0]])  # pad id 0 in the last two positions
    s_full, n_full = masked_token_loss(y_full, logits, pad_id=0)
    s_pad, n_pad = masked_token_loss(y_pad, logits, pad_id=0)
    assert float(n_full) == 4 and float(n_pad) == 2
    per_tok = tf.nn.sparse_softmax_cross_entropy_with_logits(labels=y_full, logits=logits)[0]
    np.testing.assert_allclose(float(s_pad), float(per_tok[0] + per_tok[1]), rtol=1e-6)

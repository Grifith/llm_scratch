import json
import math
from pathlib import Path

import numpy as np
import tensorflow as tf

from tinygpt.checkpoint import CONFIG_FILE, load_checkpoint, save_checkpoint
from tinygpt.data import make_eval_dataset
from tinygpt.generate import generate
from tinygpt.model import GPTConfig, build_model
from tinygpt.overfit import run_overfit
from tinygpt.tokenizer import CharTokenizer
from tinygpt.training import evaluate, make_eval_step

TEXT = "the quick brown fox jumps over the lazy dog. " * 40


def _model_and_tokenizer():
    tok = CharTokenizer.fit(TEXT)
    cfg = GPTConfig(tok.vocab_size, context_length=16, d_model=32, n_heads=2, n_layers=2, dropout=0.1)
    return build_model(cfg), tok


def test_checkpoint_reload_gives_identical_outputs(tmp_path):
    model, tok = _model_and_tokenizer()
    # Change the weights away from init so the test can't pass by re-initializing.
    for v in model.trainable_variables:
        v.assign(v + tf.random.normal(v.shape, stddev=0.01))
    save_checkpoint(tmp_path, model, tok, {"training": {"note": "test"}})

    loaded, loaded_tok, meta = load_checkpoint(tmp_path)
    assert loaded_tok == tok
    assert loaded.cfg == model.cfg
    assert meta["training"]["note"] == "test"
    x = tf.constant([tok.encode(TEXT[:16])])
    np.testing.assert_allclose(model(x).numpy(), loaded(x).numpy(), atol=1e-6)
    # Greedy generation is deterministic, so both models must produce the same text.
    assert generate(model, tok, "the ", 30) == generate(loaded, loaded_tok, "the ", 30)

    saved = json.loads((tmp_path / CONFIG_FILE).read_text())
    assert saved["model"]["d_ff"] == 4 * 32


def test_untrained_perplexity_is_near_vocab_size():
    model, tok = _model_and_tokenizer()
    ds = make_eval_dataset(tok.encode(TEXT), 16, batch_size=8, pad_id=tok.pad_id)
    res = evaluate(make_eval_step(model, tok.pad_id), ds)
    assert res["tokens"] == len(TEXT) - 1                         # every target counted once, no padding
    assert math.isclose(res["perplexity"], math.exp(res["loss"]))
    assert 0.7 * tok.vocab_size < res["perplexity"] < 1.3 * tok.vocab_size


def test_seeded_sampling_is_reproducible():
    model, tok = _model_and_tokenizer()
    a = generate(model, tok, "the ", 40, strategy="sample", seed=3)
    b = generate(model, tok, "the ", 40, strategy="sample", seed=3)
    c = generate(model, tok, "the ", 40, strategy="sample", seed=4)
    assert a == b
    assert a != c


def test_can_overfit_a_single_batch():
    text = (Path(__file__).resolve().parent.parent / "data" / "tiny_fables.txt").read_text(encoding="utf-8")
    r = run_overfit(text, context_length=16, batch_size=4, d_model=32, n_layers=1,
                    steps=150, learning_rate=5e-3, verbose=False)
    assert r["first_step_loss"] > 0.8 * r["uniform_loss"]
    assert r["final_loss"] < 0.1
    # Not 1.0: identical short prefixes with different next chars can't all be right.
    assert r["final_token_accuracy"] >= r["best_achievable_accuracy"] - 1e-9


def test_best_achievable_accuracy_detects_ambiguous_prefixes():
    from tinygpt.overfit import best_achievable_accuracy
    x = np.array([[5, 6], [5, 7]])   # both windows start with token 5 ...
    y = np.array([[6, 8], [7, 9]])   # ... followed by different tokens at t=0
    assert best_achievable_accuracy(x, y) == 3 / 4


def test_train_cli_end_to_end(tmp_path):
    from tinygpt import train
    out = tmp_path / "run"
    summary = train.main([
        "--out-dir", str(out), "--max-steps", "20", "--eval-interval", "10", "--warmup-steps", "5",
        "--context-length", "16", "--d-model", "32", "--n-heads", "2", "--n-layers", "1", "--batch-size", "8",
    ])
    model, tok, meta = load_checkpoint(out)
    assert meta["training"]["checkpoint"]["step"] == summary["best_step"]
    assert meta["training"]["summary"]["parameters"] == model.count_params()
    assert summary["final_val_loss"] < math.log(tok.vocab_size)  # it learned something
    assert (out / "metrics.jsonl").read_text().count("\n") == 3  # step 0, 10, 20

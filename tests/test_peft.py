import numpy as np
import pytest
import tensorflow as tf

from tinygpt.model import GPTConfig, build_model, linear_layers
from tinygpt.peft import (ADAPTER_METHODS, AdapterConfig, DeltaLoRAUpdate, adapter_layers,
                          build_finetune_model, changed_variables, count_trainable, merge_adapters)
from tinygpt.training import make_optimizer, make_train_step

CFG = GPTConfig(vocab_size=20, context_length=12, d_model=32, n_heads=4, n_layers=2, dropout=0.0)
TARGETS = ("query", "value", "fc_in")  # fc_in has a GELU, so it checks the pre-activation update


@pytest.fixture
def base():
    return build_model(CFG)


@pytest.fixture
def batch():
    x = tf.random.uniform((4, 12), 0, 20, dtype=tf.int32)
    y = tf.random.uniform((4, 12), 2, 20, dtype=tf.int32)
    return x, y


def _adapter(method, **kw):
    kw.setdefault("delta_start_step", -1)  # Delta-LoRA active from the first step
    return AdapterConfig(method=method, rank=2, alpha=4.0, targets=TARGETS, **kw)


def _train(model, batch, steps=3, lr=1e-2, post=None):
    opt, _ = make_optimizer(lr, steps, 0, 0.0, 0.0)
    step = make_train_step(model, opt, pad_id=0, post_update=post)
    for _ in range(steps):
        step(*batch)


@pytest.mark.parametrize("method", ADAPTER_METHODS)
def test_adapter_starts_identical_to_base(base, batch, method):
    ft = build_finetune_model(base, method, _adapter(method))
    np.testing.assert_allclose(base(batch[0]).numpy(), ft(batch[0]).numpy(), atol=1e-6)


@pytest.mark.parametrize("method,extra", [("lora", 0), ("delta_lora", 0), ("dora", 1)])
def test_only_adapter_parameters_are_trainable(base, method, extra):
    ft = build_finetune_model(base, method, _adapter(method))
    C, F, r = CFG.d_model, CFG.d_ff, 2
    per_block = r * (C + C) * 2 + r * (C + F)          # query, value: C->C; fc_in: C->F
    per_block += extra * (C + C + F)                   # DoRA: one magnitude per output unit
    assert count_trainable(ft) == CFG.n_layers * per_block
    names = {v.path.split("/")[-1] for v in ft.trainable_variables}
    assert names <= {"lora_A", "lora_B", "magnitude"}


def test_lora_leaves_pretrained_weights_bit_identical(base, batch):
    ft = build_finetune_model(base, "lora", _adapter("lora"))
    _train(ft, batch)
    changed = changed_variables(base, ft)
    assert changed, "adapters should have moved"
    assert {k.split("/")[-1] for k in changed} == {"lora_A", "lora_B"}


def test_delta_lora_moves_W_by_lambda_scale_delta_AB(base, batch):
    a = _adapter("delta_lora", delta_ratio=2.0)
    ft = build_finetune_model(base, "delta_lora", a)
    post = DeltaLoRAUpdate(ft)
    layers = adapter_layers(ft)
    W0 = [l.kernel.numpy().copy() for l in layers]
    AB0 = [(l.lora_A.numpy() @ l.lora_B.numpy()) for l in layers]
    _train(ft, batch, steps=1, post=post)
    for l, w0, ab0 in zip(layers, W0, AB0):
        ab1 = l.lora_A.numpy() @ l.lora_B.numpy()
        expected = w0 + a.delta_ratio * a.scale * (ab1 - ab0)
        np.testing.assert_allclose(l.kernel.numpy(), expected, atol=1e-6)
        assert not np.allclose(ab1, ab0)


def test_delta_lora_waits_for_start_step(base, batch):
    ft = build_finetune_model(base, "delta_lora", _adapter("delta_lora", delta_start_step=5))
    W0 = [l.kernel.numpy().copy() for l in adapter_layers(ft)]
    _train(ft, batch, steps=3, post=DeltaLoRAUpdate(ft))  # steps t=0,1,2 <= K=5
    for l, w0 in zip(adapter_layers(ft), W0):
        np.testing.assert_array_equal(l.kernel.numpy(), w0)


@pytest.mark.parametrize("method", ADAPTER_METHODS)
def test_merged_model_matches_adapter_model(base, batch, method):
    ft = build_finetune_model(base, method, _adapter(method))
    post = DeltaLoRAUpdate(ft) if method == "delta_lora" else None
    _train(ft, batch, post=post)
    plain = merge_adapters(ft)
    assert not adapter_layers(plain)
    np.testing.assert_allclose(ft(batch[0]).numpy(), plain(batch[0]).numpy(), atol=1e-5)


def test_dora_column_norms_equal_magnitude(base, batch):
    ft = build_finetune_model(base, "dora", _adapter("dora"))
    _train(ft, batch)
    for l in adapter_layers(ft):
        norms = np.linalg.norm(l.merged_kernel().numpy(), axis=0)  # one per output unit
        np.testing.assert_allclose(norms, l.magnitude.numpy(), rtol=1e-5)


def test_freeze_trains_only_last_block_and_head(base):
    ft = build_finetune_model(base, "freeze", trainable_blocks=1)
    tops = {v.path.split("/")[1] for v in ft.trainable_variables}
    assert tops == {"block_1", "final_norm", "lm_head"}


def test_full_finetune_trains_everything(base):
    ft = build_finetune_model(base, "full")
    assert count_trainable(ft) == base.count_params()


def test_base_model_has_no_adapters(base):
    assert all(type(l).__name__ == "Dense" for _, l in linear_layers(base))


def test_invalid_configs_raise():
    with pytest.raises(ValueError):
        AdapterConfig(method="delta_lora", dropout=0.1)
    with pytest.raises(ValueError):
        AdapterConfig(method="lora", targets=("nope",))


def test_finetune_cli_end_to_end(tmp_path):
    """Pretrain a tiny base, fine-tune it with each task, reload the merged checkpoint, generate."""
    from tinygpt import finetune, train
    from tinygpt.checkpoint import load_checkpoint
    from tinygpt.generate import generate

    base_dir = tmp_path / "base"
    train.main(["--out-dir", str(base_dir), "--max-steps", "20", "--eval-interval", "10",
                "--context-length", "64", "--d-model", "32", "--n-heads", "2", "--n-layers", "1",
                "--batch-size", "8", "--warmup-steps", "2"])
    for task, method in [("style", "delta_lora"), ("instruct", "dora")]:
        out = tmp_path / f"{task}_{method}"
        s = finetune.run(["--base", str(base_dir), "--task", task, "--method", method, "--steps", "10",
                          "--eval-interval", "5", "--n-train", "64", "--n-val", "8", "--batch-size", "8",
                          "--delta-start", "2", "--out-dir", str(out), "--quiet"])
        assert s["best"]["target_val_loss"] < s["before"]["target_val_loss"]
        model, tok, meta = load_checkpoint(out)                 # plain, merged checkpoint
        assert not adapter_layers(model)
        assert meta["finetune"]["method"] == method
        assert (out / "finetune_delta.npz").stat().st_size > 0
        assert len(generate(model, tok, "The ", 10)) == 14

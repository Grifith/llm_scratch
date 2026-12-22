import random

import numpy as np
import pytest
import tensorflow as tf

from tinygpt.dpo import encode_pairs, sequence_logprob
from tinygpt.grpo import group_advantages, make_grpo_update
from tinygpt.instruct import batched_decode, format_prompt
from tinygpt.model import GPTConfig, build_model
from tinygpt.peft import build_finetune_model
from tinygpt.rewards import (CORRUPTIONS, bradley_terry_loss, build_reward_model, corrupt, encode_for_scoring,
                             make_preference_pairs, rule_reward)
from tinygpt.rl import build_rl_batch, kl_estimate, make_logprob_fn
from tinygpt.tokenizer import CharTokenizer
from tinygpt.training import make_optimizer

TOK = CharTokenizer.fit("abcdefghijklmnopqrstuvwxyz ;\nRLAepatnswr")
CFG = GPTConfig(TOK.vocab_size, context_length=48, d_model=32, n_heads=2, n_layers=1, dropout=0.0)
WORDS = ["old", "fox", "hen", "sun", "red", "sea"]


# ---------------------------------------------------------------- rewards

def test_rule_reward_values():
    assert rule_reward("old fox", "old fox") == 1.0
    near, far = rule_reward("old fx", "old fox"), rule_reward("zzz", "old fox")
    assert 0 == far < near < 0.5                                     # partial credit is graded; no overlap = 0
    assert rule_reward("old fox", "old fox", stopped=False) == pytest.approx(0.8)


@pytest.mark.parametrize("kind", CORRUPTIONS)
def test_corruptions_never_return_the_answer(kind):
    rng = random.Random(0)
    for _ in range(20):
        bad, k = corrupt("old red fox", WORDS, rng, kind)
        assert bad != "old red fox" and bad.strip()


def test_preference_pairs_fit_the_context():
    ex = [{"prompt": format_prompt("Repeat", "old red fox"), "response": "old red fox", "task": "Repeat"}] * 30
    for p in make_preference_pairs(ex, WORDS, seed=1, per_example=3, max_len=CFG.context_length + 1):
        assert len(p["prompt"] + p["rejected"] + "\n") <= CFG.context_length + 1
        assert p["chosen"] != p["rejected"]


# ---------------------------------------------------------------- reward model

def test_reward_model_copies_backbone_and_scores_last_token():
    lm = build_model(CFG)
    rm = build_reward_model(CFG, init_from=lm)
    x = tf.constant([TOK.encode("old fox") + [0] * 41])
    np.testing.assert_allclose(rm.backbone(x).numpy(), lm(x).numpy(), atol=1e-6)
    ids, last = encode_for_scoring(TOK, ["ab", "abcd"], ["c", "e"], CFG.context_length)
    assert list(last) == [3, 5]                                      # "abc\n", "abcde\n" -> last index
    a = rm.score(TOK, ["ab"], ["c"])[0]
    ids2 = ids.copy()
    ids2[0, 10:] = TOK.stoi["z"]                                     # change tokens after the last real one
    b = rm(tf.constant(ids2[:1]), tf.constant(last[:1])).numpy()[0]
    assert a == pytest.approx(b, abs=1e-5)                           # causal: the score ignores padding


def test_bradley_terry_training_learns_a_preference():
    rm = build_reward_model(CFG, init_from=build_model(CFG))
    prompts = [format_prompt("Repeat", w) for w in WORDS]
    xc, lc = encode_for_scoring(TOK, prompts, WORDS, CFG.context_length)
    xr, lr = encode_for_scoring(TOK, prompts, ["zz"] * len(WORDS), CFG.context_length)
    opt, _ = make_optimizer(3e-3, 60, 0, 0.0, 1.0)
    for _ in range(60):
        with tf.GradientTape() as tape:
            loss = bradley_terry_loss(rm(xc, lc, training=True), rm(xr, lr, training=True))
        opt.apply_gradients(zip(tape.gradient(loss, rm.trainable_variables), rm.trainable_variables))
    assert (rm(xc, lc).numpy() > rm(xr, lr).numpy()).all()
    assert float(loss) < 0.1


# ---------------------------------------------------------------- GRPO pieces

def test_group_advantages_are_normalized_within_each_group():
    r = np.array([1.0, 0.0, 0.5, 0.5,   0.2, 0.2, 0.2, 0.2], dtype=np.float32)
    a = group_advantages(r, group_size=4)
    np.testing.assert_allclose(a[:4].mean(), 0.0, atol=1e-6)
    np.testing.assert_allclose(a[:4].std(), 1.0, atol=1e-4)
    assert a[0] > a[2] > a[1]
    np.testing.assert_array_equal(a[4:], 0.0)                        # identical rewards: no signal


def test_rl_batch_mask_covers_exactly_the_answer():
    prompt = format_prompt("Repeat", "old fox")
    resp = TOK.encode("old fox")
    x, y, mask = build_rl_batch(TOK, [prompt, prompt], [resp, resp], [True, False], CFG.context_length)
    P = len(TOK.encode(prompt))
    assert TOK.decode(y[0][mask[0] == 1]) == "old fox\n"              # stopped: newline is scored
    assert TOK.decode(y[1][mask[1] == 1]) == "old fox"                # cut off: no newline
    assert mask[0, : P - 1].sum() == 0
    np.testing.assert_array_equal(x[0, 1 : P + len(resp)], y[0, : P + len(resp) - 1])


def test_kl_estimate():
    lp = np.log(np.full((2, 3), 0.5))
    m = np.ones((2, 3), np.float32)
    assert kl_estimate(lp, lp, m) == pytest.approx(0.0)
    assert kl_estimate(lp, lp - 0.3, m) > 0


def test_grpo_update_moves_probability_toward_the_better_answer():
    ref = build_model(CFG)
    policy = build_finetune_model(ref, "full", dropout=0.0)
    prompt = format_prompt("Repeat", "old fox")
    good, bad = TOK.encode("old fox"), TOK.encode("sun")
    x, y, mask = (tf.constant(a) for a in build_rl_batch(TOK, [prompt, prompt], [good, bad], [True, True], CFG.context_length))
    logp_fn, ref_fn = make_logprob_fn(policy), make_logprob_fn(ref)
    seq = lambda: sequence_logprob(logp_fn(x, y), mask).numpy()
    before = seq()
    adv = tf.constant(group_advantages(np.array([1.0, 0.0], np.float32), 2))   # good +1, bad -1
    opt, _ = make_optimizer(1e-3, 10, 0, 0.0, 1.0)
    update = make_grpo_update(policy, opt, beta=0.04, clip_eps=0.2)
    old, r = logp_fn(x, y), ref_fn(x, y)
    _, kl, clip_frac = update(x, y, mask, adv, old, r)
    after = seq()
    assert after[0] > before[0] and after[1] < before[1]
    assert float(clip_frac) == 0.0                                  # first pass: ratio is exactly 1
    assert float(kl) == pytest.approx(0.0, abs=1e-6)                 # policy == reference before the step


def test_seeded_sampling_is_reproducible_and_differs_from_greedy():
    m = build_model(CFG)
    prompts = [format_prompt("Repeat", "old fox")] * 4
    a = batched_decode(m, TOK, prompts, 8, temperature=1.0, rng=np.random.default_rng(3))[0]
    b = batched_decode(m, TOK, prompts, 8, temperature=1.0, rng=np.random.default_rng(3))[0]
    g = batched_decode(m, TOK, prompts, 8)[0]
    assert a == b
    assert len(set(g)) == 1 and len(set(a)) > 1                      # greedy repeats, sampling varies


# ---------------------------------------------------------------- DPO pieces

def test_dpo_encoding_scores_only_the_answers():
    pairs = [{"prompt": format_prompt("Repeat", "old fox"), "chosen": "old fox", "rejected": "fox"}]
    enc = encode_pairs(TOK, pairs, CFG.context_length)
    for side, text in (("chosen", "old fox\n"), ("rejected", "fox\n")):
        _, y, m = enc[side]
        assert TOK.decode(y[0][m[0] == 1]) == text


def test_rl_pipeline_end_to_end(tmp_path):
    """base -> SFT -> reward model -> GRPO (rule and model) -> DPO, tiny sizes; every stage loads."""
    from tinygpt import dpo, finetune, grpo, reward_model, train
    from tinygpt.checkpoint import load_checkpoint
    from tinygpt.generate import generate

    base, sft, rm = tmp_path / "base", tmp_path / "sft", tmp_path / "rm"
    train.main(["--out-dir", str(base), "--max-steps", "10", "--eval-interval", "10", "--context-length", "64",
                "--d-model", "32", "--n-heads", "2", "--n-layers", "1", "--batch-size", "8", "--warmup-steps", "2"])
    finetune.run(["--base", str(base), "--task", "instruct", "--method", "lora", "--steps", "10", "--eval-interval", "10",
                  "--n-train", "64", "--n-val", "8", "--batch-size", "8", "--out-dir", str(sft), "--quiet"])
    r = reward_model.run(["--init", str(sft), "--out-dir", str(rm), "--steps", "6", "--eval-interval", "6",
                          "--batch-size", "8", "--quiet"])
    assert 0 <= r["after"]["pairwise_accuracy"] <= 1
    small = ["--sft", str(sft), "--steps", "2", "--eval-interval", "2", "--group-size", "4",
             "--prompts-per-step", "2", "--max-new-tokens", "6", "--quiet"]
    for name, extra in [("g_rule", ["--reward", "rule"]), ("g_rm", ["--reward", "model", "--reward-model", str(rm)])]:
        s = grpo.run(small + extra + ["--out-dir", str(tmp_path / name)])
        assert s["rollouts"] == 2 * 2 * 4
        assert s["after"]["kl_to_ref"] >= 0
    d = dpo.run(["--sft", str(sft), "--steps", "3", "--eval-interval", "3", "--batch-size", "8", "--sft-weight", "1",
                 "--out-dir", str(tmp_path / "dpo"), "--quiet"])
    assert "exact_match" in d["after"]
    for stage in ("g_rule", "g_rm", "dpo"):
        model, tok, meta = load_checkpoint(tmp_path / stage)            # merged, plain checkpoints
        assert meta["rl"]["algorithm"] in ("grpo", "dpo")
        assert generate(model, tok, "Repeat; old fox\nAnswer; ", 5, stop="\n")

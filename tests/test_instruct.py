import numpy as np

from tinygpt.generate import generate
from tinygpt.instruct import (batched_greedy_complete, encode_example, format_prompt, make_examples,
                              word_list)
from tinygpt.model import GPTConfig, build_model
from tinygpt.tokenizer import PAD_ID, CharTokenizer

TEXT = "the old fox and the red hen sat by a quiet river; Repeat Last word Answer\n"
TOK = CharTokenizer.fit(TEXT + "".join(sorted(set("abcdefghijklmnopqrstuvwxyz ;\nRLA"))))


def test_prompt_targets_are_masked_and_response_targets_kept():
    prompt = format_prompt("Repeat", "the fox")
    x, y = encode_example(TOK, prompt, "the fox", context_length=40)
    ids = TOK.encode(prompt + "the fox\n")
    P = len(TOK.encode(prompt))
    n = len(ids) - 1
    np.testing.assert_array_equal(x[:n], ids[:-1])                  # inputs = whole sequence
    assert (y[: P - 1] == PAD_ID).all()                             # prompt targets ignored
    np.testing.assert_array_equal(y[P - 1 : n], ids[P:])            # response + "\n" scored
    assert (x[n:] == PAD_ID).all() and (y[n:] == PAD_ID).all()      # right padding ignored
    assert TOK.decode(y[y != PAD_ID]) == "the fox\n"


def test_unmasked_encoding_scores_the_prompt_too():
    prompt = format_prompt("Repeat", "the fox")
    _, y = encode_example(TOK, prompt, "the fox", context_length=40, mask_prompt=False)
    assert (y != PAD_ID).sum() == len(prompt + "the fox\n") - 1


def test_validation_phrases_never_appear_in_training():
    words = word_list("the old fox and the red hen sat by a quiet river near big tall green trees today")
    train, val = make_examples(words, 60, 20, seed=1)
    strip = lambda e: e["prompt"].split("; ", 1)[1]
    assert not {strip(e) for e in train} & {strip(e) for e in val}
    assert {e["task"] for e in train} == {"Repeat", "Last word"}
    for e in train:
        phrase = strip(e).split("\n")[0].split()
        assert e["response"] == (" ".join(phrase) if e["task"] == "Repeat" else phrase[-1])


def test_batched_greedy_matches_one_at_a_time_generation():
    # Right padding + causal mask: batching prompts of different lengths must not change the output.
    model = build_model(GPTConfig(TOK.vocab_size, 48, 32, 2, 2, dropout=0.0))
    prompts = [format_prompt("Repeat", "the fox"), format_prompt("Last word", "a quiet river")]
    batched = batched_greedy_complete(model, TOK, prompts, max_new_tokens=8)
    for p, b in zip(prompts, batched):
        single = generate(model, TOK, p, 8, strategy="greedy", stop="\n")[len(p):]
        assert b == single


def test_prompt_too_long_raises():
    import pytest
    model = build_model(GPTConfig(TOK.vocab_size, 8, 16, 2, 1, dropout=0.0))
    with pytest.raises(ValueError):
        batched_greedy_complete(model, TOK, ["the old fox and"], 4)

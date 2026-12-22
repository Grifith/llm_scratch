import numpy as np
import pytest

from tinygpt.data import (
    make_eval_dataset,
    make_eval_windows,
    make_train_dataset,
    num_train_windows,
    prepare_data,
    train_val_split,
)
from tinygpt.tokenizer import PAD_ID


def test_train_val_split_is_contiguous_and_complete():
    text = "abcdefghij" * 10
    train, val = train_val_split(text, 0.2)
    assert train + val == text
    assert len(val) == 20


def test_train_targets_are_inputs_shifted_by_one():
    ids = np.arange(100, 150)  # distinct values make the shift easy to check
    ds = make_train_dataset(ids, context_length=8, batch_size=4, stride=3, shuffle=False, repeat=False)
    n_seen = 0
    for x, y in ds:
        x, y = x.numpy(), y.numpy()
        assert x.shape == y.shape == (4, 8)
        np.testing.assert_array_equal(x[:, 1:], y[:, :-1])  # y[t] == x[t+1]
        np.testing.assert_array_equal(y - x, np.ones_like(x))  # each target is the next id
        np.testing.assert_array_equal(x[:, 0] % 3, np.full(4, 100 % 3))  # windows start every `stride` tokens
        n_seen += x.shape[0]
    assert n_seen == (num_train_windows(50, 8, 3) // 4) * 4


def test_num_train_windows():
    assert num_train_windows(10, 4, 1) == 6   # starts 0..5, each needs 5 tokens
    assert num_train_windows(10, 4, 2) == 3   # starts 0, 2, 4
    assert num_train_windows(4, 4, 1) == 0


def test_eval_windows_cover_every_target_once_with_padding_masked():
    ids = np.arange(2, 25)  # 23 tokens -> 22 targets; ids >= 2 avoid the special ids
    C = 5
    windows = make_eval_windows(ids, C, PAD_ID)
    assert windows.shape == (5, C + 1)
    targets = windows[:, 1:]
    real = targets[targets != PAD_ID]
    np.testing.assert_array_equal(np.sort(real), ids[1:])  # each target exactly once
    assert (windows[-1, -3:] == PAD_ID).all()                  # tail window is right-padded

    ds = make_eval_dataset(ids, C, batch_size=2, pad_id=PAD_ID)
    for x, y in ds:
        x, y = x.numpy(), y.numpy()
        valid = y != PAD_ID
        np.testing.assert_array_equal((x + 1)[valid], y[valid])


def test_split_happens_before_windowing():
    # Train text uses only a/b/c; validation text uses only x/y/z. If windows
    # were built before the split, some training windows would contain x/y/z.
    text = "abc" * 100 + "xyz" * 12
    data = prepare_data(text, val_fraction=36 / 336, context_length=8, batch_size=4, seed=0)
    tok = data.tokenizer
    assert set(tok.chars) == {"a", "b", "c"}               # vocabulary fit on train only
    assert data.stats["val_unknown_chars"] == 36            # all validation chars unseen
    for x, y in data.train_ds.take(20):
        assert set(np.unique(x.numpy())) <= {tok.stoi[c] for c in "abc"}
        assert set(np.unique(y.numpy())) <= {tok.stoi[c] for c in "abc"}


def test_too_little_data_raises():
    with pytest.raises(ValueError):
        make_train_dataset(np.arange(10), context_length=8, batch_size=4)

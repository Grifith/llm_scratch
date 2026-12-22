import pytest

from tinygpt.tokenizer import PAD_ID, UNK_DISPLAY, UNK_ID, CharTokenizer

TEXT = "The fox found a lantern.\nIt was warm! 123 — café"


def test_round_trip_exact():
    tok = CharTokenizer.fit(TEXT)
    ids = tok.encode(TEXT)
    assert len(ids) == len(TEXT)               # one token per character
    assert tok.decode(ids) == TEXT


def test_special_tokens_are_reserved():
    tok = CharTokenizer.fit(TEXT)
    assert tok.pad_id == PAD_ID == 0
    assert tok.unk_id == UNK_ID == 1
    assert tok.vocab_size == len(set(TEXT)) + 2
    assert PAD_ID not in tok.encode(TEXT) and UNK_ID not in tok.encode(TEXT)


def test_vocab_is_deterministic():
    assert CharTokenizer.fit(TEXT).itos == CharTokenizer.fit(TEXT[::-1]).itos


def test_unknown_characters_map_to_unk():
    tok = CharTokenizer.fit("abc")
    assert tok.encode("abz") == [tok.stoi["a"], tok.stoi["b"], UNK_ID]
    assert tok.decode(tok.encode("abz")) == "ab" + UNK_DISPLAY
    assert tok.count_unknown("abzz") == 2


def test_decode_skips_padding():
    tok = CharTokenizer.fit("abc")
    assert tok.decode(tok.encode("ab") + [PAD_ID, PAD_ID]) == "ab"


def test_save_load_round_trip(tmp_path):
    tok = CharTokenizer.fit(TEXT)
    path = tmp_path / "tokenizer.json"
    tok.save(path)
    loaded = CharTokenizer.load(path)
    assert loaded == tok
    assert loaded.decode(loaded.encode(TEXT)) == TEXT


def test_rejects_bad_ids_and_empty_text():
    tok = CharTokenizer.fit("abc")
    with pytest.raises(ValueError):
        tok.decode([999])
    with pytest.raises(ValueError):
        CharTokenizer.fit("")

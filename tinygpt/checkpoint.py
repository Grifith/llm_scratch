"""Save and load a checkpoint: weights, architecture config and tokenizer together.

A checkpoint directory contains:
    model.weights.h5   all trained variables (Keras 3 weights format)
    config.json        GPTConfig + training metadata (args, final metrics)
    tokenizer.json     the vocabulary; ids must match the embedding rows

The model is rebuilt from config.json, then the weights are loaded into it, so
the architecture is defined in code rather than pickled.
"""

from __future__ import annotations

import json
from pathlib import Path

from tinygpt.model import GPTConfig, GPTModel, build_model
from tinygpt.tokenizer import CharTokenizer

WEIGHTS_FILE = "model.weights.h5"
CONFIG_FILE = "config.json"
TOKENIZER_FILE = "tokenizer.json"
FORMAT_VERSION = 1


def save_checkpoint(
    directory: str | Path, model: GPTModel, tokenizer: CharTokenizer, metadata: dict | None = None
) -> Path:
    if tokenizer.vocab_size != model.cfg.vocab_size:
        raise ValueError("tokenizer and model disagree on vocab_size")
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    model.save_weights(directory / WEIGHTS_FILE)
    tokenizer.save(directory / TOKENIZER_FILE)
    payload = {
        "format_version": FORMAT_VERSION,
        "model": model.cfg.to_dict(),
        "tokenizer": {"type": "char", "file": TOKENIZER_FILE},
        "weights_file": WEIGHTS_FILE,
        **(metadata or {}),
    }
    (directory / CONFIG_FILE).write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return directory


def update_metadata(directory: str | Path, updates: dict) -> None:
    """Merge extra keys into an existing checkpoint's config.json (weights untouched)."""
    path = Path(directory) / CONFIG_FILE
    meta = json.loads(path.read_text(encoding="utf-8"))
    meta.update(updates)
    path.write_text(json.dumps(meta, indent=2), encoding="utf-8")


def load_checkpoint(directory: str | Path) -> tuple[GPTModel, CharTokenizer, dict]:
    directory = Path(directory)
    for name in (WEIGHTS_FILE, CONFIG_FILE, TOKENIZER_FILE):
        if not (directory / name).is_file():
            raise FileNotFoundError(f"checkpoint is missing {directory / name}")
    meta = json.loads((directory / CONFIG_FILE).read_text(encoding="utf-8"))
    if meta.get("format_version") != FORMAT_VERSION:
        raise ValueError(f"unsupported checkpoint format_version {meta.get('format_version')}")
    cfg = GPTConfig.from_dict(meta["model"])
    tokenizer = CharTokenizer.load(directory / TOKENIZER_FILE)
    if tokenizer.vocab_size != cfg.vocab_size:
        raise ValueError("tokenizer.json does not match the model's vocab_size")
    model = build_model(cfg)
    model.load_weights(directory / WEIGHTS_FILE)
    return model, tokenizer, meta

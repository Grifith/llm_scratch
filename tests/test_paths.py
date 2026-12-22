import json

import pytest

from tinygpt.paths import PROJECT_ROOT, resolve_stored, to_portable

FABLES = PROJECT_ROOT / "data" / "tiny_fables.txt"


def test_paths_inside_project_are_stored_relative():
    assert to_portable(FABLES) == "data/tiny_fables.txt"
    assert resolve_stored("data/tiny_fables.txt") == FABLES


def test_paths_outside_project_stay_absolute(tmp_path):
    outside = tmp_path / "book.txt"
    assert to_portable(outside) == str(outside.resolve())
    assert resolve_stored(str(outside)) == outside


def test_relative_resolution_ignores_cwd(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    assert resolve_stored("data/tiny_fables.txt").is_file()


@pytest.fixture(scope="module")
def tiny_base(tmp_path_factory):
    from tinygpt import train

    out = tmp_path_factory.mktemp("base")
    train.main(["--out-dir", str(out), "--max-steps", "10", "--eval-interval", "10",
                "--context-length", "64", "--d-model", "32", "--n-heads", "2", "--n-layers", "1",
                "--batch-size", "8", "--warmup-steps", "2", "--overwrite"])
    return out


def _finetune(base, out, *extra):
    from tinygpt import finetune

    return finetune.run(["--base", str(base), "--task", "style", "--method", "lora", "--steps", "4",
                         "--eval-interval", "4", "--batch-size", "8", "--out-dir", str(out), "--quiet", *extra])


def test_checkpoint_stores_relative_data_path(tiny_base):
    meta = json.loads((tiny_base / "config.json").read_text())
    assert meta["training"]["args"]["data"] == "data/tiny_fables.txt"


def test_finetune_works_from_another_working_directory(tiny_base, tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)  # like running from elsewhere after moving or cloning the project
    s = _finetune(tiny_base, tmp_path / "ft")
    assert s["before"]["source_val_ppl"] > 1
    meta = json.loads((tmp_path / "ft" / "config.json").read_text())
    assert meta["finetune"]["data"]["data"] == "data/ship_log.txt"


def test_stale_absolute_path_fails_clearly_and_override_recovers(tiny_base, tmp_path):
    import shutil

    base = tmp_path / "old_base"
    shutil.copytree(tiny_base, base)
    cfg = json.loads((base / "config.json").read_text())
    cfg["training"]["args"]["data"] = "/old/location/llm_scratch/data/tiny_fables.txt"  # pre-fix checkpoint
    (base / "config.json").write_text(json.dumps(cfg))

    with pytest.raises(SystemExit, match="--source-data"):
        _finetune(base, tmp_path / "ft_fail")
    s = _finetune(base, tmp_path / "ft_ok", "--source-data", str(FABLES))
    assert s["before"]["source_val_ppl"] > 1

"""Fine-tune a pretrained tinygpt checkpoint with full / freeze / LoRA / Delta-LoRA / DoRA.

Tasks:
    style     continue language-model training on a new text (domain adaptation)
    instruct  supervised instruction tuning with the prompt masked out of the loss

Examples:
    python -m tinygpt.finetune --base runs/tiny --task style --method lora --out-dir runs/ft/style_lora
    python -m tinygpt.finetune --base runs/tiny --task instruct --method dora --rank 8 --out-dir runs/ft/inst_dora

Every run is also evaluated on the base model's own validation text (the
fables), so the "forgetting" a method causes is visible next to what it
learned. The output directory holds a merged, plain checkpoint that
`python -m tinygpt.generate` loads like any other, plus finetune_delta.npz,
which contains only the variables that differ from the base model.
"""

from __future__ import annotations

import os

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")

import argparse
import json
import math
import time
from pathlib import Path

import numpy as np

from tinygpt.checkpoint import CONFIG_FILE, load_checkpoint, save_checkpoint
from tinygpt.data import make_eval_dataset, make_train_dataset, train_val_split
from tinygpt.instruct import exact_match, make_examples, make_instruct_dataset, make_response_eval_dataset, word_list
from tinygpt.peft import (ADAPTER_METHODS, ALL_TARGETS, METHODS, AdapterConfig, DeltaLoRAUpdate,
                          build_finetune_model, changed_variables, count_trainable, merge_adapters)
from tinygpt.paths import PROJECT_ROOT, resolve_stored, to_portable
from tinygpt.training import evaluate, make_eval_step, make_optimizer, make_train_step, set_seed

ROOT = PROJECT_ROOT
DEFAULT_LR = {"full": 3e-4, "freeze": 1e-3, "lora": 3e-3, "delta_lora": 3e-3, "dora": 3e-3}


def parse_args(argv=None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Fine-tune a tinygpt checkpoint.")
    p.add_argument("--base", type=Path, default=Path("runs/tiny"), help="pretrained checkpoint directory")
    p.add_argument("--task", choices=["style", "instruct"], default="style")
    p.add_argument("--data", type=Path, default=ROOT / "data" / "ship_log.txt", help="style task: new-domain text")
    p.add_argument("--source-data", type=Path, default=None,
                   help="the base model's training text (default: the path stored in its config.json); "
                        "used to measure forgetting and as the instruct word list")
    p.add_argument("--val-fraction", type=float, default=0.15)
    p.add_argument("--n-train", type=int, default=2000, help="instruct task: training examples")
    p.add_argument("--n-val", type=int, default=120, help="instruct task: held-out examples")
    p.add_argument("--no-mask-prompt", action="store_true", help="instruct task: train on prompt tokens too")
    p.add_argument("--method", choices=METHODS, default="lora")
    p.add_argument("--trainable-blocks", type=int, default=1, help="freeze: how many final blocks to train")
    p.add_argument("--rank", type=int, default=4)
    p.add_argument("--alpha", type=float, default=8.0)
    p.add_argument("--lora-dropout", type=float, default=0.0, help="lora only; delta_lora/dora require 0")
    p.add_argument("--targets", default="query,value", help=f"comma list from {','.join(ALL_TARGETS)} or 'all'")
    p.add_argument("--delta-ratio", type=float, default=2.0, help="Delta-LoRA lambda")
    p.add_argument("--delta-start", type=int, default=20, help="Delta-LoRA K: update W after this step")
    p.add_argument("--steps", type=int, default=400)
    p.add_argument("--batch-size", type=int, default=32)
    p.add_argument("--learning-rate", type=float, default=0.0, help="0 = method default")
    p.add_argument("--warmup-steps", type=int, default=20)
    p.add_argument("--weight-decay", type=float, default=0.0)
    p.add_argument("--grad-clip", type=float, default=1.0)
    p.add_argument("--eval-interval", type=int, default=50)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--out-dir", type=Path, default=None)
    p.add_argument("--overwrite", action="store_true")
    p.add_argument("--quiet", action="store_true")
    args = p.parse_args(argv)
    args.targets = ALL_TARGETS if args.targets == "all" else tuple(t.strip() for t in args.targets.split(","))
    if args.learning_rate == 0.0:
        args.learning_rate = DEFAULT_LR[args.method]
    if args.out_dir is None:
        args.out_dir = Path("runs/ft") / f"{args.task}_{args.method}"
    return args


def source_data_path(base_meta: dict, override: Path | None = None) -> Path:
    """Where the base model's training text is: --source-data, else the path stored in
    config.json (relative paths resolve against the project root, not the cwd)."""
    stored = base_meta["training"]["args"]["data"]
    path = override if override is not None else resolve_stored(stored)
    if not path.is_file():
        raise SystemExit(
            f"base model's training text not found at {path} (stored in config.json as {stored!r}). "
            "Pass --source-data PATH, or retrain the base model so the path is stored relative to the project."
        )
    return path


def _source_eval_dataset(base_meta: dict, tok, context_length: int, batch_size: int,
                         override: Path | None = None):
    """The fables validation split the base model was selected on."""
    a = base_meta["training"]["args"]
    text = source_data_path(base_meta, override).read_text(encoding="utf-8")
    _, val_text = train_val_split(text, a["val_fraction"])
    return make_eval_dataset(tok.encode(val_text), context_length, batch_size, tok.pad_id), text


def run(argv=None) -> dict:
    args = parse_args(argv)
    log = (lambda *a: None) if args.quiet else print
    if (args.out_dir / CONFIG_FILE).exists() and not args.overwrite:
        raise SystemExit(f"{args.out_dir} already holds a checkpoint; pass --overwrite")
    set_seed(args.seed)

    base, tok, base_meta = load_checkpoint(args.base)
    C = base.cfg.context_length
    source_val_ds, source_text = _source_eval_dataset(base_meta, tok, C, args.batch_size, args.source_data)

    # ---------------- task data ----------------
    if args.task == "style":
        text = args.data.read_text(encoding="utf-8")
        unknown = tok.count_unknown(text)
        if unknown:
            log(f"warning: {unknown} characters of {args.data} are outside the base vocabulary -> <unk>")
        tr, va = train_val_split(text, args.val_fraction)
        train_ds = make_train_dataset(tok.encode(tr), C, args.batch_size, stride=1, seed=args.seed)
        target_val_ds = make_eval_dataset(tok.encode(va), C, args.batch_size, tok.pad_id)
        val_examples = None
        data_info = {"data": to_portable(args.data), "train_chars": len(tr), "val_chars": len(va), "unknown_chars": unknown}
    else:
        train_ex, val_examples = make_examples(word_list(source_text), args.n_train, args.n_val, seed=args.seed)
        train_ds = make_instruct_dataset(tok, train_ex, C, args.batch_size, mask_prompt=not args.no_mask_prompt,
                                         shuffle=True, repeat=True, seed=args.seed)
        target_val_ds = make_response_eval_dataset(tok, val_examples, C, args.batch_size)
        data_info = {"n_train": len(train_ex), "n_val": len(val_examples), "mask_prompt": not args.no_mask_prompt,
                     "example": train_ex[0]}

    # ---------------- model ----------------
    adapter = None
    if args.method in ADAPTER_METHODS:
        adapter = AdapterConfig(method=args.method, rank=args.rank, alpha=args.alpha, dropout=args.lora_dropout,
                                targets=args.targets, delta_ratio=args.delta_ratio, delta_start_step=args.delta_start)
    model = build_finetune_model(base, args.method, adapter, args.trainable_blocks)
    total_params = base.count_params()
    trainable = count_trainable(model)
    log(f"task={args.task} method={args.method} lr={args.learning_rate:g}"
        + (f" adapter={adapter.to_dict()}" if adapter else ""))
    log(f"trainable parameters: {trainable:,} of {total_params:,} ({100 * trainable / total_params:.2f}%)")

    optimizer, schedule = make_optimizer(args.learning_rate, args.steps, args.warmup_steps,
                                         args.weight_decay, args.grad_clip)
    post = DeltaLoRAUpdate(model) if args.method == "delta_lora" else None
    train_step = make_train_step(model, optimizer, tok.pad_id, post_update=post)
    eval_step = make_eval_step(model, tok.pad_id)

    def evaluate_all(step: int) -> dict:
        r = {"step": step,
             "target_val_loss": evaluate(eval_step, target_val_ds)["loss"],
             "source_val_loss": evaluate(eval_step, source_val_ds)["loss"]}
        r["target_val_ppl"] = math.exp(r["target_val_loss"])
        r["source_val_ppl"] = math.exp(r["source_val_loss"])
        if val_examples is not None:
            em = exact_match(model, tok, val_examples)
            r.update({k: v for k, v in em.items() if k != "samples"})
        return r

    args.out_dir.mkdir(parents=True, exist_ok=True)
    metrics_file = (args.out_dir / "metrics.jsonl").open("w", encoding="utf-8")

    def fmt(r):
        s = (f"step {r['step']:4d}: target_val_loss {r['target_val_loss']:.4f} (ppl {r['target_val_ppl']:.2f})  "
             f"source_val_ppl {r['source_val_ppl']:.2f}")
        if "exact_match" in r:
            s += f"  exact_match {r['exact_match']:.3f}"
        return s

    def save_best(r):
        merged = merge_adapters(model) if adapter else model
        save_checkpoint(args.out_dir, merged, tok, {
            "training": {"checkpoint": {"step": r["step"], "val_loss": r["target_val_loss"],
                                        "val_perplexity": r["target_val_ppl"]}},
            "finetune": {"base": to_portable(args.base), "task": args.task, "method": args.method,
                         "adapter": adapter.to_dict() if adapter else None, "data": data_info,
                         "args": {k: (to_portable(v) if isinstance(v, Path) else v) for k, v in vars(args).items()}},
        })
        delta = changed_variables(base, merged if args.method not in ADAPTER_METHODS else model)
        np.savez(args.out_dir / "finetune_delta.npz", **{k.replace("/", "__"): v for k, v in delta.items()})
        return delta

    start = evaluate_all(0)
    log(fmt(start) + "   <- pretrained model, before fine-tuning")
    metrics_file.write(json.dumps(start) + "\n")
    best, best_delta = None, None
    train_time, losses = 0.0, []
    batches = iter(train_ds)
    for step in range(1, args.steps + 1):
        x, y = next(batches)
        t0 = time.perf_counter()
        loss, _ = train_step(x, y)
        losses.append(float(loss))
        train_time += time.perf_counter() - t0
        if step % args.eval_interval == 0 or step == args.steps:
            r = evaluate_all(step)
            r["train_loss_running"] = float(np.mean(losses))
            losses = []
            mark = ""
            if best is None or r["target_val_loss"] < best["target_val_loss"]:
                best, best_delta = r, save_best(r)
                mark = "  * saved"
            log(fmt(r) + mark)
            metrics_file.write(json.dumps(r) + "\n")
    metrics_file.close()

    delta_params = int(sum(v.size for v in best_delta.values()))
    summary = {
        "task": args.task, "method": args.method,
        "trainable_params": trainable, "total_params": total_params,
        "trainable_pct": 100 * trainable / total_params,
        "stored_delta_params": delta_params,
        "delta_file_kb": (args.out_dir / "finetune_delta.npz").stat().st_size / 1024,
        "before": start, "best": best,
        "train_time_sec": train_time, "steps": args.steps, "learning_rate": args.learning_rate,
    }
    if val_examples is not None:
        merged, _, _ = load_checkpoint(args.out_dir)
        summary["best_samples"] = exact_match(merged, tok, val_examples)["samples"]
    (args.out_dir / "finetune_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    log(f"best step {best['step']}: target ppl {start['target_val_ppl']:.2f} -> {best['target_val_ppl']:.2f}, "
        f"source ppl {start['source_val_ppl']:.2f} -> {best['source_val_ppl']:.2f}; "
        f"stored delta {delta_params:,} params; train {train_time:.1f}s; saved to {args.out_dir}/")
    return summary


def main(argv=None) -> None:
    run(argv)


if __name__ == "__main__":
    main()

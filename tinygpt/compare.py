"""Run every fine-tuning method on both tasks and print one comparison table.

    python -m tinygpt.compare --base runs/tiny          # ~5 minutes on a Mac CPU

Writes runs/ft/<task>_<method>/ for each run plus runs/ft/compare.json and compare.md.
"""

from __future__ import annotations

import os

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")

import argparse
import json
from pathlib import Path

from tinygpt.finetune import run

ALL8 = ["--targets", "all", "--rank", "8", "--alpha", "16"]

RUNS = [
    # (name, task, extra args)
    ("full", "style", ["--method", "full"]),
    ("freeze (last block + head)", "style", ["--method", "freeze", "--trainable-blocks", "1"]),
    ("lora r=4 q,v", "style", ["--method", "lora"]),
    ("delta_lora r=4 q,v", "style", ["--method", "delta_lora"]),
    ("dora r=4 q,v", "style", ["--method", "dora"]),
    # Copying from the prompt needs more capacity than a style shift, so the
    # instruction runs adapt all six projections at rank 8 (and train longer).
    ("full", "instruct", ["--method", "full"]),
    ("freeze (last block + head)", "instruct", ["--method", "freeze", "--trainable-blocks", "1"]),
    ("lora r=4 q,v (capacity ablation)", "instruct", ["--method", "lora"]),
    ("lora r=8 all", "instruct", ["--method", "lora", *ALL8]),
    ("delta_lora r=8 all", "instruct", ["--method", "delta_lora", *ALL8]),
    ("dora r=8 all", "instruct", ["--method", "dora", *ALL8]),
    ("lora r=8 all, NO prompt mask", "instruct", ["--method", "lora", *ALL8, "--no-mask-prompt"]),
]


def slug(name: str) -> str:
    return "".join(c if c.isalnum() else "_" for c in name).strip("_").replace("__", "_")


def main(argv=None) -> list[dict]:
    p = argparse.ArgumentParser(description="Compare fine-tuning methods.")
    p.add_argument("--base", default="runs/tiny")
    p.add_argument("--out-root", type=Path, default=Path("runs/ft"))
    p.add_argument("--style-steps", type=int, default=400)
    p.add_argument("--instruct-steps", type=int, default=1500)
    p.add_argument("--only", choices=["style", "instruct"], default=None)
    p.add_argument("--seed", type=int, default=42)
    args = p.parse_args(argv)

    results = []
    for name, task, extra in RUNS:
        if args.only and task != args.only:
            continue
        out = args.out_root / f"{task}_{slug(name)}"
        steps = args.style_steps if task == "style" else args.instruct_steps
        interval = "50" if task == "style" else "250"
        print(f"== {task:8s} {name}", flush=True)
        s = run(["--base", args.base, "--task", task, "--out-dir", str(out), "--overwrite", "--quiet",
                 "--steps", str(steps), "--eval-interval", interval, "--seed", str(args.seed), *extra])
        s["name"] = name
        s["out_dir"] = str(out)
        results.append(s)
        b, bf = s["best"], s["before"]
        msg = (f"   target ppl {bf['target_val_ppl']:.2f} -> {b['target_val_ppl']:.2f}   "
               f"source ppl {bf['source_val_ppl']:.2f} -> {b['source_val_ppl']:.2f}")
        if "exact_match" in b:
            msg += f"   exact match {bf['exact_match']:.3f} -> {b['exact_match']:.3f}"
        print(msg + f"   ({s['train_time_sec']:.0f}s)", flush=True)

    lines = []
    for task in ("style", "instruct"):
        rows = [r for r in results if r["task"] == task]
        if not rows:
            continue
        before = rows[0]["before"]
        if task == "style":
            lines += ["### Style adaptation (ship's log)", "",
                      "| method | trainable params | stored delta params | ship-log val ppl | fables val ppl (forgetting) | train s |",
                      "|---|---|---|---|---|---|",
                      f"| *pretrained, no fine-tuning* | – | – | {before['target_val_ppl']:.2f} | {before['source_val_ppl']:.2f} | – |"]
            for r in rows:
                b = r["best"]
                lines.append(f"| {r['name']} | {r['trainable_params']:,} ({r['trainable_pct']:.1f}%) | "
                             f"{r['stored_delta_params']:,} | {b['target_val_ppl']:.2f} | {b['source_val_ppl']:.2f} | "
                             f"{r['train_time_sec']:.0f} |")
        else:
            lines += ["", "### Instruction tuning (held-out phrases, greedy decoding)", "",
                      "| method | trainable params | exact match (all) | Repeat | Last word | response val loss | fables val ppl | train s |",
                      "|---|---|---|---|---|---|---|---|",
                      f"| *pretrained, no fine-tuning* | – | {before['exact_match']:.3f} | "
                      f"{before['exact_match/Repeat']:.3f} | {before['exact_match/Last word']:.3f} | "
                      f"{before['target_val_loss']:.3f} | {before['source_val_ppl']:.2f} | – |"]
            for r in rows:
                b = r["best"]
                lines.append(f"| {r['name']} | {r['trainable_params']:,} ({r['trainable_pct']:.1f}%) | "
                             f"{b['exact_match']:.3f} | {b['exact_match/Repeat']:.3f} | {b['exact_match/Last word']:.3f} | "
                             f"{b['target_val_loss']:.3f} | {b['source_val_ppl']:.2f} | {r['train_time_sec']:.0f} |")
    table = "\n".join(lines)
    print("\n" + table)
    args.out_root.mkdir(parents=True, exist_ok=True)
    (args.out_root / "compare.md").write_text(table + "\n", encoding="utf-8")
    (args.out_root / "compare.json").write_text(json.dumps(results, indent=2), encoding="utf-8")
    return results


if __name__ == "__main__":
    main()

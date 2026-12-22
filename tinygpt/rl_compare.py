"""Run the whole reward-learning pipeline and print one comparison table.

    python -m tinygpt.rl_compare --base runs/tiny      # ~15 minutes on a Mac CPU

Stages (all under runs/rl/):
    sft/            instruction tuning (LoRA r=8, all projections), 500 steps: the starting policy
    rm/             Bradley-Terry reward model trained on preference pairs, initialized from sft/
    grpo_rule/      GRPO with the rule-based (verifiable) reward
    grpo_rm/        GRPO with the learned reward model
    grpo_rule_nokl/ GRPO with the rule reward and beta = 0 (no KL anchor): ablation
    dpo/            plain DPO on the same preference pairs (low learning rate)
    dpo_sft/        DPO + NLL(chosen) anchor (RPO-style)
"""

from __future__ import annotations

import os

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")

import argparse
import json
from pathlib import Path

from tinygpt import dpo, finetune, grpo, reward_model


def main(argv=None):
    p = argparse.ArgumentParser(description="Compare GRPO and DPO variants.")
    p.add_argument("--base", default="runs/tiny")
    p.add_argument("--root", type=Path, default=Path("runs/rl"))
    p.add_argument("--sft-steps", type=int, default=500)
    p.add_argument("--grpo-steps", type=int, default=300)
    p.add_argument("--dpo-steps", type=int, default=300)
    p.add_argument("--seed", type=int, default=42)
    args = p.parse_args(argv)
    R, s = args.root, str(args.seed)
    sft = str(R / "sft")

    print("== SFT starting policy", flush=True)
    finetune.run(["--base", args.base, "--task", "instruct", "--method", "lora", "--targets", "all", "--rank", "8",
                  "--alpha", "16", "--steps", str(args.sft_steps), "--eval-interval", "250", "--seed", s,
                  "--out-dir", sft, "--overwrite", "--quiet"])
    print("== reward model", flush=True)
    rm = reward_model.run(["--init", sft, "--out-dir", str(R / "rm"), "--seed", s, "--quiet"])
    print(f"   val pairwise accuracy {rm['after']['pairwise_accuracy']:.3f}", flush=True)

    rows = []
    g = ["--sft", sft, "--learning-rate", "3e-4", "--steps", str(args.grpo_steps), "--eval-interval", "50",
         "--seed", s, "--overwrite", "--quiet"]
    for name, extra in [("GRPO, rule reward", ["--reward", "rule", "--out-dir", str(R / "grpo_rule")]),
                        ("GRPO, learned reward model", ["--reward", "model", "--reward-model", str(R / "rm"),
                                                        "--out-dir", str(R / "grpo_rm")]),
                        ("GRPO, rule reward, no KL (beta=0)", ["--reward", "rule", "--beta", "0",
                                                                "--out-dir", str(R / "grpo_rule_nokl")])]:
        print(f"== {name}", flush=True)
        rows.append((name, grpo.run(g + extra)))
    d = ["--sft", sft, "--steps", str(args.dpo_steps), "--seed", s, "--quiet"]
    for name, extra in [("DPO (lr 3e-5)", ["--learning-rate", "3e-5", "--out-dir", str(R / "dpo")]),
                        ("DPO + NLL(chosen) anchor", ["--sft-weight", "1.0", "--out-dir", str(R / "dpo_sft")])]:
        print(f"== {name}", flush=True)
        rows.append((name, dpo.run(d + extra)))

    before = rows[0][1]["before"]
    head = ("| stage | exact match | Repeat | Last word | val reward | KL to SFT | fables ppl | train s |\n"
            "|---|---|---|---|---|---|---|---|")
    line = lambda n, r, t: (f"| {n} | {r['exact_match']:.3f} | {r['exact_match/Repeat']:.3f} | "
                            f"{r['exact_match/Last word']:.3f} | {r['val_reward']:.3f} | {r['kl_to_ref']:.4f} | "
                            f"{r['source_val_ppl']:.1f} | {t} |")
    table = "\n".join([head, line("*SFT starting policy*", before, "–")]
                      + [line(n, x["after"], f"{x['train_time_sec']:.0f}") for n, x in rows])
    rm_line = ("Reward model: val pairwise accuracy "
               f"{rm['after']['pairwise_accuracy']:.3f} (" + ", ".join(
                   f"{k.split('/')[1]} {v:.2f}" for k, v in rm["after"].items() if k.startswith("accuracy/")) + ")")
    print("\n" + table + "\n\n" + rm_line)
    (R / "rl_compare.md").write_text(table + "\n\n" + rm_line + "\n", encoding="utf-8")
    (R / "rl_compare.json").write_text(json.dumps({"reward_model": rm, "rows": rows}, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()

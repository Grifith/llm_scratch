# tinygpt — a GPT-style language model from scratch in TensorFlow/Keras

A small, readable, end-to-end language-model project. Raw text goes through a
character tokenizer and a `tf.data` pipeline, then trains a decoder-only
transformer from random weights. Evaluation reports cross-entropy and
perplexity, and a separate command generates text from the saved checkpoint.

The default configuration trains an ~816k-parameter model on a Mac CPU in about
a minute. It is built for learning, not for text quality.

The design follows the concepts in Sebastian Raschka's *Build a Large Language
Model (From Scratch)* and its [companion repository](https://github.com/rasbt/LLMs-from-scratch).
The reference is PyTorch; this is an independent TensorFlow/Keras
implementation, and no code is copied from it.

## Contents

1. [Pipeline at a glance](#pipeline-at-a-glance)
2. [Setup](#setup)
3. [Commands](#commands): pretraining and fine-tuning
4. [How it works](#how-it-works): tokens, windows, model, training, generation
5. [Observed results](#observed-results): pretraining
6. [Fine-tuning](#fine-tuning): full, freeze, LoRA, Delta-LoRA, DoRA, instruction tuning
7. [Reinforcement learning from rewards](#reinforcement-learning-from-rewards): reward model, GRPO, DPO
8. [Reference: every linear operation](#reference-every-linear-operation)
9. [Reference: metrics](#reference-metrics)
10. [Limitations](#limitations)
11. [Project layout](#project-layout)

## Pipeline at a glance

```
                         PRETRAINING                                       FINE-TUNING
 ┌──────────────┐   ┌───────────┐   ┌──────────────┐   ┌───────────┐   ┌──────────────────────┐
 │ raw text     │──►│ split     │──►│ char         │──►│ tf.data   │   │ load base checkpoint │
 │ (fables.txt) │   │ 90% / 10% │   │ tokenizer    │   │ windows   │   │ + new data           │
 └──────────────┘   └───────────┘   │ (57 ids)     │   │ x, y=x+1  │   └──────────┬───────────┘
                                    └──────────────┘   └─────┬─────┘              │
                                                             ▼                    ▼
   ┌─────────────┐     ┌──────────────────────────┐   ┌─────────────┐   ┌──────────────────────┐
   │ generate    │◄────│ checkpoint               │◄──│ GPT model   │   │ freeze / add adapters│
   │ greedy or   │     │ weights + config +       │   │ random init │   │ (LoRA, Delta-LoRA,   │
   │ sampling    │     │ tokenizer                │   │ AdamW       │   │  DoRA) → train       │
   └─────────────┘     └──────────────────────────┘   └─────────────┘   │ → merge → checkpoint │
         ▲                                                              └──────────┬───────────┘
         └─────────────────────────────────────────────────────────────────────────┘
```

| stage | command | module | output |
|---|---|---|---|
| sanity check | `python -m tinygpt.overfit` | `overfit.py` | PASS/FAIL on memorizing one batch |
| pretrain | `python -m tinygpt.train` | `train.py` | `runs/tiny/` checkpoint + `metrics.jsonl` |
| generate | `python -m tinygpt.generate` | `generate.py` | text |
| fine-tune | `python -m tinygpt.finetune` | `finetune.py`, `peft.py`, `instruct.py` | merged checkpoint + `finetune_delta.npz` |
| compare | `python -m tinygpt.compare` | `compare.py` | `runs/ft/compare.md` |
| reward model | `python -m tinygpt.reward_model` | `reward_model.py`, `rewards.py` | `runs/rl/rm/` |
| GRPO | `python -m tinygpt.grpo` | `grpo.py`, `rl.py` | RL-tuned checkpoint |
| DPO | `python -m tinygpt.dpo` | `dpo.py` | preference-tuned checkpoint |
| RL compare | `python -m tinygpt.rl_compare` | `rl_compare.py` | `runs/rl/rl_compare.md` |
| test | `python -m pytest` | `tests/` | 71 tests |

---

## Setup

Tested with **Python 3.12.x, TensorFlow 2.20.0, Keras 3.16.0, NumPy 2.5.5** on
macOS (Apple Silicon), CPU only. TensorFlow 2.20 supports Python 3.9–3.13, so
Python 3.14 will **not** work.

```bash
cd llm_scratch
python3.12 -m venv .venv-tf
source .venv-tf/bin/activate
pip install -r requirements.txt          # direct pins
# or, for the exact tested dependency tree:
pip install -r requirements-lock.txt
```

## Commands

Run everything from the project root with the venv active:

```bash
cd llm_scratch && source .venv-tf/bin/activate
```

### Pretraining

```bash
python -m pytest                                    # all tests (~25 s)
python -m tinygpt.overfit                           # sanity check: memorize one fixed batch (~5 s)
python -m tinygpt.train --out-dir runs/tiny         # train from random weights (~1 min)
# add --overwrite to replace an existing runs/tiny

python -m tinygpt.generate --checkpoint runs/tiny --prompt "The fox " --strategy greedy
python -m tinygpt.generate --checkpoint runs/tiny --prompt "The fox " \
    --strategy sample --temperature 0.8 --top-k 10 --seed 7
```

### Fine-tuning: style task

The defaults fit this task: 400 steps, rank 4, adapters on query and value.

```bash
python -m tinygpt.finetune --base runs/tiny --task style --method full       --out-dir runs/ft/style_full
python -m tinygpt.finetune --base runs/tiny --task style --method freeze     --out-dir runs/ft/style_freeze
python -m tinygpt.finetune --base runs/tiny --task style --method lora       --out-dir runs/ft/style_lora
python -m tinygpt.finetune --base runs/tiny --task style --method delta_lora --out-dir runs/ft/style_dlora
python -m tinygpt.finetune --base runs/tiny --task style --method dora       --out-dir runs/ft/style_dora

python -m tinygpt.generate --checkpoint runs/ft/style_lora --prompt "Morning. " --max-new-tokens 150
```

### Fine-tuning: instruction task

> **Use these flags.** Copying text out of the prompt needs more steps and
> bigger adapters than the defaults. With the defaults, exact match is only
> about 4%; with these flags it is about 98%.

```bash
python -m tinygpt.finetune --base runs/tiny --task instruct --method lora \
    --targets all --rank 8 --alpha 16 --steps 1500 --eval-interval 250 \
    --out-dir runs/ft/inst_lora
# same flags with --method delta_lora or --method dora
# ablation: add --no-mask-prompt to also train on prompt tokens

python -m tinygpt.generate --checkpoint runs/ft/inst_lora \
    --prompt 'Repeat; green wolf crow\nAnswer; ' --stop '\n'
python -m tinygpt.generate --checkpoint runs/ft/inst_lora \
    --prompt 'Last word; quiet stone bell\nAnswer; ' --stop '\n'
```

### Everything at once

```bash
python -m tinygpt.compare --base runs/tiny    # 12 fine-tuning runs, ~10 min -> runs/ft/compare.md
```

Train on your own text (any UTF-8 file):

```bash
python -m tinygpt.train --data path/to/book.txt --out-dir runs/book \
    --context-length 128 --d-model 192 --n-heads 6 --n-layers 6 \
    --batch-size 32 --learning-rate 6e-4 --max-steps 5000 --seed 1
```

### Training options

| flag | default | meaning |
|---|---|---|
| `--data` | `data/tiny_fables.txt` | UTF-8 text file |
| `--val-fraction` | `0.1` | tail of the text held out for validation |
| `--stride` | `1` | step between training windows (1 = maximum overlap) |
| `--context-length` | `64` | tokens the model can see (T) |
| `--d-model` | `128` | embedding width (C) |
| `--n-heads` | `4` | attention heads (H); must divide `d-model` |
| `--n-layers` | `4` | transformer blocks |
| `--d-ff` | `0` → `4·d-model` | feed-forward hidden width (F) |
| `--dropout` | `0.1` | dropout on embeddings, attention weights and residual branches |
| `--batch-size` | `32` | windows per step (B) |
| `--learning-rate` | `1e-3` | peak LR for AdamW |
| `--warmup-steps` | `100` | linear warmup, then cosine decay to 10% of peak |
| `--weight-decay` | `0.1` | AdamW decay; skipped for biases, LayerNorm and embeddings |
| `--grad-clip` | `1.0` | gradient-norm clipping (0 = off) |
| `--max-steps` | `1500` | optimizer steps |
| `--seed` | `42` | seeds Python, NumPy, TF, Keras and the data shuffle |
| `--deterministic` | off | also force deterministic TF kernels |
| `--eval-interval` | `100` | steps between validation passes |
| `--eval-batches` | `0` (all) | cap validation batches for big datasets |
| `--save` | `best` | `best` = lowest validation loss, `final` = last step |
| `--out-dir` / `--overwrite` | `runs/tiny` | refuses to overwrite an existing checkpoint unless asked |

### What a run writes

```
runs/tiny/
  model.weights.h5   trained variables
  config.json        model architecture + training args, data stats, checkpoint step, summary
  tokenizer.json     vocabulary (ids must match the embedding rows)
  metrics.jsonl      one JSON line per evaluation: losses, perplexity, LR, grad norm, tokens/s
```

`generate` rebuilds the model from `config.json`, loads the weights, and
reloads the tokenizer. The three files are always saved together.

Paths in `config.json` are portable. Files inside the project are recorded
relative to the project root (`"data": "data/tiny_fables.txt"`) and resolved
against it when loaded, whatever directory you run from. So a checkpoint keeps
working after you move or clone the project (`tinygpt/paths.py`).

---

## How it works

### 1. Text → tokens (`tinygpt/tokenizer.py`)

The character tokenizer assigns one id to each distinct character in the
**training** split, sorted so ids are deterministic. Two ids are reserved:
`0 = <pad>` and `1 = <unk>`. Unseen characters in validation text or prompts
map to `<unk>`. On the sample corpus the vocabulary has 57 ids. Character
tokens keep the embedding table tiny, but every word costs several positions
of context. Real LLMs use subword tokenizers such as BPE for that reason.

### 2. Tokens → training examples (`tinygpt/data.py`)

```
raw text ──split──► train text (90%) | val text (10%)    ← split first, on raw text
train text ──fit──► tokenizer
each split ──encode──► ids ──window──► (x, y)
```

A window holds `T + 1` tokens. The input `x` is the first `T` tokens and the
target `y` is the last `T`, so `y[t] = x[t+1]`: **every position is a
next-token prediction**. One window therefore gives `T` training signals, not
one.

- **Training windows** overlap (`stride=1` gives 9,702 windows from 9,766
  characters). They are shuffled with the seed and batched to `x, y: (B, T)`.
- **Validation windows** do not overlap (stride `T`), so each validation token
  is scored exactly once. The final short window is right-padded with `<pad>`,
  and the loss ignores those positions. Right padding is safe because the
  causal mask stops real positions from attending to padding that comes after
  them.
- Splitting before windowing means no overlapping window can straddle the
  boundary and leak validation text into training. `test_split_happens_before_windowing`
  checks this.

### 3. The model (`tinygpt/model.py`)

Legend: **B** batch, **T** sequence length, **C** `d_model`, **H** heads,
**D** = C/H head width, **F** feed-forward width, **V** vocabulary.

```
token ids                              (B, T)        int32
token_embedding[ids]                   (B, T, C)     lookup table V×C
+ position_embedding[0..T-1]           (T, C)        learned, broadcast over B
dropout                                (B, T, C)
┌── TransformerBlock × n_layers ──────────────────────────────────┐
│ h = LayerNorm(x)                     (B, T, C)                  │
│ x = x + CausalSelfAttention(h)       (B, T, C)   residual 1     │
│ h = LayerNorm(x)                     (B, T, C)                  │
│ x = x + FeedForward(h)               (B, T, C)   residual 2     │
└─────────────────────────────────────────────────────────────────┘
final LayerNorm                        (B, T, C)
lm_head (Dense C→V, no bias)           (B, T, V)     logits
```

**Causal multi-head self-attention**. The calculation is written out by hand
in `CausalSelfAttention.call`, not taken from `keras.layers.MultiHeadAttention`:

```
q, k, v = x·Wq, x·Wk, x·Wv            (B, T, C) each
split heads: reshape + transpose       (B, H, T, D)
scores = q · kᵀ / √D                   (B, H, T, T)   scores[b,h,i,j]: how much token i attends to token j
mask j > i with -1e9                   (B, H, T, T)   causal: no peeking at the future
weights = softmax(scores, axis=-1)     (B, H, T, T)   each row sums to 1
context = weights · v                  (B, H, T, D)
merge heads: transpose + reshape       (B, T, C)
out = context · Wo                     (B, T, C)
```

- **Why scale by √D:** without it, dot products grow with D, softmax saturates
  to one-hot, and gradients vanish.
- **Why multiple heads:** each head works in its own D-dimensional subspace,
  so different heads can track different relations. Examples are "previous
  character" and "start of the current word".
- **Why the causal mask:** training predicts all T positions in parallel. If
  position *i* could see token *i+1*, the model would just copy the answer.
  Two tests check that the masked weights are 0 and that changing future tokens
  leaves earlier logits unchanged.

**Feed-forward network:** `Dense(C→F) → GELU → Dense(F→C)`, applied to each
position independently. Attention mixes information *across* positions; the
FFN transforms it *within* a position.

**Residual connections + LayerNorm:** each sub-layer adds a correction to `x`
instead of replacing it. This gives gradients a direct path through deep
stacks. Pre-norm (LayerNorm before each sub-layer, as in GPT-2) keeps
activations well-scaled.

**Initialization:** all weights start from N(0, 0.02), as in GPT-2. There is no
pretrained model anywhere. An untrained model predicts roughly uniformly, so
its starting loss should be close to ln(V). The default run starts at 4.107
against ln(57) = 4.043.

**Parameter count** for the default config, with C=128, T=64, V=57, F=512, 4 layers:

| component | formula | params |
|---|---|---|
| token embedding | V·C | 7,296 |
| position embedding | T·C | 8,192 |
| per block: attention | 4·(C² + C) | 66,048 |
| per block: FFN | C·F + F + F·C + C | 131,712 |
| per block: 2 LayerNorms | 4·C | 512 |
| 4 blocks | | 793,088 |
| final LayerNorm | 2·C | 256 |
| lm_head | C·V | 7,296 |
| **total** | | **816,128** |

Almost all parameters sit in the blocks. In large models the embedding and
output layers grow with the vocabulary, around 50k tokens instead of 57.

### 4. Training and metrics (`tinygpt/training.py`, `tinygpt/train.py`)

- **Loss:** softmax cross-entropy between `logits (B,T,V)` and `targets (B,T)`,
  averaged over every non-padding target token.
- **Perplexity:** `exp(mean validation cross-entropy)`. Validation sums the
  loss and the token count over the whole validation set, then divides once. The
  result is an exact per-token mean, so a short padded last batch doesn't
  distort it. Perplexity ≈ V means guessing; perplexity 7 means "as uncertain
  as choosing among ~7 equally likely characters".
- **Optimizer:** AdamW (β₂ = 0.95), linear warmup, cosine decay, gradient
  clipping.
- **Logged every `--eval-interval` steps:** training loss in eval mode on the
  whole training split (dropout off, same method as validation), the running
  minibatch loss (dropout on), validation loss and perplexity, learning rate,
  gradient norm, and training throughput in tokens/s. Throughput
  excludes evaluation time; the first interval is slower because it includes
  `tf.function` tracing.

### 5. Generation (`tinygpt/generate.py`)

Autoregressive loop: feed the last ≤ T tokens, take the logits at the
**last** position, pick a token, append it, repeat. The model has no KV cache,
so each step recomputes the whole window, which is fine at this size.

- `--strategy greedy` always takes the argmax. It is deterministic and tends
  to fall into loops.
- `--strategy sample` divides logits by `--temperature`, keeps the `--top-k`
  most likely tokens, and samples with a NumPy generator seeded by `--seed`.
  The same seed gives the same text, even across processes.

---

## Observed results

Run on 2026-12-22 on an Apple Silicon Mac, CPU only, TensorFlow 2.20.0.

These come from the commands above, not from estimates. Your numbers may vary
slightly with hardware and library builds.

**Single-batch overfit (`python -m tinygpt.overfit`).** This is a memorization
check, not a validation result. Model: 109,440 params, batch of 8×32 = 256
target tokens, dropout 0.

| | value |
|---|---|
| uniform-guess loss ln(57) | 4.0431 |
| step 1 loss | 4.0290 |
| step 300 loss (eval mode) | 0.0056 |
| token accuracy | 0.9961 = best achievable on this batch |
| result | **PASS** |

Accuracy can't reach 1.0 here. At early positions the model sees only one or
two characters. If two windows in the batch share that prefix but continue
differently, no causal model can get both right. `best_achievable_accuracy`
computes that ceiling.

**Default training run (`python -m tinygpt.train --out-dir runs/tiny`).**
816,128 params, 1,500 steps, 3.07M training tokens, ~54k tokens/s, 57 s wall
time. Validation uses 1,084 target tokens.

| step | train loss (dropout off) | train loss (running, dropout on) | val loss | val perplexity |
|---|---|---|---|---|
| 0 | – | – | 4.107 | 60.78 |
| 100 | 2.253 | 2.857 | 2.387 | 10.89 |
| 300 | 1.854 | 2.044 | 2.131 | 8.42 |
| **500** | **1.416** | 1.650 | **1.940** | **6.96** ← best, saved |
| 800 | 0.829 | 1.169 | 2.024 | 7.57 |
| 1500 | 0.303 | 0.596 | 2.572 | 13.09 |

The first train-loss column scores the whole training split in eval mode,
the same way as validation, so the two columns compare directly. The running
loss averages the training minibatches with dropout on. It is always higher
and lags behind, so it is a poor guide to the train/val gap.

After step 500 the model **overfits**: training loss keeps falling while
validation loss rises. The training split has fewer than 10k characters, so the
model starts memorizing it. `--save best` (the default) keeps the step-500
weights. Two runs with seed 42 produced identical numbers at every step.

**Samples from the step-500 checkpoint, generated in a separate process:**

```
greedy:  The fox said, and the said, and the said, and the said, and the said, ...
sample (T=0.8, top-k=10, seed=7):
         The fox stoid.

         The Firrverr and the Mise fel
         A frow the said, and the com ard now took and whe fien the falsid. ...
```

That quality is expected for an 11 KB corpus and 1 minute of CPU. The model
has learned character statistics, common words ("the", "said", "and"), the
title format, and blank lines between stories. Try a larger public-domain book
from Project Gutenberg, more steps and a bigger model to see the samples
improve.

---

## Fine-tuning

Code: `tinygpt/peft.py` (adapters), `tinygpt/finetune.py` (CLI), `tinygpt/instruct.py` (instruction data).

Fine-tuning starts from the pretrained checkpoint, not from random weights,
and keeps the tokenizer fixed. New text may only use characters the base
vocabulary knows; `data/ship_log.txt` is written to satisfy that.

### Two tasks

| task | data | trained on | measured by |
|---|---|---|---|
| `style` | `data/ship_log.txt`: terse ship's-log entries, unlike the fables | next-token loss on every character | ship-log validation perplexity |
| `instruct` | 2,000 generated prompts such as `Repeat; old fox\nAnswer; old fox\n` and `Last word; old fox\nAnswer; fox\n` | **response tokens only** (prompt masked) | exact match on 120 held-out phrases, greedy decoding |

Both tasks also report **perplexity on the fables validation set**, the text
the base model was trained on. Its rise measures *catastrophic forgetting*:
how much the fine-tune overwrote what the model knew.

### Methods

In Keras, `Dense` computes `y = x·W + b` with kernel `W` of shape `(in, out)`.
With rank `r` and `scale = α / r`:

| method | forward pass | trainable | what changes in storage |
|---|---|---|---|
| `full` | unchanged | every weight | the whole model |
| `freeze` | unchanged | last N blocks + final norm + `lm_head` | those layers |
| `lora` | `y = x·W + scale·(dropout(x)·A·B) + b` | `A (in,r)`, `B (r,out)` | A, B only |
| `delta_lora` | same as LoRA, no dropout in the branch | `A`, `B`, **and** `W` moves by `λ·scale·(AₜBₜ − Aₜ₋₁Bₜ₋₁)` after each step `t > K` | A, B **and** every adapted W |
| `dora` | `W' = m · (W + scale·A·B) / ‖W + scale·A·B‖`, `y = x·W' + b` | `A`, `B`, magnitude `m (out,)` | A, B, m |

Key ideas you can verify in the code and tests:

- **Why LoRA works:** the weight *change* needed for a new task is often
  close to low rank. A 128×128 attention projection has 16,384 weights; a
  rank-4 adapter has 4·(128+128) = 1,024.
- **`B` starts at zero**, so `A·B = 0` and the fine-tuned model is *exactly*
  the base model at step 0 (`test_adapter_starts_identical_to_base`).
- **Frozen means frozen:** after LoRA training the pretrained kernels are
  bit-identical (`test_lora_leaves_pretrained_weights_bit_identical`).
  Freezing is just `variable.trainable = False`; the optimizer never sees
  those variables.
- **The update goes before the activation.** `fc_in` has a GELU, so the
  adapter adds to `x·W + b`, not to the activated output.
- **Delta-LoRA** (Zi et al., 2023, Algorithm 1) also moves `W`, using the
  change of `A·B` between two steps as a stand-in for `W`'s gradient. `W`
  needs no gradient and no optimizer state, so training memory equals
  LoRA's. You lose the small adapter file, though: the "stored delta" column
  below includes every adapted kernel. The paper removes dropout from the
  branch so that this stand-in gradient is accurate. Hyperparameters are
  `--delta-ratio` (λ, the paper uses 0.5 or 2) and `--delta-start` (K).
  Tested exactly in `test_delta_lora_moves_W_by_lambda_scale_delta_AB`.
- **DoRA** (Liu et al., 2024, Eq. 5) splits each output unit's weight vector
  into a length `m` and a direction, and lets LoRA change only the
  direction. As in the paper, the norm is treated as a constant during
  backprop. After every step, each column's length equals `m`
  (`test_dora_column_norms_equal_magnitude`).
- **Merging:** every adapter method folds back into one plain kernel
  (`peft.merge_adapters`). The saved checkpoint is a normal model that
  `generate` loads, with zero inference overhead
  (`test_merged_model_matches_adapter_model`).
- **Prompt masking:** for instruction tuning, the targets at prompt positions
  are set to the pad id, which the loss already ignores. This is the
  `ignore_index=-100` trick from PyTorch. The model is graded only on its
  answer.

### Fine-tuning options

| flag | default | meaning |
|---|---|---|
| `--base` | `runs/tiny` | pretrained checkpoint |
| `--task` | `style` | `style` or `instruct` |
| `--method` | `lora` | `full`, `freeze`, `lora`, `delta_lora`, `dora` |
| `--rank` / `--alpha` | `4` / `8` | adapter rank r and α (scale = α/r) |
| `--targets` | `query,value` | which projections get adapters, or `all` (adds key, out_proj, fc_in, fc_out) |
| `--lora-dropout` | `0` | input dropout on the LoRA branch (`lora` only) |
| `--delta-ratio` / `--delta-start` | `2.0` / `20` | Delta-LoRA λ and K |
| `--trainable-blocks` | `1` | `freeze`: how many final blocks to train |
| `--no-mask-prompt` | off | `instruct`: also train on prompt tokens (ablation) |
| `--source-data` | path in base `config.json` | the base model's training text, used to measure forgetting and for the instruct word list; only needed if that text has moved |
| `--steps`, `--learning-rate`, `--batch-size`, `--seed` | `400`, per method, `32`, `42` | default LR: 3e-4 full, 1e-3 freeze, 3e-3 adapters |

Each run writes a merged checkpoint (`model.weights.h5`, `config.json`,
`tokenizer.json`), `metrics.jsonl`, `finetune_summary.json`, and
`finetune_delta.npz`. That last file holds only the variables that differ
from the base model, which is what you would ship.

### Observed fine-tuning results

Run on 2026-12-22, same machine, seed 42.

From `python -m tinygpt.compare --base runs/tiny`: 400 steps for style, 1,500
for instruct, batch 32. Each row reports the checkpoint with the best target
validation loss. "Stored delta" counts the parameters that differ from the base
model, i.e. what you'd need to ship.

**Style adaptation (ship's log)**

| method | trainable params | stored delta | ship-log val ppl ↓ | fables val ppl (forgetting) ↓ | train s |
|---|---|---|---|---|---|
| *pretrained, no fine-tuning* | – | – | 10.17 | 6.96 | – |
| full | 816,128 (100%) | 816,128 | **3.15** | 14.34 | 19 |
| freeze (last block + head) | 205,824 (25.2%) | 205,824 | 3.23 | 14.15 | 11 |
| LoRA r=4 q,v | 8,192 (1.0%) | 8,192 | 4.61 | 8.64 | 16 |
| Delta-LoRA r=4 q,v | 8,192 (1.0%) | 139,264 | 4.64 | 8.96 | 15 |
| DoRA r=4 q,v | 9,216 (1.1%) | 9,216 | 4.67 | **8.25** | 15 |

**Instruction tuning (120 held-out phrases, greedy decoding)**

| method | trainable params | stored delta | exact match ↑ | Repeat | Last word | fables val ppl ↓ | train s |
|---|---|---|---|---|---|---|---|
| *pretrained, no fine-tuning* | – | – | 0.000 | 0.000 | 0.000 | 6.96 | – |
| full | 816,128 (100%) | 816,128 | 0.967 | 0.933 | 1.000 | 180.94 | 56 |
| freeze (last block + head) | 205,824 (25.2%) | 205,824 | 0.242 | 0.033 | 0.450 | 42.77 | 34 |
| LoRA r=4 q,v (capacity ablation) | 8,192 (1.0%) | 8,192 | 0.042 | 0.000 | 0.083 | 12.97 | 52 |
| LoRA r=8 all | 73,728 (9.0%) | 73,728 | **0.983** | 0.967 | 1.000 | 55.31 | 61 |
| Delta-LoRA r=8 all | 73,728 (9.0%) | 860,160 | 0.975 | 0.950 | 1.000 | 44.24 | 59 |
| DoRA r=8 all | 78,336 (9.6%) | 78,336 | 0.967 | 0.950 | 0.983 | **32.47** | 57 |
| LoRA r=8 all, **no prompt mask** | 73,728 (9.0%) | 73,728 | 0.725 | 0.533 | 0.917 | 17.29 | 59 |

What the numbers show:

1. **Full fine-tuning fits best and forgets most.** On the instruct task,
   fables perplexity rises from 6.96 to 181. The model has been overwritten.
2. **Adapters trade a little fit for much less forgetting.** On the style
   task, LoRA, DoRA and Delta-LoRA reach perplexity 4.6–4.7 with 1% of the
   parameters, and fables perplexity stays near 8–9 instead of 14.
3. **Capacity depends on the task.** A style shift works with rank 4 on
   query and value. Copying text from the prompt does not: that adapter
   scores 4% exact match. Rank 8 on all six projections (9% of the
   parameters) scores 98%, matching full fine-tuning.
4. **Freezing all but the top block isn't enough** for a new skill (24%).
   Copying needs changes to attention in the lower layers.
5. **Delta-LoRA** trains as cheaply as LoRA and forgot a bit less here, but
   it rewrites the pretrained kernels. The shippable delta is the full size of
   every adapted matrix (860k params, about the whole model).
6. **DoRA** matched LoRA's accuracy with the least forgetting among the
   adapter methods in both tasks (fables ppl 32 vs LoRA's 55 on instruct).
7. **Prompt masking matters.** With the same steps, training on the prompt
   too spends capacity predicting random prompt words. Exact match falls from
   0.983 to 0.725. It forgets less, because prompt text looks like ordinary
   language-model data.

These are single-seed runs on tiny data, so treat small gaps (for example
0.967 vs 0.983) as noise. Rerun with another `--seed` before trusting them.

**Samples from merged checkpoints, generated in separate processes:**

```
$ python -m tinygpt.generate --checkpoint runs/ft/instruct_lora_r_8_all \
      --prompt 'Repeat; green wolf crow\nAnswer; ' --stop '\n'
Repeat; green wolf crow
Answer; green wolf crow

$ python -m tinygpt.generate --checkpoint runs/ft/instruct_lora_r_8_all \
      --prompt 'Last word; quiet stone bell\nAnswer; ' --stop '\n'
Last word; quiet stone bell
Answer; bell

$ python -m tinygpt.generate --checkpoint runs/ft/style_lora_r_4_q_v --prompt "Morning. "
Morning. The said said said to seast sail to seass sa st. The was cound the wast.

Wind from the said from the said said fish wast. ...
```

Neither phrase appears in the training examples or the fables. The style
model has picked up the log's structure ("Wind from the", blank-line entries,
sea words) but still mixes in fable habits ("said").

---

## Reinforcement learning from rewards

Code: `tinygpt/rewards.py` (reward system), `tinygpt/reward_model.py`,
`tinygpt/grpo.py`, `tinygpt/dpo.py`, `tinygpt/rl.py` (shared pieces).

Supervised fine-tuning (SFT) copies demonstrations: "here is the right
answer, predict it". Reinforcement learning instead lets the model **try**,
**scores** what it produced, and makes high-scoring behavior more likely.
That is how chat models are aligned (RLHF) and how reasoning models are
trained on checkable answers (RL with verifiable rewards). This project
runs the whole loop on the instruction task, where every answer can be
checked.

```
            ┌───────────── rollout ─────────────┐
 prompt ──► │ policy samples G answers          │──► reward system ──► advantages ──► policy update
            └───────────────────────────────────┘   (rule or learned)  (vs. group mean)  (+ KL to SFT)
                          ▲                                                                   │
                          └───────────────────────────────────────────────────────────────────┘
```

### The reward system (`rewards.py`)

| reward | how it scores an answer | when you'd use it |
|---|---|---|
| **Rule-based** (verifiable) | `1.0` for an exact match; otherwise `0.5 × similarity` (difflib ratio, partial credit); `−0.2` if the answer never ends with a newline | When correctness can be checked by code (math answers, unit tests, formats) |
| **Learned reward model** | A transformer backbone (initialized from the SFT model) plus a `Dense(128 → 1)` head on the last real token's hidden state, trained on preference pairs | When only comparisons exist ("A is better than B"), as in RLHF |

**Preference pairs** pair the correct answer (*chosen*) with a realistic
mistake (*rejected*): a dropped word, an extra word, a wrong word, a typo, a
doubled answer, or a truncated one. The reward model learns from them with
the **Bradley–Terry** loss:

```
loss = −log σ( r(prompt, chosen) − r(prompt, rejected) )
```

Only *differences* in reward matter. That suits GRPO, which normalizes
rewards within each group anyway.

### GRPO: Group Relative Policy Optimization (`grpo.py`)

From DeepSeekMath (Shao et al., 2024, arXiv:2402.03300), Eq. 3–4 and §4.1.2:

1. **Rollout:** take P prompts and sample G answers for each (default P = 8,
   G = 8, so 64 answers per step).
2. **Reward:** score every answer.
3. **Advantage:** `Â_i = (r_i − mean(r_group)) / std(r_group)`. Each answer is
   compared with its siblings for the same prompt, so the group is the
   baseline and no separate value network is needed (unlike PPO). Every
   token of an answer gets the same `Â_i`. A group whose answers all score
   the same carries no signal.
4. **Update:** maximize, averaged per token and then per answer,

   ```
   min( ρ·Â , clip(ρ, 1−ε, 1+ε)·Â )  −  β · KL(π ‖ π_ref)
   ρ = π_θ(token) / π_old(token)               probability ratio vs. the sampling policy
   KL ≈ π_ref/π_θ − log(π_ref/π_θ) − 1          k3 estimator, always ≥ 0
   ```

   **Clipping** (ε = 0.2) limits how far one batch can move the policy.
   **KL to the frozen SFT reference** (β = 0.04, the paper's value) stops the
   policy drifting into text that games the reward. The update repeats μ = 2
   times per rollout; on the first pass ρ = 1 exactly.

Shapes for one step: answers are right-padded into `x, y: (64, 64)`; `mask
(64, 64)` marks answer tokens; per-token log-probs `(64, 64)`; advantages
`(64,)`, broadcast to `(64, 1)`.

### DPO: Direct Preference Optimization (`dpo.py`)

From Rafailov et al., 2023 (arXiv:2305.18290). It skips sampling, the reward
model and the RL loop. The policy itself defines an implicit reward,
`r(x, y) = β·(log π(y|x) − log π_ref(y|x))`, which is plugged into the same
Bradley–Terry loss:

```
loss = −log σ( β·[log π(y_c) − log π_ref(y_c)]  −  β·[log π(y_r) − log π_ref(y_r)] )
```

`--sft-weight α` adds `α · NLL(chosen)` per token (RPO, Pang et al., 2024),
an anchor that stops the chosen answer's own probability from falling.

### Commands

```bash
# 0. starting policy: instruction tuning, 500 steps
python -m tinygpt.finetune --base runs/tiny --task instruct --method lora \
    --targets all --rank 8 --alpha 16 --steps 500 --eval-interval 250 --out-dir runs/rl/sft

# 1. reward model on preference pairs
python -m tinygpt.reward_model --init runs/rl/sft --out-dir runs/rl/rm

# 2. GRPO with the rule reward, or with the learned reward model
python -m tinygpt.grpo --sft runs/rl/sft --reward rule  --learning-rate 3e-4 --steps 300 --out-dir runs/rl/grpo_rule
python -m tinygpt.grpo --sft runs/rl/sft --reward model --reward-model runs/rl/rm \
    --learning-rate 3e-4 --steps 300 --out-dir runs/rl/grpo_rm

# 3. DPO on the same kind of preference pairs
python -m tinygpt.dpo --sft runs/rl/sft --learning-rate 3e-5 --out-dir runs/rl/dpo
python -m tinygpt.dpo --sft runs/rl/sft --sft-weight 1.0 --out-dir runs/rl/dpo_sft

# everything above plus a no-KL ablation, one table (~15 min)
python -m tinygpt.rl_compare --base runs/tiny

# try an RL-tuned model
python -m tinygpt.generate --checkpoint runs/rl/grpo_rule \
    --prompt 'Repeat; green wolf crow\nAnswer; ' --stop '\n'
```

Every stage rebuilds the SFT model's exact train/validation split, so the
validation phrases stay unseen through SFT, the reward model, GRPO and DPO.

### Main options

| command | flag | default | meaning |
|---|---|---|---|
| `grpo` | `--reward` | `rule` | `rule` or `model` (needs `--reward-model DIR`) |
| | `--group-size` / `--prompts-per-step` | `8` / `8` | G answers per prompt, P prompts per step |
| | `--beta` | `0.04` | KL coefficient (0 = no anchor) |
| | `--clip-eps` / `--ppo-epochs` | `0.2` / `2` | PPO clipping ε, update passes μ per rollout |
| | `--temperature` | `1.0` | sampling temperature for rollouts |
| | `--learning-rate` | `1e-3` | **use 3e-4**: 1e-3 drifted and lowered exact match |
| | `--method`, `--rank`, `--alpha`, `--targets` | `lora`, 8, 16, `all` | which parameters RL may change |
| `reward_model` | `--pairs-per-example`, `--steps` | `2`, `300` | training pairs per example, optimizer steps |
| `dpo` | `--beta`, `--learning-rate` | `0.1`, `3e-4` | **use 3e-5** for plain DPO; see the results |
| | `--sft-weight` | `0` | NLL(chosen) anchor weight |

### RL metrics

| metric | meaning |
|---|---|
| exact match / val reward | Greedy answers on the 120 held-out phrases, scored by exact match and by the rule reward |
| rollout reward vs. rule reward | The reward the policy was trained on vs. the true rule score of the same samples. With a learned reward model, a gap between them is the proxy problem. |
| KL to SFT | k3 estimate on sampled held-out answers: how far the policy moved from its starting point |
| clip fraction | Share of answer tokens whose ratio left [1−ε, 1+ε] |
| zero-signal groups | Share of groups whose answers all got the same reward (no gradient) |
| pairwise accuracy | Reward model: how often it ranks chosen above rejected on held-out pairs, overall and per corruption type |
| DPO preference accuracy / implicit rewards | How often the policy's implicit reward prefers chosen, and the mean implicit reward of each side |

### Observed RL results

Run on 2026-12-22, same machine, seed 42, from `python -m tinygpt.rl_compare --base runs/tiny`.
The SFT starting policy is LoRA r=8 on all projections, 500 steps. GRPO
runs 300 steps × 64 sampled answers = 19,200 rollouts. Metrics come from
greedy answers on the 120 held-out phrases.

| stage | exact match ↑ | Repeat | Last word | val reward ↑ | KL to SFT | fables ppl ↓ | train s |
|---|---|---|---|---|---|---|---|
| *SFT starting policy* | 0.392 | 0.117 | 0.667 | 0.621 | 0 | 27.7 | – |
| **GRPO, rule reward** | 0.458 | 0.183 | 0.733 | 0.671 | 0.102 | 35.5 | 225 |
| GRPO, learned reward model | **0.008** | 0.017 | 0.000 | 0.205 | 1.053 | 34.8 | 254 |
| GRPO, rule reward, no KL (β = 0) | 0.458 | 0.167 | 0.750 | 0.665 | 0.143 | 42.2 | 214 |
| DPO (lr 3e-5) | 0.367 | 0.083 | 0.650 | 0.607 | 0.108 | 48.2 | 25 |
| DPO + NLL(chosen) anchor | **0.475** | 0.183 | 0.767 | 0.689 | 0.206 | 319.0 | 24 |

Reward model: 0.848 pairwise accuracy on held-out pairs (chance 0.5). By
corruption type: doubled 1.00, dropped word 1.00, extra word 1.00,
truncated 0.92, **typo 0.65, wrong word 0.66**.

What the numbers show:

1. **RL with a verifiable reward works.** GRPO raised exact match from 0.392
   to 0.458, and the true reward of its own samples climbed steadily (0.45
   at step 50 to 0.56 at step 300). It never sees a correct answer. It only
   sees scores of its own attempts.
2. **Reward hacking (Goodhart's law).** With the learned reward model, the
   optimized reward rose from 1.85 to 2.35 while the true rule reward fell
   from 0.45 to 0.18 and exact match collapsed to 0.008. The policy found
   the reward model's blind spot. The RM can't reliably tell a right word
   from a wrong one (0.66), so the policy answers with a short, well-formed
   word whatever the prompt:

   ```
   Last word; king before -> kees        (expected: before)
   Last word; bone bowl   -> kees        (expected: bowl)
   Repeat; am year        -> all lear    (expected: am year)
   ```

   This is why RLHF systems watch held-out metrics, keep KL penalties, and
   retrain reward models on the policy's own outputs.
3. **The KL anchor limits drift.** Without it (β = 0), exact match was the
   same, but the policy moved further from SFT (KL 0.143 vs 0.102) and forgot
   more of the fables (perplexity 42.2 vs 35.5).
4. **Plain DPO can make things worse.** At a learning rate of 3e-4 (tried
   while developing; not in the table), exact match fell to 0.19 while
   preference accuracy reached 88%. The *chosen* answers' implicit reward
   went negative: the model lowered both answers, the rejected one faster
   ("likelihood displacement"). At 3e-5 it is stable but still slightly
   below SFT (0.367).
5. **Anchoring DPO helps, with a caveat.** Adding NLL(chosen) gave the best
   exact match (0.475) in 1/10 of GRPO's time, because it needs no sampling.
   But that anchor *is* supervised training on correct answers, so part of
   the gain is extra SFT. It also forgot the fables badly (perplexity 319).
6. **RL sharpens, it doesn't create.** Starting GRPO from a weaker SFT model
   (250 steps, 8% exact match; tried while developing) gave little: only
   2–5% of samples were correct, so most groups had no winner to reinforce.
   RL works best when the model already sometimes succeeds.

These are single-seed runs on a tiny synthetic task. Treat gaps of a few
points (0.458 vs 0.475) as noise.

---

## Reference: every linear operation

Shapes use the default model: batch **B**, sequence length **T = 64**,
embedding width **C = 128**, **H = 4** heads of width **D = 32**,
feed-forward width **F = 512**, vocabulary **V = 57**.

### Pretrained model (`tinygpt/model.py`)

| # | operation | code | shapes | params |
|---|---|---|---|---|
| 1 | Token embedding: row lookup, the same as one-hot × E | `token_embedding` | (B,T) → (B,T,C); E is V×C | 7,296 |
| 2 | Position embedding, added to (1) | `position_embedding` | (T,C) broadcast onto (B,T,C) | 8,192 |
| 3 | **Query projection** `x·Wq + bq` | `attn.query` (Dense) | (B,T,128) → (B,T,128); Wq is 128×128 | 16,512 |
| 4 | **Key projection** `x·Wk + bk` | `attn.key` (Dense) | same as above | 16,512 |
| 5 | **Value projection** `x·Wv + bv` | `attn.value` (Dense) | same as above | 16,512 |
| 6 | Split heads (reshape and transpose, no weights) | `_split_heads` | (B,T,C) → (B,H,T,D) | 0 |
| 7 | **Attention scores** `q·kᵀ / √D` | `tf.matmul(q, k, transpose_b=True)` | (B,H,T,D)·(B,H,D,T) → (B,H,T,T) | 0 |
| 8 | Causal mask + softmax *(non-linear)* | `tf.where`, `tf.nn.softmax` | (B,H,T,T), rows sum to 1 | 0 |
| 9 | **Weighted sum of values** | `tf.matmul(weights, v)` | (B,H,T,T)·(B,H,T,D) → (B,H,T,D) | 0 |
| 10 | Merge heads (transpose and reshape) | `tf.transpose`, `tf.reshape` | (B,H,T,D) → (B,T,C) | 0 |
| 11 | **Output projection** `x·Wo + bo` | `attn.out_proj` | (B,T,128) → (B,T,128) | 16,512 |
| 12 | **Feed-forward expand** `x·W1 + b1`, then GELU *(non-linear)* | `ffn.fc_in` | (B,T,128) → (B,T,512) | 66,048 |
| 13 | **Feed-forward contract** `x·W2 + b2` | `ffn.fc_out` | (B,T,512) → (B,T,128) | 65,664 |
| 14 | LayerNorm: normalize *(non-linear)*, then elementwise `γ·x + β` | `ln_1`, `ln_2`, `final_norm` | (B,T,C) → (B,T,C) | 256 each |
| 15 | Residual addition | `x = x + sublayer(...)` | (B,T,C) | 0 |
| 16 | **Output head** `x·W`, no bias | `lm_head` | (B,T,128) → (B,T,57) logits | 7,296 |

Rows 3–15 repeat once per block. That gives **6 Dense layers per block × 4
blocks + `lm_head` = 25 learned linear maps**, with 816,128 parameters in
total. The only non-linear steps are softmax, GELU and LayerNorm's division
by the standard deviation.

Count them yourself:

```
attention per block   4 × (128·128 + 128)          =  66,048
feed-forward per block  128·512 + 512 + 512·128 + 128 = 131,712
layer norms per block   2 × (128 + 128)              =     512
4 blocks                4 × 198,272                  = 793,088
+ embeddings 7,296 + 8,192, final norm 256, lm_head 7,296   = 816,128
```

### Fine-tuning additions (`tinygpt/peft.py`)

`W` is a frozen pretrained kernel of shape (in, out), and `s = α / r`.

| method | operation | shapes (for `query`, r = 4) | trainable |
|---|---|---|---|
| LoRA | `y = x·W + s·(x·A)·B + b`, added **before** the activation | (B,T,128) → (B,T,4) → (B,T,128); A is 128×4, B is 4×128 | A, B: 1,024 per layer |
| Delta-LoRA | Forward pass as LoRA; after each step `t > K`: `W ← W + λ·s·(A_new·B_new − A_old·B_old)` | the update is a full 128×128 matrix | A, B (W moves without a gradient) |
| DoRA | `V' = W + s·A·B`, `W' = m · V' / ‖V'‖` (one norm per output unit), `y = x·W' + b` | m has length 128 | A, B, m: 1,152 per layer |
| Merge | `W_merged = W + s·A·B` (DoRA: `W'`) | 128×128 | – (inference only) |

---

## Reference: metrics

| metric | stage | how it's computed | how to read it |
|---|---|---|---|
| Cross-entropy loss | all | Mean of −log p(correct next token) over every target that isn't padding (`training.masked_token_loss`) | Lower is better. Random guessing gives ln(57) ≈ 4.04. |
| Validation perplexity | train, finetune | exp(mean validation cross-entropy), weighted by token count over the whole validation set | "Choosing among this many equally likely characters." Random ≈ 57. |
| Train loss (dropout off) | train | Same calculation as validation, run on the training split | Compare with validation loss. A growing gap means overfitting. |
| Train loss (running) | train | Mean over the last interval's training batches, with dropout on | Always higher and lags behind. Use it to spot divergence, not to judge the gap. |
| Parameter count | train | Total and per component (`model.parameter_breakdown`) | Model size |
| Throughput | train | Training tokens per second, excluding evaluation time | The first interval is slower because it includes `tf.function` tracing. |
| Gradient norm | train | Global L2 norm of all gradients, before clipping | Spikes or steady growth signal instability. |
| Learning rate | train | Warmup + cosine schedule value at that step | Check the schedule shape. |
| Token accuracy vs best achievable | overfit | Share of argmax predictions that are correct, compared with the best any causal model could reach on that batch | PASS means the training loop can memorize. |
| Target val loss / perplexity | finetune | As above, on the new task's validation data (instruct: response tokens only) | How well the new task is learned |
| Source val perplexity | finetune | Perplexity on the original fables validation set | A rise means **forgetting**. |
| Exact match (overall, Repeat, Last word) | instruct | The greedy answer equals the expected answer exactly, on 120 held-out phrases | Does it follow the instruction on unseen inputs? |
| Trainable params (%) | finetune | Parameters the optimizer updates | Training cost |
| Stored delta params / file size | finetune | Parameters that differ from the base model (`finetune_delta.npz`) | What you'd ship per task |

Every evaluation is appended to `metrics.jsonl` in the run directory, one JSON object per line.

---

## Limitations

**Model and data**

- **Fixed character vocabulary.** The vocabulary is the 57 characters in the
  fables training split. Fine-tuning text cannot use digits, `:`, `-`, `"`,
  or capital J, U, V, X and Z; any of these becomes `<unk>`.
- **Tiny corpus.** About 11 KB of fables, so the model overfits after roughly
  500 steps and generated text stays poor.
- **Short, fixed context.** 64 characters, with learned absolute positions
  that can't be extended after training. An instruction prompt and its
  answer must fit in 64 characters.
- **Synthetic instruction task.** Repeat and Last word test copying, not
  real instruction following.
- **Per-character perplexity.** It can't be compared with word- or
  subword-tokenized models.

**Training and fine-tuning**

- **No exact resume.** Checkpoints store weights, not optimizer state.
- **Merged checkpoints only.** `finetune_delta.npz` is exported, but there
  is no loader to put an adapter back on the base model and keep training it.
- **Adapter scope.** Adapters attach only to the six projections in each
  block, not to the embeddings or `lm_head`.
- **Large Delta-LoRA delta.** Delta-LoRA rewrites the pretrained kernels, so
  the shippable delta is the full size of every adapted matrix (860k
  parameters on the instruct task).
- **No DoRA dropout.** The DoRA layer has no adapter dropout.
- **Fixed comparison suite.** The run list in `compare.py` is hard-coded.
- **RL scope.** RL runs only on the synthetic instruction task, with
  single-turn answers and one outcome reward per answer. The reward model's
  preferences are synthetic corruptions, not human judgments. There is no
  value network (PPO) and no iterative reward-model retraining.
- **RL cost.** Rollouts decode without a KV cache, about 0.75 s per GRPO
  step for 64 answers on CPU.

**Engineering and portability**

- **No KV cache.** Each new token recomputes the whole window.
- **Basic training loop.** No mixed precision, gradient accumulation,
  multi-device training or early stopping. `--save best` picks the best
  checkpoint but doesn't stop the run.
- **Training text must travel with the checkpoint.** `finetune` re-reads the
  base model's training text to measure forgetting. Text inside the project
  is stored as a relative path (`data/tiny_fables.txt`), so moving or cloning
  the folder works. Text outside the project is stored as an absolute path;
  if it moves, pass `--source-data PATH`.
- **Narrow testing.** Tested only on Python 3.12, macOS on Apple Silicon,
  CPU. All results come from one seed (42), so small differences are noise.

---

## Project layout

```
tinygpt/
  tokenizer.py   CharTokenizer: fit / encode / decode / save / load
  data.py        train/val split, next-token windows with tf.data, eval padding
  model.py       GPTConfig, CausalSelfAttention, FeedForward, TransformerBlock, GPTModel
  training.py    masked cross-entropy, train step, evaluation, optimizer, seeding
  checkpoint.py  save/load weights + config + tokenizer
  paths.py       portable (project-relative) paths stored in checkpoint metadata
  train.py       CLI: python -m tinygpt.train
  generate.py    CLI: python -m tinygpt.generate
  overfit.py     CLI: python -m tinygpt.overfit
  peft.py        AdapterDense (LoRA / Delta-LoRA / DoRA), freezing, merging, Delta-LoRA update
  instruct.py    synthetic instruction data, prompt masking, batched greedy decoding, exact match
  finetune.py    CLI: python -m tinygpt.finetune
  compare.py     CLI: python -m tinygpt.compare (all methods x both tasks -> one table)
  rewards.py     rule-based reward, preference pairs, Bradley-Terry reward model
  rl.py          shared RL pieces: rollout batches, log-probs, KL estimate, policy evaluation
  reward_model.py CLI: python -m tinygpt.reward_model
  grpo.py        CLI: python -m tinygpt.grpo (Group Relative Policy Optimization)
  dpo.py         CLI: python -m tinygpt.dpo (Direct Preference Optimization, optional NLL anchor)
  rl_compare.py  CLI: python -m tinygpt.rl_compare (whole RL pipeline -> one table)
tests/           tokenizer, data windows, causal mask, checkpoint reload, overfit, PEFT, instruct, CLIs
data/            tiny_fables.txt, ship_log.txt (both CC0) + ATTRIBUTION.md
requirements.txt, requirements-lock.txt, pyproject.toml
```

## Ideas for next steps

- Swap in a BPE tokenizer and compare perplexity per *character*. Perplexity
  per token isn't comparable across tokenizers.
- Tie `lm_head` to `token_embedding` and compare the parameter count and the
  loss.
- Add a KV cache to `generate` and measure the speedup.
- Plot `metrics.jsonl` to see the overfitting point.
- Sweep LoRA rank (1, 2, 4, 8, 16) and targets on the instruct task to see where capacity runs out.
- Mix a little fables text into fine-tuning batches ("replay") and measure how much forgetting drops.
- Iterative RL: retrain the reward model on the GRPO policy's own samples (DeepSeekMath Algorithm 1).
- A process reward (credit per correct word) instead of one outcome reward per answer.
- A "continue SFT for the same compute" baseline next to GRPO and DPO.

## License

Code: [MIT](LICENSE).
Sample corpora (`data/tiny_fables.txt`, `data/ship_log.txt`): CC0, see `data/ATTRIBUTION.md`.

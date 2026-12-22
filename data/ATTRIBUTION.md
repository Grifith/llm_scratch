# Sample corpus attribution

## `tiny_fables.txt`

- **Author:** Original prose written by Claude (an AI model by Anthropic) on
  2026-12-22, generated for this project at the request of the repository owner.
- **Content:** 24 short fables in plain English, 10,851 characters (about 11 KB). Some retell
  traditional fable plots from the Aesop tradition, such as *The Lion and the
  Mouse*, *The Sun and the Wind* and *The Dog and His Reflection*. Those plots
  are centuries old and in the public domain. The wording here is new, not
  copied from any particular translation.
- **License:** [CC0 1.0 Universal (public domain dedication)](https://creativecommons.org/publicdomain/zero/1.0/).
  You may copy, modify and redistribute it for any purpose without asking
  permission.

This corpus is deliberately tiny so that a CPU training run finishes in a few
minutes. Expect the model to memorize phrases from it, not to learn English.

## `ship_log.txt`

- **Author:** Original prose written by Claude (an AI model by Anthropic) on
  2026-12-22 for this project, as a fine-tuning corpus in a different style
  from the fables: terse, repetitive ship's log entries.
- **Constraint:** it uses only characters in the base model's vocabulary, so
  no character maps to `<unk>`.
- **License:** CC0 1.0 Universal, same as above.

## Instruction-tuning data

Generated at run time by `tinygpt/instruct.py` from words in the fables corpus
(seeded, so it is reproducible). No external data.

## Using your own text

Any UTF-8 `.txt` file works:

```bash
python -m tinygpt.train --data path/to/your_text.txt --out-dir runs/mytext
```

Public-domain books from [Project Gutenberg](https://www.gutenberg.org/) make
good larger corpora. Remove the Gutenberg license header and footer before
training, and check the copyright status for your own country.

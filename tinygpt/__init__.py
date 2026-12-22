"""tinygpt: a small, readable GPT-style language model built with TensorFlow/Keras.

Modules:
    tokenizer  - character-level tokenizer with a saved vocabulary
    data       - train/validation split and tf.data next-token windows
    model      - embeddings, causal multi-head self-attention, transformer blocks
    training   - masked cross-entropy, train step, evaluation (loss / perplexity)
    checkpoint - save/load weights + architecture config + tokenizer together
    train      - CLI: train a model from scratch
    generate   - CLI: load a checkpoint and generate text
    overfit    - CLI: single-batch overfitting sanity check
"""

__version__ = "0.1.0"

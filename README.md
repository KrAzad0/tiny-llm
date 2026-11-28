# Tiny LLM

[![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/KrAzad0/tiny-llm/blob/main/tiny-llm-from-scratch.ipynb)

The Colab notebook trains a byte-pair Transformer from random weights on five human-written books from Project Gutenberg. A sixth book is held out for validation. Run all cells to test continuations about a space station, a smartphone, and a video game. The notebook works on a CPU and uses a larger configuration on a CUDA runtime.

The command-line demo trains a small, GPT-style language model from random weights on a CPU. It includes an original dataset of observatory field notes and a trained checkpoint you can use immediately. The model learns the style of the notes, and its continuations can misspell words, repeat phrases, or cut off mid-sentence.

## Run it

Use Python 3.9 or later. From the `tiny-llm` folder, install NumPy into a virtual environment.

```sh
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

On Windows PowerShell, activate the environment with `.venv\Scripts\Activate.ps1` and use `py -3` to create it if `python3` is unavailable.

Generate a continuation from the included `checkpoint.npz`.

```sh
python llm.py generate --prompt "At dawn, I" --max-new-tokens 100 --temperature 0.5 --top-k 12 --seed 7
```

Train a fresh model and save it to a new file.

```sh
python llm.py train --checkpoint my-model.npz
python llm.py generate --checkpoint my-model.npz --prompt "At dawn, I"
```

To train on your own UTF-8 text, supply two separate files. Keep the validation text independent of the training text to measure how well the model generalizes. Each file must contain more bytes than the chosen context length.

```sh
python llm.py train --train-text train.txt --validation-text validation.txt --checkpoint custom.npz
```

Run `python llm.py train --help` for model size, training length, and evaluation options. Run `python llm.py generate --help` for sampling options. Generation length counts UTF-8 bytes.

## Included checkpoint

The checkpoint has 120,832 parameters and a 64-byte context window. It trained for 1,400 updates on 32 journal entries. On fixed text windows sampled from seven separate entries, mean cross-entropy dropped from 5.5534 at initialization to 1.3885 nats per byte. Held-out perplexity dropped from 258.12 to 4.01.

Score the included checkpoint and repeat the training run.

```sh
python llm.py eval --eval-batches 16
python llm.py train --steps 1400 --eval-every 200 --eval-batches 16 --checkpoint my-model.npz
```

## How it works

- `byte_tokenizer.py` maps UTF-8 text to 256 possible byte tokens. A character may span multiple tokens.
- `model.py` implements a decoder-only Transformer with learned positions, causal multi-head self-attention, and feed-forward layers. It computes gradients explicitly in NumPy.
- `llm.py` trains the model to predict the next byte with AdamW and monitors cross-entropy on held-out text. It generates one byte at a time, using the most recent context window.

The default context is 64 bytes. At larger widths, pay attention to memory and training time. A wider model and longer context are available through the training flags, and meaningful gains will depend on the amount and quality of training text.

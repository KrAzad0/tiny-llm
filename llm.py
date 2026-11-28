"""Train and sample a byte-level language model using only NumPy."""

import argparse
from dataclasses import asdict
import json
import math
import os
from pathlib import Path
import tempfile
import time
from zipfile import BadZipFile

# Small matrix products benefit from keeping BLAS thread overhead low.
for variable in ("OPENBLAS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "OMP_NUM_THREADS"):
    os.environ.setdefault(variable, "1")

import numpy as np

from byte_tokenizer import VOCAB_SIZE, decode, encode
from model import Config, Transformer


DATA_DIR = Path(__file__).resolve().parent / "data"
DEFAULT_CHECKPOINT = Path("checkpoint.npz")
CHECKPOINT_VERSION = 1
VALIDATION_SEED = 1


class AdamW:
    """Adam with bias correction, global gradient clipping, and weight decay."""

    def __init__(self, parameters, learning_rate):
        self.learning_rate = learning_rate
        self.weight_decay = 0.01
        self.max_norm = 1.0
        self.beta1 = 0.9
        self.beta2 = 0.999
        self.epsilon = 1e-8
        self.step_count = 0
        self.first = {name: np.zeros_like(value) for name, value in parameters.items()}
        self.second = {name: np.zeros_like(value) for name, value in parameters.items()}

    def step(self, parameters, gradients):
        squared_norm = 0.0
        for gradient in gradients.values():
            flat = gradient.ravel()
            squared_norm += float(flat @ flat)
        norm = math.sqrt(squared_norm)
        if not math.isfinite(norm):
            raise ValueError("Training produced a non-finite gradient.")
        clip_scale = self.max_norm / max(norm, self.max_norm)

        self.step_count += 1
        first_correction = 1.0 - self.beta1 ** self.step_count
        second_correction = 1.0 - self.beta2 ** self.step_count
        for name, parameter in parameters.items():
            gradient = gradients[name] * clip_scale
            first = self.first[name]
            second = self.second[name]
            first *= self.beta1
            first += (1.0 - self.beta1) * gradient
            second *= self.beta2
            second += (1.0 - self.beta2) * gradient**2
            if parameter.ndim >= 2:
                parameter *= 1.0 - self.learning_rate * self.weight_decay
            mean = first / first_correction
            rms = np.sqrt(second / second_correction)
            parameter -= self.learning_rate * mean / (rms + self.epsilon)


def read_tokens(path, context_length):
    data = path.read_bytes()
    try:
        data.decode("utf-8")
    except UnicodeDecodeError as exc:
        raise ValueError(f"{path} must contain UTF-8 text.") from exc
    if len(data) <= context_length:
        raise ValueError(f"{path} needs at least {context_length + 1} bytes.")
    # Each byte is its own token. A view avoids building a large Python list.
    return np.frombuffer(data, dtype=np.uint8)


def sample_batch(data, offsets, batch_size, rng):
    number_of_windows = len(data) - len(offsets) + 1
    starts = rng.integers(0, number_of_windows, size=batch_size)
    windows = data[starts[:, None] + offsets].astype(np.int64)
    return windows[:, :-1], windows[:, 1:]


def validation_batches(data, context_length, batch_size, count):
    offsets = np.arange(context_length + 1)
    rng = np.random.default_rng(VALIDATION_SEED)
    return [sample_batch(data, offsets, batch_size, rng) for _ in range(count)]


def validation_loss(model, batches):
    loss = math.fsum(model.loss(tokens, targets) for tokens, targets in batches)
    loss /= len(batches)
    if not math.isfinite(loss):
        raise ValueError("Validation produced a non-finite loss.")
    return loss


def validation_summary(loss):
    perplexity = math.exp(loss) if loss < 709.0 else math.inf
    return f"validation loss {loss:.4f} | validation perplexity {perplexity:.2f}"


def save_checkpoint(path, model):
    """Write an inference checkpoint atomically so readers see a complete file."""
    path.parent.mkdir(parents=True, exist_ok=True)
    metadata = json.dumps(asdict(model.config))
    temporary_path = None
    try:
        with tempfile.NamedTemporaryFile(
            dir=path.parent, prefix=f".{path.name}.", suffix=".tmp", delete=False
        ) as destination:
            temporary_path = Path(destination.name)
            np.savez_compressed(
                destination, version=CHECKPOINT_VERSION, config=metadata, **model.params
            )
        temporary_path.replace(path)
    finally:
        if temporary_path is not None:
            temporary_path.unlink(missing_ok=True)


def load_checkpoint(path):
    try:
        with np.load(path, allow_pickle=False) as archive:
            if archive["version"].item() != CHECKPOINT_VERSION:
                raise ValueError("unsupported checkpoint version")
            metadata = json.loads(archive["config"].item())
            if not isinstance(metadata, dict) or set(metadata) != set(asdict(Config())):
                raise ValueError("unexpected model configuration")
            if any(type(value) is not int for value in metadata.values()):
                raise ValueError("invalid model configuration")
            config = Config(**metadata)
            if config.vocab_size != VOCAB_SIZE:
                raise ValueError("the checkpoint does not use the byte vocabulary")
            model = Transformer(config)
            if set(archive.files) != {"version", "config", *model.params}:
                raise ValueError("unexpected model parameters")
            for name, parameter in model.params.items():
                value = archive[name]
                if value.shape != parameter.shape or value.dtype != parameter.dtype:
                    raise ValueError(f"incompatible weights for {name}")
                if not np.isfinite(value).all():
                    raise ValueError(f"non-finite weights for {name}")
                parameter[...] = value
    except (BadZipFile, EOFError, KeyError, TypeError, ValueError) as exc:
        raise ValueError(f"Invalid checkpoint {path} ({exc}).") from exc
    return model


def train(args):
    if (args.train_text is None) != (args.validation_text is None):
        raise ValueError("Provide both --train-text and --validation-text for custom data.")
    train_path = args.train_text or DATA_DIR / "train.txt"
    validation_path = args.validation_text or DATA_DIR / "validation.txt"
    if train_path.resolve() == validation_path.resolve():
        raise ValueError("Training and validation need separate text files.")
    if args.checkpoint.resolve() in (train_path.resolve(), validation_path.resolve()):
        raise ValueError("Choose a checkpoint path separate from the text files.")

    config = Config(
        vocab_size=VOCAB_SIZE,
        context_length=args.context_length,
        d_model=args.d_model,
        n_heads=args.n_heads,
        n_layers=args.n_layers,
    )
    train_data = read_tokens(train_path, config.context_length)
    valid_data = read_tokens(validation_path, config.context_length)
    if np.array_equal(train_data, valid_data):
        raise ValueError("Training and validation need different text.")
    valid_batches = validation_batches(
        valid_data, config.context_length, args.batch_size, args.eval_batches
    )
    model = Transformer(config, seed=args.seed)
    optimizer = AdamW(model.params, args.learning_rate)
    rng = np.random.default_rng(args.seed)
    offsets = np.arange(config.context_length + 1)
    parameter_count = sum(parameter.size for parameter in model.params.values())
    print(
        f"{parameter_count:,} parameters | {len(train_data):,} training bytes | "
        f"{len(valid_data):,} validation bytes",
        flush=True,
    )
    loss = validation_loss(model, valid_batches)
    print(f"step 0/{args.steps} | {validation_summary(loss)}", flush=True)

    start = time.monotonic()
    interval_loss = 0.0
    interval_steps = 0
    for step in range(1, args.steps + 1):
        tokens, targets = sample_batch(train_data, offsets, args.batch_size, rng)
        loss, gradients = model.loss_and_gradients(tokens, targets)
        if not math.isfinite(loss):
            raise ValueError("Training produced a non-finite loss.")
        optimizer.step(model.params, gradients)
        interval_loss += loss
        interval_steps += 1
        if step % args.eval_every == 0 or step == args.steps:
            loss = validation_loss(model, valid_batches)
            save_checkpoint(args.checkpoint, model)
            print(
                f"step {step}/{args.steps} | training loss {interval_loss / interval_steps:.4f} "
                f"| {validation_summary(loss)} | {time.monotonic() - start:.1f}s",
                flush=True,
            )
            interval_loss = 0.0
            interval_steps = 0
    print(f"Saved checkpoint to {args.checkpoint}")


def evaluate(args):
    model = load_checkpoint(args.checkpoint)
    context_length = model.config.context_length
    data = read_tokens(args.validation_text, context_length)
    batches = validation_batches(data, context_length, args.batch_size, args.eval_batches)
    print(validation_summary(validation_loss(model, batches)))


def sample_token(logits, temperature, top_k, rng):
    if temperature == 0:
        return int(np.argmax(logits))
    candidates = np.arange(len(logits))
    if 0 < top_k < len(logits):
        candidates = np.argsort(logits, kind="stable")[-top_k:]
    scores = logits[candidates].astype(np.float64)
    with np.errstate(over="ignore"):
        scores = (scores - scores.max()) / temperature
    weights = np.exp(scores)
    return int(rng.choice(candidates, p=weights / weights.sum()))


def generate(args):
    model = load_checkpoint(args.checkpoint)
    context_length = model.config.context_length
    tokens = encode(args.prompt)
    if not tokens:
        tokens = encode("\n")
    hidden_prefix = len(tokens) if not args.prompt else 0
    rng = np.random.default_rng(args.seed)
    for _ in range(args.max_new_tokens):
        context = np.asarray(tokens[-context_length:], dtype=np.int64)[None, :]
        logits = model.forward(context)[0, -1]
        tokens.append(sample_token(logits, args.temperature, args.top_k, rng))
    print(decode(tokens[hidden_prefix:]))


def nonnegative_int(value):
    number = int(value)
    if number < 0:
        raise argparse.ArgumentTypeError("expected a nonnegative integer")
    return number


def positive_int(value):
    number = nonnegative_int(value)
    if number == 0:
        raise argparse.ArgumentTypeError("expected a positive integer")
    return number


def nonnegative_float(value):
    number = float(value)
    if not math.isfinite(number) or number < 0:
        raise argparse.ArgumentTypeError("expected a finite, nonnegative number")
    return number


def positive_float(value):
    number = nonnegative_float(value)
    if number == 0:
        raise argparse.ArgumentTypeError("expected a positive number")
    return number


def top_k_value(value):
    number = nonnegative_int(value)
    if number > VOCAB_SIZE:
        raise argparse.ArgumentTypeError(f"expected an integer from 0 to {VOCAB_SIZE}")
    return number


def build_parser():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    training = commands.add_parser("train", help="train a model from random weights")
    evaluation = commands.add_parser("eval", help="score a checkpoint on held-out text")
    generation = commands.add_parser("generate", help="continue a prompt using a checkpoint")
    defaults = Config()

    for command in (training, evaluation, generation):
        command.add_argument(
            "--checkpoint", type=Path, default=DEFAULT_CHECKPOINT,
            help="model checkpoint file (default: %(default)s)",
        )
    for command in (training, evaluation):
        command.add_argument(
            "--batch-size", type=positive_int, default=8,
            help="text windows per batch (default: %(default)s)",
        )
        command.add_argument(
            "--eval-batches", type=positive_int, default=8,
            help="batches scored during each validation (default: %(default)s)",
        )
    for command in (training, generation):
        command.add_argument("--seed", type=nonnegative_int, default=0)

    training.add_argument("--train-text", type=Path, help="custom UTF-8 training file")
    training.add_argument("--validation-text", type=Path, help="custom held-out UTF-8 file")
    training.add_argument("--steps", type=positive_int, default=1000)
    training.add_argument(
        "--context-length", type=positive_int, default=defaults.context_length,
        help="maximum input length in bytes (default: %(default)s)",
    )
    training.add_argument("--d-model", type=positive_int, default=defaults.d_model)
    training.add_argument("--n-heads", type=positive_int, default=defaults.n_heads)
    training.add_argument("--n-layers", type=positive_int, default=defaults.n_layers)
    training.add_argument("--learning-rate", type=positive_float, default=0.001)
    training.add_argument(
        "--eval-every", type=positive_int, default=100,
        help="steps between validation and checkpoint saves (default: %(default)s)",
    )
    training.set_defaults(run=train)

    evaluation.add_argument("--validation-text", type=Path, default=DATA_DIR / "validation.txt")
    evaluation.set_defaults(run=evaluate)

    generation.add_argument("--prompt", default="")
    generation.add_argument(
        "--max-new-tokens", type=nonnegative_int, default=200,
        help="number of bytes to generate (default: %(default)s)",
    )
    generation.add_argument("--temperature", type=nonnegative_float, default=0.8, help="0 is greedy")
    generation.add_argument("--top-k", type=top_k_value, default=24, help="0 uses the whole vocabulary")
    generation.set_defaults(run=generate)
    return parser


def main():
    parser = build_parser()
    args = parser.parse_args()
    try:
        args.run(args)
    except (OSError, ValueError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()

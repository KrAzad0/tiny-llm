"""A decoder-only Transformer implemented with NumPy and explicit gradients."""

from dataclasses import dataclass
import math
from typing import NamedTuple, Optional

import numpy as np


@dataclass(frozen=True)
class Config:
    vocab_size: int = 256
    context_length: int = 64
    d_model: int = 64
    n_heads: int = 4
    n_layers: int = 2

    def __post_init__(self):
        for name, value in vars(self).items():
            if type(value) is not int or value <= 0:
                raise ValueError(f"{name} must be a positive integer")
        if self.d_model % self.n_heads:
            raise ValueError("d_model must be divisible by n_heads")


class _NormCache(NamedTuple):
    normalized: np.ndarray
    inverse_std: np.ndarray


class _AttentionCache(NamedTuple):
    query: np.ndarray
    key: np.ndarray
    value: np.ndarray
    weights: np.ndarray


class _BlockCache(NamedTuple):
    attention_input: np.ndarray
    attention_norm: _NormCache
    attention: _AttentionCache
    mixed_heads: np.ndarray
    mlp_input: np.ndarray
    mlp_norm: _NormCache
    hidden: np.ndarray
    activated: np.ndarray
    gelu_tanh: np.ndarray


class _ForwardCache(NamedTuple):
    blocks: list[_BlockCache]
    output_input: np.ndarray
    final_norm: _NormCache


def _layer_norm(x, scale, bias):
    centered = x - x.mean(axis=-1, keepdims=True)
    variance = (centered * centered).mean(axis=-1, keepdims=True)
    inverse_std = 1 / np.sqrt(variance + np.float32(1e-5))
    normalized = centered * inverse_std
    return normalized * scale + bias, _NormCache(normalized, inverse_std)


def _layer_norm_backward(gradient, scale, cache):
    normalized, inverse_std = cache
    scale_gradient = (gradient * normalized).sum(axis=(0, 1))
    bias_gradient = gradient.sum(axis=(0, 1))
    scaled = gradient * scale
    average = scaled.mean(axis=-1, keepdims=True)
    projection = (scaled * normalized).mean(axis=-1, keepdims=True)
    input_gradient = inverse_std * (scaled - average - normalized * projection)
    return input_gradient, scale_gradient, bias_gradient


def _linear_backward(gradient, inputs, weights):
    flat_inputs = inputs.reshape(-1, inputs.shape[-1])
    flat_gradient = gradient.reshape(-1, gradient.shape[-1])
    return gradient @ weights.T, flat_inputs.T @ flat_gradient, flat_gradient.sum(axis=0)


_GELU_SCALE = np.float32(math.sqrt(2 / math.pi))
_GELU_CUBIC = np.float32(0.044715)


def _gelu(x):
    tanh = np.tanh(_GELU_SCALE * x * (1 + _GELU_CUBIC * x * x))
    return 0.5 * x * (1 + tanh), tanh


def _gelu_backward(gradient, x, tanh):
    inner_slope = _GELU_SCALE * (1 + 3 * _GELU_CUBIC * x * x)
    slope = 0.5 * (1 + tanh + x * (1 - tanh * tanh) * inner_slope)
    return gradient * slope


def _cross_entropy(logits, targets, compute_gradient):
    # Reuse the private logits buffer for stable exponentiation and gradients.
    flat = logits.reshape(-1, logits.shape[-1])
    row = np.arange(flat.shape[0])
    label = targets.reshape(-1)
    flat -= flat.max(axis=-1, keepdims=True)
    target_logits = flat[row, label]
    np.exp(flat, out=flat)
    totals = flat.sum(axis=-1)
    loss = float((np.log(totals) - target_logits).mean())
    if not compute_gradient:
        return loss, None
    flat /= totals[:, None]
    flat[row, label] -= 1
    flat /= len(row)
    return loss, logits


class Transformer:
    """Predict the next token at every position of an input sequence."""

    def __init__(self, config: Config, seed: int = 0):
        self.config = config
        self.params: dict[str, np.ndarray] = {}
        rng = np.random.default_rng(seed)
        width = config.d_model
        hidden = 4 * width
        self._head_width = width // config.n_heads
        self._attention_scale = np.float32(self._head_width ** -0.5)
        self._future_mask = np.triu(
            np.ones((config.context_length, config.context_length), dtype=bool),
            k=1,
        )

        def weight(name, shape, std=0.02):
            self.params[name] = rng.standard_normal(shape, dtype=np.float32) * np.float32(std)

        def bias(name, size):
            self.params[name] = np.zeros(size, dtype=np.float32)

        def norm(name):
            self.params[name + ".scale"] = np.ones(width, dtype=np.float32)
            bias(name + ".bias", width)

        weight("token_embedding", (config.vocab_size, width))
        weight("position_embedding", (config.context_length, width))
        # Scale the two residual projections in each block with network depth.
        residual_std = 0.02 / math.sqrt(2 * config.n_layers)
        for index in range(config.n_layers):
            prefix = f"blocks.{index}."
            norm(prefix + "ln1")
            weight(prefix + "qkv.weight", (width, 3 * width))
            bias(prefix + "qkv.bias", 3 * width)
            weight(prefix + "attention.weight", (width, width), residual_std)
            bias(prefix + "attention.bias", width)
            norm(prefix + "ln2")
            weight(prefix + "mlp_in.weight", (width, hidden))
            bias(prefix + "mlp_in.bias", hidden)
            weight(prefix + "mlp_out.weight", (hidden, width), residual_std)
            bias(prefix + "mlp_out.bias", width)
        norm("final_norm")
        bias("output_bias", config.vocab_size)

    def _check_ids(self, ids, name):
        if ids.dtype.kind not in "iu":
            raise ValueError(f"{name} must contain integer token IDs")
        if ids.min() < 0 or ids.max() >= self.config.vocab_size:
            raise ValueError(f"{name} must contain IDs in [0, {self.config.vocab_size})")

    def _tokens(self, tokens):
        tokens = np.asarray(tokens)
        if tokens.ndim != 2 or not tokens.shape[0] or not tokens.shape[1]:
            raise ValueError("tokens must have nonempty (batch, sequence) dimensions")
        if tokens.shape[1] > self.config.context_length:
            raise ValueError(f"sequence exceeds context length {self.config.context_length}")
        self._check_ids(tokens, "tokens")
        return tokens

    def _targets(self, targets, tokens):
        targets = np.asarray(targets)
        if targets.shape != tokens.shape:
            raise ValueError("targets must have the same shape as tokens")
        self._check_ids(targets, "targets")
        return targets

    def _attention(self, qkv):
        batch, length, _ = qkv.shape
        heads = self.config.n_heads
        # Split the projection into three tensors of shape (batch, heads, time, head width).
        query, key, value = qkv.reshape(batch, length, 3, heads, self._head_width).transpose(
            2, 0, 3, 1, 4
        )
        weights = (query @ key.swapaxes(-1, -2)) * self._attention_scale
        np.copyto(weights, -np.inf, where=self._future_mask[:length, :length])
        weights -= weights.max(axis=-1, keepdims=True)
        np.exp(weights, out=weights)
        weights /= weights.sum(axis=-1, keepdims=True)

        outputs = weights @ value
        mixed_heads = outputs.transpose(0, 2, 1, 3).reshape(batch, length, self.config.d_model)
        return mixed_heads, _AttentionCache(query, key, value, weights)

    def _attention_backward(self, gradient, cache):
        batch, length, _ = gradient.shape
        query, key, value, weights = cache
        heads = self.config.n_heads
        head_gradient = gradient.reshape(batch, length, heads, self._head_width).transpose(
            0, 2, 1, 3
        )

        weight_gradient = head_gradient @ value.swapaxes(-1, -2)
        # The softmax gradient is zero wherever the causal mask set a weight to zero.
        average = (weight_gradient * weights).sum(axis=-1, keepdims=True)
        score_gradient = weights * (weight_gradient - average) * self._attention_scale
        query_gradient = score_gradient @ key
        key_gradient = score_gradient.swapaxes(-1, -2) @ query
        value_gradient = weights.swapaxes(-1, -2) @ head_gradient

        stacked = np.stack((query_gradient, key_gradient, value_gradient), axis=2)
        return stacked.transpose(0, 3, 2, 1, 4).reshape(batch, length, -1)

    def _block(self, x, prefix, caches):
        p = self.params
        attention_input, attention_norm = _layer_norm(
            x, p[prefix + "ln1.scale"], p[prefix + "ln1.bias"]
        )
        qkv = attention_input @ p[prefix + "qkv.weight"] + p[prefix + "qkv.bias"]
        mixed_heads, attention = self._attention(qkv)
        x = x + (mixed_heads @ p[prefix + "attention.weight"] + p[prefix + "attention.bias"])

        mlp_input, mlp_norm = _layer_norm(x, p[prefix + "ln2.scale"], p[prefix + "ln2.bias"])
        hidden = mlp_input @ p[prefix + "mlp_in.weight"] + p[prefix + "mlp_in.bias"]
        activated, gelu_tanh = _gelu(hidden)
        x = x + (activated @ p[prefix + "mlp_out.weight"] + p[prefix + "mlp_out.bias"])

        if caches is not None:
            caches.append(_BlockCache(
                attention_input, attention_norm, attention, mixed_heads,
                mlp_input, mlp_norm, hidden, activated, gelu_tanh,
            ))
        return x

    def _block_backward(self, output_gradient, prefix, cache, gradients):
        p = self.params
        g = gradients

        gradient, g[prefix + "mlp_out.weight"], g[prefix + "mlp_out.bias"] = _linear_backward(
            output_gradient, cache.activated, p[prefix + "mlp_out.weight"]
        )
        gradient = _gelu_backward(gradient, cache.hidden, cache.gelu_tanh)
        gradient, g[prefix + "mlp_in.weight"], g[prefix + "mlp_in.bias"] = _linear_backward(
            gradient, cache.mlp_input, p[prefix + "mlp_in.weight"]
        )
        gradient, g[prefix + "ln2.scale"], g[prefix + "ln2.bias"] = _layer_norm_backward(
            gradient, p[prefix + "ln2.scale"], cache.mlp_norm
        )
        post_attention_gradient = output_gradient + gradient

        gradient, g[prefix + "attention.weight"], g[prefix + "attention.bias"] = _linear_backward(
            post_attention_gradient, cache.mixed_heads, p[prefix + "attention.weight"]
        )
        gradient = self._attention_backward(gradient, cache.attention)
        gradient, g[prefix + "qkv.weight"], g[prefix + "qkv.bias"] = _linear_backward(
            gradient, cache.attention_input, p[prefix + "qkv.weight"]
        )
        gradient, g[prefix + "ln1.scale"], g[prefix + "ln1.bias"] = _layer_norm_backward(
            gradient, p[prefix + "ln1.scale"], cache.attention_norm
        )
        return post_attention_gradient + gradient

    def _forward(
        self, tokens: np.ndarray, retain_cache: bool
    ) -> tuple[np.ndarray, Optional[_ForwardCache]]:
        p = self.params
        length = tokens.shape[1]
        x = p["token_embedding"][tokens] + p["position_embedding"][:length]
        blocks = [] if retain_cache else None
        for index in range(self.config.n_layers):
            x = self._block(x, f"blocks.{index}.", blocks)

        output_input, final_norm = _layer_norm(x, p["final_norm.scale"], p["final_norm.bias"])
        # Tie the token embedding and output projection weights.
        logits = output_input @ p["token_embedding"].T + p["output_bias"]
        cache = _ForwardCache(blocks, output_input, final_norm) if retain_cache else None
        return logits, cache

    def forward(self, tokens) -> np.ndarray:
        """Return logits of shape (batch, sequence, vocabulary)."""
        logits, _ = self._forward(self._tokens(tokens), retain_cache=False)
        return logits

    def loss(self, tokens, targets) -> float:
        """Compute mean next-token cross-entropy."""
        tokens = self._tokens(tokens)
        targets = self._targets(targets, tokens)
        logits, _ = self._forward(tokens, retain_cache=False)
        loss, _ = _cross_entropy(logits, targets, compute_gradient=False)
        return loss

    def loss_and_gradients(self, tokens, targets) -> tuple[float, dict[str, np.ndarray]]:
        """Compute mean cross-entropy and its gradient for every parameter."""
        tokens = self._tokens(tokens)
        targets = self._targets(targets, tokens)
        logits, cache = self._forward(tokens, retain_cache=True)
        loss, logits_gradient = _cross_entropy(logits, targets, compute_gradient=True)
        p = self.params
        gradients: dict[str, np.ndarray] = {}

        gradient, projection_gradient, gradients["output_bias"] = _linear_backward(
            logits_gradient, cache.output_input, p["token_embedding"].T
        )
        gradients["token_embedding"] = projection_gradient.T
        gradient, gradients["final_norm.scale"], gradients["final_norm.bias"] = _layer_norm_backward(
            gradient, p["final_norm.scale"], cache.final_norm
        )
        for index in reversed(range(self.config.n_layers)):
            gradient = self._block_backward(
                gradient, f"blocks.{index}.", cache.blocks[index], gradients
            )

        # Repeated token IDs must each contribute to the input embedding's gradient.
        np.add.at(gradients["token_embedding"], tokens, gradient)
        gradients["position_embedding"] = np.zeros_like(p["position_embedding"])
        gradients["position_embedding"][:tokens.shape[1]] = gradient.sum(axis=0)
        return loss, gradients

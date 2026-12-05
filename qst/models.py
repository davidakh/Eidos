"""Two models that try to rebuild the hidden states."""

from __future__ import annotations

import math

import mlx.core as mx
import mlx.nn as nn
import numpy as np

def all_configs(n: int) -> mx.array:
    idx = mx.arange(2**n)[:, None]
    shifts = mx.arange(n - 1, -1, -1)[None, :]
    return mx.right_shift(idx, shifts) & 1


def log_softmax(x: mx.array) -> mx.array:
    return x - mx.logsumexp(x, axis=-1, keepdims=True)


def pick(x: mx.array, s: mx.array) -> mx.array:
    return mx.take_along_axis(x, s[..., None], axis=-1).squeeze(-1)

# Transformer

class MPLinear(nn.Linear):
    def __call__(self, x, dtype=mx.float32):
        y = x.astype(dtype) @ self.weight.astype(dtype).T
        return y + self.bias.astype(dtype)

class Block(nn.Module):
    def __init__(self, d: int, heads: int):
        super().__init__()
        self.ln1 = nn.LayerNorm(d)
        self.qkv = MPLinear(d, 3 * d)
        self.proj = MPLinear(d, d)
        self.ln2 = nn.LayerNorm(d)
        self.fc1 = MPLinear(d, 4 * d)
        self.fc2 = MPLinear(4 * d, d)
        self.heads = heads

    def __call__(self, x, dtype):
        b, t, d = x.shape
        hd = d // self.heads
        q, k, v = mx.split(self.qkv(self.ln1(x), dtype), 3, axis=-1)
        q, k, v = (z.reshape(b, t, self.heads, hd).transpose(0, 2, 1, 3) for z in (q, k, v))
        a = mx.fast.scaled_dot_product_attention(q, k, v, scale=1 / math.sqrt(hd), mask="causal")
        a = a.transpose(0, 2, 1, 3).reshape(b, t, d)
        x = x + self.proj(a, dtype).astype(mx.float32)
        h = nn.gelu(self.fc1(self.ln2(x), dtype))
        return x + self.fc2(h, dtype).astype(mx.float32)

class QuantumTransformer(nn.Module):
    BOS = 2

    def __init__(self, n_qubits: int, d_model: int = 128, n_layers: int = 4,
                 n_heads: int = 4, positive: bool = True):
        super().__init__()
        self.n = n_qubits
        self.positive = positive
        self.compute_dtype = mx.float32
        self.tok = nn.Embedding(3, d_model)
        self.pos = nn.Embedding(n_qubits, d_model)
        self.blocks = [Block(d_model, n_heads) for _ in range(n_layers)]
        self.ln = nn.LayerNorm(d_model)
        self.prob_head = nn.Linear(d_model, 2)
        if not positive:
            self.phase_head = nn.Linear(d_model, 2)
        new = []
        for name, p in nn.utils.tree_flatten(self.parameters()):
            if p.ndim == 2:
                new.append((name, 0.02 * mx.random.normal(p.shape)))
            elif name.endswith("bias"):
                new.append((name, mx.zeros(p.shape)))
        self.update(nn.utils.tree_unflatten(new))

    def log_psi(self, s: mx.array):
        shape = s.shape[:-1]
        s = s.reshape(-1, self.n)
        start = mx.full((s.shape[0], 1), self.BOS, dtype=s.dtype)
        inp = mx.concatenate([start, s[:, :-1]], axis=1)
        h = self.tok(inp) + self.pos.weight[None]
        for blk in self.blocks:
            h = blk(h, self.compute_dtype)
        h = self.ln(h)
        logp = pick(log_softmax(self.prob_head(h)), s).sum(-1)    # log P(s)
        if self.positive:
            phase = mx.zeros_like(logp)
        else:
            phase = pick(self.phase_head(h), s).sum(-1)
        return (0.5 * logp).reshape(shape), phase.reshape(shape)

# RNN Baseline

class QuantumRNN(nn.Module):
    BOS = 2

    def __init__(self, n_qubits: int, hidden: int = 256, n_layers: int = 2, positive: bool = True):
        super().__init__()
        self.n = n_qubits
        self.positive = positive
        self.compute_dtype = mx.float32  # recurrent steps are sequential: keep fp32
        self.tok = nn.Embedding(3, hidden)
        self.grus = [nn.GRU(hidden, hidden) for _ in range(n_layers)]
        self.prob_head = nn.Linear(hidden, 2)
        if not positive:
            self.phase_head = nn.Linear(hidden, 2)

    def log_psi(self, s: mx.array):
        shape = s.shape[:-1]
        s = s.reshape(-1, self.n)
        start = mx.full((s.shape[0], 1), self.BOS, dtype=s.dtype)
        h = self.tok(mx.concatenate([start, s[:, :-1]], axis=1))
        for gru in self.grus:
            h = gru(h)
        logp = pick(log_softmax(self.prob_head(h)), s).sum(-1)
        if self.positive:
            phase = mx.zeros_like(logp)
        else:
            phase = pick(self.phase_head(h), s).sum(-1)
        return (0.5 * logp).reshape(shape), phase.reshape(shape)

# RBM Baseline

class RBMScore(nn.Module):
    def __init__(self, n: int, n_hidden: int):
        super().__init__()
        self.a = mx.zeros((n,))
        self.b = mx.zeros((n_hidden,))
        self.W = 0.01 * mx.random.normal((n_hidden, n))

    def __call__(self, s):
        s = s.astype(mx.float32)
        return s @ self.a + nn.softplus(s @ self.W.T + self.b).sum(-1)

class RBM(nn.Module):
    def __init__(self, n_qubits: int, alpha: int = 1, positive: bool = True):
        super().__init__()
        self.n = n_qubits
        self.positive = positive
        self.compute_dtype = mx.float32  # tiny model: always full precision
        self.amp = RBMScore(n_qubits, alpha * n_qubits)
        if not positive:
            self.ph = RBMScore(n_qubits, alpha * n_qubits)

    def log_psi(self, s: mx.array):
        configs = all_configs(self.n)
        log_z = mx.logsumexp(self.amp(configs), axis=0)  # exact normalization
        logmod = 0.5 * (self.amp(s) - log_z)
        phase = mx.zeros_like(logmod) if self.positive else 0.5 * self.ph(s)
        return logmod, phase

# Model Sizes

MODEL_SIZES = {
    "tf1m":  (128, 4, 4, 1e-3, 3000),
    "tf5m":  (256, 6, 8, 5e-4, 3000),
    "tf25m": (512, 8, 8, 3e-4, 3000),
    "tftiny": (32, 2, 2, 3e-3, 1000),
}

RNN_SIZES = {
    "rnn1m": (256, 2, 1e-3, 3000),
    "rnntiny": (32, 1, 3e-3, 1000)
}

RBM_SIZES = {
    "rbm1": (1, 3e-2, 20000),
    "rbm4": (4, 3e-2, 20000)
}

def default_steps(name: str) -> int:
    return (MODEL_SIZES.get(name) or RNN_SIZES.get(name) or RBM_SIZES[name])[-1]


def build_model(name: str, n_qubits: int, positive: bool):
    if name in MODEL_SIZES:
        d, l, h, lr, _ = MODEL_SIZES[name]
        return QuantumTransformer(n_qubits, d, l, h, positive=positive), lr
    if name in RNN_SIZES:
        hidden, layers, lr, _ = RNN_SIZES[name]
        return QuantumRNN(n_qubits, hidden, layers, positive=positive), lr
    if name in RBM_SIZES:
        alpha, lr, _ = RBM_SIZES[name]
        return RBM(n_qubits, alpha=alpha, positive=positive), lr
    raise ValueError(f"unknown model {name}")


def count_params(model: nn.Module) -> int:
    return sum(p.size for _, p in nn.utils.tree_flatten(model.parameters()))

def full_wavefunction(model, n: int, chunk: int = 4096) -> np.ndarray:
    """Evaluate psi on all 2^N strings, in float32. Returns a complex128 numpy vector."""
    saved, model.compute_dtype = model.compute_dtype, mx.float32
    configs = all_configs(n)
    out = []
    for i in range(0, configs.shape[0], chunk):
        lm, ph = model.log_psi(configs[i:i + chunk])
        mx.eval(lm, ph)
        out.append(np.exp(np.array(lm, dtype=np.float64)) * np.exp(1j * np.array(ph, dtype=np.float64)))
    model.compute_dtype = saved
    return np.concatenate(out)
"""Simulated measurements of shadows the model uses to learn."""

from __future__ import annotations

import numpy as np

Z, X, Y = 0, 1, 2

_H = np.array([[1, 1], [1, -1]], dtype=np.complex128) / np.sqrt(2)
_SDG = np.array([[1, 0], [0, -1j]], dtype=np.complex128)

ROT = np.stack([np.eye(2, dtype=np.complex128), _H, _H @ _SDG])

def basis_settings(n: int, mode: str = "local", n_random: int = 64,
                   rng: np.random.Generator | None = None) -> np.ndarray:
    settings = [np.zeros(n, dtype=np.int8)]
    if mode == "local":
        for i in range(n - 1):
            for a in (X, Y):
                for b in (X, Y):
                    s = np.zeros(n, dtype=np.int8)
                    s[i], s[i + 1] = a, b
                    settings.append(s)
    elif mode == "random":
        rng = rng or np.random.default_rng(0)
        for _ in range(n_random):
            settings.append(rng.integers(0, 3, size=n).astype(np.int8))
    elif mode != "z":
        raise ValueError(mode)
    return np.stack(settings)

def rotate(psi: np.ndarray, setting: np.ndarray) -> np.ndarray: 
    n = len(setting)
    t = psi.reshape((2,) * n)
    for q, b in enumerate(setting):
        if b != Z:
            t = np.moveaxis(np.tensordot(ROT[b], t, axes=([1], [q])), 0, q)
    return t.reshape(-1)

def index_to_bits(idx: np.ndarray, n: int) -> np.ndarray:
    return ((idx[:, None] >> (n - 1 - np.arange(n))[None, :]) & 1).astype(np.int8)

def sample_dataset(psi: np.ndarray, settings: np.ndarray, total_shots: int,
                   rng: np.random.Generator) -> tuple[np.ndarray, np.ndarray]:
    n_set, n = settings.shape
    per = np.full(n_set, total_shots // n_set)
    per[: total_shots % n_set] += 1
    bases, outs = [], []
    for setting, k in zip(settings, per):
        if k == 0:
            continue
        probs = np.abs(rotate(psi, setting)) ** 2
        probs = probs / probs.sum()
        idx = rng.choice(len(probs), size=k, p=probs)
        outs.append(index_to_bits(idx, n))
        bases.append(np.repeat(setting[None, :], k, axis=0))
    bases, outs = np.concatenate(bases), np.concatenate(outs)
    perm = rng.permutation(len(bases))
    return bases[perm], outs[perm]
"""Hidden states of the qubits we are trying to reconstruct."""

from __future__ import annotations # allows hint notation

import numpy as np # helps python with numbers
import scipy.sparse as sp # saves memory when dealing with huge amounts of numbers within 2d grids
import scipy.sparse.linalg as spla # helps with computing matrix operations

def ghz(n: int) -> np.ndarray: # qubit type where all the qubits agree
    psi = np.zeros(2**n, dtype=np.complex128) # figures out the possible combination basically 2 to the power of n qubits
    psi[0] = psi[-1] = 1 / np.sqrt(2) # calculation for basically a coin flip
    return psi

def w(n: int) -> np.ndarray: # only one qubit is 1 and all others are 0
    psi = np.zeros(2**n, dtype=np.complex128) # figures out the possible combination basically 2 to the power of n qubits
    for i in range(n): # repeat for each qubit
        psi[1 << (n - 1 - i)] = 1 / np.sqrt(n) # checks for state
    return psi

def w_phase(n: int, seed: int = 1234) -> np.ndarray: # prevents drift for accurate experiments
    rng = np.random.default_rng(seed) # a random number generator driven by the seed
    thetas = rng.uniform(0, 2 * np.pi, size=n) # random angles
    psi = np.zeros(2**n, dtype=np.complex128) # figures out the possible combination basically 2 to the power of n qubits
    for i in range(n):
        psi[1 << (n - 1 - i)] = np.exp(1j *thetas[i]) / np.sqrt(n)
    return psi

def tfim(n: int, h: float = 1.0, j: float = 1.0) -> np.ndarray:
    dim = 2**n # size of the grid
    idx = np.arange(dim) # fixed one number per bit string
    bits = (idx[:, None] >> (n - 1 - np.arange(n))[None, :]) & 1 # turns every number into bits
    spins = 1 - 2 * bits # energy
    diag = -j * np.sum(spins[:, :-1] * spins[:, 1:], axis=1).astype(np.float64) # matrix math

    rows, cols, vals = [idx], [idx], [diag] # sparse grids storage

    for i in range(n): # repeats for each magnet
        rows.append(idx)
        cols.append(idx ^ (1 << (n - 1 - i)))
        vals.append(np.full(dim, -h))
    ham = sp.csr_matrix(
        (np.concatenate(vals), (np.concatenate(rows), np.concatenate(cols))),
        shape=(dim, dim),
    )

    if dim <= 64:
        evals, evecs = np.linalg.eigh(ham.toarray())
        vec = evecs[:, 0]
    else:
        evals, evecs = spla.eigsh(ham, k=1, which="SA", tol=1e-12)
        vec = evecs[:, 0]
    vec = vec * np.sign(vec[np.argmax(np.abs(vec))])  # make it positive
    vec = np.abs(vec)  # exact for this Hamiltonian (Perron-Frobenius)
    vec = vec / np.linalg.norm(vec)
    return vec.astype(np.complex128)

def heisenberg(n: int, j: float = 1.0) -> np.ndarray:
    """Ground state of the antiferromagnetic Heisenberg chain (open ends).

    H = J sum_i (X_i X_{i+1} + Y_i Y_{i+1} + Z_i Z_{i+1})

    Physically: a row of tiny magnets that each want to point OPPOSITE to their
    neighbours. Unlike the Ising chain, about half of the amplitudes come out
    negative (a fixed +/- pattern called the Marshall sign rule). So this is a
    real-physics test of learning phases: the phase of each string is 0 or pi.
    """
    dim = 2**n
    idx = np.arange(dim)
    bits = (idx[:, None] >> (n - 1 - np.arange(n))[None, :]) & 1
    spins = 1 - 2 * bits
    diag = j * np.sum(spins[:, :-1] * spins[:, 1:], axis=1).astype(np.float64)
    rows, cols, vals = [idx], [idx], [diag]
    for i in range(n - 1):  # XX + YY swaps neighbours that differ: amplitude 2J
        a, b = n - 1 - i, n - 2 - i
        differ = ((idx >> a) & 1) != ((idx >> b) & 1)
        src = idx[differ]
        rows.append(src)
        cols.append(src ^ ((1 << a) | (1 << b)))
        vals.append(np.full(len(src), 2.0 * j))
    ham = sp.csr_matrix(
        (np.concatenate(vals), (np.concatenate(rows), np.concatenate(cols))),
        shape=(dim, dim),
    )
    if dim <= 64:
        vec = np.linalg.eigh(ham.toarray())[1][:, 0]
    else:
        vec = spla.eigsh(ham, k=1, which="SA", tol=1e-12)[1][:, 0]
    vec = vec * np.sign(vec[np.argmax(np.abs(vec))])  # fix the overall sign
    vec = vec / np.linalg.norm(vec)
    return vec.astype(np.complex128)

STATES = {
    "ghz": (ghz, True),
    "w": (w, True),
    "w_phase": (w_phase, False),
    "tfim": (tfim, True),
    "heisenberg": (heisenberg, False),
}


def make_state(name: str, n: int) -> tuple[np.ndarray, bool]:
    builder, positive = STATES[name]
    psi = builder(n)
    assert abs(np.linalg.norm(psi) - 1) < 1e-9
    return psi, positive

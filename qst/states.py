"""Hidden states of the qubits we are trying to reconstruct."""

from __future__ import annotations # allows hint notation

import numpy as np # helps python with numbers
import scipy.sparse as sp # saves memory when dealing with huge amounts of numbers within 2d grids
import scipy.sparse.linalg as spla # helps with computing matrix operations

def ghz(n: int) -> np.ndarray: # qubit type where all the qubits agree
    psi = np.zeroes(2**n, dtype=np.complex128) # figures out the possible combination basically 2 to the power of n qubits
    psi[0] = psi[-1] = 1 / np.sqrt(2) # calculation for basically a coin flip
    return psi

def w(n: int) -> np.ndarray: # only one qubit is 1 and all others are 0
    psi = np.zeroes(2**n, dtype=np.complex128) # figures out the possible combination basically 2 to the power of n qubits
    for i in range(n): # repeat for each qubit
        psi[1 << (n - 1 - i)] = 1 / np.sqrt(n) # checks for state
    return psi

def w_phase(n: int, seed: int = 1234) -> np.ndarray: # prevents drift for accurate experiments
    rng = np.random.default_rng(seed) # a random number generator driven by the seed
    thetas = rng.uniform(0, 2 * np.pi, size=n) # random angles
    psi = np.zeroes(2**n, dtype=np.complex128) # figures out the possible combination basically 2 to the power of n qubits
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

STATES = {
    "ghz": (ghz, True),
    "w": (w, True),
    "w_phase": (w_phase, False),
    "tfim": (tfim, True),
}


def make_state(name: str, n: int) -> tuple[np.ndarray, bool]:
    builder, positive = STATES[name]
    psi = builder(n)
    assert abs(np.linalg.norm(psi) - 1) < 1e-9
    return psi, positive

import argparse
import os
import sys

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from qst.train import RunConfig, make_data  # noqa: E402

STATES = {
    "ghz": "GHZ (cat) state",
    "w": "W state",
    "tfim": "Critical transverse-field Ising chain ground state",
    "heisenberg": "Heisenberg antiferromagnetic chain ground state (+/- signs)",
    "w_phase": "W state with hidden per-qubit phases",
}
QUBITS = [4, 8, 12, 16]
SHOTS = [1_000, 3_000, 10_000, 30_000, 100_000]
SEEDS = [0, 1, 2]
LETTERS = np.array(list("ZXY"))  # basis ids 0, 1, 2


def to_strings(arr, alphabet):
    return ["".join(row) for row in alphabet[arr]]


def write_split(path, bases, outs, n, shots, seed):
    k = len(bases)
    table = pa.table({
        "basis": to_strings(bases, LETTERS),
        "outcome": to_strings(outs, np.array(["0", "1"])),
        "n": pa.array(np.full(k, n, np.int8)),
        "shots": pa.array(np.full(k, shots, np.int32)),
        "seed": pa.array(np.full(k, seed, np.int8)),
    })
    pq.write_table(table, path, compression="zstd")


def card(repo_name, github):
    configs = "\n".join(
        f"- config_name: {s}\n  data_files:\n"
        f"  - split: train\n    path: data/{s}/*/*_train.parquet\n"
        f"  - split: validation\n    path: data/{s}/*/*_validation.parquet"
        for s in STATES)
    rows = "\n".join(f"| `{s}` | {d} |" for s, d in STATES.items())
    return f"""---
license: mit
task_categories:
- other
tags:
- quantum
- quantum-state-tomography
- physics
- simulated
pretty_name: {repo_name}
configs:
{configs}
---

# {repo_name}

Simulated quantum measurement data used to train and compare Eidos (a transformer),
an RNN and two RBMs for neural quantum state tomography. Every model in the study
trained on exactly these shots. Code: {github}

## States

| Config | State |
|---|---|
{rows}

Each state at 4, 8, 12 and 16 qubits, with {", ".join(f"{s:,}" for s in SHOTS)} shots,
seeds {", ".join(map(str, SEEDS))}. The first 10% of each dataset is the validation split,
as in training.

## Columns

- `basis`: how each qubit was measured, one letter per qubit. `Z` = as is,
  `X` = Hadamard first, `Y` = S-dagger then Hadamard.
- `outcome`: the bit each qubit read (`0` or `1`).
- `n`, `shots`, `seed`: which dataset the row belongs to. Filter on these to get one run's data.

States with no phase (GHZ, W, Ising) use only `Z` measurements. Heisenberg and
W-with-phases add `XX`, `XY`, `YX`, `YY` on each neighbouring pair of qubits.

## True states

`states/<state>_n<N>.npy` holds the exact wavefunction (complex128, length 2^N,
qubit 0 = most significant bit), so you can score your own model's fidelity.

## Load

```python
from datasets import load_dataset
ds = load_dataset("DavidAkh/{repo_name}", "heisenberg")
run = ds["train"].filter(lambda r: r["n"] == 12 and r["shots"] == 10000 and r["seed"] == 0)
```
"""


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--name", default="Eidos-QST-Measurements")
    ap.add_argument("--github", default="https://github.com/davidakh/Quantum-Tomography")
    ap.add_argument("--states", default=",".join(STATES))
    ap.add_argument("--qubits", default=",".join(map(str, QUBITS)))
    args = ap.parse_args()
    states = args.states.split(",")
    qubits = [int(q) for q in args.qubits.split(",")]

    os.makedirs(os.path.join(args.out, "states"), exist_ok=True)
    total = 0
    for state in states:
        for n in qubits:
            psi = None
            for shots in SHOTS:
                for seed in SEEDS:
                    cfg = RunConfig(state=state, n=n, shots=shots, seed=seed)
                    psi, _, (tr_b, tr_o), (va_b, va_o) = make_data(cfg)
                    d = os.path.join(args.out, "data", state, f"n{n}")
                    os.makedirs(d, exist_ok=True)
                    stem = os.path.join(d, f"m{shots}_s{seed}")
                    write_split(stem + "_train.parquet", tr_b, tr_o, n, shots, seed)
                    write_split(stem + "_validation.parquet", va_b, va_o, n, shots, seed)
                    total += shots
            np.save(os.path.join(args.out, "states", f"{state}_n{n}.npy"), psi)
            print(f"{state:11s} n{n:<3d} done", flush=True)

    with open(os.path.join(args.out, "README.md"), "w") as f:
        f.write(card(args.name, args.github))
    size = sum(os.path.getsize(os.path.join(r, x)) for r, _, fs in os.walk(args.out) for x in fs)
    print(f"\n{total:,} shots, {size / 1e6:.1f} MB -> {args.out}")


if __name__ == "__main__":
    main()
import argparse
import json
import os
import shutil

DESIGNS = {  # code id -> (repo name, one-line description, original method or None)
    "tf1m": ("Eidos-1M", "Autoregressive transformer (4 layers, d_model 128, ~0.8M parameters).", None),
    "rnn1m": ("RNN", "Recurrent network baseline (2-layer GRU, hidden size 256, ~0.8M parameters).",
              "Carrasquilla et al., Nature Machine Intelligence 1, 155 (2019); "
              "Hibat-Allah et al., Phys. Rev. Research 2, 023358 (2020)"),
    "rbm1": ("RBM-A1", "Restricted Boltzmann machine baseline, 1 hidden unit per qubit.",
             "Torlai et al., Nature Physics 14, 447 (2018)"),
    "rbm4": ("RBM-A4", "Restricted Boltzmann machine baseline, 4 hidden units per qubit.",
             "Torlai et al., Nature Physics 14, 447 (2018)"),
}
STATES = {  # state -> (display name, which night's results hold it)
    "ghz": ("GHZ", "night1"),
    "w": ("W", "night1"),
    "tfim": ("Ising chain (critical)", "night1"),
    "heisenberg": ("Heisenberg chain", "night2"),
    "w_phase": ("W with hidden phases", "night2"),
}
SIZE_DESIGNS = {  # larger Eidos models, trained at 12 qubits only (model-size study)
    "tf5m": ("Eidos-5M", "Autoregressive transformer (6 layers, d_model 256, ~4.7M parameters).", None),
    "tf25m": ("Eidos-25M", "Autoregressive transformer (8 layers, d_model 512, ~25M parameters).", None),
}
QUBITS = [4, 8, 12, 16]
SHOTS, SEED = 100_000, 0


def card(name, code, desc, original, table, github, qubits):
    base = "" if original is None else (
        f"\n> **This is our reimplementation** of the method in {original}, "
        "trained on exactly the same data as Eidos. It is not the original authors' code.\n")
    return f"""---
license: mit
library_name: mlx
tags:
- quantum-state-tomography
- neural-quantum-states
- quantum-computing
- mlx
---

# {name}

{desc} Trained for **neural quantum state tomography**: rebuilding a hidden
quantum state from simulated measurement data.
{base}
Part of the Eidos study: Eidos-1M, -5M and -25M, RNN, RBM-A1 and RBM-A4, compared
on identical data. Code, training details and full results: {github}

## What's in this repo

One trained model per test state at {", ".join(map(str, qubits))} qubits, each trained on 100,000
measurements (seed 0). A model rebuilds **one specific state**: the 12-qubit
Heisenberg model only describes that state.

```
<state>/n<qubits>/
    best_model.safetensors   weights (float32), checkpoint picked by held-out loss
    result.json              settings, fidelity and full training history
```

## Fidelity (1.0 = perfect reconstruction)

{table}

## How to load

```python
from qst.models import build_model, full_wavefunction
from qst.states import make_state

state, n = "heisenberg", 12
_, positive = make_state(state, n)
model, _ = build_model("{code}", n, positive)
model.load_weights(f"{{state}}/n{{n}}/best_model.safetensors")
psi = full_wavefunction(model, n)  # all 2^n amplitudes
```

Requires the code from {github} on an Apple silicon Mac (MLX).

## License

MIT
"""


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--night1", required=True)
    ap.add_argument("--night2", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--size2", help="results_size2 folder: export only Eidos-5M/25M (12 qubits)")
    ap.add_argument("--github", default="https://github.com/davidakh/Quantum-Tomography")
    args = ap.parse_args()
    roots = {"night1": args.night1, "night2": args.night2}
    designs, qubits = DESIGNS, QUBITS
    if args.size2:  # Heisenberg and hidden phases were retrained for 5M/25M with EMA
        roots["night2"] = args.size2
        designs, qubits = SIZE_DESIGNS, [12]

    missing = []
    for code, (name, desc, original) in designs.items():
        dest_root = os.path.join(args.out, name)
        os.makedirs(dest_root, exist_ok=True)
        rows = {}
        for state, (label, night) in STATES.items():
            for n in qubits:
                run = f"{state}_n{n}_m{SHOTS}_{code}_s{SEED}"
                src = os.path.join(roots[night], run)
                res_path = os.path.join(src, "result.json")
                weights = os.path.join(src, "best_model.safetensors")
                if not (os.path.exists(res_path) and os.path.exists(weights)):
                    missing.append(run)
                    continue
                with open(res_path) as f:
                    r = json.load(f)
                if not code.startswith("tf"):
                    r["precision"] = "fp32"  # only Eidos used float16 compute
                dest = os.path.join(dest_root, state, f"n{n}")
                os.makedirs(dest, exist_ok=True)
                shutil.copy2(weights, os.path.join(dest, "best_model.safetensors"))
                with open(os.path.join(dest, "result.json"), "w") as f:
                    json.dump(r, f, indent=1)
                rows.setdefault(label, {})[n] = r["fidelity"]
        head = "| State | " + " | ".join(f"{n} qubits" for n in qubits) + " |"
        sep = "|---" * (len(qubits) + 1) + "|"
        body = [f"| {label} | " + " | ".join(
            f"{rows[label][n]:.4f}" if n in rows.get(label, {}) else "–" for n in qubits) + " |"
            for label, _ in STATES.values()]
        table = "\n".join([head, sep] + body)
        with open(os.path.join(dest_root, "README.md"), "w") as f:
            f.write(card(name, code, desc, original, table, args.github, qubits))
        size = sum(os.path.getsize(os.path.join(d, x)) for d, _, fs in os.walk(dest_root) for x in fs)
        print(f"{name:10s} {size / 1e6:7.1f} MB  ->  {dest_root}")

    if missing:
        print(f"\n{len(missing)} runs not found (shown as '–' in the tables):")
        for m in missing:
            print("  ", m)


if __name__ == "__main__":
    main()
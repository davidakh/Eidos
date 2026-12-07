# Eidos: Transformers for Quantum State Tomography

**Eidos** is an autoregressive transformer that rebuilds a hidden quantum state from measurement data. This repo trains it, and two classic baselines, on the same simulated measurements, then compares how faithfully each one recovers the true state.

The name comes from Plato's cave: you only ever see shadows (measurement outcomes), and the goal is to recover the true form that cast them.

> **Paper in preparation.** Trained models: _Hugging Face links coming soon_.

---

## The idea in one paragraph

A state of *n* qubits is described by 2ⁿ complex numbers, and you can't read them directly. Every measurement gives one random bit string, and the copy of the state is used up. **Neural quantum state tomography** trains a neural network on many such bit strings (some taken after rotating the qubits, which reveals hidden phases) until the network *is* a compact description of the state. We measure success with **fidelity**: 1.0 means a perfect reconstruction.

Eidos reads the qubits left to right, like words in a sentence. At each qubit it predicts the probability of 0 or 1 given the earlier qubits, plus a phase for each choice.

## Models

| Name | What it is | Parameters |
|---|---|---|
| **Eidos-1M** | Autoregressive transformer (4 layers, d=128) | ~0.8M |
| **Eidos-5M** | Same, larger (6 layers, d=256) | ~5M |
| **Eidos-25M** | Same, larger (8 layers, d=512) | ~25M |
| **RNN** | My reimplementation of the recurrent-network approach (Carrasquilla et al. 2019; Hibat-Allah et al. 2020), 2-layer GRU | ~0.8M |
| **RBM-A1** | My reimplementation of the restricted Boltzmann machine approach (Torlai et al., *Nature Physics* 2018), 1 hidden unit per qubit | < 1k |
| **RBM-A4** | Same, 4 hidden units per qubit | < 5k |

The baselines are **my own reimplementations** of the published architectures, not the original authors' code. Every model sees **byte-for-byte identical data**, uses the same loss, and has its final checkpoint picked the same way: by held-out loss, never by peeking at the true state.

## Test states

| State | What it tests |
|---|---|
| **GHZ** | "Cat state": all qubits agree (00…0 + 11…1) |
| **W** | Exactly one qubit is 1, spread evenly |
| **Ising chain** | Ground state of the critical transverse-field Ising model, a quantum phase transition |
| **Heisenberg chain** | Ground state of the antiferromagnetic Heisenberg model: strict rules (exactly half the spins up) and a +/− sign pattern |
| **W with hidden phases** | A W state where each term carries a random phase, invisible to straight measurements |

Qubits: 4, 8, 12, 16. Measurements: 1k, 3k, 10k, 30k, 100k. 3 random seeds for the phase states.

## Key results

- **Easy states (GHZ, W, Ising):** every model is near perfect. Eidos and the RNN tie, and the RBMs plateau at about 1 error in 1,000 on GHZ.
- **Heisenberg chain:** **Eidos is the best model at 8, 12 and 16 qubits**, and its lead over the RBMs grows with system size.
- **Why:** autoregressive models can put almost exactly zero probability on forbidden bit strings, and RBMs can't. At 12 qubits, the probability each model leaks onto strings that should be impossible:

  | | RBM-A1 | RBM-A4 | RNN | Eidos-1M |
  |---|---|---|---|---|
  | Heisenberg | 6.6% | 2.6% | 0.38% | **0.17%** |
  | GHZ | 0.28% | 0.12% | 0.002% | 0.006% |

  On Heisenberg, every model gets the +/− signs right (≥ 99.8% of the weight). The gap comes entirely from leakage.
- **W with hidden phases:** **RBM-A4 wins** at 12 to 16 qubits, because its per-qubit biases match this state's "one phase per qubit" structure exactly. Eidos beats the RNN by a wide margin here. Past about 12 qubits, the neighbour-pair measurements carry so little phase information that every neural model becomes hit-or-miss.
- **Fairness check:** RBMs train for 20,000 steps and Eidos/RNN for 3,000. Rerunning Eidos and the RNN for 10,000 steps changes essentially nothing (e.g. Heisenberg, 16 qubits: Eidos 0.967 → 0.969), so the step budget isn't what decides the comparison.

## Quick start

Needs a Mac with Apple silicon (the code uses [MLX](https://github.com/ml-explore/mlx)) and Python 3.10+.

```bash
python3 -m venv .venv
.venv/bin/pip install -r requirements.txt
.venv/bin/python scripts/check.py          # quick self-test, ends with "All good."
```

Train one model on one state:

```bash
.venv/bin/python scripts/train_one.py --state heisenberg --n 8 --shots 10000 --model tf1m
```

Model ids: `tf1m` / `tf5m` / `tf25m` = Eidos-1M / 5M / 25M, `rnn1m` = RNN, `rbm1` / `rbm4` = RBM-A1 / RBM-A4.

## Reproduce the experiments

Every experiment is a sweep preset. Sweeps are crash-safe: stop at any time, and run the same command again to resume.

| Preset | What it runs | Runs |
|---|---|---|
| `smoke` | 10-minute sanity check | 12 |
| `all` | GHZ, W, Ising and hidden-phase W (before weight averaging was added), plus the first model-size study | 552 |
| `phase` | Hidden-phase W + Heisenberg, all models, 3 seeds | 480 |
| `fair` | Eidos + RNN at 10,000 steps (fairness check) | 48 |
| `size2` | Eidos-5M / 25M on the phase states, 3 seeds | 60 |

```bash
.venv/bin/python scripts/sweep.py --preset phase --out-root results_phase --estimate   # time it first
.venv/bin/python scripts/sweep.py --preset phase --out-root results_phase
.venv/bin/python scripts/plot.py --root results_phase                                  # charts + summary tables
```

Tip: run the RBMs on the CPU and the neural networks on the GPU side by side, with `--models rbm1,rbm4` in one terminal and `--models rnn1m,tf1m` in another. Lock files stop them from doing the same run twice.

Training details: AdamW, warmup + cosine schedule, batch 256, gradient clipping, weight averaging (EMA, decay 0.995) for every model, Eidos computes in float16 mixed precision, weights and all evaluation in float32. Phase-free states use straight (Z) measurements only. Phase states add XX/XY/YX/YY on every neighbouring qubit pair.

## Repository layout

```
qst/
  states.py        the five hidden states
  measurements.py  simulated measurements ("shadows")
  models.py        Eidos, RNN and RBM
  loss.py          negative log-likelihood under rotated bases, fidelity
  train.py         training loop: checkpoints, weight averaging, mixed precision
scripts/
  train_one.py     train a single model
  sweep.py         run a whole experiment grid
  plot.py          charts and summary tables
  check.py         self-tests
paper/             paper source (in progress)
```

## Citation

Paper in preparation. Until then, please cite this repository.

## License

MIT. See [LICENSE](LICENSE).

"""Runs the whole experimental grid.

    python scripts/sweep.py --preset phase --out-root results_phase   # night 2: phases, 3 seeds
"""

import argparse
import itertools
import os
import socket
import sys
import time
import traceback

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
import mlx.core as mx 
import mlx.nn as nn
import mlx.optimizers as optim 
import numpy as np

from qst.loss import RotatedNLL
from qst.models import build_model, default_steps, full_wavefunction
from qst.train import RunConfig, make_data, pick_device, run

STATES = ["tfim", "ghz", "w", "w_phase"]
SHOTS = [1_000, 10_000, 100_000]
SHOTS_LAW = [1_000, 3_000, 10_000, 30_000, 100_000]

def grid(states, ns, shots, models, seeds):
    """Ordered so the cheapest, most important runs finish first."""
    out = []
    for seed, n, m, state, model in itertools.product(seeds, ns, shots, states, models):
        out.append(dict(state=state, n=n, shots=m, model=model, seed=seed))
    return out

def plan(preset):
    main = dict(states=STATES, ns=[4, 8, 12, 16], shots=SHOTS, models=["rbm1", "rbm4", "rnn1m", "tf1m"])
    main_law = dict(main, shots=SHOTS_LAW)
    size = dict(states=STATES, ns=[12], shots=SHOTS_LAW, models=["tf5m", "tf25m"], seeds=[0])
    # Night 2: the two states with phases (hidden twists, and real +/- signs),
    # every model, 3 seeds, with weight averaging on. Seed 0 first, so a short
    # night still gives a full picture.
    phase = dict(states=["w_phase", "heisenberg"], ns=[4, 8, 12, 16], shots=SHOTS_LAW,
                 models=["rbm1", "rbm4", "rnn1m", "tf1m"])
    if preset == "phase":
        return grid(**phase, seeds=[0]) + grid(**phase, seeds=[1]) + grid(**phase, seeds=[2])
    # Fairness check: the neural nets at 10,000 steps (instead of 3,000) on the
    # hard cases, to see if their losses were just under-training.
    fair = dict(states=["w_phase", "heisenberg"], ns=[12, 16], shots=[10_000, 30_000],
                models=["rnn1m", "tf1m"])
    if preset == "fair":
        return [dict(c, steps=10_000) for s in (0, 1, 2) for c in grid(**fair, seeds=[s])]
    # Bigger transformers retrained with tonight's code (EMA on), 3 seeds.
    size2 = dict(states=["heisenberg", "w_phase"], ns=[12], shots=SHOTS_LAW, models=["tf5m", "tf25m"])
    if preset == "size2":
        return grid(**size2, seeds=[0]) + grid(**size2, seeds=[1]) + grid(**size2, seeds=[2])
    if preset == "smoke":
        return [dict(c, steps=300) for c in grid(STATES, [4], [1_000], ["rbm1", "rnn1m", "tf1m"], [0])]
    if preset == "main":
        return grid(**main_law, seeds=[0]) + grid(**main, seeds=[1])
    if preset == "size":
        return grid(**size)
    if preset == "all":
        return grid(**main_law, seeds=[0]) + grid(**size) + grid(**main, seeds=[1])
    raise ValueError(preset)

def pid_alive(pid):
    try:
        os.kill(pid, 0)
        return True
    except OSError:
        return False


def take_lock(path):
    """Create a lock file; steal it only if the process that made it is dead."""
    try:
        fd = os.open(path, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
    except FileExistsError:
        try:
            host, pid = open(path).read().split(":")
            if host == socket.gethostname() and not pid_alive(int(pid)):
                os.remove(path)
                return take_lock(path)
        except (ValueError, FileNotFoundError):
            pass
        return False
    os.write(fd, f"{socket.gethostname()}:{os.getpid()}".encode())
    os.close(fd)
    return True

def estimate(configs, out_root, device):
    """Time a few steps of each (model, n) pair and project the total."""
    cache, total = {}, 0.0
    for c in configs:
        cfg = RunConfig(**{**c, "out_root": out_root, "device": device})
        if os.path.exists(os.path.join(cfg.out_dir, "result.json")):
            continue
        key = (cfg.model, cfg.n)
        if key not in cache:
            mx.set_default_device(pick_device(cfg.device, cfg.model))
            _, _, (b, o), _ = make_data(RunConfig(**{**c, "state": "w_phase", "shots": 2000}))
            model, _ = build_model(cfg.model, cfg.n, positive=False)
            if cfg.model.startswith("tf") and cfg.precision == "fp16":
                model.compute_dtype = mx.float16
            opt = optim.AdamW(learning_rate=1e-4)
            loss_fn = RotatedNLL(2)
            b, o = mx.array(b.astype(np.int32)), mx.array(o.astype(np.int32))
            vg = nn.value_and_grad(model, lambda bb, oo: loss_fn(model, bb, oo).mean())
            rng = np.random.default_rng(0)
            times = []
            for i in range(13):
                t = time.time()
                idx = mx.array(rng.integers(0, b.shape[0], cfg.batch))
                loss, grads = vg(b[idx], o[idx])
                opt.update(model, grads)
                mx.eval(model.parameters(), opt.state, loss)
                times.append(time.time() - t)
            t = time.time()
            full_wavefunction(model, cfg.n)
            ev = time.time() - t
            cache[key] = (sorted(times[3:])[len(times[3:]) // 2], ev)
            print(f"  {cfg.model:6s} n={cfg.n:2d} on {mx.default_device()}: "
                  f"{cache[key][0]*1000:7.1f} ms/step, {ev:5.2f} s/eval")
        step_t, ev_t = cache[key]
        steps = c.get("steps") or default_steps(cfg.model)
        total += steps * step_t + (steps / cfg.eval_every + 1) * ev_t
    return total

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--preset", default="smoke", choices=["smoke", "main", "size", "all", "phase", "fair", "size2"])
    ap.add_argument("--models", default="", help="comma list to keep, e.g. rbm1,rbm4")
    ap.add_argument("--out-root", default="results")
    ap.add_argument("--device", default="auto")
    ap.add_argument("--precision", default="fp16", choices=["fp16", "fp32"],
                    help="transformer compute precision")
    ap.add_argument("--estimate", action="store_true")
    args = ap.parse_args()

    configs = plan(args.preset)
    if args.models:
        keep = set(args.models.split(","))
        configs = [c for c in configs if c["model"] in keep]
    os.makedirs(args.out_root, exist_ok=True)

    if args.estimate:
        secs = estimate([{**c, "precision": args.precision} for c in configs],
                        args.out_root, args.device)
        print(f"\n{len(configs)} runs, about {secs / 3600:.1f} hours left on this machine.")
        return

    log_path = os.path.join(args.out_root, "sweep.log")

    def log(msg):
        line = f"{time.strftime('%Y-%m-%d %H:%M:%S')}  {msg}"
        print(line, flush=True)
        with open(log_path, "a") as f:
            f.write(line + "\n")

    log(f"=== sweep '{args.preset}' started: {len(configs)} runs ===")
    done = failed = 0
    for i, c in enumerate(configs, 1):
        cfg = RunConfig(**{**c, "out_root": args.out_root, "device": args.device,
                           "precision": args.precision})
        if os.path.exists(os.path.join(cfg.out_dir, "result.json")):
            done += 1
            continue
        os.makedirs(cfg.out_dir, exist_ok=True)
        lock = os.path.join(cfg.out_dir, ".lock")
        if not take_lock(lock):
            continue  # another process is on it
        try:
            log(f"({i}/{len(configs)}) start {cfg.run_id}")
            r = run(cfg, log=log)
            log(f"({i}/{len(configs)}) done  {cfg.run_id}  fidelity {r['fidelity']:.5f}  "
                f"({r['train_seconds']:.0f}s)")
            done += 1
        except KeyboardInterrupt:
            log("stopped by user; run the same command again to resume")
            raise
        except Exception:
            failed += 1
            log(f"FAILED {cfg.run_id}\n{traceback.format_exc()}")
        finally:
            if os.path.exists(lock):
                os.remove(lock)
    log(f"=== sweep finished: {done} done, {failed} failed ===")


if __name__ == "__main__":
    main()
"""Training loop in MLX.

Weight averaging (EMA): besides the weights being trained, we keep a slowly
moving average of them, and that average is what gets scored and saved. The
hidden phases are fragile: plain training learns them and then knocks them
loose again (one test run went 0.96 -> 0.54). The average smooths that out.
"""

from __future__ import annotations

import json
import math
import os
import pickle
import time
from dataclasses import asdict, dataclass

import mlx.core as mx
import mlx.nn as nn
import mlx.optimizers as optim
import numpy as np
from mlx.utils import tree_map

from .loss import RotatedNLL, fidelity
from .measurements import Z, basis_settings, sample_dataset
from .models import build_model, count_params, default_steps, full_wavefunction
from .states import make_state

mx.set_cache_limit(2 * 1024**3)

@dataclass
class RunConfig:
    state: str = "tfim"
    n: int = 8
    shots: int = 10_000
    model: str = "tf1m"
    seed: int = 0
    steps: int = 0
    batch: int = 256
    eval_every: int = 250
    basis_mode: str = "auto"
    precision: str = "fp16"
    ema: float = 0.995      # weight averaging; 0 turns it off
    device: str = "auto"
    out_root: str = "results"

    @property
    def run_id(self) -> str:
        return f"{self.state}_n{self.n}_m{self.shots}_{self.model}_s{self.seed}"

    @property
    def out_dir(self) -> str:
        return os.path.join(self.out_root, self.run_id)

def pick_device(name: str, model_name: str):
    if name == "cpu" or model_name.startswith("rbm"):
        return mx.cpu  # tiny model: CPU beats GPU launch overhead
    if name in ("auto", "gpu") and mx.metal.is_available():
        return mx.gpu
    return mx.cpu


def lr_at(step: int, total: int, base: float, warmup: int = 100) -> float:
    if step < warmup:
        return base * (step + 1) / warmup
    progress = (step - warmup) / max(1, total - warmup)
    return base * (0.1 + 0.9 * 0.5 * (1 + math.cos(math.pi * progress)))


def to_numpy(tree):
    return tree_map(lambda x: np.array(x) if isinstance(x, mx.array) else x, tree)


def to_mlx(tree):
    return tree_map(lambda x: mx.array(x) if isinstance(x, np.ndarray) else x, tree)

# Run

def bases_for(cfg: RunConfig, positive: bool) -> str:
    if cfg.basis_mode != "auto":
        return cfg.basis_mode
    return "z" if positive else "local"

def make_data(cfg: RunConfig):
    rng = np.random.default_rng([cfg.seed, cfg.n, cfg.shots, sum(map(ord, cfg.state))])
    psi, positive = make_state(cfg.state, cfg.n)
    settings = basis_settings(cfg.n, bases_for(cfg, positive), rng=rng)
    bases, outs = sample_dataset(psi, settings, cfg.shots, rng)
    n_val = max(1, len(bases) // 10)
    return psi, positive, (bases[n_val:], outs[n_val:]), (bases[:n_val], outs[:n_val])

def run(cfg: RunConfig, log=print) -> dict:
    if cfg.steps <= 0:
        cfg.steps = default_steps(cfg.model)
    os.makedirs(cfg.out_dir, exist_ok=True)
    result_path = os.path.join(cfg.out_dir, "result.json")
    if os.path.exists(result_path):
        with open(result_path) as f:
            return json.load(f)

    mx.set_default_device(pick_device(cfg.device, cfg.model))
    psi_true, positive, (tr_b, tr_o), (va_b, va_o) = make_data(cfg)
    k_max = int(max((tr_b != Z).sum(1).max(), (va_b != Z).sum(1).max()))
    tr_b, tr_o, va_b, va_o = (mx.array(x.astype(np.int32)) for x in (tr_b, tr_o, va_b, va_o))

    mx.random.seed(cfg.seed)
    model, lr = build_model(cfg.model, cfg.n, positive)
    is_rbm = cfg.model.startswith("rbm")
    mixed = cfg.precision == "fp16" and cfg.model.startswith("tf")
    model.compute_dtype = mx.float16 if mixed else mx.float32
    opt = optim.AdamW(learning_rate=lr, weight_decay=0.0 if is_rbm else 0.01, bias_correction=True)
    loss_fn = RotatedNLL(k_max)
    rng = np.random.default_rng(cfg.seed + 1)

    def scaled_loss(b, o, scale):
        return loss_fn(model, b, o).mean() * scale

    loss_and_grad = nn.value_and_grad(model, scaled_loss)

    ckpt_path = os.path.join(cfg.out_dir, "ckpt.pkl")
    state = {"step": 0, "history": [], "best_val": float("inf"), "best": None,
             "best_model": None, "train_seconds": 0.0, "loss_scale": 1024.0 if mixed else 1.0,
             "clean_steps": 0, "skipped_steps": 0}
    if os.path.exists(ckpt_path):
        with open(ckpt_path, "rb") as f:
            ck = pickle.load(f)
        model.update(to_mlx(ck["model"]))
        opt.init(model.trainable_parameters())
        opt.state = to_mlx(ck["opt"])
        rng.bit_generator.state = ck["rng"]
        state = ck["state"]
        log(f"[{cfg.run_id}] resuming at step {state['step']}")

    # The running average lives next to the model (same shapes), as MLX arrays.
    ema = to_mlx(state["ema"]) if state.get("ema") else model.parameters()

    def ema_update():
        nonlocal ema
        t = state["step"]
        d = min(cfg.ema, (1 + t) / (10 + t))  # average over fewer steps early on
        ema = tree_map(lambda e, p: d * e + (1 - d) * p, ema, model.parameters())
        mx.eval(ema)

    def evaluate(step, train_loss):
        if cfg.ema > 0:  # score the averaged weights, then put the live ones back
            live = model.parameters()
            model.update(ema)
        saved, model.compute_dtype = model.compute_dtype, mx.float32
        val = mx.concatenate([loss_fn(model, va_b[i:i + 1024], va_o[i:i + 1024])
                              for i in range(0, va_b.shape[0], 1024)]).mean().item()
        model.compute_dtype = saved
        fid = fidelity(psi_true, full_wavefunction(model, cfg.n))
        rec = {"step": step, "train_nll": train_loss, "val_nll": val, "fidelity": fid}
        state["history"].append(rec)
        if val < state["best_val"]:
            state["best_val"] = val
            state["best"] = rec
            state["best_model"] = to_numpy(model.parameters())
        if cfg.ema > 0:
            model.update(live)
        return rec

    def save_ckpt():
        state["ema"] = to_numpy(ema)
        tmp = ckpt_path + ".tmp"
        with open(tmp, "wb") as f:
            pickle.dump({"model": to_numpy(model.parameters()), "opt": to_numpy(opt.state),
                         "rng": rng.bit_generator.state, "state": state, "cfg": asdict(cfg)}, f)
        os.replace(tmp, ckpt_path)

    running, t0 = [], time.time()
    while state["step"] < cfg.steps:
        step = state["step"]
        opt.learning_rate = lr_at(step, cfg.steps, lr)
        idx = mx.array(rng.integers(0, tr_b.shape[0], cfg.batch))
        scale = state["loss_scale"]
        loss, grads = loss_and_grad(tr_b[idx], tr_o[idx], mx.array(scale))
        grads = tree_map(lambda g: g / scale, grads)
        grads, norm = optim.clip_grad_norm(grads, 1.0)
        if mixed and not math.isfinite(norm.item()):
            state["loss_scale"] = scale / 2
            state["skipped_steps"] += 1
            state["clean_steps"] = 0
            if state["loss_scale"] < 1e-3:
                raise FloatingPointError("loss keeps overflowing; try --precision fp32")
            continue
        opt.update(model, grads)
        mx.eval(model.parameters(), opt.state)
        running.append(loss.item() / scale)

        state["step"] = step + 1
        if cfg.ema > 0:
            ema_update()
        if mixed:
            state["clean_steps"] += 1
            if state["clean_steps"] % 1000 == 0:
                state["loss_scale"] = min(scale * 2, 2.0**16)
        if state["step"] % cfg.eval_every == 0 or state["step"] == cfg.steps:
            rec = evaluate(state["step"], float(np.mean(running)))
            running = []
            state["train_seconds"] += time.time() - t0
            t0 = time.time()
            log(f"[{cfg.run_id}] step {rec['step']:5d}  train {rec['train_nll']:.4f}  "
                f"val {rec['val_nll']:.4f}  fidelity {rec['fidelity']:.4f}")
            save_ckpt()

    model.update(to_mlx(state["best_model"]))
    psi_best = full_wavefunction(model, cfg.n)
    result = {
        **asdict(cfg),
        "run_id": cfg.run_id,
        "params": count_params(model),
        "positive": positive,
        "device": str(mx.default_device()),
        "n_settings": int(len(basis_settings(cfg.n, bases_for(cfg, positive)))),
        "fidelity": fidelity(psi_true, psi_best),
        "best_step": state["best"]["step"],
        "best_val_nll": state["best_val"],
        "final_fidelity": state["history"][-1]["fidelity"],
        "max_fidelity_seen": max(h["fidelity"] for h in state["history"]),
        "skipped_steps": state["skipped_steps"],
        "ema": cfg.ema,
        "train_seconds": state["train_seconds"],
        "history": state["history"],
    }
    if cfg.n <= 12:  # small enough to keep for the demo
        np.save(os.path.join(cfg.out_dir, "psi_model.npy"), psi_best)
        np.save(os.path.join(cfg.out_dir, "psi_true.npy"), psi_true)
    model.save_weights(os.path.join(cfg.out_dir, "best_model.safetensors"))
    with open(result_path + ".tmp", "w") as f:
        json.dump(result, f, indent=1)
    os.replace(result_path + ".tmp", result_path)
    os.remove(ckpt_path)  # result.json + best_model.safetensors replace it
    return result
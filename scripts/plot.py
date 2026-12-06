"""Convert results inot charts and summaries."""

import argparse
import glob
import json
import os
from collections import defaultdict

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np 

STYLE = {
    "tf1m":  dict(color="#257de0", ls="-",  marker="o", label="Eidos-1M"),
    "rbm1":  dict(color="#f47230", ls="--", marker="s", label="RBM (2018), α=1"),
    "rbm4":  dict(color="#00b894", ls="--", marker="D", label="RBM (2018), α=4"),
    "rnn1m": dict(color="#6a4ce2", ls=":",  marker="P", label="RNN (2019), 0.8M"),
    "tf5m":  dict(color="#f2a600", ls="-",  marker="^", label="Eidos-5M"),
    "tf25m": dict(color="#ee7fac", ls="-",  marker="v", label="Eidos-25M"),
}
STATE_NAMES = {"tfim": "Ising chain (critical)", "ghz": "GHZ (cat state)",
               "w": "W state", "w_phase": "W state with hidden phases",
               "heisenberg": "Heisenberg chain (+/- signs)"}
INK, INK2, GRID = "#191919", "#666666", "#e7e7e7"

def load(root):
    rows = []
    for p in glob.glob(os.path.join(root, "*", "result.json")):
        with open(p) as f:
            r = json.load(f)
        r.pop("history", None)
        rows.append(r)
    return rows

def style_axes(ax):
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(INK2)
    ax.tick_params(colors=INK2, labelsize=9)
    ax.grid(True, which="major", color=GRID, lw=0.8)
    ax.set_axisbelow(True)

def infid(f):
    return np.clip(1 - np.asarray(f), 1e-5, 1)

def line_panel(ax, rows, x_key, models):
    for model in models:
        by_x = defaultdict(list)
        for r in rows:
            if r["model"] == model:
                by_x[r[x_key]].append(r["fidelity"])
        if not by_x:
            continue
        xs = sorted(by_x)
        med = [np.median(infid(by_x[x])) for x in xs]
        lo = [infid(by_x[x]).min() for x in xs]
        hi = [infid(by_x[x]).max() for x in xs]
        s = STYLE[model]
        ax.fill_between(xs, lo, hi, color=s["color"], alpha=0.12, lw=0)
        ax.plot(xs, med, color=s["color"], ls=s["ls"], marker=s["marker"], ms=6, lw=2,
                label=s["label"])

def grid_figure(rows, x_key, fixed, title, xlabel, path, models, logx):
    states = [s for s in STATE_NAMES if any(r["state"] == s for r in rows)]
    if not states:
        return
    fig, axes = plt.subplots(1, len(states), figsize=(4 * len(states), 3.6), sharey=True)
    axes = np.atleast_1d(axes)
    for ax, state in zip(axes, states):
        sub = [r for r in rows if r["state"] == state and all(r[k] == v for k, v in fixed.items())]
        line_panel(ax, sub, x_key, models)
        ax.set_title(STATE_NAMES[state], color=INK, fontsize=11)
        ax.set_yscale("log")
        if logx:
            ax.set_xscale("log")
        ax.set_xlabel(xlabel, color=INK2, fontsize=10)
        style_axes(ax)
    axes[0].set_ylabel("Infidelity, 1 − F  (lower is better)", color=INK2, fontsize=10)
    handles, labels = axes[0].get_legend_handles_labels()
    for ax in axes[1:]:
        for h, l in zip(*ax.get_legend_handles_labels()):
            if l not in labels:
                handles.append(h)
                labels.append(l)
    if not labels:
        plt.close(fig)
        return
    fig.legend(handles, labels, loc="upper center", ncol=len(labels), frameon=False,
               fontsize=9, bbox_to_anchor=(0.5, 1.0))
    fig.suptitle(title, color=INK, fontsize=13, y=1.08)
    fig.tight_layout()
    fig.savefig(path, dpi=160, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print("wrote", path)

def learning_speed(rows, model, state, n):
    by_m = defaultdict(list)
    for r in rows:
        if r["model"] == model and r["state"] == state and r["n"] == n:
            by_m[r["shots"]].append(r["fidelity"])
    if len(by_m) < 3:
        return None
    ms = sorted(by_m)
    err = [np.median(infid(by_m[m])) for m in ms]
    slope, _ = np.polyfit(np.log(ms), np.log(err), 1)
    return -slope

def speed_figure(rows, n, models, path):
    states = [s for s in STATE_NAMES if any(r["state"] == s for r in rows)]
    pts = {m: [learning_speed(rows, m, st, n) for st in states] for m in models}
    pts = {m: v for m, v in pts.items() if any(a is not None for a in v)}
    if not pts:
        return
    fig, ax = plt.subplots(figsize=(1.9 * len(states) + 2, 3.8))
    width = 0.7 / len(pts)
    for i, (m, speeds) in enumerate(pts.items()):
        s = STYLE[m]
        xs = [k + (i - (len(pts) - 1) / 2) * width for k, v in enumerate(speeds) if v is not None]
        ys = [v for v in speeds if v is not None]
        ax.scatter(xs, ys, color=s["color"], marker=s["marker"], s=60, label=s["label"],
                   edgecolor="white", linewidth=2, zorder=3)
    ax.axhline(1.0, color=INK2, ls="--", lw=1.2, zorder=2)
    ax.text(len(states) - 0.5, 1.0, "speed limit", color=INK2, fontsize=9,
            ha="right", va="bottom")
    ax.set_xticks(range(len(states)))
    ax.set_xticklabels([STATE_NAMES[s] for s in states], fontsize=9)
    ax.set_xlim(-0.5, len(states) - 0.5)
    ax.set_ylim(bottom=0)
    ax.set_ylabel("Learning speed  (1.0 = speed limit)", color=INK2, fontsize=10)
    style_axes(ax)
    ax.grid(False, axis="x")
    ax.legend(loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=3, frameon=False, fontsize=9)
    ax.set_title(f"How fast does each model learn from measurements?  ({n} qubits)",
                 color=INK, fontsize=13, pad=48)
    fig.tight_layout()
    fig.savefig(path, dpi=160, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print("wrote", path)

def speed_table(rows, models, path):
    lines = ["| state | qubits | " + " | ".join(models) + " |",
             "|---|---|" + "---|" * len(models)]
    for state in STATE_NAMES:
        for n in sorted({r["n"] for r in rows}):
            speeds = [learning_speed(rows, m, state, n) for m in models]
            if all(v is None for v in speeds):
                continue
            cells = ["–" if v is None else f"{v:.2f}" for v in speeds]
            lines.append(f"| {state} | {n} | " + " | ".join(cells) + " |")
    if len(lines) == 2:
        return
    with open(path, "w") as f:
        f.write("Learning speed: mistakes fall like 1/M^speed (M = measurements). 1.0 is the speed limit.\n\n")
        f.write("\n".join(lines) + "\n")
    print("wrote", path)


def summary_table(rows, path):
    groups = defaultdict(list)
    for r in rows:
        groups[(r["state"], r["n"], r["shots"], r["model"])].append(r["fidelity"])
    lines = ["| state | qubits | measurements | model | fidelity (mean over seeds) | seeds |",
             "|---|---|---|---|---|---|"]
    for (state, n, shots, model), fs in sorted(groups.items()):
        lines.append(f"| {state} | {n} | {shots:,} | {model} | {np.mean(fs):.4f} | {len(fs)} |")
    with open(path, "w") as f:
        f.write("\n".join(lines) + "\n")
    print("wrote", path)

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default="results")
    ap.add_argument("--n", type=int, default=12, help="qubit count for the measurements chart")
    ap.add_argument("--shots", type=int, default=10_000, help="measurement count for the qubits chart")
    args = ap.parse_args()
    rows = load(args.root)
    if not rows:
        print("no results yet")
        return
    out = os.path.join(args.root, "figures")
    os.makedirs(out, exist_ok=True)
    base = ["rbm1", "rbm4", "rnn1m", "tf1m"]
    n_avail = sorted({r["n"] for r in rows})
    n = args.n if args.n in n_avail else n_avail[-1]
    shots_avail = sorted({r["shots"] for r in rows})
    shots = args.shots if args.shots in shots_avail else shots_avail[-1]
    grid_figure(rows, "shots", {"n": n}, f"How many measurements does each model need?  ({n} qubits)",
                "Measurements (log scale)", os.path.join(out, "fidelity_vs_measurements.png"), base, True)
    grid_figure(rows, "n", {"shots": shots}, f"How does each model cope with more qubits?  "
                f"({shots:,} measurements)", "Qubits", os.path.join(out, "fidelity_vs_qubits.png"),
                base, False)
    sizes = ["tf1m", "tf5m", "tf25m"]
    if any(r["model"] in ("tf5m", "tf25m") for r in rows):
        grid_figure(rows, "shots", {"n": 12}, "Does a bigger transformer help?  (12 qubits)",
                    "Measurements (log scale)", os.path.join(out, "model_size.png"), sizes + ["rbm4"], True)
    speed_figure(rows, n, base + [m for m in ("tf5m", "tf25m") if n == 12],
                 os.path.join(out, "learning_speed.png"))
    speed_table(rows, base + ["tf5m", "tf25m"], os.path.join(args.root, "learning_speed.md"))
    summary_table(rows, os.path.join(args.root, "summary.md"))


if __name__ == "__main__":
    main()
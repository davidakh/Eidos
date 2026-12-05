"""Train a singular modle on one state."""

import argparse
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from qst.train import RunConfig, run 

if __name__ == "__main__":
    p = argparse.ArgumentParser()
    d = RunConfig()
    for field, default in vars(d).items():
        p.add_argument(f"--{field.replace('_', '-')}", type=type(default), default=default)
    args = p.parse_args()
    cfg = RunConfig(**{k: v for k, v in vars(args).items()})
    r = run(cfg)
    print(f"\n{r['run_id']}: fidelity {r['fidelity']:.5f} "
          f"(picked at step {r['best_step']}, {r['params']:,} params, {r['train_seconds']:.0f}s)")
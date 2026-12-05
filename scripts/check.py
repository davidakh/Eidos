"""Checks code as parts are added."""

import os # helps python work with files and folders
import sys # helps python work with applications

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..")) # helps python find the qst library

import numpy as np # helps python with math

def check_states():
    from qst.states import make_state, STATES
    for name in STATES:
        for n in (3, 6):
            psi, positive = make_state(name, n)
            assert psi.shape == (2**n,), f"{name}: expected {2**n} amplitudes, got {psi.shape}"
            assert abs(np.linalg.norm(psi) - 1) < 1e-9, f"{name}: probabilities don't add up to 1"
            if positive:
                assert np.all(psi.real >= -1e-12) and np.allclose(psi.imag, 0), f"{name}: should be positive"
        ok(f"{name}: right length, normalized")
    psi, _ = make_state("ghz", 3)
    assert np.isclose(abs(psi[0]), 1 / np.sqrt(2)) and np.isclose(abs(psi[7]), 1 / np.sqrt(2))
    ok("ghz: only 000 and 111")
    psi, _ = make_state("w", 3)
    assert np.allclose(np.abs(psi[[1, 2, 4]]), 1 / np.sqrt(3)), "w: 001, 010, 100 should each be 1/sqrt(3)"
    ok("w: only 001, 010, 100")
    psi, _ = make_state("tfim", 2)
    # 2-site chain, J=h=1: known ground state, computed by hand
    h = -np.kron(np.diag([1, -1]), np.diag([1, -1])) - np.kron([[0, 1], [1, 0]], np.eye(2)) - np.kron(np.eye(2), [[0, 1], [1, 0]])
    e = np.linalg.eigvalsh(h)[0]
    assert np.isclose(np.real(np.conj(psi) @ h @ psi), e), "tfim: not the lowest-energy state"
    ok("tfim: lowest energy on a 2-qubit chain")

def check_measurements():
    from qst.measurements import basis_settings, rotate, sample_dataset, X, Y, Z
    s = basis_settings(5, "local")
    assert s.shape == (1 + 4 * 4, 5), f"local mode on 5 qubits should give 17 settings, got {s.shape[0]}"
    assert (s[0] == Z).all() and ((s != Z).sum(1)[1:] == 2).all()
    ok("17 basis settings for 5 qubits, each rotates 2 neighbours")
    plus = np.array([1, 1]) / np.sqrt(2)
    assert np.allclose(np.abs(rotate(plus, np.array([X]))), [1, 0]), "|+> measured in X should always give 0"
    plus_i = np.array([1, 1j]) / np.sqrt(2)
    assert np.allclose(np.abs(rotate(plus_i, np.array([Y]))), [1, 0]), "|+i> measured in Y should always give 0"
    ok("rotations: |+> in X and |+i> in Y always read 0")
    ghz = np.zeros(8, complex)
    ghz[[0, 7]] = 1 / np.sqrt(2)
    p = np.abs(rotate(ghz, np.array([X, X, X]))) ** 2
    odd = [i for i in range(8) if bin(i).count("1") % 2]
    assert np.allclose(p[odd], 0), "GHZ in XXX should only give an even number of 1s"
    ok("GHZ measured in XXX: only even numbers of 1s (interference works)")
    b, o = sample_dataset(ghz, basis_settings(3, "local"), 900, np.random.default_rng(0))
    assert b.shape == o.shape == (900, 3)
    z = (b == Z).all(1)
    assert set(map(tuple, o[z])) <= {(0, 0, 0), (1, 1, 1)}
    ok("sampling: 900 shots, Z-basis shots of GHZ are only 000 or 111")

def check_models():
    import mlx.core as mx
    from qst.models import build_model, full_wavefunction, count_params
    expect = {"tf1m": (0.7e6, 0.9e6), "rnn1m": (0.7e6, 0.9e6),
              "tf5m": (4.5e6, 5.0e6), "tf25m": (24e6, 26e6)}
    for name, (lo, hi) in expect.items():
        m, _ = build_model(name, 12, positive=False)
        assert lo < count_params(m) < hi, f"{name}: {count_params(m):,} params, expected {lo:,.0f}-{hi:,.0f}"
        ok(f"{name}: {count_params(m):,} parameters")
    for name in ("tf1m", "rnn1m", "rbm1"):
        for positive in (True, False):
            mx.random.seed(0)
            m, _ = build_model(name, 6, positive=positive)
            psi = full_wavefunction(m, 6)
            assert abs(np.linalg.norm(psi) - 1) < 1e-4, f"{name}: |psi|^2 sums to {np.linalg.norm(psi)**2:.4f}, not 1"
            if positive:
                assert np.allclose(np.angle(psi), 0), f"{name}: positive mode should have zero phase"
        ok(f"{name}: probabilities add up to 1, phase off in positive mode")
    m, _ = build_model("tf1m", 8, positive=False)
    s = mx.array(np.random.default_rng(0).integers(0, 2, (64, 8)))
    m.compute_dtype = mx.float32
    lm32, ph32 = m.log_psi(s)
    m.compute_dtype = mx.float16
    lm16, ph16 = m.log_psi(s)
    assert lm16.dtype == mx.float32, "outputs should come back in float32 even in mixed precision"
    err = float(mx.abs(lm16 - lm32).max())
    assert err < 1e-2, f"float16 and float32 disagree by {err:.4f}"
    ok(f"mixed precision: float16 matches float32 to within {err:.5f}")

def check_loss():
    import mlx.core as mx
    from qst.loss import RotatedNLL, fidelity
    from qst.measurements import basis_settings, rotate
    from qst.states import make_state

    class Exact:
        """A fake 'model' that knows the true state exactly."""
        def __init__(self, psi, n):
            self.psi, self.n = psi, n

        def log_psi(self, c):
            c = np.array(c)
            idx = (c * (2 ** np.arange(self.n - 1, -1, -1))).sum(-1)
            a = self.psi[idx]
            return (mx.array(np.log(np.maximum(np.abs(a), 1e-300)).astype(np.float32)),
                    mx.array(np.angle(a).astype(np.float32)))

    n = 4
    outs = mx.array((np.arange(2**n)[:, None] >> np.arange(n - 1, -1, -1)) & 1)
    for name in ("ghz", "w_phase", "tfim"):
        psi, _ = make_state(name, n)
        model, loss = Exact(psi, n), RotatedNLL(n)
        for setting in basis_settings(n, "random", n_random=15):
            true_p = np.abs(rotate(psi, setting)) ** 2
            b = mx.array(np.repeat(setting[None], 2**n, 0).astype(np.int32))
            model_p = np.exp(-np.array(loss(model, b, outs), dtype=np.float64))
            assert np.allclose(model_p, true_p, atol=1e-5), f"{name}: wrong probabilities in basis {setting}"
        ok(f"{name}: the loss gives the exact measurement odds in 16 bases")
    psi, _ = make_state("w_phase", 4)
    assert np.isclose(fidelity(psi, psi), 1) and np.isclose(fidelity(psi, np.exp(1.3j) * psi), 1)
    ok("fidelity: 1 for the same state, and ignores a global phase")

def check_train():
    import tempfile
    from qst.train import RunConfig, run
    with tempfile.TemporaryDirectory() as tmp:
        cfg = RunConfig(state="w_phase", n=4, shots=2000, model="tftiny", steps=600,
                        eval_every=150, precision="fp16", out_root=tmp)
        r = run(cfg, log=lambda m: print("        " + m))
        assert os.path.exists(os.path.join(cfg.out_dir, "result.json")), "no result.json written"
        assert not os.path.exists(os.path.join(cfg.out_dir, "ckpt.pkl")), "checkpoint should be removed at the end"
        assert len(r["history"]) == 4, f"expected 4 evaluations, got {len(r['history'])}"
        assert r["skipped_steps"] < 10, f"{r['skipped_steps']} steps overflowed in float16"
        ok("a short run trains, evaluates 4 times, and saves its result")
        assert r["fidelity"] > 0.95, f"fidelity only {r['fidelity']:.3f}; expected > 0.95"
        ok(f"it learned hidden phases in mixed precision: fidelity {r['fidelity']:.4f}")
        r2 = run(cfg, log=print)
        assert r2["fidelity"] == r["fidelity"]
        ok("running it again reuses the saved result instead of retraining")

def ok(msg): # wraps a message
    print(f"  PASS  {msg}") # prints the message with 'Pass' infront

if __name__ == "__main__": # main function
    CHECKS = {k[len("ckeck_"):]: f for k, f in list(globals().items()) if k.startswith("check_")} # allows check.py to add more checks as parts are added
    which = sys.argv[1] if len(sys.argv) > 1 else "all" # helps with file search
    if not CHECKS: # prevents crashes if checks are absent
        sys.exit("No checks yet. Each guide adds one.")
    if which != "all" and which not in CHECKS: # prevents crashes if check is misspelled or absent
        sys.exit(f"No checks called '{which}'. Checks you have so far: {', '.join(CHECKS or 'none')}")
    for name in (CHECKS if which == "all" else [which]): # checks for the available checks
        print(f"\n{name}")
        CHECKS[name]() # looks up a function to run
    print("\nAll good.") 
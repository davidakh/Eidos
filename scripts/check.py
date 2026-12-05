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
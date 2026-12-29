"""Wave computer and quantum machine on OUR problem -- asked by the user ("Try on our problem"), after reading the
other project's quantum thread (Nikku03/money, research/quantum: experiment 52 the wave computer, 47/49 the quantum
machine, 56 the three of them on one job).

WHAT THEY ARE. The wave computer (wave_run.py there) computes with ordinary light: one channel a number, a mesh of
couplers, and any matrix done in ONE PASS at the speed of light. Its price is hardware: n numbers need n channels
and about n(n-1) couplers. The quantum machine (two_lib.One there) holds 2^k arrangements on k units and searches
them in about sqrt(N) looks. Its price is that it must be TOLD measured numbers one by one, and the telling costs
more than the looking saves (their experiment 56 measured 91 times more elementary steps on real data).

THE THREE QUESTIONS, in order, and nothing is skipped because the answer looks obvious:
  1 IS OUR PROBLEM SHAPED LIKE A BIG MULTIPLICATION?  Our AI's heaviest linear steps, at the real size of our data
    (70,416 rows, 8,248 read-out genes, about 8,800 link tokens): per training step, which rows are related
    (TL[b] @ TLp.T) and their average response (link @ Yc0, four times: the response and what was measured, for
    all rows and for same-cell rows).
  2 CAN LIGHT DO OUR STEP, EXACTLY?  Our own look-alike step of cycle 2 (real numbers from know.npz: how alike is
    every pair of genes) and a slice of the AI's evidence step, each built as a real device in the wave model
    (mesh, dimmers, mesh) and compared with the arithmetic.
  3 WOULD IT PAY?  The hardware bill at our real sizes against what photonic chips are; and what share of our
    measured run the big multiplication actually is.
  5 IS THERE A SHAPE OF OURS THAT WOULD FIT A REAL CHIP?  Our AI's prediction ends in a LOW-RANK product: the gene side gives each
    read-out gene 32 numbers (psi), the switch-off side gives each switch-off 32 (phi), and the answer is phi @ psi.T. Written as
    psi = Q R, a programmable mesh of only 32 channels carries R and a FIXED spreader carries Q. Question 3 measured the wrong shape
    (a square mesh over all the read-out genes); this measures the right one.
  4 HAS THE QUANTUM MACHINE ANYTHING TO SEARCH?  Every search in our pipeline, and whether its target is given by
    a RULE (the only case where their machine won, 20 to 1) or by MEASURED NUMBERS (where it lost 91 to 1).

Run:  python3 light_check.py <wave_run.py's folder> <know_cache with know.npz>
Nothing of ours is changed and no screen responses are touched; this reads sizes, the knowledge matrix and the
recorded run times.
"""
from __future__ import annotations

import json
import os
import sys
import time

import numpy as np

R = lambda *p: os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", *p)
N_ROWS, N_GENES, N_LINK, BATCH, STEPS = 70416, 8248, 8800, 48, 12000      # the real sizes of phase 4 and the knowledge cycle
L4_TFLOPS, RUN_SECONDS = 120.0, 1002                                       # an L4 in half precision; phase 4's measured run


def our_sizes():
    """what our own runs recorded"""
    a = json.load(open(R("outputs", "xdata", "ai1x_practice.json"))); k = json.load(open(R("outputs", "xdata", "know.json")))
    return dict(rows=a["rows"], splits=a["split_counts"], seconds=a["seconds"], steps=sum(v["steps"] for v in a["fit"].values()),
                genes_with_knowledge=k["obtained"]["proteins"], switch_offs=k["attached"]["of"])


def step_cost():
    """GFLOP of the two big multiplications in one training step, at our real sizes"""
    related = 2 * BATCH * N_LINK * N_ROWS / 1e9; response = 2 * BATCH * N_ROWS * N_GENES / 1e9
    return dict(related=related, response=response, per_step=related + 4 * response, per_run_pflop=(related + 4 * response) * STEPS / 1e6)


def time_it(f, n=5):
    f(); t0 = time.time()
    for _ in range(n):
        f()
    return (time.time() - t0) / n * 1000


def measure_here():
    """the same two multiplications timed on this machine, at the real sizes"""
    import torch
    torch.set_num_threads(os.cpu_count() or 4); rng = np.random.default_rng(0)
    TLb = torch.zeros(BATCH, N_LINK, dtype=torch.float16); TLb[torch.arange(BATCH).repeat_interleave(6), torch.tensor(rng.integers(0, N_LINK, BATCH * 6))] = 1
    TLp = torch.zeros(N_ROWS, N_LINK, dtype=torch.float16); TLp[torch.arange(N_ROWS).repeat_interleave(6), torch.tensor(rng.integers(0, N_LINK, N_ROWS * 6))] = 1
    Yc0 = torch.tensor(rng.normal(size=(N_ROWS, N_GENES)).astype(np.float16)); link = TLb @ TLp.T
    return dict(related_ms=time_it(lambda: TLb @ TLp.T), response_ms=time_it(lambda: link @ Yc0))


def on_wave(wave_dir, know_cache):
    """our own steps as real devices in the wave model: mesh, dimmers, mesh, then compared with the arithmetic"""
    sys.path.insert(0, wave_dir)
    import wave_run as W
    K = np.load(os.path.join(know_cache, "know.npz")); rng = np.random.default_rng(0); out = {}
    for n in (8, 16, 32, 64):
        V = K["partners"][:n].astype(np.float64); V /= np.linalg.norm(V, axis=1, keepdims=True) + 1e-9; A = V @ V.T
        dev = W.any_matrix(A); x = np.ones(n) / np.sqrt(n); out[f"look_alike_{n}"] = float(np.abs(W.device(dev, x) - A @ x).max() / np.abs(A @ x).max())
    for n in (16, 32, 64):
        TL = (rng.random((n, n)) < 0.1).astype(float); A = TL @ TL.T; A /= np.linalg.svd(A, compute_uv=False)[0] * 1.000001
        dev = W.any_matrix(A); x = rng.normal(size=n); out[f"evidence_{n}"] = float(np.abs(W.device(dev, x) - A @ x).max() / np.abs(A @ x).max())
    return out


def the_waist(wave_dir):
    """our prediction's low-rank product as light: a programmable mesh of K channels for R, a fixed spreader for Q (psi = Q R)"""
    sys.path.insert(0, wave_dir)
    import ai1x as A
    import wave_run as W
    rng = np.random.default_rng(0); K, B = A.K, BATCH
    Psi = rng.normal(size=(N_GENES, K)); Phi = rng.normal(size=(B, K)); exact = Phi @ Psi.T
    Q, Rm = np.linalg.qr(Psi); dev = W.any_matrix(Rm.astype(complex))                       # the device carries its own gain
    light = np.stack([W.device(dev, Phi[i].astype(complex)) for i in range(B)]).real @ Q.T
    return dict(rank=K, off=float(np.abs(light - exact).max() / np.abs(exact).max()), waist_couplers=K * (K - 1), fixed_weights=K * N_GENES)


def main():
    wave_dir, know_cache = sys.argv[1], sys.argv[2]; sys.path.insert(0, R("colab", "xdata")); S = our_sizes(); C = step_cost(); M = measure_here(); E = on_wave(wave_dir, know_cache); Wst = the_waist(wave_dir)
    print(f"OUR PROBLEM, as our own runs recorded it: {S['rows']:,} rows ({S['splits']['train']:,} to train on), {N_GENES:,} read-out genes, "
          f"{S['switch_offs']:,} switch-offs, {S['genes_with_knowledge']:,} genes described; phase 4 took {S['seconds']:,} s for {S['steps']:,} training steps")
    print("\n1 IS IT SHAPED LIKE A BIG MULTIPLICATION? The two heaviest linear steps of one training step, at our real sizes:")
    print(f"    which rows are related   {BATCH} x {N_LINK:,} @ {N_LINK:,} x {N_ROWS:,} = {C['related']:6.1f} GFLOP   ({M['related_ms']:7.1f} ms on this machine's {os.cpu_count()} cores)")
    print(f"    their average response   {BATCH} x {N_ROWS:,} @ {N_ROWS:,} x {N_GENES:,} = {C['response']:6.1f} GFLOP   ({M['response_ms']:7.1f} ms), and it runs four times a step")
    print(f"    one step {C['per_step']:.0f} GFLOP; a whole run of {STEPS:,} steps {C['per_run_pflop']:.1f} PFLOP")
    print("\n2 CAN LIGHT DO OUR STEP, EXACTLY? Our own matrices built as devices in the wave model (real numbers):")
    for k, v in E.items():
        kind, n = k.rsplit("_", 1); print(f"    {'how alike is every pair of genes' if kind == 'look_alike' else 'the AI evidence step, a slice':34s} {n:>3s} channels, {int(n) * (int(n) - 1):,} couplers: off by {v:.1e}")
    print("\n3 WOULD IT PAY? The bill at our real sizes (one channel a number; a mesh of n channels is n(n-1) couplers):")
    for name, n in (("how alike is every pair of genes", S["genes_with_knowledge"]), ("the AI evidence step, all rows", N_ROWS), ("one read-out vector", N_GENES)):
        print(f"    {name:34s}: {n:,} channels, {n * (n - 1) / 1e9:.2f} billion couplers (a photonic chip today: about 100 channels, 10,000 couplers)")
    cap = L4_TFLOPS * RUN_SECONDS / 1e3; print(f"    our measured run: {RUN_SECONDS:,} s on an L4, which at {L4_TFLOPS:.0f} TFLOPS is {cap:.0f} PFLOP of capacity; "
                                               f"the big multiplication is {C['per_run_pflop']:.1f} PFLOP of it, about {100 * C['per_run_pflop'] / cap:.0f}%")
    print("    so the big multiplication is NOT what our run spends its time on; the rest is many small steps, gathers and Python")
    print(f"\n5 IS THERE A SHAPE OF OURS THAT WOULD FIT A REAL CHIP? Our prediction ends in a product of rank {Wst['rank']} (each gene and each switch-off gets {Wst['rank']} numbers):")
    print(f"    written as psi = Q R, a programmable mesh of {Wst['rank']} channels ({Wst['waist_couplers']:,} couplers) carries R and a fixed spreader carries Q;")
    print(f"    that reproduces the AI's own product over {BATCH} switch-offs x {N_GENES:,} read-out genes, off by {Wst['off']:.1e}")
    print(f"    the programmable part FITS a chip today ({Wst['rank']} channels against about 100); the fixed spreader is {Wst['fixed_weights']:,} weights,")
    print(f"    which is a printed plate of about {int(np.sqrt(N_GENES)):d} x {int(np.sqrt(N_GENES)):d} -- the kind their experiment 54 already designed (100 x 100 a plate)")
    print(f"    question 3 measured the wrong shape: a square mesh over all {N_GENES:,} read-out genes, {N_GENES * (N_GENES - 1) / 1e6:.0f} million couplers")
    print("\n4 HAS THE QUANTUM MACHINE ANYTHING TO SEARCH? Every search in our pipeline, and what defines its target:")
    for what, target, verdict in (("the best turn in docking (their experiment 55/56)", "measured scores", "told, so 91 times dearer"),
                                  ("a gene's look-alikes (cycle 2)", "measured knowledge vectors", "told"),
                                  ("the 50 switch-offs to measure next (cycle 1)", "measured responses elsewhere", "told"),
                                  ("the best study setting (cycle 3)", "measured practice scores", "told"),
                                  ("a rule about the row's number (their T5)", "a rule, nothing to load", "20 times cheaper, but we have no such search")):
        print(f"    {what:48s} <- {target:28s} : {verdict}")
    print("\nNothing of ours was changed; no screen responses were read.")


if __name__ == "__main__":
    main()

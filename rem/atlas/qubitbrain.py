"""QUBITBRAIN -- qubit-style neurons: every neuron and weight is 'both' until data arrives; the data decides what it becomes.

Asked by the user: "What if we create a dynamic neural weight system. Like every neuron can be at any number between 0 and 1
or both just like the qubit. And when data comes to it, it has a value." -- then: "Build and test".

THE QUBIT NEURON (run on an ordinary computer; a simulation of the idea, not a quantum computer)
  a qubit weight   is +s or -s when measured; before that it is 'both', with chance cos^2(theta/2) of +s (theta learnt). Its
                   average is s cos(theta) (anywhere in -s..+s) and its spread s sin(theta): a weight near +-s is sure, one
                   near 0 is fully 'both'. The learning decides how sure each weight is.
  a qubit neuron   is +1 or -1 when measured (= 1 or 0); before that 'both'. THE DATA TURNS IT: its angle is
                   a = sum_k w_k x_k + b (qubit weights w), and it reads +1 with chance cos^2(a/2) -- the same input always
                   gives the same chances, a new input gives new ones ('when data comes to it, it has a value').
  the block        answer = plain weights (started from ridge, fluid, as the current brain) + sum_j v_j n_j over 16 qubit
                   neurons n_j with qubit output weights v_j. One 'shot' measures every weight and neuron once; over many
                   shots the answer has an average (the prediction) and a spread (how sure the brain is). Both are computed
                   exactly (moments: E cos a = cos(mu_a) exp(-var_a / 2); a measured neuron squared is 1), plus a learnt
                   floor of noise per answer; 'shots' are also simulated once to show they give the same numbers.
  learning         every number is fluid (angles, scales, plain weights, noise floors) until validation stops improving
                   (batches of 1,024, 15% of training rows for validation -- the ridge start is fitted on the other 85%
                   only --, stop after 15 passes without a better validation loss, at most 300; a qubit layer that never
                   beats the plain weights alone on validation is switched off); loss = how unlikely the measured answers are under the predicted average
                   and spread (Gaussian), with the ridge restraint on the plain weights and the average weights; 3 seeds,
                   combined (average of averages; spread = average spread + spread of the averages). Then LOCKED (sha).
THE TWO TASKS (the brain's two whole-cell skills, same inputs as the current brain, so only the neurons differ)
  SIDE   the side measurements of a switch-off it never saw (cellside.py, part A): 9,825 switch-offs, 8 answers (normal
         scores), all-data inputs. Current brain = the locked 'whole' blocks of cellside.py's 23 folds.
  CELL   the cell's response to a switch-off (cellfluid.py): 3,740 switch-offs, the 50 response patterns, chromosome +
         whole-cell inputs. Current brain = the locked 'whole' blocks of cellfluid.py's 23 folds.
THE CLAIMS (23 folds: each chromosome 1-22, X held out in turn, trained on the other 22, locked; gain rule = one-sided
sign test p < 0.05 AND median gain >= +0.01 over the 23 chromosomes; BH over the cycle's claims)
  NRN-QB-<T>-A  MORE ACCURATE: the qubit brain's average beats the current brain. SIDE: per chromosome, the mean over the 7
                trusted side answers (all but cells captured) of the Spearman correlation; CELL: per chromosome, the median
                over switch-offs of Pearson r over the 998 processes.
  NRN-QB-<T>-C  HONEST CONFIDENCE: on each chromosome, the switch-offs the brain is surer about (the surer half by its
                spread) are predicted better than the other half. SIDE: sureness = minus the mean spread over the 7 answers;
                quality = minus the mean absolute error over them (normal scores; gap = mean). CELL: sureness chosen on DEV
                between minus the total spread and the predicted size / total spread; quality = process r (gap = median).
                PASS: gain rule on the gap against 0.
  NRN-QB-<T>-S  BETTER CONFIDENCE THAN A SIMPLE STAND-IN: the gap of the qubit brain beats the gap of the current brain
                sorted by a plain error-predictor (ridge from the same inputs to how well a ridge brain did on each training
                switch-off, cross-fitted in 4 parts inside the training rows).
  Controls (trained and locked in every fold like the real blocks)
    A  negative: a qubit brain trained with the inputs shuffled among the switch-offs of each chromosome must not beat
       the current brain; planted: an answer + the product of two inputs (RNA level x copy timing: no weighted sum can make
       it) must be found better by the qubit brain than by plain weights.
    C  negative: the qubit sureness shuffled within each chromosome must not pass; planted: an answer + noise whose size
       grows with the gene's number of enhancer links (|z|), learnt by a qubit brain, must give a surer half that is better.
    S  negative: the shuffled qubit sureness must not beat the stand-in; planted: on the noise-planted answer the qubit
       sureness must beat the stand-in trained on it.
THE LOOP fit (DEV halves: learning rate, CELL sureness, gates) -> trial (DEV halves, controls only, outcomes hidden) ->
declare + commit -> cv (46 fold jobs, locked) -> test (numpy only, the current brain from its own locked folds) -> write
(a task whose claims pass with their controls, BH q < 0.10, gets its qubit block in the network, trusted for those claims).
Reported: how often the truth falls inside the average +- 1 spread (68% if the spread is right), and a shot simulation.
DEV FINDINGS BEFORE THE FIT (half 0 only, recorded): (1) the ridge start had been fitted on all training rows, the 15% validation rows
included, so the start looked unbeatable on validation and the layer never learnt -- the same set-up as the fluid blocks of
cellfluid.py and cellside.py (their tests stay fair: held-out chromosomes; but their 'settled on the plain weights' may partly come
from it); fixed here: start fitted on the learning 85% only. (2) the qubit layer first started nearly silent (outputs 0.05 x
cos(~pi/2)): a dead start; now angles start spread and outputs at 0.1; a quieter start (0.03) was tried and learnt nothing on
either task, so 0.1 is kept.
NOT: a simulation of qubits on an ordinary computer (no entanglement, no quantum speed-up); one cell line; the DEV
chromosomes are in the 23-fold test (design fixed on DEV halves), as in cellfluid.py and cellside.py.

Run: python3 -I rem/atlas/qubitbrain.py fit | trial | declare | cv | test | write
"""

from __future__ import annotations
import concurrent.futures as cfu
import hashlib
import importlib.util
import json
import math
import os
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
R = lambda *p: os.path.normpath(os.path.join(HERE, "..", "..", *p))


def _load(name):
    argv = sys.argv; sys.argv = [sys.argv[0]]
    s = importlib.util.spec_from_file_location(name, os.path.join(HERE, name + ".py")); m = importlib.util.module_from_spec(s); s.loader.exec_module(m)
    sys.argv = argv; return m


cs = _load("cellside"); fx, cl, nl = cs.fx, cs.cl, cs.nl; nc, cbb, gx, Fact = nl.nc, nl.cbb, nl.gx, nl.Fact
chrom_gain, ctl = nl.chrom_gain, nl.ctl
LEDGER = nl.LEDGER
OUT = R("outputs", "qubitbrain"); CACHE = os.path.join(cbb.HOME, "qubitbrain")
FITJ, LOCKJ, TESTJ, STATE = (os.path.join(OUT, f) for f in ("qb_fit.json", "qb_locks.json", "qb_tests.json", "qb_state.json"))
DEV, ALLCH = cs.DEV, cs.ALLCH
NOTDEV = [c for c in ALLCH if c not in DEV]
H, SEEDS, SEED, WORKERS = 16, (0, 1, 2), 20261220, 4
LRS, BATCH, PASSES, PATIENCE, VAL = (0.003, 0.01, 0.03), 1024, 300, 15, 0.15
TRUSTED = [a for a in cs.NAMES if a != "cells_captured"]; TI = [cs.NAMES.index(a) for a in TRUSTED]
TASKS = ("SIDE", "CELL")
CLAIMS = [f"NRN-QB-{t}-{k}" for t in TASKS for k in ("A", "C", "S")]
FORMS = ("noise", "snr")
LAYERS = cs.LAYERS
WHAT = dict(A="IS MORE ACCURATE THAN THE CURRENT BRAIN", C="KNOWS WHEN IT IS SURE: THE SWITCH-OFFS IT IS SURER ABOUT ARE PREDICTED BETTER THAN THE OTHERS",
            S="KNOWS WHEN IT IS SURE BETTER THAN A SIMPLE STAND-IN (THE CURRENT BRAIN SORTED BY A PLAIN ERROR-PREDICTOR)")
TASKW = dict(SIDE="the 8 side measurements of a switch-off it never saw (Replogle 2022 K562; score over the 7 trusted ones: Spearman for A, absolute error in normal scores for C and S)",
             CELL="the cell's response to a switch-off it never saw (Replogle 2022 K562 genome-wide, 3,740 switch-offs; Pearson r over the 998 processes)")


def text(cid):
    t, k = cid.split("-")[2], cid.split("-")[3]
    return (f"ON {TASKW[t].upper()}, THE QUBIT-STYLE BRAIN {WHAT[k]}. Qubit block: plain weights (ridge start) + 16 qubit neurons whose angle is turned by the data, with qubit weights (each +-s when measured, "
            f"chance cos^2(theta/2)); prediction = average over measurements, sureness from the spread; every number fluid until validation stops improving, 3 seeds, locked. Same inputs as the current brain; "
            f"current brain = the locked 'whole' blocks of {'cellside.py' if t == 'SIDE' else 'cellfluid.py'}. 23 folds (chromosomes 1-22, X held out in turn). PASS: gain rule (one-sided sign test p < 0.05 and median gain "
            f">= +0.01) over the 23 chromosomes, on " + {"A": "the accuracy, qubit minus current", "C": "the gap between the surer and the less sure half of each chromosome's switch-offs, against 0",
                                                         "S": "the gap of the qubit brain minus the gap of the current brain sorted by a plain error-predictor"}[k] +
            ". Controls locked in every fold (see qubitbrain.py): " + {"A": "inputs shuffled within chromosomes must not pass; an answer + the product of two inputs must be found better than by plain weights",
                                                                       "C": "the sureness shuffled within chromosomes must not pass; an answer + input-dependent noise must give a better surer half",
                                                                       "S": "the shuffled sureness must not beat the stand-in; on the noise-planted answer the qubit sureness must beat the stand-in"}[k] + ".")


def code_sha():
    h = hashlib.sha256()
    for f in ("qubitbrain.py", "cellside.py", "cellfluid.py", "celllearn.py", "neurocell.py", "neurolearn.py", "genewhole.py", "foldlearn.py", "epitest.py"):
        h.update(open(os.path.join(HERE, f), "rb").read())
    for f in (FITJ, cs.FITJ, cs.LOCKJ, fx.FITJ, fx.LOCKJ):
        if os.path.exists(f):
            h.update(open(f, "rb").read())
    for n in LAYERS:
        h.update(cbb.bank().facts(f"LAYER-{n}", "layer")[-1].value["sha256"].encode())
    return h.hexdigest()[:16]


# ---------------------------------------------------------------- the qubit block
KEYS = ("th1", "ls1", "b", "ph2", "ls2", "Wp", "bp", "lsig")


def q_moments(m, Z):
    """exact average and spread of one member's answer over all measurements (numpy, float64)."""
    s1 = np.exp(m["ls1"])[:, None]; m1 = s1 * np.cos(m["th1"]); v1 = (s1 * np.sin(m["th1"])) ** 2
    mua = Z @ m1.T + m["b"]; vara = (Z * Z) @ v1.T; mn = np.cos(mua) * np.exp(-vara / 2)
    s2 = np.exp(m["ls2"])[None, :]; m2 = s2 * np.cos(m["ph2"])
    mu = Z @ m["Wp"] + m["bp"] + mn @ m2; varq = m["th1"].shape[0] * s2 ** 2 - (mn ** 2) @ (m2 ** 2)
    return mu, np.exp(2 * m["lsig"])[None, :] + np.maximum(varq, 0.0) + 1e-6


def q_run(blk, X):
    """the locked qubit block on raw inputs: (average, variance) in the answer's units."""
    X = np.where(np.isfinite(X), X, blk["fill"]); Z = (X - blk["x_mean"]) / blk["x_sd"]; out = [q_moments(m, Z) for m in blk["members"]]
    mus = np.stack([o[0] for o in out]); var = np.mean([o[1] for o in out], 0) + mus.var(0); return mus.mean(0) * blk["y_sd"], var * blk["y_sd"] ** 2


def q_shots(m, Z, shots, rng):
    """measure every weight and neuron `shots` times (one member; standardised units): the simulation behind the exact moments."""
    s1 = np.exp(m["ls1"]); s2 = np.exp(m["ls2"]); out = np.zeros((shots,) + (Z.shape[0], m["Wp"].shape[1]))
    for k in range(shots):
        W1 = np.where(rng.random(m["th1"].shape) < np.cos(m["th1"] / 2) ** 2, 1.0, -1.0) * s1[:, None]
        a = Z @ W1.T + m["b"]; n = np.where(rng.random(a.shape) < np.cos(a / 2) ** 2, 1.0, -1.0)
        W2 = np.where(rng.random(m["ph2"].shape) < np.cos(m["ph2"] / 2) ** 2, 1.0, -1.0) * s2[None, :]
        out[k] = Z @ m["Wp"] + m["bp"] + n @ W2 + rng.normal(0, 1, (Z.shape[0], m["Wp"].shape[1])) * np.exp(m["lsig"])[None, :]
    return out.mean(0), out.var(0)


def _q_train(Z, Yt, M, tr, va, W0, b0, sig0, pen, seed, lr):
    """one member. The plain weights start from ridge fitted on the learning rows only (never on the validation rows); the qubit layer starts awake
    (angles spread, outputs at 0.1). The baseline to beat on validation is the same block with the qubit layer silent (= the plain weights alone):
    if no pass beats it, the member keeps the silent layer (it adds nothing)."""
    import torch
    torch.set_num_threads(1); torch.manual_seed(seed); g = torch.Generator().manual_seed(seed); rng = np.random.default_rng(SEED + 31 * seed)
    n, F = Z.shape; O = Yt.shape[1]; T_ = lambda a: torch.tensor(np.asarray(a), dtype=torch.float64)
    P = dict(th1=T_(rng.uniform(0, math.pi, (H, F))), ls1=T_(np.full(H, -0.5 * math.log(F))), b=T_(math.pi / 2 + rng.normal(0, 0.5, H)), ph2=T_(rng.uniform(0, math.pi, (H, O))),
             ls2=T_(np.full(O, math.log(0.1))), Wp=T_(W0), bp=T_(b0), lsig=T_(np.log(sig0)))
    for p in P.values():
        p.requires_grad_(True)
    opt = torch.optim.Adam(list(P.values()), lr=lr); Zt, Yt_, Mt = T_(Z), T_(Yt), T_(M.astype(float))

    def mom(z):
        s1 = torch.exp(P["ls1"])[:, None]; m1 = s1 * torch.cos(P["th1"]); v1 = (s1 * torch.sin(P["th1"])) ** 2
        mua = z @ m1.T + P["b"]; vara = (z * z) @ v1.T; mn = torch.cos(mua) * torch.exp(-vara / 2)
        s2 = torch.exp(P["ls2"])[None, :]; m2 = s2 * torch.cos(P["ph2"])
        mu = z @ P["Wp"] + P["bp"] + mn @ m2; varq = H * s2 ** 2 - (mn ** 2) @ (m2 ** 2)
        return mu, torch.exp(2 * P["lsig"])[None, :] + torch.clamp(varq, min=0.0) + 1e-6

    def nll(rows):
        mu, var = mom(Zt[rows]); e = 0.5 * ((Yt_[rows] - mu) ** 2 / var + torch.log(var)); m = Mt[rows]; return (e * m).sum() / m.sum().clamp(min=1.0)

    def penalty():
        m1 = torch.exp(P["ls1"])[:, None] * torch.cos(P["th1"]); m2 = torch.exp(P["ls2"])[None, :] * torch.cos(P["ph2"]); return pen * ((P["Wp"] ** 2).sum() + (m1 ** 2).sum() + (m2 ** 2).sum())
    vt, trt = torch.tensor(va), torch.tensor(tr)
    with torch.no_grad():
        silent = {k: v.detach().clone() for k, v in P.items()}; silent["ls2"].fill_(-8.0); keep = {k: v.detach().clone() for k, v in P.items()}
        for k in P:
            P[k].copy_(silent[k])
        best, state, passes, bad = float(nll(vt)), silent, 0, 0
        for k in P:
            P[k].copy_(keep[k])
    for p_ in range(PASSES):
        order = trt[torch.randperm(len(trt), generator=g)]
        for i in range(0, len(order), BATCH):
            opt.zero_grad(); loss = nll(order[i:i + BATCH]) + penalty(); loss.backward(); opt.step()
            with torch.no_grad():
                P["ls1"].clamp_(-8, 2); P["ls2"].clamp_(-8, 2); P["lsig"].clamp_(-6, 3)
        with torch.no_grad():
            v = float(nll(vt))
        if v < best - 1e-6:
            best, state, passes, bad = v, {k: x.detach().clone() for k, x in P.items()}, p_ + 1, 0
        else:
            bad += 1
            if bad >= PATIENCE:
                break
    return {k: state[k].numpy().astype(np.float64) for k in KEYS}, best, passes


def q_fit(X, Y, M, lr=None, seeds=SEEDS):
    """train a qubit block on raw inputs X, answers Y (missing where M is False); returns (block, learning rate). One split for all seeds: 15% of the rows
    for validation; the ridge start, the standardisation and the noise floor come from the other 85% only."""
    n = len(X); idx = np.random.default_rng(SEED).permutation(n); nv = int(round(VAL * n)); va, tr = np.sort(idx[:nv]), np.sort(idx[nv:])
    r = cl.ridge_fit(X[tr], np.where(M, Y, 0.0)[tr]); Xf = np.where(np.isfinite(X), X, r["fill"]); Z = (Xf - r["x_mean"]) / r["x_sd"]; ys = float(np.std(Y[M])) + 1e-9; Yt = np.where(M, Y, 0.0) / ys
    res = np.where(M, Yt - (Z @ r["coef"] + r["intercept"]) / ys, np.nan)[tr]; sig0 = np.sqrt(np.nanmean(res ** 2, 0)); sig0 = np.where(np.isfinite(sig0) & (sig0 > 0.05), sig0, 1.0)
    pen = float(r["alpha"]) / (2 * len(tr) * Y.shape[1] * float(np.mean(sig0 ** 2)))     # the ridge restraint, in the units of this loss
    go = lambda s, l: _q_train(Z, Yt, M, tr, va, r["coef"] / ys, r["intercept"] / ys, sig0, pen, s, l)
    if lr is None:
        tries = {l: go(seeds[0], l) for l in LRS}; lr = min(tries, key=lambda l: tries[l][1]); mem = [tries[lr]]
    else:
        mem = [go(seeds[0], lr)]
    mem += [go(s, lr) for s in seeds[1:]]
    return dict(kind="qubit", H=H, members=[m[0] for m in mem], val_nll=[float(m[1]) for m in mem], passes=[int(m[2]) for m in mem], x_mean=r["x_mean"], x_sd=r["x_sd"], fill=r["fill"], y_sd=ys,
                alpha=float(r["alpha"]), lr=lr), lr


def q_arrays(blk, pre):
    A = {f"{pre}.x_mean": blk["x_mean"], f"{pre}.x_sd": blk["x_sd"], f"{pre}.fill": blk["fill"], f"{pre}.y_sd": np.array(blk["y_sd"])}
    for i, m in enumerate(blk["members"]):
        A.update({f"{pre}.m{i}.{k}": m[k] for k in KEYS})
    A[f"{pre}.meta"] = np.array(json.dumps({k: blk[k] for k in ("kind", "H", "val_nll", "passes", "alpha", "lr")})); return A


def q_from(z, pre):
    meta = json.loads(str(z[f"{pre}.meta"])); n = len(meta["passes"])
    return dict(meta, members=[{k: z[f"{pre}.m{i}.{k}"] for k in KEYS} for i in range(n)], x_mean=z[f"{pre}.x_mean"], x_sd=z[f"{pre}.x_sd"], fill=z[f"{pre}.fill"], y_sd=float(z[f"{pre}.y_sd"]))


def q_sha(blk):
    return cl.arr_sha([blk["x_mean"], blk["x_sd"], blk["fill"], [blk["y_sd"]]] + [m[k] for m in blk["members"] for k in KEYS])


def r_arrays(r, pre):
    return {f"{pre}.{k}": np.asarray(r[k]) for k in ("coef", "intercept", "x_mean", "x_sd", "fill")}


def r_from(z, pre):
    return {k: z[f"{pre}.{k}"] for k in ("coef", "intercept", "x_mean", "x_sd", "fill")}


def r_sha(r):
    return cl.arr_sha([r[k] for k in ("coef", "intercept", "x_mean", "x_sd", "fill")])


# ---------------------------------------------------------------- the two tasks
def ns_test(Y, T, rows):
    """answers of `rows` as normal scores of their place among the training answers (as the brain's targets)."""
    from scipy.stats import norm
    out = np.full((len(rows), Y.shape[1]), np.nan)
    for j in range(Y.shape[1]):
        v = np.sort(Y[T, j][np.isfinite(Y[T, j])]); y = Y[rows, j]; ok = np.isfinite(y); n = len(v)
        p = (np.searchsorted(v, y[ok], "left") + np.searchsorted(v, y[ok], "right")) / 2 / n; out[ok, j] = norm.ppf(np.clip(p, 0.5 / n, 1 - 0.5 / n))
    return out


def gaps(sure, qual, ch, chroms, how, shuffle=False):
    out = {}
    for c in chroms:
        m = np.nonzero(ch == c)[0]; s, q = sure[m].copy(), qual[m]
        if shuffle:
            s = s[np.random.default_rng(SEED + 99 + (ALLCH.index(c) if c in ALLCH else 0)).permutation(len(s))]
        ok = np.isfinite(s) & np.isfinite(q); s, q = s[ok], q[ok]
        if len(s) < 10:
            out[c] = 0.0; continue
        o = np.argsort(-s, kind="stable"); h = len(o) // 2; f = np.mean if how == "mean" else np.median; out[c] = float(f(q[o[:h]]) - f(q[o[len(o) - h:]]))
    return out


def plants(task, D, seed):
    """shuffle, the interaction-planted answer (A) and the noise-planted answer (C, S); fixed by the seed."""
    rng = np.random.default_rng(seed); zs = lambda v: np.nan_to_num((v - np.nanmean(v)) / (np.nanstd(v) + 1e-9))
    if task == "SIDE":
        rl, ct = D["before"][:, -1].astype(float), D["C"][:, 0].astype(float); e = D["facts"][:, list(D["fnames"]).index("enhancer_links")].astype(float)
    else:
        rl, ct = D["before"][:, -1].astype(float), D["C"][:, 0].astype(float); e = D["facts"][:, list(D["fnames"]).index("enhancer_links")].astype(float)
    zz = zs(zs(rl) * zs(ct)); g = 0.25 + np.clip(np.abs(zs(e)), 0, 3)
    if task == "SIDE":
        perm = cs.s_perm(D, seed); z0 = cs.nscore(D["Y"], np.arange(len(D["genes"]))); fin = np.isfinite(D["Y"])
        Ypi = np.where(fin, z0 + zz[:, None], np.nan); Ypn = np.where(fin, z0 + rng.normal(0, 1, z0.shape) * g[:, None], np.nan); return perm, Ypi, Ypn
    perm = fx.perm_of(D, seed); v = rng.normal(0, 1, D["R"].shape[1]); sm = float(np.median(D["R"].std(1))); v = v / v.std() * sm
    Ypi = (D["R"] + zz[:, None] * v[None, :]).astype(np.float32); Ypn = (D["R"] + g[:, None].astype(np.float32) * rng.normal(0, sm, D["R"].shape).astype(np.float32)).astype(np.float32); return perm, Ypi, Ypn


def tdata(task):
    return cs.sdata() if task == "SIDE" else fx.data()


def halves(task, D):
    return cs.s_halves(D) if task == "SIDE" else cl.halves(D)


# SIDE
def s_q(D, T, Y, lr, perm=None):
    YT = cs.nscore(Y, T); X = cs.s_inputs(D, "whole", T, T, YT, perm); blk, lr = q_fit(X, YT, np.isfinite(Y[T]), lr); return dict(blk=blk, T=np.asarray(T), YT=YT, lr=lr)


def s_qpred(D, m, rows, perm=None):
    return q_run(m["blk"], cs.s_inputs(D, "whole", rows, m["T"], m["YT"], perm))


def s_ridge(D, T, Y):
    YT = cs.nscore(Y, T); return dict(r=cl.ridge_fit(cs.s_inputs(D, "whole", T, T, YT), YT), T=np.asarray(T), YT=YT)


def s_rpred(D, m, rows):
    return cl.ridge_run(m["r"], cs.s_inputs(D, "whole", rows, m["T"], m["YT"]))


def s_quality(mu, Y, T, rows):
    """minus the mean absolute error over the 7 trusted answers (normal scores), per switch-off."""
    yn = ns_test(Y, T, rows)[:, TI]; e = np.abs(mu[:, TI] - yn); n = np.isfinite(e).sum(1); return np.where(n > 0, -np.nansum(e, 1) / np.maximum(n, 1), np.nan)


def s_err(D, T, Y):
    """the stand-in's error-predictor: ridge from the inputs to how well a ridge brain did on each training switch-off (4 parts, cross-fitted)."""
    YT = cs.nscore(Y, T); X = cs.s_inputs(D, "whole", T, T, YT); f = np.random.default_rng(SEED + 5).integers(0, 4, len(T)); q = np.full(len(T), np.nan)
    for k in range(4):
        a, b = f != k, f == k; r = cl.ridge_fit(X[a], YT[a]); q[b] = s_quality(cl.ridge_run(r, X[b]), Y, T, T[b])
    ok = np.isfinite(q); return dict(r=cl.ridge_fit(X[ok], q[ok, None]), T=np.asarray(T), YT=YT)


def s_acc(mu, Y, D, rows, chroms):
    S = cs.s_score(mu, Y, D["chrom"], rows, chroms); return {c: float(np.mean([S[a][c] for a in TRUSTED])) for c in chroms}


# CELL
def c_q(D, T, Y, lr, perm=None):
    tide, V = fx.basis(Y, T); PT = (Y[T] - tide) @ V.T; X = fx.inputs(D, "whole", T, T, PT, perm); blk, lr = q_fit(X, PT, np.ones(PT.shape, bool), lr)
    return dict(blk=blk, tide=tide, V=V, PT=PT, T=np.asarray(T), lr=lr)


def c_qpred(D, m, rows, perm=None):
    mu, var = q_run(m["blk"], fx.inputs(D, "whole", rows, m["T"], m["PT"], perm)); return m["tide"] + mu @ m["V"], mu, var


def c_ridge(D, T, Y):
    tide, V = fx.basis(Y, T); PT = (Y[T] - tide) @ V.T; return dict(r=cl.ridge_fit(fx.inputs(D, "whole", T, T, PT), PT), tide=tide, V=V, PT=PT, T=np.asarray(T))


def c_rpred(D, m, rows):
    return m["tide"] + cl.ridge_run(m["r"], fx.inputs(D, "whole", rows, m["T"], m["PT"])) @ m["V"]


def c_quality(pred, D, Y, rows):
    return cl.rscore(pred, dict(D, R=Y), rows)[1]


def c_err(D, T, Y):
    tide, V = fx.basis(Y, T); PT = (Y[T] - tide) @ V.T; X = fx.inputs(D, "whole", T, T, PT); f = np.random.default_rng(SEED + 5).integers(0, 4, len(T)); q = np.full(len(T), np.nan)
    for k in range(4):
        a, b = f != k, f == k; r = cl.ridge_fit(X[a], PT[a]); q[b] = c_quality(tide + cl.ridge_run(r, X[b]) @ V, D, Y, T[b])
    return dict(r=cl.ridge_fit(X, q[:, None]), tide=tide, V=V, PT=PT, T=np.asarray(T))


def c_errpred(D, m, rows):
    return cl.ridge_run(m["r"], fx.inputs(D, "whole", rows, m["T"], m["PT"]))[:, 0]


def c_sure(mu, var, form):
    tot = np.sqrt(var.sum(1)); return -tot if form == "noise" else np.sqrt((mu ** 2).sum(1)) / tot


# ---------------------------------------------------------------- a fold: train, score
def train_fold(task, D, T, lr, seed):
    perm, Ypi, Ypn = plants(task, D, seed)
    if task == "SIDE":
        Y = D["Y"]; return dict(q=s_q(D, T, Y, lr), q_shuf=s_q(D, T, Y, lr, perm), q_pint=s_q(D, T, Ypi, lr), q_pnoise=s_q(D, T, Ypn, lr), r_pint=s_ridge(D, T, Ypi), r_pnoise=s_ridge(D, T, Ypn),
                                e=s_err(D, T, Y), e_pnoise=s_err(D, T, Ypn))
    Y = D["R"]; return dict(q=c_q(D, T, Y, lr), q_shuf=c_q(D, T, Y, lr, perm), q_pint=c_q(D, T, Ypi, lr), q_pnoise=c_q(D, T, Ypn, lr), r_pint=c_ridge(D, T, Ypi), r_pnoise=c_ridge(D, T, Ypn),
                            e=c_err(D, T, Y), e_pnoise=c_err(D, T, Ypn))


def score_fold(task, D, M, cur, E, chroms, seed, form=None):
    """per-chromosome scores of every block of a fold on the rows E; `cur` = the current brain's block for these rows."""
    perm, Ypi, Ypn = plants(task, D, seed); ch = D["chrom"][E]; out = {}; T = M["q"]["T"]
    if task == "SIDE":
        Y = D["Y"]; mu, var = s_qpred(D, M["q"], E); sd = np.sqrt(var); sure = -sd[:, TI].mean(1); q_ = s_quality(mu, Y, T, E)
        mc = cs.s_pred(D, cur, "whole", E); sure_st = cl.ridge_run(M["e"]["r"], cs.s_inputs(D, "whole", E, M["e"]["T"], M["e"]["YT"]))[:, 0]; qc = s_quality(mc, Y, T, E)
        out["acc_q"], out["acc_cur"] = s_acc(mu, Y, D, E, chroms), s_acc(mc, Y, D, E, chroms)
        out["acc_q_shuf"] = s_acc(s_qpred(D, M["q_shuf"], E, perm)[0], Y, D, E, chroms)
        out["acc_q_pint"], out["acc_r_pint"] = s_acc(s_qpred(D, M["q_pint"], E)[0], Ypi, D, E, chroms), s_acc(s_rpred(D, M["r_pint"], E), Ypi, D, E, chroms)
        out["gap_q"], out["gap_q_shuf"], out["gap_st"] = gaps(sure, q_, ch, chroms, "mean"), gaps(sure, q_, ch, chroms, "mean", True), gaps(sure_st, qc, ch, chroms, "mean")
        mun, varn = s_qpred(D, M["q_pnoise"], E); qn = s_quality(mun, Ypn, M["q_pnoise"]["T"], E); out["gap_q_pnoise"] = gaps(-np.sqrt(varn)[:, TI].mean(1), qn, ch, chroms, "mean")
        mrn = s_rpred(D, M["r_pnoise"], E); srn = cl.ridge_run(M["e_pnoise"]["r"], cs.s_inputs(D, "whole", E, M["e_pnoise"]["T"], M["e_pnoise"]["YT"]))[:, 0]
        out["gap_st_pnoise"] = gaps(srn, s_quality(mrn, Ypn, M["r_pnoise"]["T"], E), ch, chroms, "mean")
        yn = ns_test(Y, T, E)[:, TI]; inside = np.abs(yn - mu[:, TI]) <= sd[:, TI]; desc = dict(inside_1sd=float(np.nanmean(np.where(np.isfinite(yn), inside, np.nan))))
        rows = dict(sure=sure.tolist(), quality=q_.tolist(), sure_st=sure_st.tolist(), quality_cur=qc.tolist())
    else:
        Y = D["R"]; pred, mu, var = c_qpred(D, M["q"], E); q_ = c_quality(pred, D, Y, E); pc = fx.pred_arm(D, cur, "whole", E); qc = c_quality(pc, D, Y, E); sure_st = c_errpred(D, M["e"], E)
        out["acc_q"], out["acc_cur"] = cl.per_chrom(q_, D, E, chroms), cl.per_chrom(qc, D, E, chroms)
        out["acc_q_shuf"] = cl.per_chrom(c_quality(c_qpred(D, M["q_shuf"], E, perm)[0], D, Y, E), D, E, chroms)
        out["acc_q_pint"] = cl.per_chrom(c_quality(c_qpred(D, M["q_pint"], E)[0], D, Ypi, E), D, E, chroms); out["acc_r_pint"] = cl.per_chrom(c_quality(c_rpred(D, M["r_pint"], E), D, Ypi, E), D, E, chroms)
        for f in FORMS:
            out[f"gap_q_{f}"] = gaps(c_sure(mu, var, f), q_, ch, chroms, "median"); out[f"gap_q_shuf_{f}"] = gaps(c_sure(mu, var, f), q_, ch, chroms, "median", True)
        out["gap_st"] = gaps(sure_st, qc, ch, chroms, "median")
        pn, mun, varn = c_qpred(D, M["q_pnoise"], E); qn = c_quality(pn, D, Ypn, E)
        for f in FORMS:
            out[f"gap_q_pnoise_{f}"] = gaps(c_sure(mun, varn, f), qn, ch, chroms, "median")
        out["gap_st_pnoise"] = gaps(c_errpred(D, M["e_pnoise"], E), c_quality(c_rpred(D, M["r_pnoise"], E), D, Ypn, E), ch, chroms, "median")
        if form:
            for k in ("gap_q", "gap_q_shuf", "gap_q_pnoise"):
                out[k] = out[f"{k}_{form}"]
        PE = (Y[E] - M["q"]["tide"]) @ M["q"]["V"].T; desc = dict(inside_1sd=float(np.mean(np.abs(PE - mu) <= np.sqrt(var))))
        rows = dict(sure={f: c_sure(mu, var, f).tolist() for f in FORMS}, quality=q_.tolist(), sure_st=sure_st.tolist(), quality_cur=qc.tolist())
    return dict(scores=out, desc=desc, rows=rows, n=int(len(E)))


def judge(task, acc, chroms):
    z = {c: 0.0 for c in chroms}; res = {}
    for k, (real, neg, pl) in dict(A=(("acc_q", "acc_cur"), ("acc_q_shuf", "acc_cur"), ("acc_q_pint", "acc_r_pint")),
                                   C=(("gap_q", None), ("gap_q_shuf", None), ("gap_q_pnoise", None)),
                                   S=(("gap_q", "gap_st"), ("gap_q_shuf", "gap_st"), ("gap_q_pnoise", "gap_st_pnoise"))).items():
        G = lambda p: chrom_gain(acc[p[0]], acc[p[1]] if p[1] else z, chroms); g, n_, p_ = G(real), G(neg), G(pl)
        nd = chrom_gain(acc[real[0]], acc[real[1]] if real[1] else z, NOTDEV) if set(NOTDEV) <= set(chroms) else None
        o = dict(task=task, measure=k, chromosomes=g["chromosomes"], median=g["median"], median_comparison=g["median_comparison"], sign_p=g["sign_p"], median_gain=g["median_gain"], passed=g["passed"],
                 better_on=int(sum(acc[real[0]][c] > (acc[real[1]][c] if real[1] else 0.0) for c in chroms)), per_chromosome={real[0]: acc[real[0]], **({real[1]: acc[real[1]]} if real[1] else {})},
                 not_dev_only=(dict(chromosomes=nd["chromosomes"], median_gain=nd["median_gain"], sign_p=nd["sign_p"]) if nd else None),
                 control_detail=dict(negative=dict(median_gain=n_["median_gain"], sign_p=n_["sign_p"]), planted=dict(median_gain=p_["median_gain"], sign_p=p_["sign_p"])))
        o = ctl(o, n_["passed"], p_["passed"]); o["gate"] = dict(real=o["passed"], controls_ok=o["controls"]["ok"], verdict=("PASS" if o["passed"] else "FAIL") if o["controls"]["ok"] else "VOID (controls)")
        res[f"NRN-QB-{task}-{k}"] = o
    return res


def merge(parts):
    acc = {}
    for p in parts:
        for k, v in p.items():
            acc.setdefault(k, {}).update(v)
    return acc


# ---------------------------------------------------------------- 1 + 2: fit and gate (DEV halves)
def w_fit(task, i):
    t0 = time.time(); D = tdata(task); T, E, cs_ = halves(task, D)[i]; lf = os.path.join(CACHE, f"lr_{task}.json"); lrs = json.load(open(lf)) if i == 1 else {}
    if task == "SIDE":
        cur = cs.s_train(D, T, "whole", D["Y"], json.load(open(cs.FITJ))["learning_rates"]["side"]["whole"]); Y = D["Y"]
        m = s_q(D, T, Y, lrs.get(task)); mu, var = s_qpred(D, m, E); sure = -np.sqrt(var)[:, TI].mean(1); q_ = s_quality(mu, Y, T, E); mc = cs.s_pred(D, cur, "whole", E); qc = s_quality(mc, Y, T, E)
        e = s_err(D, T, Y); sst = cl.ridge_run(e["r"], cs.s_inputs(D, "whole", E, e["T"], e["YT"]))[:, 0]; ch = D["chrom"][E]
        sc = dict(acc_q=s_acc(mu, Y, D, E, cs_), acc_cur=s_acc(mc, Y, D, E, cs_), gap_q=gaps(sure, q_, ch, cs_, "mean"), gap_st=gaps(sst, qc, ch, cs_, "mean"))
        yn = ns_test(Y, T, E)[:, TI]; desc = dict(inside_1sd=float(np.nanmean(np.where(np.isfinite(yn), np.abs(yn - mu[:, TI]) <= np.sqrt(var)[:, TI], np.nan))))
    else:
        cur = fx.train_arm(D, T, "whole", D["R"], json.load(open(fx.FITJ))["learning_rates"]["whole"]); Y = D["R"]
        m = c_q(D, T, Y, lrs.get(task)); pred, mu, var = c_qpred(D, m, E); q_ = c_quality(pred, D, Y, E); qc = c_quality(fx.pred_arm(D, cur, "whole", E), D, Y, E); e = c_err(D, T, Y); ch = D["chrom"][E]
        sc = dict(acc_q=cl.per_chrom(q_, D, E, cs_), acc_cur=cl.per_chrom(qc, D, E, cs_), gap_st=gaps(c_errpred(D, e, E), qc, ch, cs_, "median"))
        for f in FORMS:
            sc[f"gap_q_{f}"] = gaps(c_sure(mu, var, f), q_, ch, cs_, "median")
        PE = (Y[E] - m["tide"]) @ m["V"].T; desc = dict(inside_1sd=float(np.mean(np.abs(PE - mu) <= np.sqrt(var))))
    if i == 0:                                      # half 0 chooses the learning rate, half 1 uses it
        json.dump({task: m["lr"]}, open(lf, "w"))
    return (task, i), dict(scores=sc, desc=desc, lr=m["lr"], passes=m["blk"]["passes"], val_nll=m["blk"]["val_nll"], seconds=round(time.time() - t0))


def fit():
    os.makedirs(CACHE, exist_ok=True); os.makedirs(OUT, exist_ok=True); t0 = time.time(); res = {}
    for t in TASKS:
        if os.path.exists(os.path.join(CACHE, f"lr_{t}.json")):
            os.remove(os.path.join(CACHE, f"lr_{t}.json"))
    for i in (0, 1):
        with cfu.ProcessPoolExecutor(2) as ex:
            for f in cfu.as_completed([ex.submit(w_fit, t, i) for t in TASKS]):
                k, v = f.result(); res[k] = v; print(k, "done", f"({time.time() - t0:.0f}s)", flush=True)
    med = lambda x: float(np.median(list(x.values()))); F = dict(fitted_on="DEV (odd autosomes); two halves cross-check each other", seconds=round(time.time() - t0), tasks={})
    for t in TASKS:
        sc = merge([res[(t, 0)]["scores"], res[(t, 1)]["scores"]]); o = dict(learning_rate=res[(t, 0)]["lr"], passes={i: res[(t, i)]["passes"] for i in (0, 1)}, inside_1sd={i: res[(t, i)]["desc"]["inside_1sd"] for i in (0, 1)})
        if t == "CELL":
            o["sureness_gaps_dev"] = {f: med(sc[f"gap_q_{f}"]) for f in FORMS}; form = max(FORMS, key=lambda f: o["sureness_gaps_dev"][f]); o["sureness"] = form; sc["gap_q"] = sc[f"gap_q_{form}"]
        z = {c: 0.0 for c in DEV}; G = dict(A=chrom_gain(sc["acc_q"], sc["acc_cur"], DEV), C=chrom_gain(sc["gap_q"], z, DEV), S=chrom_gain(sc["gap_q"], sc["gap_st"], DEV))
        o["dev_median"] = dict(accuracy_qubit=med(sc["acc_q"]), accuracy_current=med(sc["acc_cur"]), gap_qubit=med(sc["gap_q"]), gap_stand_in=med(sc["gap_st"]))
        o["claims"] = {f"NRN-QB-{t}-{k}": dict(sign_p=g["sign_p"], median_gain=g["median_gain"], gate=bool(g["passed"])) for k, g in G.items()}; F["tasks"][t] = o
    json.dump(F, open(FITJ, "w"), indent=1, default=float); print(json.dumps(F, indent=1, default=float))


def gates():
    F = json.load(open(FITJ)); return {c: bool(v["gate"] and not v.get("closed")) for t in TASKS for c, v in F["tasks"][t]["claims"].items()}


def tasks_open():
    g = gates(); return [t for t in TASKS if any(g[f"NRN-QB-{t}-{k}"] for k in "ACS")]


# ---------------------------------------------------------------- 3: trial (DEV halves, controls only)
def w_trial(task, i):
    D = tdata(task); T, E, cs_ = halves(task, D)[i]; F = json.load(open(FITJ))["tasks"][task]; lr = F["learning_rate"]; M = train_fold(task, D, T, lr, SEED + 1)
    cur = cs.s_train(D, T, "whole", D["Y"], json.load(open(cs.FITJ))["learning_rates"]["side"]["whole"]) if task == "SIDE" else fx.train_arm(D, T, "whole", D["R"], json.load(open(fx.FITJ))["learning_rates"]["whole"])
    return (task, i), score_fold(task, D, M, cur, E, cs_, SEED + 1, F.get("sureness"))["scores"]


def trial():
    todo = tasks_open(); F = json.load(open(FITJ)); g = gates()
    with cfu.ProcessPoolExecutor(WORKERS) as ex:
        out = dict(f.result() for f in [ex.submit(w_trial, t, i) for t in todo for i in (0, 1)])
    for t in todo:
        res = judge(t, merge([out[(t, 0)], out[(t, 1)]]), DEV)
        for cid, o in res.items():
            if not g[cid]:
                continue
            F["tasks"][t]["claims"][cid]["trial"] = dict(controls=o["controls"], control_detail=o["control_detail"]); print(cid, "controls", "ok" if o["controls"]["ok"] else "NOT ok", json.dumps(o["control_detail"]))
            if not o["controls"]["ok"]:
                F["tasks"][t]["claims"][cid]["closed"] = "a control failed in the trial"
    json.dump(F, open(FITJ, "w"), indent=1, default=float); print("trial ran inside DEV; outcomes not shown. open:", [k for k, v in gates().items() if v])


# ---------------------------------------------------------------- 4-6: declare, cv, test
def _read():
    return [json.loads(x) for x in open(LEDGER)] if os.path.exists(LEDGER) else []


def declare():
    have = {r["id"] for r in _read() if r["op"] == "declare"}; F = json.load(open(FITJ)); new = []
    with open(LEDGER, "a") as f:
        for cid, ok in gates().items():
            if ok and cid not in have:
                t = cid.split("-")[2]
                f.write(json.dumps(dict(op="declare", id=cid, at=cbb.now(), code_sha=code_sha(), commit=gx._git("rev-parse", "HEAD").stdout.strip(), claim=text(cid), folds=ALLCH,
                                        fitted=dict(F["tasks"][t]["claims"][cid], learning_rate=F["tasks"][t]["learning_rate"], sureness=F["tasks"][t].get("sureness"))), sort_keys=True, default=float) + "\n"); new.append(cid)
    print("declared", new)


def fold_path(t, c):
    return os.path.join(CACHE, f"fold_{t}_{c}.npz")


def w_cv(task, c):
    t0 = time.time(); D = tdata(task); lr = json.load(open(FITJ))["tasks"][task]["learning_rate"]; T = np.nonzero(D["chrom"] != c)[0]; M = train_fold(task, D, T, lr, SEED + 2); Z = dict(T=T); shas = {}
    for k, m in M.items():
        if k.startswith("q"):
            Z.update(q_arrays(m["blk"], k)); shas[k] = q_sha(m["blk"])
        else:
            Z.update(r_arrays(m["r"], k)); shas[k] = r_sha(m["r"])
        for x in ("YT", "tide", "V", "PT"):
            if x in m:
                Z[f"{k}.{x}"] = np.asarray(m[x], np.float32 if x in ("V", "PT", "tide") else np.float64)
    np.savez_compressed(fold_path(task, c), **Z); return (task, c), dict(sha=hashlib.sha256(open(fold_path(task, c), "rb").read()).hexdigest()[:16], blocks=shas, trained_on=int(len(T)), seconds=round(time.time() - t0))


def cv():
    head = gx._git("show", "HEAD:rem/atlas/cellbrain_ledger.jsonl").stdout; dec = {json.loads(x)["id"]: json.loads(x) for x in head.splitlines() if x.strip() and json.loads(x)["op"] == "declare"}
    for cid, ok in gates().items():
        if ok and (cid not in dec or dec[cid]["code_sha"] != code_sha()):
            raise SystemExit(f"{cid}: not declared in HEAD, or the code changed since")
    t0 = time.time(); L = json.load(open(LOCKJ)) if os.path.exists(LOCKJ) else dict(what="23 folds per task of the qubit-brain test: trained on the other 22 chromosomes and locked here; the test only runs them", folds={})
    jobs = [(t, c) for t in tasks_open() for c in ALLCH if f"{t}_{c}" not in L["folds"]]
    with cfu.ProcessPoolExecutor(WORKERS) as ex:
        for f in cfu.as_completed([ex.submit(w_cv, t, c) for t, c in jobs]):
            (t, c), v = f.result(); L["folds"][f"{t}_{c}"] = v; json.dump(L, open(LOCKJ, "w"), indent=1); print(f"  {t} fold {c} locked {v['sha']} ({time.time() - t0:.0f}s)", flush=True)
    L["at"] = cbb.now(); json.dump(L, open(LOCKJ, "w"), indent=1); t = cbb.now()
    cbb.bank().add_many([Fact("LOCK-QUBIT-folds", "weights_lock", dict(state="locked", folds={k: v["sha"] for k, v in L["folds"].items()}, file=os.path.relpath(LOCKJ, R())), t[:10], t, "derived", {"name": "qubitbrain:cv"},
                              inputs=tuple(json.load(open(cs.BUILDJ))["layer_facts"]))])


def load_fold(task, c):
    L = json.load(open(LOCKJ))["folds"][f"{task}_{c}"]
    if hashlib.sha256(open(fold_path(task, c), "rb").read()).hexdigest()[:16] != L["sha"]:
        raise RuntimeError(f"{task} fold {c}: the locked file changed")
    z = np.load(fold_path(task, c)); T = z["T"]; M = {}
    for k in L["blocks"]:
        m = dict(T=T, **({"blk": q_from(z, k)} if k.startswith("q") else {"r": r_from(z, k)}))
        for x in ("YT", "tide", "V", "PT"):
            if f"{k}.{x}" in z.files:
                m[x] = z[f"{k}.{x}"]
        if (q_sha(m["blk"]) if k.startswith("q") else r_sha(m["r"])) != L["blocks"][k]:
            raise RuntimeError(f"{task} fold {c}: block {k} does not match its lock")
        M[k] = m
    return M


def current_locked(task, c, T):
    if task == "CELL":
        return cs._whole_locked(c, T)
    L = json.load(open(cs.LOCKJ))["folds"][f"side_{c}"]
    if hashlib.sha256(open(cs.fold_path("side", c), "rb").read()).hexdigest()[:16] != L["sha"]:
        raise RuntimeError(f"cellside fold {c}: the locked file changed")
    z = np.load(cs.fold_path("side", c)); m = dict(blk=json.loads(str(z["whole.blk"])), T=z["T"], YT=z["whole.YT"])
    if cs.s_sha(m) != L["blocks"]["whole"] or not np.array_equal(z["T"], T):
        raise RuntimeError(f"cellside fold {c}: the whole block does not match its lock")
    return m


def w_test(task, c):
    D = tdata(task); M = load_fold(task, c); E = np.nonzero(D["chrom"] == c)[0]; form = json.load(open(FITJ))["tasks"][task].get("sureness")
    o = score_fold(task, D, M, current_locked(task, c, M["q"]["T"]), E, [c], SEED + 2, form); shots = None
    if c == "1":                                     # the shots behind the exact numbers (one member, 20 switch-offs, 4,000 measurements)
        m = M["q"]["blk"]["members"][0]; b = M["q"]["blk"]; rows = E[:20]
        X = cs.s_inputs(D, "whole", rows, M["q"]["T"], M["q"]["YT"]) if task == "SIDE" else fx.inputs(D, "whole", rows, M["q"]["T"], M["q"]["PT"])
        Z = (np.where(np.isfinite(X), X, b["fill"]) - b["x_mean"]) / b["x_sd"]; mu, var = q_moments(m, Z); smu, svar = q_shots(m, Z, 4000, np.random.default_rng(SEED + 3))
        shots = dict(rows=20, shots=4000, max_abs_diff_average=float(np.max(np.abs(mu - smu))), max_rel_diff_spread=float(np.max(np.abs(np.sqrt(svar) - np.sqrt(var)) / np.sqrt(var))))
    return (task, c), dict(o, torch_loaded="torch" in sys.modules, shots=shots)


def test():
    claims = [c for c, ok in gates().items() if ok]; head = gx._git("show", "HEAD:rem/atlas/cellbrain_ledger.jsonl").stdout
    dec = {json.loads(x)["id"]: json.loads(x) for x in head.splitlines() if x.strip() and json.loads(x)["op"] == "declare"}
    for cid in claims:
        if cid not in dec or dec[cid]["code_sha"] != code_sha():
            raise SystemExit(f"{cid}: not declared in HEAD, or the code changed since")
    if any(r["op"] == "result" and r["id"] in claims for r in _read()):
        raise SystemExit("already tested")
    t0 = time.time(); parts = {}; todo = tasks_open()
    with cfu.ProcessPoolExecutor(WORKERS) as ex:
        for f in cfu.as_completed([ex.submit(w_test, t, c) for t in todo for c in ALLCH]):
            k, v = f.result(); parts[k] = v
    if any(v["torch_loaded"] for v in parts.values()):
        raise SystemExit("the training library was loaded while testing")
    res = {}; desc = {}
    for t in todo:
        res.update(judge(t, merge([parts[(t, c)]["scores"] for c in ALLCH]), ALLCH)); n = sum(parts[(t, c)]["n"] for c in ALLCH)
        desc[t] = dict(inside_1sd=float(sum(parts[(t, c)]["desc"]["inside_1sd"] * parts[(t, c)]["n"] for c in ALLCH) / n), shots=parts[(t, "1")]["shots"], rows=int(n))
    res = {c: res[c] for c in claims}; q = nl.bh([res[c]["sign_p"] for c in claims]); locks = json.load(open(LOCKJ))["folds"]
    for c, x in zip(claims, q):
        t = c.split("-")[2]; res[c].update(bh_q=float(x), counts_for_learning=bool(res[c]["gate"]["verdict"] == "PASS" and x < 0.10), rows_scored=desc[t]["rows"], locks={k: v["sha"] for k, v in locks.items() if k.startswith(t + "_")})
    rows = {t: {c: parts[(t, c)]["rows"] for c in ALLCH} for t in todo}
    json.dump(dict(res, description=desc, tested_at=cbb.now()), open(TESTJ, "w"), default=float); json.dump(rows, open(os.path.join(CACHE, "test_rows.json"), "w"))
    t_ = cbb.now(); refs = tuple(json.load(open(cs.BUILDJ))["layer_facts"])
    cbb.bank().add_many([Fact(f"CLAIM-{cid}", "qubitbrain_test", res[cid], t_[:10], t_, "derived", {"name": "qubitbrain", "code_sha": code_sha()}, inputs=refs) for cid in claims])
    with open(LEDGER, "a") as f:
        for cid in claims:
            f.write(json.dumps(dict(op="result", id=cid, at=cbb.now(), code_sha=code_sha(), inputs=LAYERS, **res[cid]), sort_keys=True, default=float) + "\n")
            print(cid, res[cid]["gate"]["verdict"], "median", round(res[cid]["median"], 4), "vs", round(res[cid]["median_comparison"], 4), "gain", round(res[cid]["median_gain"], 4), "p", f"{res[cid]['sign_p']:.2g}",
                  "q", f"{res[cid]['bh_q']:.2g}", "better on", res[cid]["better_on"], flush=True)
    print("description:", json.dumps(desc), f"({time.time() - t0:.0f}s; locked folds only, nothing trained)")


# ---------------------------------------------------------------- 7: write
def w_final(task):
    D = tdata(task); lr = json.load(open(FITJ))["tasks"][task]["learning_rate"]; T = np.arange(len(D["genes"]))
    return task, (s_q(D, T, D["Y"], lr) if task == "SIDE" else c_q(D, T, D["R"], lr))


def write():
    T_ = json.load(open(TESTJ)); ok = [c for c in CLAIMS if T_.get(c, {}).get("counts_for_learning")]; fb = _load("foldbrain"); before = json.load(open(fb.WJSON))["entity"]; after = before
    todo = [t for t in TASKS if any(c.startswith(f"NRN-QB-{t}-") for c in ok)]; written = {}
    if todo:
        with cfu.ProcessPoolExecutor(len(todo)) as ex:
            Mf = dict(f.result() for f in [ex.submit(w_final, t) for t in todo])
        d = json.load(open(nl.BLOCKS)); info = json.load(open(cs.BUILDJ)); F = json.load(open(FITJ))
        for t, m in Mf.items():
            b = m["blk"]; trusted = [c.split("-")[3] for c in ok if c.startswith(f"NRN-QB-{t}-")]; sha = q_sha(b)
            qb = dict(kind="qubit", H=H, members=[{k: m_[k].tolist() for k in KEYS} for m_ in b["members"]], x_mean=b["x_mean"].tolist(), x_sd=b["x_sd"].tolist(), fill=b["fill"].tolist(), y_sd=b["y_sd"], locked_sha=sha,
                      lesson="qubit." + t.lower(), inputs=(info["inputs"]["chrom"] + info["inputs"]["added"]) if t == "SIDE" else fx.input_names(), answers=(cs.NAMES if t == "SIDE" else [f"pattern_{j}" for j in range(cl.NPC)]),
                      trusted_for=dict(A="accuracy", C="honest sureness", S="sureness better than a plain error-predictor"), passed=trusted, sureness=F["tasks"][t].get("sureness") or "minus the mean spread over the 7 trusted answers",
                      basis_layer=("CELLRESP2_K562" if t == "CELL" else None))
            vals = np.concatenate([np.ravel(m_[k]) for m_ in b["members"] for k in KEYS]).tolist()
            blk = dict(name="qubit." + t.lower(), claims=[c for c in ok if c.startswith(f"NRN-QB-{t}-")], names=[f"m{i}.{k}" for i in range(len(b["members"])) for k in KEYS], values=vals, qubit=qb,
                       how=f"learnt by the qubit learner (qubitbrain.py): plain weights + 16 qubit neurons turned by the data, qubit weights; every number fluid until validation stopped improving; trained on all chromosomes "
                           f"after the 23-fold test and locked (sha {sha}); gives an average and a spread; passed: {', '.join(trusted)}")
            d["blocks"] = [x for x in d["blocks"] if x["name"] != blk["name"]] + [blk]; written[t] = dict(locked_sha=sha, passed=trusted)
        json.dump(d, open(nl.BLOCKS, "w"), indent=1, default=float); fb.build(); after = json.load(open(fb.WJSON))["entity"]
    json.dump(dict(at=cbb.now(), written=written, passed=ok, network_before=before, network_after=after), open(STATE, "w"), indent=1); print("passed:", ok, "written:", written, "network", before, "->", after)


if __name__ == "__main__":
    {"fit": fit, "trial": trial, "declare": declare, "cv": cv, "test": test, "write": write}[sys.argv[1]]()

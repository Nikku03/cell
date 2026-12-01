"""CELLFLUID -- the whole cell's response, with fluid weights, chromosome + whole-cell inputs, tested over the whole cell.

Asked by the user: "Make the brain weights fluid and also this time give it whole cell data along with chromosome and also
test it on whole cell, not just the chromosome".

THE QUESTION (as celllearn.py): when gene X is switched off in K562 (Replogle 2022 genome-wide Perturb-seq; knockdowns
with >= 50 measured genes at -log10 p > 3), how do all 8,248 measured genes change, and so all 998 processes of the cell?

WHAT IS NEW
  fluid weights   the block is plain weights + 16 neurons of He et al. 2024 (hh2); while it learns EVERY number moves --
                  the plain weights (started from ridge), the neurons' weights, the neurons' gate rates and time steps --
                  until validation stops improving (neurocell.py, until_learnt); then it is LOCKED (sha) and only run in a
                  test. It answers 50 response patterns at once (multi-output plain part). DEV finding before anything was
                  declared: with ~1,000-3,600 knockdowns and 235 inputs, all numbers set free overfit from the first pass
                  (validation loss up from 0.756 to 0.83-1.2); so every fluid weight carries the same restraint as the
                  ridge start (penalty = ridge strength / (rows x 50) on plain weights and neuron weights) and the neurons
                  start nearly silent. Even so, on both DEV halves the fluid block never beat its start on validation and
                  fell back to it: here learning settles on the restrained plain weights.
  chromosome      the gene's place on its chromosome, all K562: the 7 start tracks (open, methylation, CpGs, methylation x
                  CpGs, Polycomb, H3K9me3, zone), when its 100 kb are copied (Repli-seq), loop anchors within 10 kb of its
                  start (Hi-C loops of K562_PMA_3D), bound CTCF stop signs and CTCF motifs within 50 kb; and its RNA level.
  + whole cell    the gene's whole-cell facts (GENEWHOLE_K562 minus every column made from this screen), its complex /
                  pathway memberships (32 numbers), and what the cell did when its partners were switched off (training
                  knockdowns only, never X itself).
  whole-cell test EVERY knocked-down gene of the cell is predicted by a locked brain that never saw its chromosome: 23
                  folds (chromosomes 1-22 and X), each trained on the other 22 chromosomes, locked, then run on the held-out
                  one. Each knockdown is scored on its whole-cell response (all measured genes; all processes).
THE LOOP
  1 fit (DEV only, two halves of the DEV chromosomes): ridge and fluid, chromosome only vs chromosome + whole cell;
    learning rates chosen here and then fixed.
  2 gate: the fluid chromosome + whole-cell block must be BETTER than the fluid chromosome-only block on DEV (per level).
  3 trial (DEV, both halves, all 11 DEV chromosomes): controls only, outcomes hidden.
  4 declare + commit; 5 cv: the 23 folds are trained and locked (sha of each fold file recorded); 6 test: numpy only, the
    locked folds are run on their held-out chromosomes; 7 write.
  NRN-CELLF-G  ACROSS THE WHOLE CELL, THE FLUID BRAIN WITH CHROMOSOME + WHOLE-CELL INPUTS PREDICTS THE TRANSCRIPTOME'S
               RESPONSE TO SWITCHING A GENE OFF BETTER THAN THE FLUID BRAIN WITH CHROMOSOME INPUTS ONLY. PASS: gain rule
               (one-sided sign test p < 0.05 AND median gain >= +0.01) on the per-chromosome median Pearson r (whole cell
               minus chromosome only) over the 23 chromosomes.
  NRN-CELLF-P  ... AND THE RESPONSE OF THE CELL'S PROCESSES. Same, with r over the processes.
  Controls (trained and locked in every fold like the real blocks): whole-cell inputs shuffled among the knocked-down genes
  of each chromosome must not pass; a planted answer (the response + a fixed pattern scaled by the gene's number of
  enhancer links) must pass.
  WRITE: if at least one claim passes with its controls (BH q < 0.10 over the two), the fluid chromosome + whole-cell
  block is trained once more on ALL chromosomes, locked, and written into the network as cell.response; the block says
  which levels passed. Otherwise nothing is written.
  Reported with the claims: the average knockdown (tide), the ridge versions, fluid vs ridge.
NOT: the even chromosomes and chromosome X were used for this question before (celllearn.py: NRN-CELL-G, P, PX); this
whole-cell test reuses them with a new design fixed on DEV. One cell line; RNA readout only.

Run: python3 -I rem/atlas/cellfluid.py build | fit | trial | declare | cv | test | write
"""

from __future__ import annotations
import concurrent.futures as cf
import hashlib
import importlib.util
import json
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


cl = _load("celllearn"); nl = cl.nl; nc = nl.nc; et, fl, cbb, gx, Fact = nl.et, nl.fl, nl.cbb, nl.gx, nl.Fact
chrom_gain, ctl = nl.chrom_gain, nl.ctl
LEDGER = nl.LEDGER
OUT = R("outputs", "cellfluid"); CACHE = os.path.join(cbb.HOME, "cellfluid")
FITJ, LOCKJ, TESTJ, STATE = (os.path.join(OUT, f) for f in ("fluid_fit.json", "fluid_locks.json", "fluid_tests.json", "fluid_state.json"))
DEV, EXAM = cl.DEV, cl.EXAM
ALLCH = [str(c) for c in range(1, 23)] + ["X"]
ARM, H, SEEDS, WORKERS, SEED = "hh2", 16, (0, 1, 2), 4, 20261216
CNAMES = ["copy_timing", "loops_at_start", "ctcf_bound_50kb", "ctcf_motifs_50kb"]
LAYERS = cl.LAYERS
CLAIMS = ["NRN-CELLF-G", "NRN-CELLF-P"]
TEXT = {"NRN-CELLF-G": "ACROSS THE WHOLE CELL, THE FLUID BRAIN WITH CHROMOSOME + WHOLE-CELL INPUTS PREDICTS THE TRANSCRIPTOME'S RESPONSE TO SWITCHING A GENE OFF BETTER THAN THE FLUID BRAIN WITH CHROMOSOME INPUTS ONLY (K562, "
                       "Replogle 2022 genome-wide Perturb-seq, knockdowns with >= 50 measured genes at -log10 p > 3). Every knockdown is predicted by a brain locked after training on the other 22 chromosomes (23 folds: 1-22, X). Block: plain "
                       "weights + 16 hh2 neurons, every number fluid until validation stops improving, then locked. Chromosome inputs: 7 start tracks, copy timing, loop anchors within 10 kb, bound CTCF sites and CTCF motifs within 50 kb, RNA "
                       "level. Whole cell: + GENEWHOLE facts (without the columns made from this screen), 32 membership numbers, partners' responses (training knockdowns only). PASS: gain rule (one-sided sign test p < 0.05, median gain "
                       ">= +0.01) on the per-chromosome median Pearson r over the measured genes (the gene itself left out), whole cell minus chromosome only, over the 23 chromosomes. Controls (locked in every fold): whole-cell inputs shuffled "
                       "among the knocked-down genes of each chromosome must not pass; a planted answer (response + a fixed pattern scaled by the number of enhancer links) must pass.",
        "NRN-CELLF-P": "... AND THE RESPONSE OF THE CELL'S PROCESSES: as NRN-CELLF-G with r over the 998 Reactome processes with 15-300 measured genes; same folds, same locked blocks, same controls."}


def code_sha():
    h = hashlib.sha256()
    for f in ("cellfluid.py", "celllearn.py", "neurocell.py", "neurolearn.py", "genewhole.py", "foldlearn.py", "epitest.py"):
        h.update(open(os.path.join(HERE, f), "rb").read())
    if os.path.exists(FITJ):
        h.update(open(FITJ, "rb").read())
    for n in LAYERS:
        h.update(cbb.bank().facts(f"LAYER-{n}", "layer")[-1].value["sha256"].encode())
    return h.hexdigest()[:16]


# ---------------------------------------------------------------- data
def build():
    """the chromosome inputs of every knocked-down gene (all from the bank's K562 layers)."""
    t0 = time.time(); os.makedirs(CACHE, exist_ok=True); d = cl.data(); genes = d["genes"]; ch = d["chrom"]; W = np.load(cbb.layer("GENEWHOLE_K562")[1]); wi = {g: i for i, g in enumerate(W["gene"].astype(str))}
    tss = np.array([int(W["tss"][wi[g]]) for g in genes]); D = et.load(); A = D["A"]; key = {(str(c), int(s)): i for i, (c, s) in enumerate(zip(A["bin_chrom"], A["bin_start"]))}; rt = D["EP"]["rt_k562"].astype(float)
    b = np.array([key.get((c, int(t) // 100000 * 100000), -1) for c, t in zip(ch, tss)]); copy = np.where(b >= 0, rt[np.maximum(b, 0)], np.nan)
    Z = np.load(cbb.layer("K562_PMA_3D")[1]); an = Z["loop_anchor"]; ac = np.r_[an[:, 0], an[:, 3]].astype(str); am = np.r_[an[:, 1].astype(np.int64), an[:, 4].astype(np.int64)] + 5000
    S = et.sites(D); sc, sp_, sb = S["chrom"].astype(str), S["pos"].astype(np.int64), S["bound_k562"].astype(bool)

    def near(cs, ps, c, t, w):
        m = cs == c
        if not m.any():
            return 0
        p = np.sort(ps[m]); return int(np.searchsorted(p, t + w, "right") - np.searchsorted(p, t - w, "left"))
    loops = np.array([near(ac, am, c, t, 10_000) for c, t in zip(ch, tss)], float); bound = np.array([near(sc[sb], sp_[sb], c, t, 50_000) for c, t in zip(ch, tss)], float)
    motifs = np.array([near(sc, sp_, c, t, 50_000) for c, t in zip(ch, tss)], float)
    C = np.c_[copy, np.log1p(loops), np.log1p(bound), np.log1p(motifs)].astype(np.float32); np.savez(os.path.join(CACHE, "chrom.npz"), C=C, names=np.array(CNAMES))
    info = dict(knockdowns=int(len(genes)), by_chromosome={c: int((ch == c).sum()) for c in ALLCH}, measured={n: int(np.isfinite(C[:, j]).sum()) for j, n in enumerate(CNAMES)},
                share_nonzero={n: float((C[:, j] > 0).mean()) for j, n in enumerate(CNAMES[1:], 1)}, seconds=round(time.time() - t0))
    os.makedirs(OUT, exist_ok=True); json.dump(info, open(os.path.join(OUT, "fluid_build.json"), "w"), indent=1); print(json.dumps(info, indent=1))


def data():
    d = cl.data(); d["C"] = np.load(os.path.join(CACHE, "chrom.npz"))["C"].astype(float); return d


def inputs(d, which, rows, T, PT, perm=None):
    X = np.c_[d["before"][rows].astype(float), d["C"][rows]]
    if which == "chrom":
        return X
    src = rows if perm is None else perm[rows]
    return np.c_[X, d["facts"][src].astype(float), d["emb"][src].astype(float), cl.partner_feats(d, T, PT, src)]


def perm_of(d, seed):
    rng = np.random.default_rng(seed); perm = np.arange(len(d["genes"]))
    for c in np.unique(d["chrom"]):
        m = np.nonzero(d["chrom"] == c)[0]; perm[m] = m[rng.permutation(len(m))]
    return perm


# ---------------------------------------------------------------- the fluid block (answers 50 pattern strengths at once)
def _threads():
    import torch
    torch.set_num_threads(1)


def fluid_fit(X, PT, lr=None, seeds=SEEDS):
    r = cl.ridge_fit(X, PT); Xf = np.where(np.isfinite(X), X, r["fill"]); Z = ((Xf - r["x_mean"]) / r["x_sd"]).astype(np.float32); ys = float(PT.std()) + 1e-9; ym = 0.0
    skip = dict(lag=False, multi=True, coef=r["coef"] / ys, intercept=(r["intercept"] - ym) / ys); Yt = (PT / ys).astype(np.float32)[:, None, :]
    pen = float(r["alpha"]) / (len(Z) * PT.shape[1])      # the ridge restraint, for every fluid weight (DEV finding: unrestrained, all numbers overfit from the first pass)
    go = lambda s, l: nc.train(ARM, H, Z[:, None, :], Yt, "reg", s, l, nc.K_STATIC, fluid=skip, until_learnt=True, penalty=pen)
    if lr is None:
        tries = {l: go(seeds[0], l) for l in nc.LRS}; lr = min(tries, key=lambda l: tries[l][1]); nets = [tries[lr][0]]
    else:
        nets = [go(seeds[0], lr)[0]]
    nets += [go(s, lr)[0] for s in seeds[1:]]
    blk = dict(fluid=True, members=[nc.export(n) for n in nets], x_mean=r["x_mean"].tolist(), x_sd=r["x_sd"].tolist(), y_mean=ym, y_sd=ys, fill=r["fill"].tolist(), version=ARM, passes=[int(n.passes) for n in nets], alpha=float(r["alpha"]))
    return blk, lr, r


def fluid_run(blk, X):
    X = np.where(np.isfinite(X), X, np.asarray(blk["fill"], float)); return nc.run_block(blk, X[:, None, :])[:, 0, :]


_BASIS = {}


def basis(Y, T):
    """the tide and the top 50 response patterns of the training knockdowns: exactly the top singular vectors of the centred table, computed from the
    knockdown x knockdown cross-product (a full SVD of 3,600 x 8,248 took minutes per call); kept for the fold so the five blocks share it."""
    key = (id(Y), hashlib.sha1(np.asarray(T).tobytes()).hexdigest())
    if key not in _BASIS:
        Yt = Y[T].astype(np.float64); tide = Yt.mean(0); C = Yt - tide; w, U = np.linalg.eigh(C @ C.T); top = np.argsort(w)[::-1][:cl.NPC]; s = np.sqrt(np.maximum(w[top], 1e-12))
        V = (U[:, top].T @ C) / s[:, None]; _BASIS.clear(); _BASIS[key] = (tide, V)
    return _BASIS[key]


def train_arm(d, T, which, Y, lr=None, perm=None):
    tide, V = basis(Y, T); PT = (Y[T] - tide) @ V.T; blk, lr, r = fluid_fit(inputs(d, which, T, T, PT, perm), PT, lr); return dict(blk=blk, tide=tide, V=V, PT=PT, T=np.asarray(T), lr=lr, ridge=r)


def pred_arm(d, m, which, rows, perm=None, ridge=False):
    X = inputs(d, which, rows, m["T"], m["PT"], perm); P = cl.ridge_run(m["ridge"], X) if ridge else fluid_run(m["blk"], X); return m["tide"] + P @ m["V"]


def sha_blk(m):
    return cl.arr_sha([np.asarray(nc.flat_block(m["blk"])[1]), m["tide"], m["V"], m["PT"], m["T"]])


# ---------------------------------------------------------------- 1 + 2: fit and gate (DEV)
def w_half(i):
    _threads(); d = data(); T, E, cs = cl.halves(d)[i]; lrs = json.load(open(os.path.join(CACHE, "lrs.json"))) if i == 1 else {}; out = {}
    for which in ("chrom", "whole"):
        m = train_arm(d, T, which, d["R"], lrs.get(which)); lrs[which] = m["lr"]
        for kind, p in (("fluid", pred_arm(d, m, which, E)), ("ridge", pred_arm(d, m, which, E, ridge=True))):
            g, pp = cl.rscore(p, d, E); out[f"{kind}_{which}"] = (cl.per_chrom(g, d, E, cs), cl.per_chrom(pp, d, E, cs))
        if which == "chrom":
            g, pp = cl.rscore(np.broadcast_to(m["tide"], (len(E), len(m["tide"]))), d, E); out["tide"] = (cl.per_chrom(g, d, E, cs), cl.per_chrom(pp, d, E, cs))
        out.setdefault("passes", {})[which] = m["blk"]["passes"]
    if i == 0:
        json.dump(lrs, open(os.path.join(CACHE, "lrs.json"), "w"))
    return i, dict(scores=out, lrs=lrs)


def fit():
    t0 = time.time(); os.makedirs(CACHE, exist_ok=True); res = {}
    for i in (0, 1):                                         # half 0 chooses the learning rates, half 1 uses them
        with cf.ProcessPoolExecutor(1) as ex:
            k, v = ex.submit(w_half, i).result(); res[k] = v; print("half", i, "done", f"({time.time() - t0:.0f}s)", flush=True)
    arms = [a for a in res[0]["scores"] if a != "passes"]; sg = {a: {**res[0]["scores"][a][0], **res[1]["scores"][a][0]} for a in arms}; sp_ = {a: {**res[0]["scores"][a][1], **res[1]["scores"][a][1]} for a in arms}
    med = lambda x: float(np.median(list(x.values()))); gg, gp = chrom_gain(sg["fluid_whole"], sg["fluid_chrom"], DEV), chrom_gain(sp_["fluid_whole"], sp_["fluid_chrom"], DEV)
    F = dict(fitted_on="DEV (odd autosomes); two halves cross-check each other", unit=ARM, learning_rates=res[0]["lrs"], passes={i: res[i]["scores"]["passes"] for i in (0, 1)},
             genes=dict(dev_median={a: med(sg[a]) for a in arms}, whole_vs_chrom=dict(sign_p=gg["sign_p"], median_gain=gg["median_gain"]), fluid_vs_ridge_whole=nl.diff(sg["fluid_whole"], sg["ridge_whole"], DEV), gate=bool(gg["passed"])),
             processes=dict(dev_median={a: med(sp_[a]) for a in arms}, whole_vs_chrom=dict(sign_p=gp["sign_p"], median_gain=gp["median_gain"]), fluid_vs_ridge_whole=nl.diff(sp_["fluid_whole"], sp_["ridge_whole"], DEV), gate=bool(gp["passed"])),
             seconds=round(time.time() - t0))
    json.dump(F, open(FITJ, "w"), indent=1, default=float); print(json.dumps({k: v for k, v in F.items() if k != "passes"}, indent=1, default=float))


def gates():
    F = json.load(open(FITJ)); return {"NRN-CELLF-G": bool(F["genes"]["gate"] and not F.get("closed_G")), "NRN-CELLF-P": bool(F["processes"]["gate"] and not F.get("closed_P"))}


# ---------------------------------------------------------------- the five blocks of a fold, and their scores
def fold_blocks(d, T, lrs, perm, Yp):
    return dict(chrom=train_arm(d, T, "chrom", d["R"], lrs["chrom"]), whole=train_arm(d, T, "whole", d["R"], lrs["whole"]), shuffled=train_arm(d, T, "whole", d["R"], lrs["whole"], perm),
                planted_chrom=train_arm(d, T, "chrom", Yp, lrs["chrom"]), planted_whole=train_arm(d, T, "whole", Yp, lrs["whole"]))


def fold_scores(d, M, E, perm, Yp, chroms):
    dp = dict(d, R=Yp); out = {}
    for name, which, dd, pm in (("chrom", "chrom", d, None), ("whole", "whole", d, None), ("shuffled", "whole", d, perm), ("planted_chrom", "chrom", dp, None), ("planted_whole", "whole", dp, None)):
        g, p = cl.rscore(pred_arm(dd, M[name], which, E, pm), dd, E); out[name] = (cl.per_chrom(g, dd, E, chroms), cl.per_chrom(p, dd, E, chroms), g.tolist(), p.tolist())
    g, p = cl.rscore(np.broadcast_to(M["chrom"]["tide"], (len(E), len(M["chrom"]["tide"]))), d, E); out["tide"] = (cl.per_chrom(g, d, E, chroms), cl.per_chrom(p, d, E, chroms), g.tolist(), p.tolist())
    return out


def judge(acc, chroms):
    res = {}
    for i, cid in ((0, "NRN-CELLF-G"), (1, "NRN-CELLF-P")):
        g = chrom_gain(acc["whole"][i], acc["chrom"][i], chroms); neg = chrom_gain(acc["shuffled"][i], acc["chrom"][i], chroms); pl = chrom_gain(acc["planted_whole"][i], acc["planted_chrom"][i], chroms)
        o = dict(score="Pearson r over " + ("measured genes" if i == 0 else "processes"), chromosomes=g["chromosomes"], median_whole=g["median"], median_chrom=g["median_comparison"], median_tide=float(np.median(list(acc["tide"][i].values()))),
                 sign_p=g["sign_p"], median_gain=g["median_gain"], passed=g["passed"], per_chromosome={k: acc[k][i] for k in ("tide", "chrom", "whole")},
                 control_detail=dict(shuffled=dict(median_gain=neg["median_gain"], sign_p=neg["sign_p"]), planted=dict(median_gain=pl["median_gain"], sign_p=pl["sign_p"])))
        o = ctl(o, neg["passed"], pl["passed"]); o["gate"] = dict(real=o["passed"], controls_ok=o["controls"]["ok"], verdict=("PASS" if o["passed"] else "FAIL") if o["controls"]["ok"] else "VOID (controls)"); res[cid] = o
    return res


# ---------------------------------------------------------------- 3: trial (DEV halves, controls only)
def w_trial(i):
    _threads(); d = data(); T, E, cs = cl.halves(d)[i]; lrs = json.load(open(FITJ))["learning_rates"]; perm = perm_of(d, SEED + 1); Yp = cl.plant(d, np.random.default_rng(SEED + 1))
    return i, fold_scores(d, fold_blocks(d, T, lrs, perm, Yp), E, perm, Yp, cs)


def merge(parts):
    acc = {}
    for o in parts:
        for k, v in o.items():
            a = acc.setdefault(k, [{}, {}]); a[0].update(v[0]); a[1].update(v[1])
    return acc


def trial():
    with cf.ProcessPoolExecutor(2) as ex:
        parts = [f.result()[1] for f in [ex.submit(w_trial, i) for i in (0, 1)]]
    res = judge(merge(parts), DEV); F = json.load(open(FITJ)); F["trial"] = {}
    for cid, o in res.items():
        F["trial"][cid] = dict(controls=o["controls"], control_detail=o["control_detail"]); print(cid, "controls", "ok" if o["controls"]["ok"] else "NOT ok", json.dumps(F["trial"][cid]))
        if not o["controls"]["ok"]:
            F["closed_" + cid[-1]] = "a control failed in the trial"
    json.dump(F, open(FITJ, "w"), indent=1, default=float); print("trial ran inside DEV; outcomes not shown. open:", [k for k, v in gates().items() if v])


# ---------------------------------------------------------------- 4-6: declare, cv (train + lock every fold), test (run the locked folds)
def _read():
    return [json.loads(x) for x in open(LEDGER)] if os.path.exists(LEDGER) else []


def declare(why=None):
    """a claim is declared once; it may be declared again (the newest declaration counts) only before it has a result, with a stated reason."""
    have = {r["id"]: r for r in _read() if r["op"] == "declare"}; done = {r["id"] for r in _read() if r["op"] == "result"}; F = json.load(open(FITJ)); new = []
    with open(LEDGER, "a") as f:
        for cid, ok in gates().items():
            if ok and (cid not in have or (why and cid not in done)):
                f.write(json.dumps(dict(op="declare", id=cid, at=cbb.now(), code_sha=code_sha(), commit=gx._git("rev-parse", "HEAD").stdout.strip(), claim=TEXT[cid], folds=ALLCH,
                                        **({"supersedes": have[cid]["code_sha"], "why": why} if cid in have else {}),
                                        fitted={k: v for k, v in F.items() if k in ("genes", "processes", "trial", "learning_rates")}), sort_keys=True, default=float) + "\n"); new.append(cid)
    print("declared", new)


def fold_path(c):
    return os.path.join(CACHE, f"fold_{c}.npz")


def w_cv(c):
    """train the five blocks of fold c (everything but chromosome c), and lock them in one file."""
    _threads(); t0 = time.time(); d = data(); lrs = json.load(open(FITJ))["learning_rates"]; perm = perm_of(d, SEED + 2); Yp = cl.plant(d, np.random.default_rng(SEED + 2)); T = np.nonzero(d["chrom"] != c)[0]
    M = fold_blocks(d, T, lrs, perm, Yp); Z = {"T": T, "perm": perm}
    for n, m in M.items():
        Z[n + ".blk"] = np.array(json.dumps(m["blk"])); Z[n + ".tide"] = m["tide"]; Z[n + ".V"] = m["V"]; Z[n + ".PT"] = m["PT"]
    np.savez(fold_path(c), **Z); return c, dict(sha=hashlib.sha256(open(fold_path(c), "rb").read()).hexdigest()[:16], blocks={n: sha_blk(m) for n, m in M.items()}, trained_on=int(len(T)), seconds=round(time.time() - t0))


def cv():
    head = gx._git("show", "HEAD:rem/atlas/cellbrain_ledger.jsonl").stdout; dec = {json.loads(x)["id"]: json.loads(x) for x in head.splitlines() if x.strip() and json.loads(x)["op"] == "declare"}
    for cid, ok in gates().items():
        if ok and (cid not in dec or dec[cid]["code_sha"] != code_sha()):
            raise SystemExit(f"{cid}: not declared in HEAD, or the code changed since")
    t0 = time.time(); L = dict(what="23 folds of the whole-cell test: each trained on the other 22 chromosomes (fluid until learnt) and locked here; the test only runs them", folds={})
    with cf.ProcessPoolExecutor(WORKERS) as ex:
        for f in cf.as_completed([ex.submit(w_cv, c) for c in ALLCH]):
            c, v = f.result(); L["folds"][c] = v; print(f"  fold {c} locked {v['sha']} ({time.time() - t0:.0f}s)", flush=True)
    L["at"] = cbb.now(); json.dump(L, open(LOCKJ, "w"), indent=1); t = cbb.now()
    cbb.bank().add_many([Fact("LOCK-CELLF-folds", "weights_lock", dict(state="locked", folds={c: v["sha"] for c, v in L["folds"].items()}, file=os.path.relpath(LOCKJ, R())), t[:10], t, "derived", {"name": "cellfluid:cv"},
                              inputs=tuple(json.load(open(os.path.join(cl.OUT, "cell_build.json")))["layer_facts"]))])


def w_test(c):
    """numpy only: run the locked blocks of fold c on chromosome c."""
    L = json.load(open(LOCKJ))["folds"][c]
    if hashlib.sha256(open(fold_path(c), "rb").read()).hexdigest()[:16] != L["sha"]:
        raise RuntimeError(f"fold {c}: the locked file changed")
    d = data(); z = np.load(fold_path(c)); T, perm = z["T"], z["perm"]; Yp = cl.plant(d, np.random.default_rng(SEED + 2)); E = np.nonzero(d["chrom"] == c)[0]
    M = {n: dict(blk=json.loads(str(z[n + ".blk"])), tide=z[n + ".tide"], V=z[n + ".V"], PT=z[n + ".PT"], T=T) for n in ("chrom", "whole", "shuffled", "planted_chrom", "planted_whole")}
    for n, m in M.items():
        if sha_blk(m) != L["blocks"][n]:
            raise RuntimeError(f"fold {c}: block {n} does not match its lock")
    out = fold_scores(d, M, E, perm, Yp, [c]); return c, dict(scores=out, torch_loaded="torch" in sys.modules, knockdowns=int(len(E)))


def test():
    claims = [c for c, ok in gates().items() if ok]; head = gx._git("show", "HEAD:rem/atlas/cellbrain_ledger.jsonl").stdout
    dec = {json.loads(x)["id"]: json.loads(x) for x in head.splitlines() if x.strip() and json.loads(x)["op"] == "declare"}
    for cid in claims:
        if cid not in dec or dec[cid]["code_sha"] != code_sha():
            raise SystemExit(f"{cid}: not declared in HEAD, or the code changed since")
    if any(r["op"] == "result" and r["id"] in claims for r in _read()):
        raise SystemExit("already tested")
    t0 = time.time(); parts = {}
    with cf.ProcessPoolExecutor(WORKERS) as ex:
        for f in cf.as_completed([ex.submit(w_test, c) for c in ALLCH]):
            c, v = f.result(); parts[c] = v
    if any(v["torch_loaded"] for v in parts.values()):
        raise SystemExit("the training library was loaded while testing")
    acc = merge([parts[c]["scores"] for c in ALLCH]); res = judge(acc, ALLCH); q = nl.bh([res[c]["sign_p"] for c in claims])
    for c, x in zip(claims, q):
        res[c]["bh_q"] = float(x); res[c]["counts_for_learning"] = bool(res[c]["gate"]["verdict"] == "PASS" and x < 0.10); res[c]["knockdowns_scored"] = int(sum(v["knockdowns"] for v in parts.values()))
        res[c]["locks"] = {k: v["sha"] for k, v in json.load(open(LOCKJ))["folds"].items()}
    per_knock = {c: dict(genes={k: parts[c]["scores"][k][2] for k in ("tide", "chrom", "whole")}, processes={k: parts[c]["scores"][k][3] for k in ("tide", "chrom", "whole")}) for c in ALLCH}
    json.dump(dict(res, per_knockdown=per_knock), open(TESTJ, "w"), default=float); t = cbb.now(); refs = tuple(json.load(open(os.path.join(cl.OUT, "cell_build.json")))["layer_facts"])
    cbb.bank().add_many([Fact(f"CLAIM-{cid}", "cellfluid_test", res[cid], t[:10], t, "derived", {"name": "cellfluid", "code_sha": code_sha()}, inputs=refs) for cid in claims])
    with open(LEDGER, "a") as f:
        for cid in claims:
            f.write(json.dumps(dict(op="result", id=cid, at=cbb.now(), code_sha=code_sha(), inputs=LAYERS, **res[cid]), sort_keys=True, default=float) + "\n"); print(cid, res[cid]["gate"]["verdict"], "q", round(res[cid]["bh_q"], 4), flush=True)
    print(f"({time.time() - t0:.0f}s; locked folds only, nothing trained)")


# ---------------------------------------------------------------- 7: write
def input_names():
    c = np.load(os.path.join(cl.CACHE, "cell.npz"))
    return (list(c["bnames"]) + CNAMES + list(c["fnames"]) + [f"membership_{j}" for j in range(cl.NEMB)]
            + [f"{k}_{x}" for k in ("complex", "pathway", "partner") for x in [f"pattern_{j}" for j in range(cl.NPC)] + ["count"]])


def w_final():
    _threads(); d = data(); lrs = json.load(open(FITJ))["learning_rates"]; T = np.arange(len(d["genes"])); m = train_arm(d, T, "whole", d["R"], lrs["whole"]); return m


def write():
    T_ = json.load(open(TESTJ)); ok = [c for c in CLAIMS if T_.get(c, {}).get("counts_for_learning")]; fb = _load("foldbrain"); before = json.load(open(fb.WJSON))["entity"]; after = before
    if ok:
        with cf.ProcessPoolExecutor(1) as ex:
            m = ex.submit(w_final).result()
        lay = os.path.join(cbb.LAY, "cellresp2_k562.npz"); c = np.load(os.path.join(cl.CACHE, "cell.npz")); S = __import__("scipy.sparse", fromlist=["load_npz"]).load_npz(os.path.join(cl.CACHE, "processes.npz"))
        np.savez_compressed(lay, tide=m["tide"], V=m["V"], PT=m["PT"], T=m["T"], genes=c["genes"], measured=c["measured"], proc_data=S.data, proc_indices=S.indices, proc_indptr=S.indptr, proc_shape=np.array(S.shape))
        f = cbb.layer_fact("CELLRESP2_K562", 1, "genewhole", lay, "the fluid whole-cell response brain's basis: tide + 50 patterns over 8,248 measured genes from all chromosomes, the pattern strengths of every knockdown, the process table",
                           "-", "log2 fold change", inputs=tuple(json.load(open(os.path.join(cl.OUT, "cell_build.json")))["layer_facts"]), tier="derived"); cbb.bank().add_many([f])
        b = dict(m["blk"], lesson="cell.response", inputs=input_names(), task="reg", time=False, K=nc.K_STATIC,
                 locked_sha=nc.block_sha({k: v for k, v in m["blk"].items() if k in ("members", "x_mean", "x_sd", "y_mean", "y_sd")}), basis_layer="CELLRESP2_K562", basis_sha=f.value["sha256"], trusted_levels=["genes" if c == "NRN-CELLF-G" else "processes" for c in ok])
        names, vals = nc.flat_block(b); d = json.load(open(nl.BLOCKS))
        blk = dict(name="neuro.cell.response", claims=ok, names=names, values=vals, neuro=b,
                   how=f"learnt by the fluid whole-cell learner (cellfluid.py): plain weights + 16 hh2 neurons, every number fluid until validation stopped improving, trained on all chromosomes after the whole-cell test and locked "
                       f"(sha {b['locked_sha']}); inputs: chromosome (start tracks, copy timing, loops, stop signs, RNA level) + whole cell; answers the 50 response patterns of the whole cell (basis in CELLRESP2_K562); "
                       f"trusted for: {', '.join(b['trusted_levels'])}")
        d["blocks"] = [x for x in d["blocks"] if x["name"] != blk["name"]] + [blk]; json.dump(d, open(nl.BLOCKS, "w"), indent=1, default=float); fb.build(); after = json.load(open(fb.WJSON))["entity"]
    json.dump(dict(at=cbb.now(), written=bool(ok), passed=ok, network_before=before, network_after=after), open(STATE, "w"), indent=1); print("passed:", ok, "network", before, "->", after)


if __name__ == "__main__":
    {"build": build, "fit": fit, "trial": trial, "declare": lambda: declare(sys.argv[2] if len(sys.argv) > 2 else None), "cv": cv, "test": test, "write": write}[sys.argv[1]]()

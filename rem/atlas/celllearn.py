"""CELLLEARN -- the whole cell at once: what does the cell do when one gene is switched off?

Asked by the user: "Ok what about overall cell not just chromosome?"
Every lesson so far asked about ONE gene (is it on, how much protein, does the cell need it); chromosomes were only the
way genes were hidden for a fair test. Here the answer is the WHOLE CELL: when gene X is knocked down in K562, how does
every one of the 8,248 measured genes change (Replogle 2022 genome-wide Perturb-seq, log2 fold change), and so how does
every process of the cell change (Reactome processes with 15-300 measured genes: the mean change of their genes)?
Knockdowns that visibly change the cell are used: at least 50 measured genes with -log10 p > 3 (the same rule for every
model; 2,025 knocked-down genes on DEV chromosomes, 1,589 on EXAM).

WHAT THE BRAIN IS GIVEN about gene X (all from the memory bank; never X's own knockdown response)
  before      the gene's start on the DNA (7 tracks) and its RNA level -- what gene lessons saw before
  whole cell  + the gene's whole-cell facts (layer GENEWHOLE_K562 minus every column made from this knockdown screen:
                ko_influence, knocked_down, ko_sensitivity, measured_in_screen)
              + WHICH machines and processes it belongs to (32-number summary of its Complex Portal and Reactome
                memberships, SVD of the gene x set table; no responses used)
              + WHAT THE CELL DID WHEN ITS PARTNERS WERE SWITCHED OFF: the mean response of knocked-down genes that
                share a complex with X, that share a pathway with X (weighted 1 / pathway size), that are X's interaction
                partners (HPA) -- only knockdowns of the training chromosomes, never X itself, never a test gene.
THE BLOCK: the cell's response is written as the average response (the 'tide') + 50 response patterns (principal
components of the training knockdowns); plain weights (ridge, strength chosen inside the training rows) map the inputs
to the 50 pattern strengths. No neurons: in every whole-cell lesson so far they added nothing on top of the plain
weights. Fitted to convergence (closed form), then LOCKED (sha of every number) and only run in the test.

SCORE of one knockdown: Pearson r between the predicted and the measured response, over the measured genes (the gene
itself left out) -- or over the processes. Per chromosome: the median over its knockdowns. BETTER = gain rule (one-sided
sign test p < 0.05 over the 11 chromosomes AND median gain >= +0.01). DEV = odd autosomes, EXAM = even.
  NRN-CELL-G  WITH THE WHOLE CELL THE BRAIN PREDICTS THE WHOLE TRANSCRIPTOME'S RESPONSE TO SWITCHING A GENE OFF BETTER
              THAN BEFORE. PASS: gain rule on r(whole-cell block) - r(before block) over the EXAM chromosomes.
  NRN-CELL-P  ... AND THE RESPONSE OF THE CELL'S PROCESSES. Same, with r over the processes.
  Controls (blocks locked on DEV like the real ones): the whole-cell inputs shuffled among the knocked-down genes of each
  chromosome must not pass; a planted answer (the measured response + a fixed pattern scaled by the gene's number of
  enhancer links, which only the whole-cell block sees) must pass.
  Reported with them: the tide alone (what the brain can say without knowing anything about X), and on DEV what each
  part of the whole cell adds (facts, memberships, partners' responses).
THE LOOP (house rules): fit (two halves of the DEV chromosomes cross-check) -> gate -> trial (controls only, both halves,
all 11 DEV chromosomes) -> lock -> declare + commit -> test once on EXAM (locked numbers, numpy) -> write into the network
on PASS (BH q < 0.10 over the two claims).
NOT: one cell line, one kind of switching off (CRISPRi, ~6 days), RNA only (no metabolites, no protein readout); the
knockdown screen was used before (wholecell.py: hash split of genes; best model there r 0.138 against the tide 0.145).

CYCLE 2 (asked by the user: "do both" -- (1) let the brain keep the process skill, (2) find out why the partners'
responses did not help and use them more directly).
 (2) DEV only: partners' measured responses, averaged, predict worse than the tide alone (complex partners 0.24 against
     0.28), because one knockdown's response is mostly noise: the same knockdown measured twice (genome-wide screen
     against the K562 essential screen, 832 DEV genes) agrees at median r 0.23. Their specific part is real but small
     (r 0.16-0.18 for complex partners, 0.04-0.09 for pathways and interaction partners) and only a quarter of the genes
     have a knocked-down complex partner. Tried on DEV against the before block: the current design +0.011; trained on
     cleaner answers (the two measurements averaged where both exist) +0.008; plus complex partners added directly
     +0.008 / +0.010. None beats the current design, so the gene-level question is not taken to EXAM again.
 (1) The process claim NRN-CELL-P passed on EXAM, but the block was not written (the rule needed both claims). The
     EXAM chromosomes cannot test it again, so the SAME LOCKED BLOCKS (shas in cell_locked.json, file beb9b31da7602939)
     get a fresh test on knockdowns that were never used for anything here: genes on chromosome X (126 knockdowns with
     >= 50 measured genes moving).
   NRN-CELL-PX  THE LOCKED WHOLE-CELL BLOCK PREDICTS THE RESPONSE OF THE CELL'S PROCESSES TO SWITCHING OFF A GENE ON
                CHROMOSOME X BETTER THAN THE LOCKED BEFORE BLOCK. One chromosome, so the gain rule runs over knockdowns:
                one-sided paired sign test p < 0.05 over the 126 knockdowns AND median gain >= +0.01.
                Controls (the locked control blocks): whole-cell inputs shuffled among the X knockdowns must not pass;
                the planted answer must pass (same rule).
   On PASS the locked block goes into the network as cell.process_response (claims NRN-CELL-P, NRN-CELL-PX).

Run: python3 -I rem/atlas/celllearn.py build | fit | trial | lock | declare | test | write | fresh_declare | fresh_test | fresh_write
"""

from __future__ import annotations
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


nl = _load("neurolearn"); fl, et, cbb, gx, Fact = nl.fl, nl.et, nl.cbb, nl.gx, nl.Fact
chrom_gain, ctl = nl.chrom_gain, nl.ctl
LEDGER = nl.LEDGER
OUT = R("outputs", "celllearn"); CACHE = os.path.join(cbb.HOME, "celllearn")
FITJ, LOCKJ, LOCKZ, TESTJ, STATE = os.path.join(OUT, "cell_fit.json"), os.path.join(OUT, "cell_locked.json"), os.path.join(CACHE, "cell_locked.npz"), os.path.join(OUT, "cell_tests.json"), os.path.join(OUT, "cell_state.json")
DEV, EXAM = nl.DEV, nl.EXAM
HITS, NPC, NEMB, SEED = 50, 50, 32, 20261214
ALPHAS = (1.0, 10.0, 100.0, 1000.0, 10000.0)
EXCL = ("ko_influence", "knocked_down", "ko_sensitivity", "measured_in_screen")
LAYERS = ["XCELL_K562GW", "GENEWHOLE_K562", "SETS_COMPLEX", "SETS_PATHWAY", "PPI_HPA", "K562_PMA_3D", "LOOPCODE_K562", "EPI_ENCODE"]
CLAIMS = ["NRN-CELL-G", "NRN-CELL-P"]
TEXT = {"NRN-CELL-G": "WITH THE WHOLE CELL THE BRAIN PREDICTS THE WHOLE TRANSCRIPTOME'S RESPONSE TO SWITCHING A GENE OFF BETTER THAN BEFORE (K562, Replogle 2022 genome-wide Perturb-seq; knockdowns with >= 50 measured genes at -log10 p > 3). "
                      "Before: the gene's start (7 tracks) + RNA level. Whole cell: + the gene's whole-cell facts (GENEWHOLE_K562 without the columns made from this screen) + its complex / pathway memberships (32-number SVD) + the mean "
                      "response of knocked-down training genes that share a complex, a pathway (1 / size) or are interaction partners. Both: tide + 50 response patterns, ridge weights, trained on the DEV chromosomes and locked "
                      "(before {sb}, whole cell {sw}). PASS: gain rule (one-sided sign test p < 0.05, median gain >= +0.01) on Pearson r(predicted, measured response over the measured genes, the gene itself left out) of the "
                      "whole-cell block minus the before block, median per chromosome, over the 11 EXAM chromosomes. Controls: whole-cell inputs shuffled among the knocked-down genes of each chromosome must not pass; a planted "
                      "answer (response + a fixed pattern scaled by the gene's number of enhancer links) must pass.",
        "NRN-CELL-P": "... AND THE RESPONSE OF THE CELL'S PROCESSES: as NRN-CELL-G with r over the Reactome processes with 15-300 measured genes (process change = mean change of its measured genes); same blocks, same controls."}


def code_sha():
    h = hashlib.sha256()
    for f in ("celllearn.py", "wholelearn.py", "genewhole.py", "neurolearn.py", "foldlearn.py", "epitest.py"):
        h.update(open(os.path.join(HERE, f), "rb").read())
    for f in (FITJ, LOCKJ):
        if os.path.exists(f):
            h.update(open(f, "rb").read())
    for n in LAYERS:
        h.update(cbb.bank().facts(f"LAYER-{n}", "layer")[-1].value["sha256"].encode())
    return h.hexdigest()[:16]


# ---------------------------------------------------------------- data from the bank
def build():
    import scipy.sparse as sp
    from sklearn.decomposition import TruncatedSVD
    t0 = time.time(); os.makedirs(CACHE, exist_ok=True); z = np.load(cbb.layer("XCELL_K562GW")[1]); ce = z["cols_ens"].astype(str); hits = (np.nan_to_num(z["nlp"].astype(np.float32)) > 3).sum(0)
    W = np.load(cbb.layer("GENEWHOLE_K562")[1]); wg = W["gene"].astype(str); wi_of = {g: i for i, g in enumerate(wg)}; _, first = np.unique(ce, return_index=True); keep = np.zeros(len(ce), bool); keep[first] = True
    ok = keep & (hits >= HITS) & np.isin(ce, wg); cols = np.nonzero(ok)[0]; genes = ce[cols]; Rk = z["lfc"][:, cols].T.astype(np.float16); measured = z["rows"].astype(str)
    D = et.load(); G = fl.gene_table(D); S = np.c_[fl.mx(G, list(fl.OFFER)), G["zone"]]; wi = np.array([wi_of[g] for g in genes]); WX = W["X"].astype(float); wc = [str(c) for c in W["cols"]]
    before = np.c_[S[wi], WX[wi, wc.index("rna_level")]]; bnames = list(fl.OFFER) + ["zone", "rna_level"]; fnames = [c for c in wc if c not in EXCL and c != "rna_level"]; facts = WX[wi][:, [wc.index(c) for c in fnames]]
    sets = {}
    for name in ("SETS_COMPLEX", "SETS_PATHWAY"):
        for k, v in json.load(open(cbb.layer(name)[1])).items():
            sets[name[5:].lower() + ":" + k] = [m for m in v["members"] if m in wi_of]
    sets = {k: v for k, v in sets.items() if len(v) >= 2}; keys = sorted(sets); rr, cc = [], []
    for j, k in enumerate(keys):
        rr += [wi_of[m] for m in sets[k]]; cc += [j] * len(sets[k])
    M = sp.csr_matrix((np.ones(len(rr)), (rr, cc)), shape=(len(wg), len(keys))); emb = TruncatedSVD(NEMB, random_state=SEED).fit_transform(M)[wi]
    kin = {g: i for i, g in enumerate(genes)}; n = len(genes); P = {}
    for kind in ("complex", "pathway"):
        rows, colz, ws = [], [], []
        for k in keys:
            if not k.startswith(kind + ":") or len(sets[k]) > 300:
                continue
            mem = [kin[m] for m in sets[k] if m in kin]; w = 1.0 if kind == "complex" else 1.0 / len(sets[k])
            for a in mem:
                for b in mem:
                    if a != b:
                        rows.append(a); colz.append(b); ws.append(w)
        P[kind] = sp.csr_matrix((ws, (rows, colz)), shape=(n, n))
    pz = np.load(cbb.layer("PPI_HPA")[1]); a_, b_ = pz["a"].astype(str), pz["b"].astype(str); m = np.array([x in kin and y in kin and x != y for x, y in zip(a_, b_)])
    ai, bi = np.array([kin[x] for x in a_[m]]), np.array([kin[x] for x in b_[m]]); Pp = sp.csr_matrix((np.ones(2 * len(ai)), (np.r_[ai, bi], np.r_[bi, ai])), shape=(n, n)); Pp.data[:] = 1.0; P["partner"] = Pp
    mi = {g: i for i, g in enumerate(measured)}; pr, pc = [], []
    pw = json.load(open(cbb.layer("SETS_PATHWAY")[1])); pnames = []
    for k, v in pw.items():
        mm = sorted({mi[x] for x in v["members"] if x in mi})
        if 15 <= len(mm) <= 300:
            pr += [len(pnames)] * len(mm); pc += mm; pnames.append(k)
    Sproc = sp.csr_matrix((np.ones(len(pr)), (pr, pc)), shape=(len(pnames), len(measured))); Sproc = sp.diags(1.0 / np.asarray(Sproc.sum(1)).ravel()) @ Sproc
    own = np.array([mi.get(g, -1) for g in genes]); chrom = np.array([str(W["chrom"][wi_of[g]]) for g in genes])
    np.savez(os.path.join(CACHE, "cell.npz"), genes=genes, chrom=chrom, R=Rk, measured=measured, own=own, before=before.astype(np.float32), facts=facts.astype(np.float32), emb=emb.astype(np.float32), bnames=np.array(bnames), fnames=np.array(fnames))
    for k, v in P.items():
        sp.save_npz(os.path.join(CACHE, f"partners_{k}.npz"), v.tocsr())
    sp.save_npz(os.path.join(CACHE, "processes.npz"), Sproc.tocsr())
    info = dict(knockdowns=int(n), dev=int(np.isin(chrom, DEV).sum()), exam=int(np.isin(chrom, EXAM).sum()), measured_genes=int(len(measured)), processes=len(pnames), sets=len(keys),
                partner_links={k: int(v.nnz) for k, v in P.items()}, before_inputs=bnames, fact_inputs=fnames, seconds=round(time.time() - t0), layer_facts=[cbb.layer(x)[0].ref for x in LAYERS])
    os.makedirs(OUT, exist_ok=True); json.dump(info, open(os.path.join(OUT, "cell_build.json"), "w"), indent=1); print(json.dumps({k: v for k, v in info.items() if k not in ("fact_inputs", "layer_facts")}, indent=1))


def data():
    import scipy.sparse as sp
    z = np.load(os.path.join(CACHE, "cell.npz")); d = {k: z[k] for k in z.files}; d["R"] = np.nan_to_num(d["R"].astype(np.float32)); d["mask"] = np.isfinite(z["R"].astype(np.float32))
    d["P"] = {k: sp.load_npz(os.path.join(CACHE, f"partners_{k}.npz")) for k in ("complex", "pathway", "partner")}; d["S"] = sp.load_npz(os.path.join(CACHE, "processes.npz")); return d


# ---------------------------------------------------------------- the block (numpy; ridge chosen inside the training rows)
def basis(Y):
    tide = Y.mean(0); U, s, Vt = np.linalg.svd(Y - tide, full_matrices=False); return tide, Vt[:NPC]


def partner_feats(d, T, PT, rows):
    """for `rows`: the mean pattern strengths of the training knockdowns T that are their partners (never themselves), and how many there are."""
    out = []
    for k in ("complex", "pathway", "partner"):
        Wk = d["P"][k][rows][:, T].toarray(); self_ = np.equal.outer(rows, T); Wk[self_] = 0; den = Wk.sum(1, keepdims=True)
        out += [np.where(den > 0, Wk @ PT / np.maximum(den, 1e-12), 0.0), np.log1p((Wk > 0).sum(1, keepdims=True))]
    return np.concatenate(out, 1)


def inputs(d, which, rows, T, PT):
    X = d["before"][rows].astype(float)
    if which == "before":
        return X
    parts = {"facts": d["facts"][rows].astype(float), "memberships": d["emb"][rows].astype(float), "partners": partner_feats(d, T, PT, rows)}
    return np.c_[X, np.concatenate([parts[p] for p in parts if p not in which.split("-")[1:]], 1)]


def ridge_fit(X, Y, folds=4, seed=SEED):
    """standardise, fill missing with the training medians, choose the strength by 4-fold CV inside the training rows, fit."""
    fill = np.nanmedian(X, 0); fill = np.where(np.isfinite(fill), fill, 0.0); X = np.where(np.isfinite(X), X, fill); mu, sd = X.mean(0), X.std(0) + 1e-9; Z = (X - mu) / sd
    rng = np.random.default_rng(seed); f = rng.integers(0, folds, len(Z)); err = {}
    for a in ALPHAS:
        e = 0.0
        for k in range(folds):
            tr, te = f != k, f == k; B = np.linalg.solve(Z[tr].T @ Z[tr] + a * np.eye(Z.shape[1]), Z[tr].T @ (Y[tr] - Y[tr].mean(0))); e += float(((Z[te] @ B + Y[tr].mean(0) - Y[te]) ** 2).sum())
        err[a] = e
    a = min(err, key=err.get); B = np.linalg.solve(Z.T @ Z + a * np.eye(Z.shape[1]), Z.T @ (Y - Y.mean(0)))
    return dict(coef=B, intercept=Y.mean(0), x_mean=mu, x_sd=sd, fill=fill, alpha=a)


def ridge_run(m, X):
    X = np.where(np.isfinite(X), X, m["fill"]); return ((X - m["x_mean"]) / m["x_sd"]) @ m["coef"] + m["intercept"]


def rscore(pred, d, rows):
    """Pearson r per knockdown over the measured genes (the gene itself left out), and over the processes."""
    Y = d["R"][rows]; M = d["mask"][rows].copy(); own = d["own"][rows]; M[np.arange(len(rows))[own >= 0], own[own >= 0]] = False
    def r(a, b, m):
        a = np.where(m, a, 0); b = np.where(m, b, 0); n = m.sum(1, keepdims=True); a = np.where(m, a - a.sum(1, keepdims=True) / n, 0); b = np.where(m, b - b.sum(1, keepdims=True) / n, 0)
        return (a * b).sum(1) / np.sqrt((a * a).sum(1) * (b * b).sum(1) + 1e-12)
    S = d["S"]; pp = np.asarray((S @ np.where(M, pred, 0).T).T); pm = np.asarray((S @ np.where(M, Y, 0).T).T)
    return r(pred, Y, M), r(pp, pm, np.ones_like(pp, bool))


def per_chrom(v, d, rows, chroms):
    ch = d["chrom"][rows]; return {c: float(np.median(v[ch == c])) if (ch == c).sum() else 0.0 for c in chroms}


def plant(d, rng):
    """the measured response + a fixed pattern over the measured genes, scaled by the gene's (standardised) number of enhancer links."""
    e = d["facts"][:, list(d["fnames"]).index("enhancer_links")].astype(float); e = (e - np.nanmean(e)) / (np.nanstd(e) + 1e-9); v = rng.normal(0, 1, d["R"].shape[1]); v = v / v.std() * float(np.median(d["R"].std(1)))
    return d["R"] + np.nan_to_num(e)[:, None] * v[None, :]


def train(d, T, which, Y=None):
    """fit on the training knockdowns T: the tide, 50 patterns, and the ridge map from the inputs to the pattern strengths."""
    Y = d["R"] if Y is None else Y; tide, V = basis(Y[T]); PT = (Y[T] - tide) @ V.T; m = ridge_fit(inputs(d, which, T, T, PT), PT); m.update(tide=tide, V=V, PT=PT, T=np.asarray(T)); return m


def predict(d, m, which, rows):
    if which == "tide":
        return np.broadcast_to(m["tide"], (len(rows), len(m["tide"])))
    return m["tide"] + ridge_run(m, inputs(d, which, rows, m["T"], m["PT"])) @ m["V"]


# ---------------------------------------------------------------- 1 + 2: fit and gate (DEV)
def halves(d):
    A, B = DEV[::2], DEV[1::2]; rows = lambda cs: np.nonzero(np.isin(d["chrom"], cs))[0]; return [(rows(A), rows(B), B), (rows(B), rows(A), A)]


def fit():
    t0 = time.time(); d = data(); arms = ("tide", "before", "whole", "whole-partners", "whole-memberships", "whole-facts"); sg, sp_ = {a: {} for a in arms}, {a: {} for a in arms}; alphas = {}
    for T, E, cs in halves(d):
        for a in arms:
            m = train(d, T, "before" if a == "tide" else a); g, p = rscore(predict(d, m, a, E), d, E); sg[a].update(per_chrom(g, d, E, cs)); sp_[a].update(per_chrom(p, d, E, cs)); alphas.setdefault(a, []).append(m["alpha"])
        print("half done", f"({time.time() - t0:.0f}s)", flush=True)
    med = lambda x: float(np.median(list(x.values()))); gg, gp = chrom_gain(sg["whole"], sg["before"], DEV), chrom_gain(sp_["whole"], sp_["before"], DEV)
    F = dict(fitted_on="DEV (odd autosomes); two halves cross-check each other", knockdowns_dev=int(np.isin(d["chrom"], DEV).sum()), alphas=alphas,
             genes=dict(dev_median={a: med(sg[a]) for a in arms}, whole_vs_before=dict(sign_p=gg["sign_p"], median_gain=gg["median_gain"]), whole_vs_tide=chrom_gain(sg["whole"], sg["tide"], DEV)["median_gain"], gate=bool(gg["passed"])),
             processes=dict(dev_median={a: med(sp_[a]) for a in arms}, whole_vs_before=dict(sign_p=gp["sign_p"], median_gain=gp["median_gain"]), whole_vs_tide=chrom_gain(sp_["whole"], sp_["tide"], DEV)["median_gain"], gate=bool(gp["passed"])),
             what_each_part_adds={p: dict(genes=med(sg["whole"]) - med(sg["whole-" + p]), processes=med(sp_["whole"]) - med(sp_["whole-" + p])) for p in ("partners", "memberships", "facts")},
             seconds=round(time.time() - t0))
    json.dump(F, open(FITJ, "w"), indent=1, default=float); print(json.dumps(F, indent=1, default=float))


def gates():
    F = json.load(open(FITJ)); return {"NRN-CELL-G": F["genes"]["gate"] and not F.get("closed_G"), "NRN-CELL-P": F["processes"]["gate"] and not F.get("closed_P")}


# ---------------------------------------------------------------- 3: trial (controls only, both halves, all 11 DEV chromosomes)
def shuffled_inputs(d, which, rows, T, PT, perm):
    """whole-cell inputs of the gene perm[i] (another knocked-down gene of the same chromosome) next to the before inputs of gene i."""
    X = inputs(d, which, rows, T, PT); Xs = inputs(d, which, perm[rows], T, PT); nb = d["before"].shape[1]; X[:, nb:] = Xs[:, nb:]; return X


def control_scores(d, T, E, cs, seed):
    rng = np.random.default_rng(seed); Yp = plant(d, rng); perm = np.arange(len(d["genes"]))
    for c in np.unique(d["chrom"]):
        m = np.nonzero(d["chrom"] == c)[0]; perm[m] = m[rng.permutation(len(m))]
    out = {}
    mb = train(d, T, "before"); tide, V = mb["tide"], mb["V"]; PT = mb["PT"]; ms = ridge_fit(shuffled_inputs(d, "whole", T, T, PT, perm), PT)
    ps = tide + ridge_run(ms, shuffled_inputs(d, "whole", E, T, PT, perm)) @ V; pb = predict(d, mb, "before", E)
    for key, (a, b) in dict(shuffled=(ps, pb)).items():
        ga, pa = rscore(a, d, E); gb, pb_ = rscore(b, d, E); out[key] = dict(g=(per_chrom(ga, d, E, cs), per_chrom(gb, d, E, cs)), p=(per_chrom(pa, d, E, cs), per_chrom(pb_, d, E, cs)))
    dp = dict(d, R=Yp); mpb, mpw = train(dp, T, "before"), train(dp, T, "whole"); a, b = predict(dp, mpw, "whole", E), predict(dp, mpb, "before", E)
    ga, pa = rscore(a, dp, E); gb, pb_ = rscore(b, dp, E); out["planted"] = dict(g=(per_chrom(ga, dp, E, cs), per_chrom(gb, dp, E, cs)), p=(per_chrom(pa, dp, E, cs), per_chrom(pb_, dp, E, cs)))
    return out, perm, Yp


def trial():
    d = data(); acc = {}
    for T, E, cs in halves(d):
        o, _, _ = control_scores(d, T, E, cs, SEED + 1)
        for k, v in o.items():
            for s in ("g", "p"):
                x = acc.setdefault(k, {}).setdefault(s, ({}, {})); x[0].update(v[s][0]); x[1].update(v[s][1])
    F = json.load(open(FITJ)); F["trial"] = {}
    for s, cid in (("g", "NRN-CELL-G"), ("p", "NRN-CELL-P")):
        neg = chrom_gain(*acc["shuffled"][s], DEV); pl = chrom_gain(*acc["planted"][s], DEV); c = ctl({}, neg["passed"], pl["passed"])["controls"]
        F["trial"][cid] = dict(controls=c, shuffled=dict(median_gain=neg["median_gain"], sign_p=neg["sign_p"]), planted=dict(median_gain=pl["median_gain"], sign_p=pl["sign_p"])); print(cid, "controls", "ok" if c["ok"] else "NOT ok", json.dumps(F["trial"][cid]))
        if not c["ok"]:
            F["closed_" + s.upper()] = "a control failed in the trial"
    json.dump(F, open(FITJ, "w"), indent=1, default=float); print("trial ran inside DEV on all 11 chromosomes; outcomes not shown. open:", [k for k, v in gates().items() if v])


# ---------------------------------------------------------------- 4-7: lock, declare, test, write
def arr_sha(arrs):
    h = hashlib.sha256()
    for a in arrs:
        h.update(np.ascontiguousarray(np.asarray(a, np.float64)).tobytes())
    return h.hexdigest()[:16]


def lock():
    d = data(); T = np.nonzero(np.isin(d["chrom"], DEV))[0]; rng = np.random.default_rng(SEED + 2); Yp = plant(d, rng); perm = np.arange(len(d["genes"]))
    for c in np.unique(d["chrom"]):
        m = np.nonzero(d["chrom"] == c)[0]; perm[m] = m[rng.permutation(len(m))]
    mb = train(d, T, "before"); mw = train(d, T, "whole"); ms = ridge_fit(shuffled_inputs(d, "whole", T, T, mb["PT"], perm), mb["PT"]); dp = dict(d, R=Yp); mpb, mpw = train(dp, T, "before"), train(dp, T, "whole")
    Z = {}
    for name, m in (("before", mb), ("whole", mw), ("planted_before", mpb), ("planted_whole", mpw)):
        for k in ("coef", "intercept", "x_mean", "x_sd", "fill", "tide", "V", "PT"):
            Z[f"{name}.{k}"] = m[k]
    for k in ("coef", "intercept", "x_mean", "x_sd", "fill"):
        Z[f"shuffled.{k}"] = ms[k]
    Z["T"] = T; Z["perm"] = perm; Z["planted_R"] = Yp.astype(np.float32); np.savez(LOCKZ, **Z)
    shas = {n: arr_sha([Z[k] for k in sorted(Z) if k.startswith(n + ".")]) for n in ("before", "whole", "shuffled", "planted_before", "planted_whole")}; shas["file"] = hashlib.sha256(open(LOCKZ, "rb").read()).hexdigest()[:16]
    L = dict(what="the whole-cell response blocks, trained on the DEV chromosomes and locked; the test only runs them", trained_on=DEV, knockdowns=int(len(T)), alphas={n: float(m["alpha"]) for n, m in (("before", mb), ("whole", mw))}, shas=shas, at=cbb.now())
    json.dump(L, open(LOCKJ, "w"), indent=1); t = cbb.now()
    cbb.bank().add_many([Fact("LOCK-CELL-knockdown_response", "weights_lock", dict(state="locked", shas=shas, trained_on="DEV chromosomes", file=os.path.relpath(LOCKJ, R())), t[:10], t, "derived", {"name": "celllearn:lock"},
                              inputs=tuple(json.load(open(os.path.join(OUT, "cell_build.json")))["layer_facts"]))]); print("locked", json.dumps(shas))


def _read():
    return [json.loads(x) for x in open(LEDGER)] if os.path.exists(LEDGER) else []


def declare():
    L = json.load(open(LOCKJ)); have = {r["id"] for r in _read() if r["op"] == "declare"}; F = json.load(open(FITJ)); new = []
    with open(LEDGER, "a") as f:
        for cid, ok in gates().items():
            if ok and cid not in have:
                f.write(json.dumps(dict(op="declare", id=cid, at=cbb.now(), code_sha=code_sha(), commit=gx._git("rev-parse", "HEAD").stdout.strip(), claim=TEXT[cid].format(sb=L["shas"]["before"], sw=L["shas"]["whole"]),
                                        weights_locked=L["shas"], fitted={k: v for k, v in F.items() if k in ("genes", "processes", "what_each_part_adds", "trial", "alphas")}), sort_keys=True, default=float) + "\n"); new.append(cid)
    print("declared", new)


def test():
    claims = [c for c, ok in gates().items() if ok]; head = gx._git("show", "HEAD:rem/atlas/cellbrain_ledger.jsonl").stdout; dec = {json.loads(x)["id"]: json.loads(x) for x in head.splitlines() if x.strip() and json.loads(x)["op"] == "declare"}
    for cid in claims:
        if cid not in dec or dec[cid]["code_sha"] != code_sha():
            raise SystemExit(f"{cid}: not declared in HEAD, or the code or the locked weights changed since")
    if any(r["op"] == "result" and r["id"] in claims for r in _read()):
        raise SystemExit("already tested")
    L = json.load(open(LOCKJ))
    if hashlib.sha256(open(LOCKZ, "rb").read()).hexdigest()[:16] != L["shas"]["file"]:
        raise SystemExit("the locked weights changed since they were locked")
    t0 = time.time(); d = data(); Z = dict(np.load(LOCKZ)); T, perm = Z["T"], Z["perm"]; E = np.nonzero(np.isin(d["chrom"], EXAM))[0]
    get = lambda n: {k.split(".", 1)[1]: Z[k] for k in Z if k.startswith(n + ".")}; mb, mw, mpb, mpw, ms = (dict(get(n), T=T) for n in ("before", "whole", "planted_before", "planted_whole", "shuffled"))
    pred = dict(tide=np.broadcast_to(mb["tide"], (len(E), len(mb["tide"]))), before=predict(d, mb, "before", E), whole=predict(d, mw, "whole", E))
    ps = mb["tide"] + ridge_run(ms, shuffled_inputs(d, "whole", E, T, mb["PT"], perm)) @ mb["V"]; dp = dict(d, R=Z["planted_R"]); ppb, ppw = predict(dp, mpb, "before", E), predict(dp, mpw, "whole", E)
    S = {k: rscore(v, d, E) for k, v in pred.items()}; Ss = rscore(ps, d, E); Spb, Spw = rscore(ppb, dp, E), rscore(ppw, dp, E); out = {}
    for i, cid in enumerate(CLAIMS):
        if cid not in claims:
            continue
        pc = {k: per_chrom(v[i], d, E, EXAM) for k, v in S.items()}; g = chrom_gain(pc["whole"], pc["before"], EXAM); neg = chrom_gain(per_chrom(Ss[i], d, E, EXAM), pc["before"], EXAM); pl = chrom_gain(per_chrom(Spw[i], dp, E, EXAM), per_chrom(Spb[i], dp, E, EXAM), EXAM)
        o = dict(score="Pearson r over " + ("measured genes" if i == 0 else "processes"), knockdowns_scored=int(len(E)), chromosomes=g["chromosomes"], median_whole=g["median"], median_before=g["median_comparison"], median_tide=float(np.median(list(pc["tide"].values()))),
                 sign_p=g["sign_p"], median_gain=g["median_gain"], passed=g["passed"], whole_vs_tide=chrom_gain(pc["whole"], pc["tide"], EXAM)["median_gain"], per_chromosome=pc,
                 control_detail=dict(shuffled=dict(median_gain=neg["median_gain"], sign_p=neg["sign_p"]), planted=dict(median_gain=pl["median_gain"], sign_p=pl["sign_p"])), locked=L["shas"], training_library_loaded_in_test="torch" in sys.modules)
        o = ctl(o, neg["passed"], pl["passed"]); o["gate"] = dict(real=o["passed"], controls_ok=o["controls"]["ok"], verdict=("PASS" if o["passed"] else "FAIL") if o["controls"]["ok"] else "VOID (controls)"); out[cid] = o
    q = nl.bh([out[c]["sign_p"] for c in claims])
    for c, x in zip(claims, q):
        out[c]["bh_q"] = float(x); out[c]["counts_for_learning"] = bool(out[c]["gate"]["verdict"] == "PASS" and x < 0.10)
    json.dump(out, open(TESTJ, "w"), indent=1, default=float); t = cbb.now(); refs = tuple(json.load(open(os.path.join(OUT, "cell_build.json")))["layer_facts"])
    cbb.bank().add_many([Fact(f"CLAIM-{cid}", "celllearn_test", out[cid], t[:10], t, "derived", {"name": "celllearn", "code_sha": code_sha()}, inputs=refs) for cid in claims])
    with open(LEDGER, "a") as f:
        for cid in claims:
            f.write(json.dumps(dict(op="result", id=cid, at=cbb.now(), code_sha=code_sha(), inputs=LAYERS, **out[cid]), sort_keys=True, default=float) + "\n"); print(cid, out[cid]["gate"]["verdict"], "q", round(out[cid]["bh_q"], 4), flush=True)
    print(f"({time.time() - t0:.0f}s; locked weights only, nothing trained)")


def write():
    T_ = json.load(open(TESTJ)); L = json.load(open(LOCKJ)); ok = all(T_[c]["counts_for_learning"] for c in T_); fb = _load("foldbrain"); before = json.load(open(fb.WJSON))["entity"]; d = json.load(open(nl.BLOCKS)); after = before
    if ok and T_:
        Z = dict(np.load(LOCKZ)); names, vals = [], []
        for k in ("coef", "intercept", "x_mean", "x_sd", "fill"):
            a = np.ravel(Z["whole." + k]).astype(float); names += [f"{k}.{j}" for j in range(len(a))]; vals += a.tolist()
        lay = os.path.join(cbb.LAY, "cellresp_k562.npz"); np.savez_compressed(lay, tide=Z["whole.tide"], V=Z["whole.V"], PT=Z["whole.PT"], T=Z["T"], genes=np.load(os.path.join(CACHE, "cell.npz"))["genes"], measured=np.load(os.path.join(CACHE, "cell.npz"))["measured"])
        f = cbb.layer_fact("CELLRESP_K562", 1, "genewhole", lay, "the whole-cell response basis of the brain: tide + 50 patterns over 8,248 measured genes, and the pattern strengths of the DEV knockdowns", "-", "log2 fold change",
                           inputs=tuple(json.load(open(os.path.join(OUT, "cell_build.json")))["layer_facts"]), tier="derived"); cbb.bank().add_many([f])
        blk = dict(name="cell.knockdown_response", claims=list(T_), names=names, values=vals, linear=dict(basis_layer="CELLRESP_K562", basis_sha=f.value["sha256"], locked_sha=L["shas"]["whole"], inputs="before (start + RNA level), whole-cell facts, 32 membership numbers, partners' responses (3 x 51)"),
                   how=f"learnt by the whole-cell response learner (celllearn.py): ridge weights from the gene's inputs to 50 response patterns of the whole cell (basis in layer CELLRESP_K562), trained on the DEV chromosomes and locked "
                       f"(sha {L['shas']['whole']}); on EXAM r over genes {T_['NRN-CELL-G']['median_whole']:.3f} against {T_['NRN-CELL-G']['median_before']:.3f} before, over processes {T_['NRN-CELL-P']['median_whole']:.3f} against {T_['NRN-CELL-P']['median_before']:.3f}")
        d["blocks"] = [b for b in d["blocks"] if b["name"] != blk["name"]] + [blk]; json.dump(d, open(nl.BLOCKS, "w"), indent=1, default=float); fb.build(); after = json.load(open(fb.WJSON))["entity"]
    json.dump(dict(at=cbb.now(), learnt=bool(ok and T_), verdicts={c: T_[c]["gate"]["verdict"] for c in T_}, network_before=before, network_after=after), open(STATE, "w"), indent=1); print("network", before, "->", after)


# ---------------------------------------------------------------- cycle 2: a fresh test of the process skill on chromosome X
FRESH = "NRN-CELL-PX"
FRESH_TEXT = ("THE LOCKED WHOLE-CELL BLOCK PREDICTS THE RESPONSE OF THE CELL'S PROCESSES TO SWITCHING OFF A GENE ON CHROMOSOME X BETTER THAN THE LOCKED BEFORE BLOCK. Same locked blocks as NRN-CELL-P (before {sb}, whole cell {sw}; "
              "file {sf}); knockdowns of genes on chromosome X with >= 50 measured genes at -log10 p > 3, never used for fitting, gating, trial or test. Score: Pearson r over the Reactome processes with 15-300 measured genes. "
              "PASS: one-sided paired sign test p < 0.05 over the knockdowns AND median gain >= +0.01. Controls (the locked control blocks): whole-cell inputs shuffled among the X knockdowns must not pass; the planted answer must pass.")


def per_knock(a, b):
    from scipy.stats import binom
    x = np.asarray(a) - np.asarray(b); x = x[x != 0]; n = len(x); k = int((x > 0).sum()); p = float(binom.sf(k - 1, n, 0.5)) if n else 1.0; mg = float(np.median(np.asarray(a) - np.asarray(b)))
    return dict(sign_p=p, median_gain=mg, better_in=k, knockdowns=n, passed=bool(p < 0.05 and mg >= 0.01))


def fresh_declare():
    L = json.load(open(LOCKJ)); have = {r["id"] for r in _read() if r["op"] == "declare"}
    if FRESH in have:
        print("already declared"); return
    with open(LEDGER, "a") as f:
        f.write(json.dumps(dict(op="declare", id=FRESH, at=cbb.now(), code_sha=code_sha(), commit=gx._git("rev-parse", "HEAD").stdout.strip(), claim=FRESH_TEXT.format(sb=L["shas"]["before"], sw=L["shas"]["whole"], sf=L["shas"]["file"]),
                            weights_locked=L["shas"], knockdowns="chromosome X"), sort_keys=True) + "\n")
    print("declared", FRESH)


def fresh_test():
    head = gx._git("show", "HEAD:rem/atlas/cellbrain_ledger.jsonl").stdout; dec = {json.loads(x)["id"]: json.loads(x) for x in head.splitlines() if x.strip() and json.loads(x)["op"] == "declare"}
    if FRESH not in dec or dec[FRESH]["code_sha"] != code_sha():
        raise SystemExit(f"{FRESH}: not declared in HEAD, or the code or the locked weights changed since")
    if any(r["op"] == "result" and r["id"] == FRESH for r in _read()):
        raise SystemExit("already tested")
    L = json.load(open(LOCKJ))
    if hashlib.sha256(open(LOCKZ, "rb").read()).hexdigest()[:16] != L["shas"]["file"]:
        raise SystemExit("the locked weights changed since they were locked")
    d = data(); Z = dict(np.load(LOCKZ)); T, perm = Z["T"], Z["perm"]; E = np.nonzero(d["chrom"] == "X")[0]; assert not np.isin(E, T).any()
    get = lambda n: {k.split(".", 1)[1]: Z[k] for k in Z if k.startswith(n + ".")}; mb, mw, mpb, mpw, ms = (dict(get(n), T=T) for n in ("before", "whole", "planted_before", "planted_whole", "shuffled"))
    sc = {k: rscore(p, d, E)[1] for k, p in (("before", predict(d, mb, "before", E)), ("whole", predict(d, mw, "whole", E)), ("tide", np.broadcast_to(mb["tide"], (len(E), len(mb["tide"])))))}
    gsc = {k: rscore(p, d, E)[0] for k, p in (("before", predict(d, mb, "before", E)), ("whole", predict(d, mw, "whole", E)))}
    ss = rscore(mb["tide"] + ridge_run(ms, shuffled_inputs(d, "whole", E, T, mb["PT"], perm)) @ mb["V"], d, E)[1]; dp = dict(d, R=Z["planted_R"]); spb, spw = rscore(predict(dp, mpb, "before", E), dp, E)[1], rscore(predict(dp, mpw, "whole", E), dp, E)[1]
    g = per_knock(sc["whole"], sc["before"]); neg = per_knock(ss, sc["before"]); pl = per_knock(spw, spb)
    o = dict(score="Pearson r over processes, per knockdown", chromosome="X", knockdowns_scored=int(len(E)), median_whole=float(np.median(sc["whole"])), median_before=float(np.median(sc["before"])), median_tide=float(np.median(sc["tide"])),
             sign_p=g["sign_p"], median_gain=g["median_gain"], better_in=g["better_in"], passed=g["passed"], genes_level=dict(median_whole=float(np.median(gsc["whole"])), median_before=float(np.median(gsc["before"]))),
             control_detail=dict(shuffled=neg, planted=pl), locked=L["shas"], training_library_loaded_in_test="torch" in sys.modules)
    o = ctl(o, neg["passed"], pl["passed"]); o["gate"] = dict(real=o["passed"], controls_ok=o["controls"]["ok"], verdict=("PASS" if o["passed"] else "FAIL") if o["controls"]["ok"] else "VOID (controls)")
    o["bh_q"] = o["sign_p"]; o["counts_for_learning"] = bool(o["gate"]["verdict"] == "PASS")
    allr = json.load(open(TESTJ)); allr[FRESH] = o; json.dump(allr, open(TESTJ, "w"), indent=1, default=float); t = cbb.now()
    cbb.bank().add_many([Fact(f"CLAIM-{FRESH}", "celllearn_test", o, t[:10], t, "derived", {"name": "celllearn", "code_sha": code_sha()}, inputs=tuple(json.load(open(os.path.join(OUT, "cell_build.json")))["layer_facts"]))])
    with open(LEDGER, "a") as f:
        f.write(json.dumps(dict(op="result", id=FRESH, at=cbb.now(), code_sha=code_sha(), inputs=LAYERS, **o), sort_keys=True, default=float) + "\n")
    print(FRESH, o["gate"]["verdict"], json.dumps({k: o[k] for k in ("median_tide", "median_before", "median_whole", "median_gain", "sign_p", "better_in", "knockdowns_scored")}), json.dumps(o["control_detail"]))


def fresh_write():
    T_ = json.load(open(TESTJ)); L = json.load(open(LOCKJ)); fb = _load("foldbrain"); before = json.load(open(fb.WJSON))["entity"]; d = json.load(open(nl.BLOCKS)); after = before
    if T_["NRN-CELL-P"]["counts_for_learning"] and T_.get(FRESH, {}).get("counts_for_learning"):
        Z = dict(np.load(LOCKZ)); names, vals = [], []
        for k in ("coef", "intercept", "x_mean", "x_sd", "fill"):
            a = np.ravel(Z["whole." + k]).astype(float); names += [f"{k}.{j}" for j in range(len(a))]; vals += a.tolist()
        lay = os.path.join(cbb.LAY, "cellresp_k562.npz"); c = np.load(os.path.join(CACHE, "cell.npz")); S = __import__("scipy.sparse", fromlist=["load_npz"]).load_npz(os.path.join(CACHE, "processes.npz"))
        np.savez_compressed(lay, tide=Z["whole.tide"], V=Z["whole.V"], PT=Z["whole.PT"], T=Z["T"], genes=c["genes"], measured=c["measured"], proc_data=S.data, proc_indices=S.indices, proc_indptr=S.indptr, proc_shape=np.array(S.shape))
        f = cbb.layer_fact("CELLRESP_K562", 1, "genewhole", lay, "the whole-cell response basis of the brain: tide + 50 patterns over 8,248 measured genes, the pattern strengths of the DEV knockdowns, and the process table (998 processes)",
                           "-", "log2 fold change", inputs=tuple(json.load(open(os.path.join(OUT, "cell_build.json")))["layer_facts"]), tier="derived"); cbb.bank().add_many([f])
        blk = dict(name="cell.process_response", claims=["NRN-CELL-P", FRESH], names=names, values=vals,
                   linear=dict(basis_layer="CELLRESP_K562", basis_sha=f.value["sha256"], locked_sha=L["shas"]["whole"], answer="the cell's response to switching a gene off, read at the level of its 998 processes",
                               inputs="before (start + RNA level), whole-cell facts, 32 membership numbers, partners' responses (3 x 51)"),
                   how=f"learnt by the whole-cell response learner (celllearn.py): ridge weights from the gene's inputs to 50 response patterns of the whole cell (basis and process table in layer CELLRESP_K562), trained on the DEV "
                       f"chromosomes and locked (sha {L['shas']['whole']}); processes r {T_['NRN-CELL-P']['median_whole']:.3f} against {T_['NRN-CELL-P']['median_before']:.3f} before on EXAM, {T_[FRESH]['median_whole']:.3f} against "
                       f"{T_[FRESH]['median_before']:.3f} on the fresh chromosome X knockdowns; gene by gene not kept (NRN-CELL-G failed)")
        d["blocks"] = [b for b in d["blocks"] if b["name"] != blk["name"]] + [blk]; json.dump(d, open(nl.BLOCKS, "w"), indent=1, default=float); fb.build(); after = json.load(open(fb.WJSON))["entity"]
    st = json.load(open(STATE)); st = st if "cycles" in st else dict(cycles=[st]); st["cycles"].append(dict(at=cbb.now(), cycle=2, learnt=after != before, verdicts={FRESH: T_.get(FRESH, {}).get("gate", {}).get("verdict")}, network_before=before, network_after=after))
    json.dump(st, open(STATE, "w"), indent=1); print("network", before, "->", after)


if __name__ == "__main__":
    {"build": build, "fit": fit, "trial": trial, "lock": lock, "declare": declare, "test": test, "write": write, "fresh_declare": fresh_declare, "fresh_test": fresh_test, "fresh_write": fresh_write}[sys.argv[1]]()

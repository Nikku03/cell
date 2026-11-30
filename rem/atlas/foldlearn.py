"""FOLDLEARN -- the brain learns by itself: a loop that lets the folding network (foldbrain.py) change its own weights,
but only through evidence.

Asked by the user: "well, make it self learning and also make changes so the failed and stayed out also work."
A LESSON is one thing the network does not do right yet. For every lesson the loop does, in this order:
  1 fit       search on DEV chromosomes only (which tracks to use, which strengths): `fit`
  2 gate      the change must help on DEV chromosomes it was not fitted on; otherwise the lesson stops here. Thresholds
              of the lesson's claims are set here by rule: half of the value seen on DEV
  3 trial     the lesson's test is run on DEV with outcomes hidden: its safety checks must behave (`test --trial`)
  4 declare   the lesson's claims go into the ledger with the fitted numbers and the code sha; committed (`declare`)
  5 confirm   the claims are scored ONCE on EXAM chromosomes, with a negative and a planted control each (`test`)
  6 write     only if EVERY claim of the lesson passed, its controls held, and it survives a correction for the
              number of claims in the cycle (Benjamini-Hochberg q < 0.10): the new weights are written into the
              network, which gets a new name (NN-<sha of its weights>). Otherwise the weights stay as they were and
              the failure is recorded. (`write`; `cycle` runs 1-6 in one go and commits the declaration itself.)
A lesson that has no data to learn from is listed as WAITING with what it needs. `status` shows what was learnt, what
failed, what waits, and how often each held-out set has been used.
Halves, map score and gain rule as everywhere (DEV = odd autosomes, EXAM = even; one-sided sign test p < 0.05 AND
median gain >= +0.01).

CYCLE 1 -- the lessons are the things that failed or were left out of the network (G22, G23):
 LESSON gene_mask (failed: G23-M1, M2). The mask is now learnt from tracks on offer at a gene's start (TSS +- 500 bp;
   K562, 0 h): is the start open (ATAC signal), its methylation, its number of CpGs, methylation x CpGs, the share of
   +- 5 kb under H3K27me3, under H3K9me3. Forward selection on DEV: a track joins when it raises the cross-checked AUC
   for on / off (TPM >= 1) by >= 0.01. The model is then fitted on the DEV genes.
   LRN-M1 THE LEARNT MASK SAYS MORE ABOUT ON / OFF THAN THE ZONE. PASS: gain rule on AUC(mask) - AUC(zone value of the
          gene's bin) over the 11 EXAM chromosomes.
          Controls: mask tracks shuffled among genes must not pass; planted (on = start is open) must pass.
   LRN-M2 A MASKED GENE DOES NOT WAKE UP AFTER A SIGNAL. Genes off at 0 h (mean TPM < 0.5) on EXAM chromosomes, ranked
          by the mask's 'unmasked' score; woken = mean TPM >= 1 after 72 h of PMA. PASS: share woken in the most
          unmasked third - share in the most masked third >= {T_M2} AND permutation p < 0.05 (2,000).
          Controls: scores shuffled must not pass; planted (a fifth of the top third forced awake) must pass.
 LESSON motor_dose (failed: G22-B2, G23-Z4 -- 'the network without motors is a better picture of the cell without
   cohesin'). On DEV the picture is different: without cohesin NO version is better; what happens is that the motor
   part stops adding anything. Advantage of the motor part on a measured map = score(whole network) - score(network
   without motors). FRESH maps (never scored against the network): the same HCT116 cells 20, 40, 60 and 180 min after
   cohesin was allowed back (ENCODE; washbank.py). All six maps of a region thinned to the same depth.
   LRN-B1 THE MOTOR PART'S ADVANTAGE COMES BACK WHEN THE MOTOR COMES BACK. PASS: gain rule over EXAM regions on
          advantage(180 min after wash-out) - advantage(6 h without cohesin).
          Controls: another region's measured maps must not pass; planted (180 min map = whole network x noise,
          no-cohesin map = network without motors x noise) must pass.
   LRN-B2 AND IT COMES BACK STEP BY STEP. Per EXAM region: Spearman rho between time (no cohesin, 20, 40, 60, 180 min)
          and advantage. PASS: sign test p < 0.05 on rho > 0 AND median rho >= {T_B2}.
          Controls: time labels shuffled within each region must not pass; planted (advantage = rank of time +
          noise) must pass.
 LESSON zone_scale (left out: no gain from version 3 in K562, G23-Z1). The zone tracks were rescaled to the same
   spread inside every 3 Mb window, which makes a uniform stretch look as zoned as a mixed one. Now: centred in the
   window but NOT rescaled; one strength multiplier fitted on the DEV regions of K562.
   LRN-Z1 ZONES ON THE GENOME-WIDE SCALE DRAW BETTER MAPS THAN ZONES RESCALED PER WINDOW. Per cell type (K562, GM12878,
          IMR-90, HepG2, HCT116): gain rule on score(not rescaled) - score(version 3) over EXAM regions. PASS: >= 3 of 5.
          Controls (same count rule): tracks moved 20 Mb must not pass; planted must pass.
 LESSON chain3d_springs (failed: G22-D3, the 3D chain against the microscope in HCT116). The 3D chain pulled beads
   of the 'same zone' together all-or-none, with the zone judged inside the window. Now: a spring between two beads in
   proportion to how alike they are, k x max(0, sum over tracks of strength x z_i x z_j), z centred in the window and
   not rescaled; k fitted on DEV maps of K562 and HCT116 (never on microscope data).
   LRN-D1 THE NEW 3D CHAIN DRAWS THE MAPS (K562 and HCT116, EXAM regions). Per cell type: median score >= {T_D1} AND gain
          rule on score(real places) - score(stop signs at random places, tracks moved 20 Mb). PASS: both.
          Controls: another region's measured map must not pass; planted must pass.
   LRN-D2 IT MATCHES DISTANCES UNDER THE MICROSCOPE IN K562 (rule of G22-D2: r >= 0.01 and above 95% of {N_MC} random-place
          runs).  Controls: against other regions' measured matrices (every 65-segment window of the two HCT116
          matrices, 38 in all), each judged against the random-place runs compared with that same matrix, the model
          may reach p_MC < 0.05 in at most a fifth; a second model run must reach it.
          (In G22 and in the first trials of this lesson the other-region comparison was judged against random-place
          runs scored on the K562 matrix -- not like for like, because the measured matrices differ in how much
          structure they have; that control failed three times here and was the flaw.)
   LRN-D3 IN HCT116 THE MATCH NEEDS THE MOTOR (rule of G22-D3: r(with cohesin) - r(without) >= 0.01 and above 95% of
          the differences from {N_MC} random-place runs).  Controls: mirrored matrices must not; planted must.
   LRN-E2 SINGLE K562 CHROMOSOMES PUT THEIR BORDERS WHERE IT DOES (rule of G22-E2).  Controls as G22-E2.
   (The microscope regions lie on chr21, a DEV chromosome, and their earlier outcomes are known: G22-D2 0.58, D3
   0.02, E2 0.54. They are counted here because the spring strength is chosen on maps only.)
 WAITING stop_sign_removal (failed: G22-B1, G23-Z5): the two CTCF-degron maps were used twice; a fresh test needs maps
   of cells with another amount of CTCF. On DEV no amount of stop signs in the network matches the CTCF-less cell
   better than any other (0.32-0.34).
 WAITING marks_or_folding_first: needs methylation measured over time; ENCODE has no such series for K562, THP-1, A549.
CYCLE 2 -- lesson chain3d_springs again, with its comparison repaired. In cycle 1 the lesson was closed in the trial: the
   'random places' runs moved the zone tracks by a fixed 20 Mb, which on chr21 lands in an empty stretch, so those
   runs had no zone springs and almost any structured model beat them. Now every random-place run moves the tracks by
   its own random amount (and puts the stop signs at random places, as before). Claims LRN-D1, D2, D3, E2 as written
   above; nothing of them was declared or scored in cycle 1.
A lesson that failed on EXAM is not run again unless its design changes (`reopen` records why).
NOT: the learner searches a small, hand-listed space per lesson (tracks on offer, strength grids), not every possible
model; the EXAM chromosomes are the same ones used since G21 (the use counter is in `status`).

Run: python3 -I rem/atlas/foldlearn.py fit | declare | test [--trial] | write | status | cycle | close LESSON WHY | reopen LESSON WHY
"""

from __future__ import annotations
import hashlib
import importlib.util
import json
import os
import subprocess
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
R = lambda *p: os.path.normpath(os.path.join(HERE, "..", "..", *p))
TRIAL = "--trial" in sys.argv
T_D1 = 0.25                                         # the 3D map bar of G22-D1; the other two thresholds are set by `fit`: half of what DEV showed


def _load(name):
    argv = sys.argv; sys.argv = [sys.argv[0]]
    s = importlib.util.spec_from_file_location(name, os.path.join(HERE, name + ".py")); m = importlib.util.module_from_spec(s); s.loader.exec_module(m)
    sys.argv = argv; return m


et = _load("epitest")
f2, ft, fs, gx, cbb, Fact, gain, spearman = et.f2, et.ft, et.fs, et.gx, et.cbb, et.Fact, et.gain, et.spearman
scores, paired, planted, rotated, ctl, med, thin, chrom_gain = et.scores, et.paired, et.planted, et.rotated, et.ctl, et.med, et.thin, et.chrom_gain
LEDGER = gx.LEDGER
OUT = R("outputs", "foldbrain")
FITJ, TESTJ, LEARNED, STATE = (os.path.join(OUT, f) for f in ("learn_fit.json", "learn_tests.json", "learned.json", "learn_state.json"))
LESSONS = {"gene_mask": ["LRN-M1", "LRN-M2"], "motor_dose": ["LRN-B1", "LRN-B2"], "zone_scale": ["LRN-Z1"], "chain3d_springs": ["LRN-D1", "LRN-D2", "LRN-D3", "LRN-E2"]}
WAITING = {"stop_sign_removal": "needs maps of cells with another amount of CTCF than the two already used (G22-B1, G23-Z5 failed on those)",
           "marks_or_folding_first": "needs methylation measured over time; ENCODE has no such series for K562, THP-1 or A549"}
CLAIMS = [c for v in LESSONS.values() for c in v]
LAYERS = et.LAYERS + ["FOLDLEARN_WASHOUT"]
SEED = 20261207
DEV, EXAM, NB, SITE, WIN, BINBP, AUTO, SHIFT = et.DEV, et.EXAM, et.NB, et.SITE, et.WIN, et.BINBP, et.AUTO, et.SHIFT
N_MC = 100                                           # also in the trial: with 20 draws the smallest possible p (1 / 21) sits on the 0.05 line
MULTS = (1.0, 1.5, 2.0, 3.0, 4.0)
KZS = (0.002, 0.005, 0.01, 0.02)
OFFER = ("open_start", "methylation", "cpg_count", "methylation_x_cpg", "polycomb_cover", "h3k9me3_cover")
WASH_T = ("20", "40", "60", "180")


def code_sha():
    h = hashlib.sha256()
    for f in ("foldlearn.py", "epitest.py", "foldsim2test.py", "foldsimtest.py", "foldsim.py", "loopcodetest.py", "loopdyntest.py"):
        h.update(open(os.path.join(HERE, f), "rb").read())
    for f in (FITJ, et.FIT3, f2.FIT2, ft.FIT):
        h.update(open(f, "rb").read())
    for n in LAYERS:
        h.update(cbb.bank().facts(f"LAYER-{n}", "layer")[-1].value["sha256"].encode())
    return h.hexdigest()[:16]


def load():
    D = et.load(); D["W"] = np.load(os.path.join(cbb.LAY, "foldlearn_washout.npz")); gx.USED.update(LAYERS); return D


# ---------------------------------------------------------------- zone terms on the genome-wide scale
def zwin(D, r, X, rescale):
    c, b0 = D["reg"][r]; Z = X[D["boff"][c] + b0:D["boff"][c] + b0 + NB]; Z = Z - Z.mean(0); return Z / (Z.std(0) + 1e-9) if rescale else Z


def zoned(D, base, X, kp, rescale=False):
    out = {}
    for r, M in base.items():
        Z = zwin(D, r, X, rescale); out[r] = M * np.exp((Z * np.asarray(kp)) @ Z.T)
    return out


# ---------------------------------------------------------------- lesson gene_mask
def gene_table(D):
    G = et.genes(D); A, EP = D["A"], D["EP"]; ch, tss = G["chrom"], G["tss"]; t0 = np.array([c.split("_")[0] == "0" for c in A["atac_cols"]]); cnt = np.nan_to_num(A["atac_counts"][:, t0]).mean(1)
    ac, as_, ae = A["atac_chrom"].astype(str), A["atac_start"], A["atac_stop"]; opn = np.zeros(len(tss))
    for c in AUTO:
        m = np.nonzero(ch == c)[0]; a = np.nonzero(ac == c)[0]; a = a[np.argsort(as_[a])]; i = np.searchsorted(as_[a], tss[m] + 500, side="right") - 1; ok = (i >= 0) & (ae[a][np.maximum(i, 0)] > tss[m] - 500)
        opn[m[ok]] = np.log2(1 + cnt[a][i[ok]])
    lc = np.log1p(EP["wgbs_k562_prom_cpgs"].astype(float) / 2); meth = np.nan_to_num(G["meth"], nan=float(np.nanmean(G["meth"])))
    G["F"] = dict(open_start=opn, methylation=meth, cpg_count=lc, methylation_x_cpg=meth * lc, polycomb_cover=D["pk"]["H3K27me3"].frac_all(ch, tss - 5000, tss + 5000), h3k9me3_cover=D["pk"]["H3K9me3"].frac_all(ch, tss - 5000, tss + 5000))
    G["on"] = G["tpm0"] >= 1; return G


def mx(G, names):
    return np.stack([G["F"][n] for n in names], 1)


def mask_select(G, dev):
    """forward selection on DEV: two interleaved halves of the DEV chromosomes cross-check each other."""
    ch, ok, on = G["chrom"], G["ok"], G["on"]; folds = ((dev[::2], dev[1::2]), (dev[1::2], dev[::2]))

    def cv(X):
        return float(np.mean([et.auc(on[ok & np.isin(ch, te)], et.logit(X[ok & np.isin(ch, tr)], on[ok & np.isin(ch, tr)]).predict_proba(X[ok & np.isin(ch, te)])[:, 1]) for tr, te in folds]))
    chosen, best, path = [], 0.5, []
    while len(chosen) < len(OFFER):
        cand = {n: cv(mx(G, chosen + [n])) for n in OFFER if n not in chosen}; n = max(cand, key=cand.get)
        if cand[n] < best + 0.01:
            break
        chosen.append(n); best = cand[n]; path.append(dict(added=n, auc=best))
    return chosen, best, cv(G["zone"][:, None]), path


def woken_stat(G, sc, e, rng, woke=None):
    woke = (G["tpm72"] >= 1) if woke is None else woke; s = sc[e]; w = woke[e]; q = np.quantile(s, [1 / 3, 2 / 3]); top, bot = s > q[1], s <= q[0]; st = float(w[top].mean() - w[bot].mean())

    def one(p):
        return w[p][top].mean() - w[p][bot].mean()
    null = np.array([one(rng.permutation(len(w))) for _ in range(2000)]); p = float((1 + (null >= st).sum()) / 2001)
    return st, p, float(w[top].mean()), float(w[bot].mean()), int(top.sum()), int(bot.sum())


def mask_claims(D, dev, exam, rng, fit):
    G = gene_table(D); names = fit["tracks"]; ch, ok, on = G["chrom"], G["ok"], G["on"]; X = mx(G, names); Xz = G["zone"][:, None]; d = ok & np.isin(ch, dev)

    def run(X, on):
        fm, fz = et.logit(X[d], on[d]), et.logit(Xz[d], on[d]); am, az = {}, {}
        for c in exam:
            m = ok & (ch == c); am[c] = et.auc(on[m], fm.predict_proba(X[m])[:, 1]); az[c] = et.auc(on[m], fz.predict_proba(Xz[m])[:, 1])
        return chrom_gain(am, az, exam), fm
    g, fm = run(X, on); sc_, lr = fm[0], fm[1]
    m1 = dict(genes=int((ok & np.isin(ch, exam)).sum()), tracks=names, auc_mask=g["median"], auc_zone=g["median_comparison"], sign_p=g["sign_p"], median_gain=g["median_gain"], passed=g["passed"],
              weights=dict(zip(names, map(float, lr.coef_[0]))), bias=float(lr.intercept_[0]), scale={n: [float(a), float(b)] for n, a, b in zip(names, sc_.mean_, sc_.scale_)})
    Xp = X.copy(); Xp[ok] = X[ok][rng.permutation(int(ok.sum()))]; out = {"LRN-M1": ctl(m1, run(Xp, on)[0]["passed"], run(X, G["F"]["open_start"] > 0)[0]["passed"])}
    score = fm.decision_function(X); e = ok & np.isin(ch, exam) & (G["tpm0"] < 0.5); st, p, wt, wb, nt, nb_ = woken_stat(G, score, e, rng)
    T_M2 = fit["threshold"]; m2 = dict(off_genes=int(e.sum()), woken_most_unmasked_third=wt, woken_most_masked_third=wb, difference=st, perm_p=p, n_third=[nt, nb_], passed=bool(st >= T_M2 and p < 0.05))
    sp = score.copy(); sp[e] = rng.permutation(score[e]); stn, pn = woken_stat(G, sp, e, rng)[:2]; wk = (G["tpm72"] >= 1).copy(); q = np.quantile(score[e], 2 / 3); wk[e & (score > q)] |= rng.random(int((e & (score > q)).sum())) < 0.2
    stp, pp = woken_stat(G, score, e, rng, wk)[:2]; out["LRN-M2"] = ctl(m2, stn >= T_M2 and pn < 0.05, stp >= T_M2 and pp < 0.05)
    return out


# ---------------------------------------------------------------- lesson motor_dose
def advantage(D, chroms, rng, base, X, kap, P):
    """per condition {region: score(whole network) - score(network without motors)} on maps thinned to one depth."""
    whole = et.with_zone(D, base, X, kap); nomotor = {r: f2.plain(P) * et.zf3(D, r, X, kap) for r in whole}; FH, W = D["FH"], D["W"]
    raw = dict(untreated=FH["maps_untreated"], auxin=FH["maps_auxin"], **{"back_" + t: W["maps_washout_" + t] for t in WASH_T}); depth = {r: min(float(raw[c][r].sum()) for c in raw) for r in whole}
    maps = {c: {r: thin(raw[c][r], depth[r], rng) for r in whole} for c in raw}
    return maps, whole, nomotor


def adv_of(whole, nomotor, M):
    sw, sn = scores(whole, M), scores(nomotor, M); return {r: sw[r] - sn[r] for r in sw if r in sn}


def dose_claims(D, exam, rng, base, X, kap, P, T_B2):
    from scipy.stats import spearmanr
    maps, whole, nomotor = advantage(D, exam, rng, base, X, kap, P); order = ["auxin"] + ["back_" + t for t in WASH_T]; times = [0, 20, 40, 60, 180]
    A = {c: adv_of(whole, nomotor, maps[c]) for c in maps}; ks = sorted(set.intersection(*(set(v) for v in A.values()))); mdn = {c: float(np.median([A[c][r] for r in ks])) for c in A}

    def b1(A_):
        ks_ = sorted(set(A_["back_180"]) & set(A_["auxin"])); ok, p, md, n = gain(np.array([A_["back_180"][r] - A_["auxin"][r] for r in ks_])); return ok, p, md, n
    ok, p, md, n = b1(A); r1 = dict(regions=n, sign_p=p, median_gain=md, advantage=mdn, share_of_untreated={c: mdn[c] / max(mdn["untreated"], 1e-9) for c in mdn}, passed=bool(ok))
    rot = {c: rotated(maps[c], ks) for c in ("auxin", "back_180")}; pl = dict(back_180=planted(whole, rng), auxin=planted(nomotor, rng))
    out = {"LRN-B1": ctl(r1, b1({c: adv_of(whole, nomotor, rot[c]) for c in rot})[0], b1({c: adv_of(whole, nomotor, pl[c]) for c in pl})[0])}
    V = np.array([[A[c][r] for c in order] for r in ks])

    def b2(V_):
        rho = np.array([spearmanr(times, v)[0] if np.std(v) > 0 else 0.0 for v in V_]); ok, p, md, n = gain(rho); return bool(p < 0.05 and md >= T_B2), p, md, float((rho > 0).mean())
    ok, p, md, sh = b2(V); r2 = dict(regions=len(ks), median_rho=md, sign_p=p, share_rising=sh, passed=ok)
    neg = b2(np.array([rng.permutation(v) for v in V]))[0]; plv = np.arange(5)[None, :] * 0.02 + rng.normal(0, 0.02, V.shape); out["LRN-B2"] = ctl(r2, neg, b2(plv)[0])
    return out


# ---------------------------------------------------------------- lesson zone_scale
def scale_claims(D, exam, rng, bases, kap, mult):
    cells, neg, plc = {}, [], []; k2 = [x * mult for x in kap]
    for k, base in bases.items():
        M = et.measured(D, k); X = et.chan(D, k); old, new = zoned(D, base, X, kap, True), zoned(D, base, X, k2, False); so, sn = scores(old, M), scores(new, M); r = paired(sn, so)
        r.update(median_version3=r.pop("median_comparison"), median_not_rescaled=r.pop("median_score")); cells[k] = r; pl = planted(new, rng)
        neg.append(paired(scores(zoned(D, base, et.chan(D, k, shift=SHIFT), k2, False), M), so)["passed"]); plc.append(paired(scores(new, pl), scores(old, pl))["passed"])
    n = int(sum(c["passed"] for c in cells.values())); ps = sorted(c["sign_p"] for c in cells.values())
    return {"LRN-Z1": ctl(dict(cells=cells, cells_passed=n, multiplier=mult, strengths=dict(zip(et.TRACKS, k2)), p_third_best=ps[2], passed=bool(n >= 3)), sum(neg) >= 3, sum(plc) >= 3)}


# ---------------------------------------------------------------- lesson chain3d_springs
def springs(Z, kap, kz):
    Z = Z - Z.mean(0); return kz * np.maximum((Z * np.asarray(kap)) @ Z.T, 0.0)


def maps3d(D, cell, chroms, P, rng, kap, kz, random=False, snaps=None, max_snaps=600):
    X = et.chan(D, cell, shift=int(rng.integers(400, 1200)) if random else 0); out = {}; rg = f2.regs(D, cell, chroms)
    for c in chroms:
        rc = [r for r in rg if r[1] == c]
        if rc:
            L, Rr, n = snaps[c] if snaps else f2.simulate(D, cell, c, P, rng, shuffle="signs" if random else None, R_=20, snaps=150)
            for r, _, b0 in rc:
                Z = X[D["boff"][c] + b0:D["boff"][c] + b0 + NB]; out[r] = fs.chain3d(L, Rr, b0 * 5, b0 * 5 + NB * 5, 5, P["k_loop"], P["radius"], max_snaps=max_snaps, rng=rng, springs=springs(Z, kap, kz) if kz else None)[0]
    return out


def trace_model(D, cell, start, nseg, P, rng, kap, kz, random=False, motors=True, n_s=2000):
    L, Rr, n = f2.simulate(D, cell, "21", P, rng, shuffle="signs" if random else None, R_=20, snaps=100, motors=motors); nb21 = len(D["ix"]["21"])
    X = et.chan(D, cell, shift=int(rng.integers(120, nb21 - 120)) if random else 0)          # each random-place run moves the tracks by its own amount
    ix = D["boff"]["21"] + (start + (np.arange(nseg) * 6 + 3) * SITE) // BINBP; lo = start // SITE
    Xs = fs.chain3d(L, Rr, lo, lo + nseg * 6, 6, P["k_loop"], P["radius"], max_snaps=n_s, rng=rng, sample=True, springs=springs(X[ix], kap, kz))[2]; M = np.zeros((nseg, nseg))
    for i in range(nseg):
        M[i] = np.median(np.sqrt(((Xs[:, i:i + 1] - Xs) ** 2).sum(2)), 0)
    return M, fs.border_calls(Xs)[0]


def chain_claims(D, exam, rng, P, kap, kz):
    out = {}; cells, neg, plc = {}, [], []
    for k in ("k562", "hct116"):
        M = et.measured(D, k); m3 = maps3d(D, k, exam, P, rng, kap, kz); s3 = scores(m3, M); s3r = scores(maps3d(D, k, exam, P, rng, kap, kz, random=True), M); r = paired(s3, s3r, T_D1)
        r["median_random_places"] = r.pop("median_comparison"); cells[k] = r; neg.append(paired(scores(m3, rotated(M, list(s3))), s3r, T_D1)["passed"]); plc.append(paired(scores(m3, planted(m3, rng)), s3r, T_D1)["passed"])
    out["LRN-D1"] = ctl(dict(cells=cells, spring=kz, p_worst=max(c["sign_p"] for c in cells.values()), passed=bool(all(c["passed"] for c in cells.values()))), any(neg), all(plc))
    Lc = D["Lc"]; dist_r, border_r = f2.dist_r, f2.border_r; pmc = lambda obs, null: float((1 + np.sum(np.array(null) >= obs)) / (len(null) + 1)); tm = lambda *a, **kw: trace_model(D, *a, P, rng, kap, kz, **kw)

    def claim(obs, null, rev, pl):
        res = dict(r=float(obs), p_mc=pmc(obs, null), null_95=float(np.quantile(null, 0.95)), passed=bool(obs >= 0.01 and pmc(obs, null) < 0.05))
        if isinstance(rev, list):                              # p of many other-region comparisons, each against its own random-place runs: at most a fifth may look like a match
            sh = float(np.mean([x < 0.05 for x in rev])); res["controls"] = dict(negative_share_below_0_05=sh, negatives=len(rev), planted_p_mc=pmc(pl, null), ok=bool(sh <= 0.2 and pmc(pl, null) < 0.05)); return res
        res["controls"] = dict(negative_p_mc=pmc(rev, null), planted_p_mc=pmc(pl, null), ok=bool(pmc(rev, null) >= 0.05 and pmc(pl, null) < 0.05)); return res
    Mk, Bk = Lc["trace_k562_28_median_nm"], Lc["trace_k562_28_border_share"]; n = len(Mk); st = int(Lc["trace_k562_28_start"]); Ms, Bs = tm("k562", st, n); nullM, nullB = [], []
    nm = []
    for _ in range(N_MC):
        m_, b_ = tm("k562", st, n, random=True, n_s=1000); nm.append(m_); nullM.append(dist_r(m_, Mk)); nullB.append(border_r(b_, Bk))
    M2, B2 = tm("k562", st, n)
    oth = [Lc[q][o:o + n, o:o + n] for q in ("trace_hct116_34_untreated_median_nm", "trace_hct116_34_auxin_median_nm") for o in range(len(Lc[q]) - n + 1)]
    out["LRN-D2"] = claim(dist_r(Ms, Mk), nullM, [pmc(dist_r(Ms, o), [dist_r(m_, o) for m_ in nm]) for o in oth], dist_r(Ms, M2)); out["LRN-E2"] = claim(border_r(Bs, Bk), nullB, border_r(Bs, Bk[::-1]), border_r(Bs, B2))
    Mu, Ma = Lc["trace_hct116_34_untreated_median_nm"], Lc["trace_hct116_34_auxin_median_nm"]; n = len(Mu); st = int(Lc["trace_hct116_34_untreated_start"]); Mh, Bh = tm("hct116", st, n); dobs = dist_r(Mh, Mu) - dist_r(Mh, Ma); null = []
    for _ in range(N_MC):
        m_, _b = tm("hct116", st, n, random=True, n_s=1000); null.append(dist_r(m_, Mu) - dist_r(m_, Ma))
    Mh2, _ = tm("hct116", st, n); M0, _ = tm("hct116", st, n, motors=False); rev = dist_r(Mh, Mu[::-1, ::-1]) - dist_r(Mh, Ma[::-1, ::-1]); pl = dist_r(Mh, Mh2) - dist_r(Mh, M0)
    res = dict(r_untreated=float(dist_r(Mh, Mu)), r_auxin=float(dist_r(Mh, Ma)), difference=float(dobs), p_mc=pmc(dobs, null), passed=bool(dobs >= 0.01 and pmc(dobs, null) < 0.05))
    res["controls"] = dict(negative_p_mc=pmc(rev, null), planted_p_mc=pmc(pl, null), ok=bool(pmc(rev, null) >= 0.05 and pmc(pl, null) < 0.05)); out["LRN-D3"] = res
    return out


# ---------------------------------------------------------------- step 1 + 2: fit and gate (DEV only)
def fit():
    t0 = time.time(); D = load(); rng = np.random.default_rng(SEED + 1); P, P0, kap = et.params(); Q = dict(R_=10, snaps=100, max_snaps=600); F = dict(fitted_on="DEV (odd autosomes)", seed=SEED + 1, lessons={}); half = (DEV[::2], DEV[1::2])
    # gene_mask
    G = gene_table(D); tracks, cv, cvz, path = mask_select(G, DEV); ev = []
    for tr, te in (half, half[::-1]):
        d = G["ok"] & np.isin(G["chrom"], tr); f = et.logit(mx(G, tracks)[d], G["on"][d]); e = G["ok"] & np.isin(G["chrom"], te) & (G["tpm0"] < 0.5); ev.append(woken_stat(G, f.decision_function(mx(G, tracks)), e, rng)[0])
    F["lessons"]["gene_mask"] = dict(tracks=tracks, path=path, dev_auc_mask=cv, dev_auc_zone=cvz, dev_woken_difference=float(np.mean(ev)), threshold=max(0.01, float(np.floor(50 * np.mean(ev)) / 100)),
                                     gate=bool(cv >= cvz + 0.02 and np.mean(ev) > 0)); print("gene_mask", F["lessons"]["gene_mask"], f"({time.time() - t0:.0f}s)", flush=True)
    # bases (DEV)
    bases = {k: f2.maps(D, k, DEV, P0, rng, **Q) for k in et.ZCELLS}; print("base maps", f"({time.time() - t0:.0f}s)", flush=True)
    # zone_scale: multiplier on K562, gate in the other cell types
    Mk = et.measured(D, "k562"); Xk = et.chan(D, "k562"); grid = {m: med(scores(zoned(D, bases["k562"], Xk, [x * m for x in kap], False), Mk)) for m in MULTS}; mult = max(grid, key=grid.get); old = med(scores(zoned(D, bases["k562"], Xk, kap, True), Mk)); oth = {}
    for k in et.OTHER4:
        M = et.measured(D, k); X = et.chan(D, k); oth[k] = paired(scores(zoned(D, bases[k], X, [x * mult for x in kap], False), M), scores(zoned(D, bases[k], X, kap, True), M))["median_gain"]
    F["lessons"]["zone_scale"] = dict(multiplier=mult, k562_grid={str(m): v for m, v in grid.items()}, k562_version3=old, dev_gain_other_cells=oth, gate=bool(sum(v > 0 for v in oth.values()) >= 3)); print("zone_scale", F["lessons"]["zone_scale"], f"({time.time() - t0:.0f}s)", flush=True)
    # motor_dose (HCT116 DEV regions, fresh maps)
    maps, whole, nomotor = advantage(D, DEV, rng, bases["hct116"], et.chan(D, "hct116"), kap, P); A = {c: adv_of(whole, nomotor, maps[c]) for c in maps}; ks = sorted(set.intersection(*(set(v) for v in A.values())))
    from scipy.stats import spearmanr
    mdn = {c: float(np.median([A[c][r] for r in ks])) for c in A}; rho = [spearmanr([0, 20, 40, 60, 180], [A[c][r] for c in ["auxin"] + ["back_" + t for t in WASH_T]])[0] for r in ks]
    d180 = float(np.median([A["back_180"][r] - A["auxin"][r] for r in ks])); F["lessons"]["motor_dose"] = dict(dev_advantage=mdn, dev_gain_180_vs_auxin=d180, dev_median_rho=float(np.median(rho)), threshold=max(0.1, float(np.floor(5 * np.median(rho)) / 10)), regions=len(ks), gate=bool(d180 >= 0.02))
    print("motor_dose", F["lessons"]["motor_dose"], f"({time.time() - t0:.0f}s)", flush=True)
    # chain3d_springs: k on DEV maps of K562 and HCT116
    rows = {}
    for k in ("k562", "hct116"):
        rg = f2.regs(D, k, DEV); snaps = {c: f2.simulate(D, k, c, P, rng, R_=10, snaps=100) for c in DEV if any(r[1] == c for r in rg)}; M = et.measured(D, k)
        rows[k] = {str(kz): med(scores(maps3d(D, k, DEV, P, rng, kap, kz, snaps=snaps, max_snaps=300), M)) for kz in (0.0,) + KZS}
        old3 = {}
        for r, c, b0 in rg:
            old3[r] = fs.chain3d(snaps[c][0], snaps[c][1], b0 * 5, b0 * 5 + NB * 5, 5, P["k_loop"], P["radius"], zone=f2.zone_z(D, k, c, b0 * BINBP, NB, BINBP, P["smooth"]), k_zone=P["k_zone"], max_snaps=300, rng=rng)[0]
        rows[k]["old"] = med(scores(old3, M))
    mean = lambda q: (rows["k562"][q] + rows["hct116"][q]) / 2; kz = max(KZS, key=lambda q: mean(str(q)))
    F["lessons"]["chain3d_springs"] = dict(spring=kz, dev_maps=rows, gate=bool(mean(str(kz)) >= mean("old") + 0.01 and all(rows[k][str(kz)] >= rows[k]["0.0"] for k in rows))); print("chain3d_springs", F["lessons"]["chain3d_springs"], f"({time.time() - t0:.0f}s)", flush=True)
    F["waiting"] = WAITING; os.makedirs(OUT, exist_ok=True); json.dump(F, open(FITJ, "w"), indent=1, default=float)
    print("gates:", {k: v["gate"] for k, v in F["lessons"].items()})


def open_lessons():
    F = json.load(open(FITJ))["lessons"]; return [k for k in LESSONS if F[k]["gate"] and not F[k].get("done")], F


# ---------------------------------------------------------------- steps 3 + 5: trial / confirm
def evaluate(dev, exam, rng):
    D = load(); P, P0, kap = et.params(); todo, F = open_lessons(); out = {}; bases = {}
    need = set(et.ZCELLS) if "zone_scale" in todo else ({"hct116"} if "motor_dose" in todo else set())
    for k in et.ZCELLS:
        if k in need:
            bases[k] = f2.maps(D, k, exam, P0, rng)
    if "gene_mask" in todo:
        out.update(mask_claims(D, dev, exam, rng, F["gene_mask"]))
    if "motor_dose" in todo:
        out.update(dose_claims(D, exam, rng, bases["hct116"], et.chan(D, "hct116"), kap, P, F["motor_dose"]["threshold"]))
    if "zone_scale" in todo:
        out.update(scale_claims(D, exam, rng, bases, kap, F["zone_scale"]["multiplier"]))
    if "chain3d_springs" in todo:
        out.update(chain_claims(D, exam, rng, P, kap, F["chain3d_springs"]["spring"]))
    for cid, v in out.items():
        ok = v["controls"]["ok"]; v["gate"] = dict(real=v["passed"], controls_ok=ok, verdict=("PASS" if v["passed"] else "FAIL") if ok else "VOID (controls)")
    return out


def pvalue(v):
    return float(v.get("sign_p", v.get("perm_p", v.get("p_mc", v.get("p_third_best", v.get("p_worst", 1.0))))))


def bh(ps):
    o = np.argsort(ps); q = np.empty(len(ps)); m = len(ps); run = 1.0
    for rank, i in enumerate(o[::-1]):
        run = min(run, ps[i] * m / (m - rank)); q[i] = run
    return q


def _read():
    return [json.loads(x) for x in open(LEDGER)] if os.path.exists(LEDGER) else []


def claim_text(cid):
    F = json.load(open(FITJ))["lessons"]; doc = __doc__.format(T_M2=F["gene_mask"]["threshold"], T_B2=F["motor_dose"]["threshold"], T_D1=T_D1, N_MC=100); t = doc.split("   " + cid)[1]
    for stop in ("\n   LRN-", "\n LESSON", "\n WAITING", "\n   (The microscope"):
        t = t.split(stop)[0]
    return t.strip()[:1500]


def declare():
    todo, F = open_lessons(); have = {r["id"] for r in _read() if r["op"] == "declare"}; new = []
    with open(LEDGER, "a") as f:
        for les in todo:
            for cid in LESSONS[les]:
                if cid in have:
                    continue
                f.write(json.dumps(dict(op="declare", id=cid, at=cbb.now(), code_sha=code_sha(), commit=gx._git("rev-parse", "HEAD").stdout.strip(), claim=claim_text(cid), lesson=les, fitted=F[les], trial=TRIAL), sort_keys=True, default=float) + "\n")
                new.append(cid)
    print("declared", new); return new


def test():
    todo, F = open_lessons(); claims = [c for les in todo for c in LESSONS[les]]
    if not TRIAL:
        head = gx._git("show", "HEAD:rem/atlas/cellbrain_ledger.jsonl").stdout
        dec = {json.loads(x)["id"]: json.loads(x) for x in head.splitlines() if x.strip() and json.loads(x)["op"] == "declare"}
        for cid in claims:
            if cid not in dec or dec[cid]["code_sha"] != code_sha():
                raise SystemExit(f"{cid}: not declared in HEAD, or the code changed since")
        if any(r["op"] == "result" and r["id"] in claims for r in _read()):
            raise SystemExit("this cycle was already tested")
    t0 = time.time(); out = evaluate(*((DEV[:6], DEV[6:]) if TRIAL else (DEV, EXAM)), np.random.default_rng(SEED))
    if TRIAL:
        for cid in claims:
            print(cid, "controls", "ok" if out[cid]["gate"]["controls_ok"] else "NOT ok", json.dumps(out[cid]["controls"]))
        print("trial ran on DEV chromosomes; outcomes not shown", f"({time.time() - t0:.0f}s)"); return {cid: bool(out[cid]["gate"]["controls_ok"]) for cid in claims}
    q = bh(np.array([pvalue(out[c]) for c in claims]))
    for c, x in zip(claims, q):
        out[c]["bh_q"] = float(x); out[c]["counts_for_learning"] = bool(out[c]["gate"]["verdict"] == "PASS" and x < 0.10)
    allr = json.load(open(TESTJ)) if os.path.exists(TESTJ) else {}; allr.update(out); json.dump(allr, open(TESTJ, "w"), indent=1, default=float)
    t = cbb.now(); src = {"name": "foldlearn", "code_sha": code_sha()}; inp = tuple(sorted(gx.USED))
    cbb.bank().add_many([Fact(f"CLAIM-{cid}", "foldlearn_test", out[cid], t[:10], t, "derived", src, inputs=inp) for cid in claims])
    with open(LEDGER, "a") as f:
        for cid in claims:
            f.write(json.dumps(dict(op="result", id=cid, at=cbb.now(), code_sha=code_sha(), inputs=sorted(gx.USED), **out[cid]), sort_keys=True, default=float) + "\n"); print(cid, out[cid]["gate"]["verdict"], "q", round(out[cid]["bh_q"], 4), flush=True)
    print(f"({time.time() - t0:.0f}s)")


# ---------------------------------------------------------------- step 6: write the weights (only what was confirmed)
USES0 = {"K562 maps": 3, "HCT116 maps": 3, "GM12878 / IMR-90 / HepG2 maps": 2, "K562 genes": 1, "microscope traces (chr21, DEV)": 2, "HCT116 wash-out maps": 0}      # before the learner (G21-G23)
LESSON_USES = {"gene_mask": ["K562 genes"], "motor_dose": ["HCT116 maps", "HCT116 wash-out maps"], "zone_scale": ["K562 maps", "HCT116 maps", "GM12878 / IMR-90 / HepG2 maps"],
               "chain3d_springs": ["K562 maps", "HCT116 maps", "microscope traces (chr21, DEV)"]}


def exam_uses(hist):
    u = dict(USES0)
    for c in hist["cycles"]:
        for les in c["learnt"] + [f["lesson"] for f in c["failed"] if f["stage"] == "confirm on EXAM"]:
            for k in LESSON_USES[les]:
                u[k] += 1
    return u


def block_of(les, T, P):
    if les == "gene_mask":
        m = T["LRN-M1"]; names = m["tracks"]
        return [dict(name="gene.mask", claims=LESSONS[les], names=names + ["bias"], values=[m["weights"][n] for n in names] + [m["bias"]],
                     how="learnt: logistic weights recorded in LRN-M1 (tracks standardised with gene.mask.scale); high = unmasked (the gene can be on / can wake up)"),
                dict(name="gene.mask.scale", claims=LESSONS[les], names=[f"{n}_{s}" for n in names for s in ("mean", "sd")], values=[x for n in names for x in m["scale"][n]], how="learnt: the DEV means and spreads recorded in LRN-M1")]
    if les == "motor_dose":
        b = T["LRN-B1"]["share_of_untreated"]
        return [dict(name="motor.dose", claims=LESSONS[les], names=["cohesin_destroyed_6h"] + [f"back_{t}_min" for t in WASH_T], values=[b["auxin"]] + [b["back_" + t] for t in WASH_T],
                     how="learnt: the motor part's advantage on each measured map as a share of its advantage in untreated cells, recorded in LRN-B1 (EXAM regions)")]
    if les == "zone_scale":
        z = T["LRN-Z1"]["strengths"]
        return [dict(name="zone.like_with_like", claims=LESSONS[les] + ["G23-Z2", "G23-Z3"], names=list(et.TRACKS) + ["smooth_bins_each_side", "rescale_in_window"], values=[z[k] for k in et.TRACKS] + [4, 0],
                     how=f"learnt: version 3 strengths x {T['LRN-Z1']['multiplier']} with the tracks centred in the window but not rescaled (LRN-Z1)")]
    return [dict(name="chain3d", claims=LESSONS[les] + ["G22-D1"], names=["motor_spring", "contact_radius", "like_spring"], values=[P["k_loop"], P["radius"], T["LRN-D1"]["spring"]],
                 how="learnt: springs between beads in proportion to how alike their tracks are (LRN-D1, D2, D3, E2); replaces the all-or-none zone spring")]


def write():
    T = json.load(open(TESTJ)); Fall = json.load(open(FITJ)); F = Fall["lessons"]; P, P0, kap = et.params(); hist = json.load(open(STATE)) if os.path.exists(STATE) else dict(cycles=[]); cyc = len(hist["cycles"]) + 1
    blocks = json.load(open(LEARNED))["blocks"] if os.path.exists(LEARNED) else []; learnt, failed = [], []
    for les in LESSONS:
        if F[les].get("done"):
            continue
        if not F[les]["gate"]:
            st = "trial on DEV" if F[les].get("closed") else "gate on DEV"; failed.append(dict(lesson=les, stage=st, why=F[les].get("closed", "the change did not help on DEV chromosomes it was not fitted on"))); F[les]["done"] = f"not taken to EXAM in cycle {cyc} ({st})"; continue
        bad = [c for c in LESSONS[les] if not T[c]["counts_for_learning"]]
        if bad:
            failed.append(dict(lesson=les, stage="confirm on EXAM", claims=bad, why="; ".join(f"{c} {T[c]['gate']['verdict']}" for c in bad))); F[les]["done"] = f"failed on EXAM in cycle {cyc}"; continue
        new = block_of(les, T, P); blocks = [b for b in blocks if b["name"] not in {x["name"] for x in new}] + new; learnt.append(les); F[les]["done"] = f"learnt in cycle {cyc}"
    json.dump(dict(blocks=blocks, through_cycle=cyc), open(LEARNED, "w"), indent=1, default=float); json.dump(Fall, open(FITJ, "w"), indent=1, default=float)
    fb = _load("foldbrain"); before = json.load(open(fb.WJSON))["entity"] if os.path.exists(fb.WJSON) else None; fb.build(); after = json.load(open(fb.WJSON))["entity"]
    hist["cycles"].append(dict(cycle=cyc, at=cbb.now(), learnt=learnt, failed=failed, waiting=WAITING, network_before=before, network_after=after, verdicts={c: T[c]["gate"]["verdict"] for les in learnt + [f["lesson"] for f in failed if f["stage"] == "confirm on EXAM"] for c in LESSONS[les]}))
    hist["exam_uses"] = exam_uses(hist); json.dump(hist, open(STATE, "w"), indent=1); print(f"\nlearnt: {learnt}\nnot learnt: {[f['lesson'] for f in failed]}\nwaiting: {list(WAITING)}\nnetwork {before} -> {after}")


def reopen(lesson, why):
    """a closed or failed lesson may run again only with a stated change of design."""
    Fall = json.load(open(FITJ)); L_ = Fall["lessons"][lesson]; L_.setdefault("history", []).append(dict(done=L_.pop("done", None), closed=L_.pop("closed", None))); L_.update(gate=True, reopened=why)
    json.dump(Fall, open(FITJ, "w"), indent=1, default=float); print(lesson, "reopened:", why)


def status():
    if not os.path.exists(STATE):
        print("no cycle finished yet"); return
    h = json.load(open(STATE))
    for c in h["cycles"]:
        print(f"cycle {c['cycle']} ({c['at'][:10]}): learnt {c['learnt']}; not learnt {[(f['lesson'], f['stage']) for f in c['failed']]}; network {c['network_before']} -> {c['network_after']}")
    print("waiting for data:", json.dumps(h["cycles"][-1]["waiting"], indent=1)); print("times each held-out set has been used:", json.dumps(h["exam_uses"], indent=1))


def close(lesson, why):
    """step 3 by hand: a lesson whose safety checks misbehaved in the trial is closed before anything is declared."""
    F = json.load(open(FITJ)); F["lessons"][lesson].update(gate=False, closed=why); json.dump(F, open(FITJ, "w"), indent=1, default=float); print(lesson, "closed:", why)


def cycle():
    """steps 1-6 in one go; the declaration is committed by the loop itself before the EXAM run."""
    global TRIAL
    fit(); TRIAL = True; okc = test(); TRIAL = False; F = json.load(open(FITJ))
    for les, cl in LESSONS.items():                         # a lesson whose safety checks misbehave on DEV is not taken to EXAM
        if F["lessons"][les]["gate"] and not all(okc.get(c, True) for c in cl):
            F["lessons"][les].update(gate=False, closed="a control of this lesson failed in the trial")
    json.dump(F, open(FITJ, "w"), indent=1, default=float)
    if declare():
        subprocess.run(["git", "-C", R(), "add", "rem/atlas/cellbrain_ledger.jsonl", os.path.relpath(FITJ, R())], check=True)
        subprocess.run(["git", "-C", R(), "commit", "-q", "-m", "Foldlearn: declarations of a learning cycle (written by the loop)"], check=True)
    test(); write()


if __name__ == "__main__":
    a = [x for x in sys.argv[1:] if x != "--trial"]
    {"fit": fit, "declare": declare, "test": test, "write": write, "status": status, "cycle": cycle, "close": lambda: close(a[1], a[2]), "reopen": lambda: reopen(a[1], a[2])}[a[0]]()

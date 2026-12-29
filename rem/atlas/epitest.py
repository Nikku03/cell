"""EPITEST (G23) -- the epigenetic layer: do the marks on histones and the methylation of DNA decide the zones, which genes
are masked, where the stop-sign protein can bind, and when DNA is copied?

Asked by the user: "we also have constant epigenetics influencing it. like methylation, demethylation and many more.
did we consider that too?" -> "we need to do this and also we need to consider the masking of genes and also how
protein and dna bind, where the dna splitting is prohibited or dna polymerase can't attach".
Data: EPI_ENCODE (epibank.py): six histone marks per 25 kb bin in K562, HCT116, GM12878, IMR-90, HepG2; methylation of
CpGs (WGBS) and replication timing (Repli-seq) in K562, GM12878, IMR-90, HepG2; methylation per bin in HCT116 (Blattler
et al. 2014); every clear CTCF motif of the genome. Plus the layers of G19-G22. Halves (house rule): DEV = odd autosomes
(all fitting, previews, trial), EXAM = even autosomes (scored once). Gain rule: one-sided sign test p < 0.05 AND median
gain >= +0.01. Map score as in G21 / G22.
VERSION 3 of the simulator = version 2 (G22) with its one-mark zone replaced by three 'like sticks with like' terms:
contact x exp(ka z_ac,i z_ac,j + ke z_me1,i z_me1,j + km z_meth,i z_meth,j), where z = the share of a 25 kb bin covered
by H3K27ac peaks, by H3K4me1 peaks, and the methylation level of its CpGs (each: running mean over 9 bins, standardised
within the cell type, then within the window). The three strengths are fitted ONCE on the DEV regions of K562 (result:
H3K27ac 0, H3K4me1 0.06, methylation 0.06 -- H3K4me1 carries the activity term) and used in every cell type with that
cell's own tracks; motors and stop signs are unchanged. The choice of tracks was made on
DEV (ledger note G23): blending all six histone marks and methylation into one zone value, or giving all seven their
own term, did not beat version 2; activity + methylation did, in the other cell types.

CLAIMS (declared before the EXAM run; thresholds set after the DEV preview; ids G23-*):
 MARKS AND METHYLATION SET THE ZONES
 G23-Z1 VERSION 3 DRAWS BETTER MAPS THAN VERSION 2 IN K562 (EXAM regions). PASS: gain rule on score(V3) - score(V2).
        Controls: V3 with its three tracks moved 20 Mb along the chromosome must not pass; planted (measured map
        replaced by the V3 map x log-normal noise SD 0.05) must pass.
 G23-Z2 AND IN THE OTHER CELL TYPES, WITH THE STRENGTHS FITTED IN K562 (GM12878, IMR-90, HepG2, HCT116). Per cell type: gain
        rule on score(V3) - score(V2) over EXAM regions. PASS: at least 3 of the 4.
        Controls (per cell type, same count rule): tracks moved 20 Mb must not pass; planted must pass.
 G23-Z3 THE METHYLATION TERM ADDS (all five cell types). Per cell type: gain rule on score(V3) - score(V3 with the
        methylation strength set to 0). PASS: at least 3 of the 5.
        Controls (same count rule): the methylation track moved 20 Mb must not pass; planted must pass.
 G23-Z4 DESTROY THE MOTOR, AGAIN (HCT116 RAD21 degron): each simulator matches its own cell best, with version 3. Whole V3
        and V3 without motors (zones only; HCT116 methylation from Blattler 2014) against the untreated map and the map
        without cohesin (thinned to equal depth). PASS: gain rule on score(whole, untreated) - score(no motors, untreated) AND on
        score(no motors, no cohesin) - score(whole, no cohesin).   (G22-B2 failed on the second half.)
        Controls: another region's measured maps must not pass; planted maps must pass.
 G23-Z5 DESTROY THE STOP SIGNS, AGAIN (HCT116 CTCF degron): as Z4 with 'no stop signs'.   (G22-B1 failed likewise.)
 LOOPS WITHOUT STOP SIGNS
 G23-L1 LOOPS WITH NO CLEAR STOP SIGN JOIN LIKE WITH LIKE (K562 loops with no bound clear CTCF motif at either end). Score of
        a loop = the larger of [min over its two anchors of the share covered by H3K27ac] and the same for H3K27me3
        (anchor +- 5 kb). Against the same windows moved 100 kb left, and right: AUC per chromosome (ties half).
        PASS: gain rule on AUC - 0.5 over the 11 EXAM chromosomes.
        Controls: the loops moved to random places of their chromosome must not pass; planted (0.2 added to the score
        of a random fifth of the loops) must pass.
 MASKED GENES   (promoter = TSS +- 500 bp; K562 at 0 h; genes on DEV / EXAM chromosomes)
 G23-M1 THE MASK ON THE PROMOTER SAYS MORE ABOUT ON / OFF THAN THE ZONE DOES. On = TPM >= 1. Logistic models fitted on DEV
        genes: mask (promoter methylation, H3K27me3 over the promoter, H3K9me3 over the promoter) against zone (measured
        zone value of the gene's bin). PASS: gain rule on AUC(mask) - AUC(zone) over the 11 EXAM chromosomes.
        Controls: mask features shuffled among genes must not pass; planted (on = promoter methylation < 0.5) must pass.
 G23-M2 A MASKED GENE DOES NOT WAKE UP WHEN THE CELL GETS A SIGNAL (72 h of PMA). Genes off at 0 h (mean TPM < 0.5). Masked =
        promoter methylation >= 0.5, or H3K27me3 or H3K9me3 over the promoter. Unmasked = methylation < 0.2 and neither
        mark. Woken = mean TPM >= 1 at 72 h. PASS: share woken (unmasked) - share woken (masked) >= {T_M2} on EXAM genes
        AND label-permutation p < 0.05 (2,000 permutations).
        Controls: labels shuffled must not pass; planted (a fifth of the unmasked off genes forced awake) must pass.
 HOW PROTEIN AND DNA BIND   (the stop-sign protein CTCF; every clear motif of the genome is a possible site)
 G23-P1 METHYLATION ON THE MOTIF GOES WITH AN EMPTY SITE (K562). Sites with measured methylation (>= 5 reads on CpGs in the
        motif +- 20 bp). Bound = the motif lies in a CTCF peak. Logistic models fitted on DEV sites: motif score alone
        against motif score + methylation. PASS: gain rule on the AUC difference over the 11 EXAM chromosomes.
        Controls: methylation shuffled among sites must not pass; planted (bound drawn from methylation) must pass.
 G23-P2 A SITE THAT IS BOUND IN ONE CELL TYPE AND EMPTY IN ANOTHER IS MORE METHYLATED WHERE IT IS EMPTY (K562, GM12878,
        IMR-90, HepG2; all pairs). d = methylation in the cell where it is empty - methylation where it is bound.
        PASS: gain rule on the mean d per EXAM chromosome.
        Controls: 'bound' and 'empty' swapped at random per site must not pass; planted (0.2 added) must pass.
 G23-P3 THE SIMULATOR CAN RUN WITHOUT MEASURING THE PROTEIN (K562). Stop signs chosen from DNA sequence + marks: a logistic
        model (motif score, methylation, openness = ATAC signal at the site; fitted on DEV sites) ranks all motifs of a
        chromosome; the top share (the share bound on DEV) become stop signs, strength = rank. PASS: gain rule on
        score(V3 with these signs) - score(V3 with no stop signs) over EXAM regions AND these signs keep >= {T_P3} of the
        gain that the measured strong stop signs give (medians).
        Controls: the same number of signs drawn at random from the motifs must not pass; planted must pass.
 WHERE AND WHEN DNA IS COPIED   (replication timing per 100 kb, high = copied early)
 G23-R1 THE OPEN ZONE IS COPIED FIRST (K562). Per EXAM chromosome: Spearman r between the measured zone value and
        replication timing. PASS: median r >= {T_R1} AND gain rule on r(zone) - r(number of genes in the bin).
        Controls: zone values moved 100 bins must not pass; planted (timing = zone + noise of the same SD) must pass.
 G23-R2 THE MARKS SAY WHEN DNA IS COPIED, IN OTHER CELL TYPES TOO. A ridge regression from the 7 marks (100 kb bins) to
        replication timing, fitted on the DEV chromosomes of K562, applied to GM12878, IMR-90 and HepG2 with their own
        marks. Per cell type: median r over EXAM chromosomes >= {T_R2} AND gain rule on r - r(number of genes). PASS: all 3.
        Controls: the marks moved 100 bins must not pass; planted must pass.
 REPORTED: the fitted strengths; P3 with signs chosen by motif score alone, and marks against sequence alone; how well a ridge regression from all marks predicts the large zones (first eigenvector)
        of K562 on EXAM chromosomes, with and without methylation; zones-only scores; AUCs per mark for L1;
        on-share by mask inside the open zone; looped off genes whose switch gained activity (woken, by mask); bound
        share by methylation level; binding AUCs with openness; scores with measured signs and with none.
NOT: methylation and binding are measured in the same cells at one time, so 'goes with' is not 'causes' (a bound
protein also keeps its site unmethylated); no methylation data for HCT116; demethylation over time is not measured here
(no time course of WGBS); replication timing is a 1D summary, origins are not located; the zone strengths come from one
cell type; cancer or immortalised cell lines except IMR-90.

Run: python3 -I rem/atlas/epitest.py fit | preview | declare | test [--trial]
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
TRIAL = "--trial" in sys.argv
T_M2, T_P3, T_R1, T_R2 = 0.02, 0.5, 0.6, 0.6          # set after the DEV preview (DEV values 0.044; 0.76; 0.83; 0.82-0.88), before declaring


def _load(name):
    argv = sys.argv; sys.argv = [sys.argv[0]]
    s = importlib.util.spec_from_file_location(name, os.path.join(HERE, name + ".py")); m = importlib.util.module_from_spec(s); s.loader.exec_module(m)
    sys.argv = argv; return m


f2 = _load("foldsim2test")
ft, fs, lt, ld, gx, cbb, Fact, gain, spearman = f2.ft, f2.fs, f2.lt, f2.ld, f2.gx, f2.cbb, f2.Fact, f2.gain, f2.spearman
scores, paired, planted, rotated, ctl, med, thin, broken = f2.scores, f2.paired, f2.planted, f2.rotated, f2.ctl, f2.med, f2.thin, f2.broken
LEDGER = gx.LEDGER
OUT = R("outputs", "foldsim")
FIT3 = os.path.join(OUT, "fit3.json")
CLAIMS = ["G23-Z1", "G23-Z2", "G23-Z3", "G23-Z4", "G23-Z5", "G23-L1", "G23-M1", "G23-M2", "G23-P1", "G23-P2", "G23-P3", "G23-R1", "G23-R2"]
LAYERS = f2.LAYERS + ["EPI_ENCODE"]
SEED = 20261205
DEV, EXAM, NB, SITE, WIN, BINBP = f2.DEV, f2.EXAM, f2.NB, f2.SITE, f2.WIN, f2.BINBP
AUTO = [str(c) for c in range(1, 23)]
SM, SHIFT = 4, 800                                    # running mean over +-4 bins; control shift of 800 bins (20 Mb)
WG = ("k562", "gm12878", "imr90", "hepg2")            # cell types with methylation and replication timing
OTHER4 = ("gm12878", "imr90", "hepg2", "hct116")
ZCELLS = ("k562",) + OTHER4
TRACKS = ("H3K27ac", "H3K4me1", "methylation")
GRID3 = (0.0, 0.03, 0.06, 0.12, 0.25)


def code_sha():
    h = hashlib.sha256()
    for f in ("epitest.py", "foldsim2test.py", "foldsimtest.py", "foldsim.py", "loopcodetest.py", "loopdyntest.py"):
        h.update(open(os.path.join(HERE, f), "rb").read())
    for f in (FIT3, f2.FIT2, ft.FIT):
        h.update(open(f, "rb").read())
    for n in LAYERS:
        h.update(cbb.bank().facts(f"LAYER-{n}", "layer")[-1].value["sha256"].encode())
    return h.hexdigest()[:16]


# ---------------------------------------------------------------- helpers
def perchrom(bc):
    return {c: np.nonzero(bc == c)[0] for c in AUTO}


def smooth_z(V, ix):
    """running mean over +-SM bins within each chromosome, then standardised over all bins. V: (bins,) or (bins, k)."""
    V = np.asarray(V, float); V2 = V.reshape(len(V), -1).copy(); k = np.ones(2 * SM + 1) / (2 * SM + 1)
    for i in ix.values():
        for j in range(V2.shape[1]):
            V2[i, j] = np.convolve(V2[i, j], k, "same")
    V2 = (V2 - V2.mean(0)) / (V2.std(0) + 1e-9); return V2.reshape(V.shape)


def rollc(v, ix, n):
    out = np.array(v, copy=True)
    for i in ix.values():
        out[i] = np.roll(v[i], n, axis=0)
    return out


class Cum:
    """merged intervals per chromosome with a running total: share of any window that the intervals cover."""
    def __init__(self, ch, st, en):
        self.d = {}
        for c in np.unique(ch):
            m = ch == c; s, e = st[m], en[m]; o = np.argsort(s); s, e = s[o], np.maximum.accumulate(e[o]); new = np.r_[True, s[1:] > e[:-1]]
            s0 = s[new]; e0 = np.r_[e[np.nonzero(new)[0][1:] - 1], e[-1]]; self.d[c] = (s0, e0, np.r_[0, np.cumsum(e0 - s0)])

    def upto(self, c, x):
        if c not in self.d:
            return np.zeros(len(x))
        s0, e0, cs = self.d[c]; i = np.searchsorted(s0, x, side="right") - 1; j = np.maximum(i, 0)
        return np.where(i >= 0, cs[j] + np.minimum(x, e0[j]) - s0[j], 0.0)

    def frac(self, c, a, b):
        a, b = np.asarray(a, np.int64), np.asarray(b, np.int64); return (self.upto(c, b) - self.upto(c, a)) / np.maximum(b - a, 1)

    def frac_all(self, ch, a, b):
        out = np.zeros(len(ch))
        for c in np.unique(ch):
            m = ch == c; out[m] = self.frac(c, a[m], b[m])
        return out

    def find(self, ch, x):
        """index (within the chromosome's merged intervals) holding point x, or -1; as one array over all chromosomes."""
        out = np.full(len(ch), False)
        for c in np.unique(ch):
            if c in self.d:
                m = ch == c; s0, e0, _ = self.d[c]; i = np.searchsorted(s0, x[m], side="right") - 1; out[m] = (i >= 0) & (x[m] < e0[np.maximum(i, 0)])
        return out


def auc(y, s):
    from sklearn.metrics import roc_auc_score
    return float(roc_auc_score(y, s)) if 0 < y.sum() < len(y) else 0.5


def logit(X, y):
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    return make_pipeline(StandardScaler(), LogisticRegression(max_iter=500)).fit(X, y)


def chrom_gain(a, b, exam, thr=None):
    """a, b: {chromosome: value}. Gain rule on a - b over the chromosomes (and median of a >= thr)."""
    x = np.array([a[c] for c in exam]); y = np.array([b[c] for c in exam]); ok, p, md, n = gain(x - y)
    return dict(median=float(np.median(x)), median_comparison=float(np.median(y)), sign_p=p, median_gain=md, chromosomes=n, passed=bool(ok and (thr is None or np.median(x) >= thr)))


# ---------------------------------------------------------------- data
def load():
    D = f2.load(); EP = np.load(os.path.join(cbb.LAY, "epi_encode.npz")); gx.USED.update(LAYERS); A, Z = D["A"], D["Z"]
    bc, bs = EP["bin_chrom"], EP["bin_start"]; ix = perchrom(bc); D.update(EP=EP, bc=bc, bs=bs, ix=ix, boff={c: int(ix[c][0]) for c in AUTO})
    k100 = {(c, int(s)): i for i, (c, s) in enumerate(zip(A["bin_chrom"], A["bin_start"]))}; D["i100"] = np.array([k100.get((c, int(s) // 100000 * 100000), -1) for c, s in zip(bc, bs)])
    e1 = Z["e1"][:, 0].astype(float); D["e1_100"] = e1; D["e1_25"] = np.where(D["i100"] >= 0, e1[np.maximum(D["i100"], 0)], np.nan)
    X6, XM = {}, {}
    for k in ("k562", "hct116", "gm12878", "imr90", "hepg2"):
        X6[k] = smooth_z(EP[f"cov_{k}"], ix)
        if f"wgbs_{k}_bin_reads" in EP.files:
            r = EP[f"wgbs_{k}_bin_reads"].astype(float); m = np.where(r > 0, EP[f"wgbs_{k}_bin_meth"] / np.maximum(r, 1), np.nan); XM[k] = np.where(np.isfinite(m), m, np.nanmean(m))
    D.update(X6=X6, XM=XM, marks=[str(m) for m in EP["mark_names"]])
    D["pk"] = {m: Cum(EP[f"peaks_k562_{m}_chrom"], EP[f"peaks_k562_{m}_start"], EP[f"peaks_k562_{m}_stop"]) for m in D["marks"]}
    return D


def x7(D, k, shift_meth=0):
    xm = D["XM"][k] if not shift_meth else rollc(D["XM"][k], D["ix"], shift_meth); return np.c_[D["X6"][k], smooth_z(xm, D["ix"])]


def recipes(D, dev):
    """the mark-to-zone recipes, fitted on the DEV chromosomes of K562: 6 marks, and 6 marks + methylation."""
    from sklearn.linear_model import Ridge
    d = np.isin(D["bc"], dev) & np.isfinite(D["e1_25"]); y = D["e1_25"][d]
    return dict(r6=Ridge(alpha=1.0).fit(D["X6"]["k562"][d], y), r7=Ridge(alpha=1.0).fit(x7(D, "k562")[d], y))


def chan(D, k, shift=0, shift_meth=0):
    """the three tracks of version 3 per 25 kb bin: H3K27ac cover, H3K4me1 cover, methylation (smoothed, standardised)."""
    xm = rollc(D["XM"][k], D["ix"], shift_meth) if shift_meth else D["XM"][k]; X = np.c_[D["X6"][k][:, 0], D["X6"][k][:, 1], smooth_z(xm, D["ix"])]
    return rollc(X, D["ix"], shift) if shift else X


def zf3(D, r, X, kap):
    c, b0 = D["reg"][r]; Z = X[D["boff"][c] + b0:D["boff"][c] + b0 + NB]; Z = (Z - Z.mean(0)) / (Z.std(0) + 1e-9); return np.exp((Z * np.asarray(kap)) @ Z.T)


def with_zone(D, base, X, kap):
    return {r: M * zf3(D, r, X, kap) for r, M in base.items()}


def params():
    P, P1 = f2.params(); return P, dict(P, kappa=0.0), [float(x) for x in json.load(open(FIT3))["kap"]]


def measured(D, k):
    return D["FK"]["maps"] if k == "k562" else (D["FH"]["maps_untreated"] if k == "hct116" else D["E"][f"maps_{k}"])


# ---------------------------------------------------------------- zones (Z1 - Z5)
def zone_claims(D, dev, exam, rng, P, P0, kap):
    out, rep, base, X = {}, {}, {}, {}; count = lambda v: int(sum(v)); nom = [kap[0], kap[1], 0.0]
    v2 = lambda k: {r: M * f2.zfac(D, k, r, P) for r, M in base[k].items()}
    for k in ZCELLS:
        base[k] = f2.maps(D, k, exam, P0, rng); X[k] = chan(D, k)
    # Z1
    M = measured(D, "k562"); m2, m3 = v2("k562"), with_zone(D, base["k562"], X["k562"], kap); s2, s3 = scores(m2, M), scores(m3, M)
    z1 = paired(s3, s2); z1.update(median_v2=z1.pop("median_comparison"), median_v3=z1.pop("median_score"), median_v3_zones_alone=med(scores({r: f2.plain(P) * zf3(D, r, X["k562"], kap) for r in m3}, M)))
    pl = planted(m3, rng); out["G23-Z1"] = ctl(z1, paired(scores(with_zone(D, base["k562"], chan(D, "k562", shift=SHIFT), kap), M), s2)["passed"], paired(scores(m3, pl), scores(m2, pl))["passed"])
    # Z2
    cells, neg, plc = {}, [], []
    for k in OTHER4:
        M = measured(D, k); m2, m3 = v2(k), with_zone(D, base[k], X[k], kap); s2, s3 = scores(m2, M), scores(m3, M); r = paired(s3, s2)
        r.update(median_v2=r.pop("median_comparison"), median_v3=r.pop("median_score")); cells[k] = r; pl = planted(m3, rng)
        neg.append(paired(scores(with_zone(D, base[k], chan(D, k, shift=SHIFT), kap), M), s2)["passed"]); plc.append(paired(scores(m3, pl), scores(m2, pl))["passed"])
    out["G23-Z2"] = ctl(dict(cells=cells, cells_passed=count(c["passed"] for c in cells.values()), passed=bool(count(c["passed"] for c in cells.values()) >= 3)), count(neg) >= 3, count(plc) >= 3)
    # Z3
    cells, neg, plc = {}, [], []
    for k in ZCELLS:
        M = measured(D, k); m7, m6 = with_zone(D, base[k], X[k], kap), with_zone(D, base[k], X[k], nom); s7, s6 = scores(m7, M), scores(m6, M)
        r = paired(s7, s6); r.update(median_without=r.pop("median_comparison"), median_with=r.pop("median_score")); cells[k] = r; pl = planted(m7, rng)
        neg.append(paired(scores(with_zone(D, base[k], chan(D, k, shift_meth=SHIFT), kap), M), s6)["passed"]); plc.append(paired(scores(m7, pl), scores(m6, pl))["passed"])
    out["G23-Z3"] = ctl(dict(cells=cells, cells_passed=count(c["passed"] for c in cells.values()), passed=bool(count(c["passed"] for c in cells.values()) >= 3)), count(neg) >= 3, count(plc) >= 3)
    # Z4, Z5 (HCT116)
    FH, E = D["FH"], D["E"]; Xh = X["hct116"]; whole3 = with_zone(D, base["hct116"], Xh, kap)
    eq = lambda U, A: ({k: thin(U[k], min(float(U[k].sum()), float(A[k].sum())), rng) for k in whole3}, {k: thin(A[k], min(float(U[k].sum()), float(A[k].sum())), rng) for k in whole3})
    nomotor = {k: f2.plain(P) * zf3(D, k, Xh, kap) for k in whole3}; out["G23-Z4"], _ = broken(whole3, nomotor, *eq(FH["maps_untreated"], FH["maps_auxin"]), rng)
    nosign = with_zone(D, f2.maps(D, "hct116", exam, dict(P0, c=0.0, w=0.0), rng), Xh, kap); out["G23-Z5"], _ = broken(whole3, nosign, *eq(E["maps_hct116_ctcf_untreated"], E["maps_hct116_ctcf_auxin"]), rng)
    rec = recipes(D, dev); d = np.isin(D["bc"], exam) & np.isfinite(D["e1_25"]); rep["strengths"] = dict(zip(TRACKS, kap))
    rep["big_zones_from_marks_r_k562"] = dict(six_marks=spearman(rec["r6"].predict(D["X6"]["k562"])[d], D["e1_25"][d]), six_marks_and_methylation=spearman(rec["r7"].predict(x7(D, "k562"))[d], D["e1_25"][d]),
                                              h3k27ac_alone=spearman(D["X6"]["k562"][d, 0], D["e1_25"][d]), methylation_alone=spearman(smooth_z(D["XM"]["k562"], D["ix"])[d], D["e1_25"][d]))
    return out, rep, X["k562"]


# ---------------------------------------------------------------- loops without stop signs (L1)
def l1(D, exam, rng):
    L, S = D["L"], D["S"]; LS = {k: (len(le), len(ri)) for k, le, ri in lt.loop_sites(S, L, exam)}; pk = D["pk"]

    def stat(a0, a1, b0, b1, chrom, plant=None):
        res = {}; parts = {m: [] for m in ("H3K27ac", "H3K27me3", "both")}
        for c in exam:
            k = np.nonzero(chrom == c)[0]
            def sc(sh):
                f = lambda m, x0, x1: pk[m].frac(c, x0[k] - WIN + sh, x1[k] + WIN + sh); ac = np.minimum(f("H3K27ac", a0, a1), f("H3K27ac", b0, b1)); me = np.minimum(f("H3K27me3", a0, a1), f("H3K27me3", b0, b1))
                return ac, me, np.maximum(ac, me)
            o, l_, r_ = sc(0), sc(-100000), sc(100000)
            for j, m in enumerate(("H3K27ac", "H3K27me3", "both")):
                x = o[j] + (plant[k] if plant is not None and m == "both" else 0); parts[m].append(f2.auc_of(x, l_[j], r_[j]))
            res[c] = float(parts["both"][-1].mean()) if len(k) else 0.5
        return res, {m: float(np.concatenate(v).mean()) for m, v in parts.items()}
    bare = np.array([LS.get(i, (1, 1)) == (0, 0) for i in range(len(L["chrom"]))]); sel = lambda m: (L["a0"][m], L["a1"][m], L["b0"][m], L["b1"][m], L["chrom"][m])
    res, allm = stat(*sel(bare)); half = {c: 0.5 for c in exam}; g = chrom_gain(res, half, exam); withs = np.array([i in LS and LS[i] != (0, 0) for i in range(len(L["chrom"]))])
    out = dict(loops=int(bare.sum()), auc=g["median"], sign_p=g["sign_p"], median_gain=g["median_gain"], auc_by_mark=allm, auc_loops_with_stop_signs=stat(*sel(withs))[1], passed=g["passed"])
    a0, a1, b0, b1, ch = sel(bare); mv = np.array([rng.integers(-int(a0[i]) + 200000, D["len"][ch[i]] - int(b1[i]) - 200000) for i in range(len(a0))])
    neg = chrom_gain(stat(a0 + mv, a1 + mv, b0 + mv, b1 + mv, ch)[0], half, exam)["passed"]; pl = chrom_gain(stat(a0, a1, b0, b1, ch, plant=0.2 * (rng.random(len(a0)) < 0.2))[0], half, exam)["passed"]
    return ctl(out, neg, pl)


# ---------------------------------------------------------------- masked genes (M1, M2)
def genes(D):
    Z, EP = D["Z"], D["EP"]; ch = Z["chrom"].astype(str); tss = Z["tss"].astype(np.int64); cols = [str(c) for c in Z["rna_cols"]]; tp = lambda t: Z["tpm"][:, [c.split("_")[0] == t for c in cols]].mean(1)
    reads = EP["wgbs_k562_prom_reads"].astype(float); meth = np.where(reads >= 10, EP["wgbs_k562_prom_meth"] / np.maximum(reads, 1), np.nan); ok = np.isin(ch, AUTO)
    k27 = D["pk"]["H3K27me3"].frac_all(ch, tss - 500, tss + 500) > 0; k9 = D["pk"]["H3K9me3"].frac_all(ch, tss - 500, tss + 500) > 0
    key = {(c, int(s)): i for i, (c, s) in enumerate(zip(D["A"]["bin_chrom"], D["A"]["bin_start"]))}; b = np.array([key.get((c, int(t) // 100000 * 100000), -1) for c, t in zip(ch, tss)])
    zone = np.where(b >= 0, D["e1_100"][np.maximum(b, 0)], np.nan)
    return dict(chrom=ch, tss=tss, tpm0=tp("0"), tpm72=tp("4320"), meth=meth, k27=k27, k9=k9, zone=zone, ok=ok & np.isfinite(meth) & np.isfinite(zone), bin=b)


def m1(D, dev, exam, rng):
    G = genes(D); ok = G["ok"]; on = G["tpm0"] >= 1; Xm = np.c_[G["meth"], G["k27"], G["k9"]].astype(float); Xz = G["zone"][:, None]

    def run(Xm, on):
        d = ok & np.isin(G["chrom"], dev); fm, fz = logit(Xm[d], on[d]), logit(Xz[d], on[d]); am, az = {}, {}
        for c in exam:
            m = ok & (G["chrom"] == c); am[c] = auc(on[m], fm.predict_proba(Xm[m])[:, 1]); az[c] = auc(on[m], fz.predict_proba(Xz[m])[:, 1])
        return chrom_gain(am, az, exam)
    g = run(Xm, on); e = ok & np.isin(G["chrom"], exam); opn = e & (G["zone"] > 0); masked = (G["meth"] >= 0.5) | G["k27"] | G["k9"]; unm = (G["meth"] < 0.2) & ~G["k27"] & ~G["k9"]
    out = dict(genes=int(e.sum()), auc_mask=g["median"], auc_zone=g["median_comparison"], sign_p=g["sign_p"], median_gain=g["median_gain"], passed=g["passed"],
               on_share_in_open_zone=dict(masked=float(on[opn & masked].mean()), unmasked=float(on[opn & unm].mean()), n_masked=int((opn & masked).sum()), n_unmasked=int((opn & unm).sum())),
               on_share_in_closed_zone=dict(masked=float(on[e & (G["zone"] <= 0) & masked].mean()), unmasked=float(on[e & (G["zone"] <= 0) & unm].mean())))
    Xp = Xm.copy(); Xp[ok] = Xm[ok][rng.permutation(int(ok.sum()))]; return ctl(out, run(Xp, on)["passed"], run(Xm, np.where(np.isfinite(G["meth"]), G["meth"] < 0.5, False))["passed"])


def m2(D, exam, rng):
    G = genes(D); H = D["H"]; L = D["L"]; e = G["ok"] & np.isin(G["chrom"], exam) & (G["tpm0"] < 0.5); woke = G["tpm72"] >= 1
    masked = e & ((G["meth"] >= 0.5) | G["k27"] | G["k9"]); unm = e & (G["meth"] < 0.2) & ~G["k27"] & ~G["k9"]; lab = np.r_[np.ones(int(unm.sum()), bool), np.zeros(int(masked.sum()), bool)]

    def run(w, lab):
        st = float(w[lab].mean() - w[~lab].mean()); null = np.array([(lambda q: w[q].mean() - w[~q].mean())(rng.permutation(lab)) for _ in range(2000)]); p = float((1 + (null >= st).sum()) / 2001)
        return st, p, bool(st >= T_M2 and p < 0.05)
    w = np.r_[woke[unm], woke[masked]]; st, p, ok = run(w, lab)
    out = dict(off_genes=int(e.sum()), unmasked=int(unm.sum()), masked=int(masked.sum()), woken_unmasked=float(woke[unm].mean()), woken_masked=float(woke[masked].mean()), difference=st, perm_p=p, passed=ok)
    # reported: off genes looped to a switch whose activity rose (H3K27ac log2 change > 0.5 between 0 and 72 h)
    gi = np.nonzero(masked | unm)[0]; hit = np.zeros(len(G["chrom"]), bool)
    for side, oth in ((("a0", "a1"), ("b0", "b1")), (("b0", "b1"), ("a0", "a1"))):
        Wd = H.window(L["chrom"], L[oth[0]] - WIN, L[oth[1]] + WIN)[0]; ch = np.mean([Wd[:, H.col(ld.T72, k)] for k in (0, 1)], 0) - np.mean([Wd[:, H.col(ld.T0, k)] for k in (0, 1)], 0)
        for i in gi:
            m = (L["chrom"] == G["chrom"][i]) & (L[side[0]] - WIN <= G["tss"][i]) & (G["tss"][i] <= L[side[1]] + WIN)
            if m.any() and ch[m].max() > 0.5:
                hit[i] = True
    out["looped_to_a_rising_switch"] = dict(unmasked=int((hit & unm).sum()), woken_unmasked=float(woke[hit & unm].mean()) if (hit & unm).any() else None,
                                            masked=int((hit & masked).sum()), woken_masked=float(woke[hit & masked].mean()) if (hit & masked).any() else None)
    wp = w.copy(); wp[lab] |= rng.random(int(lab.sum())) < 0.2
    return ctl(out, run(w, rng.permutation(lab))[2], run(wp, lab)[2])


# ---------------------------------------------------------------- protein-DNA binding (P1 - P3)
def sites(D):
    EP, A, E = D["EP"], D["A"], D["E"]; ch = EP["motif_chrom"].astype(str); pos = EP["motif_pos"].astype(np.int64) + 9; S = dict(chrom=ch, pos=pos, strand=EP["motif_strand"].astype(int), score=EP["motif_score"].astype(float))
    pk = dict(k562=Cum(A["ctcf_chrom"].astype(str), A["ctcf_start"].astype(np.int64), A["ctcf_stop"].astype(np.int64)))
    for k in ("gm12878", "imr90", "hepg2"):
        pk[k] = Cum(E[f"ctcf_{k}_chrom"].astype(str), E[f"ctcf_{k}_start"].astype(np.int64), E[f"ctcf_{k}_stop"].astype(np.int64))
    for k in WG:
        r = EP[f"wgbs_{k}_motif_reads"].astype(float); S["meth_" + k] = np.where(r >= 5, EP[f"wgbs_{k}_motif_meth"] / np.maximum(r, 1), np.nan); S["bound_" + k] = pk[k].find(ch, pos)
    t0 = np.array([c.split("_")[0] == "0" for c in A["atac_cols"]]); cnt = np.nan_to_num(A["atac_counts"][:, t0]).mean(1); opn = np.zeros(len(pos)); ac, as_, ae = A["atac_chrom"].astype(str), A["atac_start"], A["atac_stop"]
    for c in AUTO:
        m = np.nonzero(ch == c)[0]; a = np.nonzero(ac == c)[0]; o = np.argsort(as_[a]); a = a[o]; i = np.searchsorted(as_[a], pos[m], side="right") - 1; ok = (i >= 0) & (pos[m] < ae[a][np.maximum(i, 0)])
        opn[m[ok]] = np.log2(1 + cnt[a][i[ok]])
    S["open"] = opn; return S


def p1(S, dev, exam, rng):
    ok = np.isfinite(S["meth_k562"]); y = S["bound_k562"]; X0 = S["score"][:, None]

    def run(meth, y):
        X1 = np.c_[S["score"], meth]; d = ok & np.isin(S["chrom"], dev); f0, f1 = logit(X0[d], y[d]), logit(X1[d], y[d]); a0, a1 = {}, {}
        for c in exam:
            m = ok & (S["chrom"] == c); a0[c] = auc(y[m], f0.predict_proba(X0[m])[:, 1]); a1[c] = auc(y[m], f1.predict_proba(X1[m])[:, 1])
        return chrom_gain(a1, a0, exam)
    g = run(S["meth_k562"], y); e = ok & np.isin(S["chrom"], exam); me = S["meth_k562"]; sh = lambda m: float(y[e & m].mean()) if (e & m).any() else None
    out = dict(sites=int(e.sum()), sites_all=int(np.isin(S["chrom"], exam).sum()), bound=int(y[e].sum()), auc_score=g["median_comparison"], auc_score_methylation=g["median"], sign_p=g["sign_p"], median_gain=g["median_gain"],
               bound_share=dict(unmethylated=sh(me < 0.2), partly=sh((me >= 0.2) & (me <= 0.8)), methylated=sh(me > 0.8)), n=dict(unmethylated=int((e & (me < 0.2)).sum()), methylated=int((e & (me > 0.8)).sum())), passed=g["passed"])
    mp = np.where(ok, 0.0, np.nan); mp[ok] = rng.permutation(me[ok]); ypl = ok & (rng.random(len(y)) < 1 / (1 + np.exp(6 * (np.nan_to_num(me) - 0.5))) * 0.3)
    return ctl(out, run(mp, y)["passed"], run(me, ypl)["passed"])


def p2(S, exam, rng):
    def run(flip=None, add=0.0):
        tot = {c: [] for c in exam}; pairs = {}
        for i, a in enumerate(WG):
            for b in WG[i + 1:]:
                m = np.isin(S["chrom"], exam) & np.isfinite(S["meth_" + a]) & np.isfinite(S["meth_" + b]) & (S["bound_" + a] != S["bound_" + b])
                d = np.where(S["bound_" + a][m], S["meth_" + b][m] - S["meth_" + a][m], S["meth_" + a][m] - S["meth_" + b][m]) + add
                if flip is not None:
                    d = d * np.where(flip.random(len(d)) < 0.5, 1, -1)
                pairs[f"{a}-{b}"] = dict(sites=int(m.sum()), mean_d=float(d.mean()), share_d_above_0_2=float((d > 0.2).mean()))
                for c in exam:
                    tot[c].append(d[S["chrom"][m] == c])
        return chrom_gain({c: float(np.concatenate(v).mean()) for c, v in tot.items()}, {c: 0.0 for c in exam}, exam), pairs
    g, pairs = run()
    return ctl(dict(mean_d=g["median"], sign_p=g["sign_p"], median_gain=g["median_gain"], pairs=pairs, passed=g["passed"]), run(flip=rng)[0]["passed"], run(add=0.2)[0]["passed"])


def custom_maps(D, chroms, P, rng, signs):
    """K562 maps with the stop signs given: signs = {chromosome: (positions, strands, capture probabilities)}; no weak signs."""
    out = {}; rg = f2.regs(D, "k562", chroms)
    for c in chroms:
        rc = [r for r in rg if r[1] == c]
        if rc:
            pos, st, p = signs[c]; L, Rr, n = fs.chromosome(D["len"][c], pos, st, None, P["processivity_kb"], P["separation_kb"], P["c"], R=20, snaps=150, every=5, rng=rng, p=p)
            for k, _, b0 in rc:
                out[k] = fs.contact_map(L, Rr, b0 * 5, b0 * 5 + NB * 5, 5, (P["alpha"],), max_snaps=1500, rng=rng)[0]
    return out


def p3(D, S, dev, exam, rng, P, P0, kap, Xk):
    y = S["bound_k562"]; d = np.isin(S["chrom"], dev); nocpg = ~np.isfinite(S["meth_k562"]); me = np.nan_to_num(S["meth_k562"]); M = measured(D, "k562")
    feats = dict(sequence=S["score"][:, None], sequence_methylation=np.c_[S["score"], me, nocpg], sequence_methylation_openness=np.c_[S["score"], me, nocpg, S["open"]]); share = float(y[d].mean())
    prob = {k: logit(X[d], y[d]).predict_proba(X)[:, 1] for k, X in feats.items()}; e = np.isin(S["chrom"], exam); aucs = {k: auc(y[e], v[e]) for k, v in prob.items()}

    def signs(pr):
        out = {}
        for c in exam:
            m = np.nonzero(S["chrom"] == c)[0]; n = max(int(round(share * len(m))), 1); top = m[np.argsort(-pr[m])[:n]]; out[c] = (S["pos"][top], S["strand"][top], P["c"] * f2.rank(pr[top]))
        return out
    z = lambda mm: with_zone(D, mm, Xk, kap); mc = z(custom_maps(D, exam, P0, rng, signs(prob["sequence_methylation_openness"]))); ma = z(custom_maps(D, exam, P0, rng, signs(prob["sequence"])))
    mr = z(custom_maps(D, exam, P0, rng, signs(rng.random(len(y))))); mm = z(f2.maps(D, "k562", exam, dict(P0, w=0.0), rng)); mn = z(f2.maps(D, "k562", exam, dict(P0, c=0.0, w=0.0), rng))

    def run(M_, mc_):
        sc, sn, sm = scores(mc_, M_), scores(mn, M_), scores(mm, M_); r = paired(sc, sn); kept = float((med(sc) - med(sn)) / max(med(sm) - med(sn), 1e-9)); r["passed"] = bool(r["passed"] and kept >= T_P3)
        return r, kept, sc
    r, kept, sc = run(M, mc); sa = scores(ma, M); vs = paired(sc, sa)
    r.update(median_marks_signs=r.pop("median_score"), median_no_signs=r.pop("median_comparison"), median_sequence_signs=med(sa), median_random_motif_signs=med(scores(mr, M)), median_measured_strong_signs=med(scores(mm, M)),
             share_of_measured_gain_kept=kept, marks_vs_sequence=dict(sign_p=vs["sign_p"], median_gain=vs["median_gain"]), binding_auc=aucs, share_of_motifs_bound_dev=share,
             signs_used=int(sum(len(v[0]) for v in signs(prob["sequence"]).values())))
    return ctl(r, run(M, mr)[0]["passed"], run(planted(mc, rng), mc)[0]["passed"])


# ---------------------------------------------------------------- DNA copying (R1, R2)
def per_chrom_r(x, y, bc, exam):
    out = {}
    for c in exam:
        m = (bc == c) & np.isfinite(x) & np.isfinite(y); out[c] = spearman(x[m], y[m]) if m.sum() > 10 else 0.0
    return out


def x100(D, X):
    """25 kb features -> mean per 100 kb bin of the G19 bin table."""
    n = len(D["e1_100"]); g = D["i100"] >= 0; s = np.zeros((n, X.shape[1])); cnt = np.zeros(n); np.add.at(s, D["i100"][g], X[g]); np.add.at(cnt, D["i100"][g], 1); return s / np.maximum(cnt, 1)[:, None]


def r_claims(D, dev, exam, rng):
    from sklearn.linear_model import Ridge
    A, Z, EP = D["A"], D["Z"], D["EP"]; bc = A["bin_chrom"].astype(str); n = len(bc); key = {(c, int(s)): i for i, (c, s) in enumerate(zip(bc, A["bin_start"]))}
    ng = np.zeros(n); gi = np.array([key.get((c, int(t) // 100000 * 100000), -1) for c, t in zip(Z["chrom"].astype(str), Z["tss"])]); np.add.at(ng, gi[gi >= 0], 1)
    rt = {k: EP[f"rt_{k}"].astype(float) for k in WG}; e1 = D["e1_100"]; roll = lambda v: np.concatenate([np.roll(v[bc == c], 100, axis=0) for c in dict.fromkeys(bc)])
    rz, rg = per_chrom_r(e1, rt["k562"], bc, exam), per_chrom_r(ng, rt["k562"], bc, exam); g = chrom_gain(rz, rg, exam, T_R1)
    r1 = dict(median_r_zone=g["median"], median_r_genes=g["median_comparison"], sign_p=g["sign_p"], median_gain=g["median_gain"], passed=g["passed"])
    fin = np.isfinite(rt["k562"]) & np.isfinite(e1); pl = np.where(fin, e1 + rng.normal(0, np.nanstd(e1), n), np.nan)
    r1 = ctl(r1, chrom_gain(per_chrom_r(roll(e1), rt["k562"], bc, exam), rg, exam, T_R1)["passed"], chrom_gain(per_chrom_r(e1, pl, bc, exam), per_chrom_r(ng, pl, bc, exam), exam, T_R1)["passed"])
    X = {k: x100(D, x7(D, k)) for k in WG}; d = np.isin(bc, dev) & np.isfinite(rt["k562"]); f = Ridge(alpha=1.0).fit(X["k562"][d], rt["k562"][d]); cells, neg, plc = {}, [], []
    for k in ("gm12878", "imr90", "hepg2"):
        pr = f.predict(X[k]); rg = per_chrom_r(ng, rt[k], bc, exam); g = chrom_gain(per_chrom_r(pr, rt[k], bc, exam), rg, exam, T_R2)
        cells[k] = dict(median_r=g["median"], median_r_genes=g["median_comparison"], sign_p=g["sign_p"], median_gain=g["median_gain"], passed=g["passed"])
        neg.append(chrom_gain(per_chrom_r(roll(pr), rt[k], bc, exam), rg, exam, T_R2)["passed"]); pl = np.where(np.isfinite(rt[k]), pr + rng.normal(0, pr.std(), n), np.nan)
        plc.append(chrom_gain(per_chrom_r(pr, pl, bc, exam), per_chrom_r(ng, pl, bc, exam), exam, T_R2)["passed"])
    r2 = ctl(dict(cells=cells, passed=bool(all(c["passed"] for c in cells.values())), k562_exam_r=float(np.median(list(per_chrom_r(f.predict(X["k562"]), rt["k562"], bc, exam).values()))),
                  weights=dict(zip(D["marks"] + ["methylation"], map(float, f.coef_)))), any(neg), all(plc))
    c = exam[0]; m = bc == c; z = lambda v: [None if not np.isfinite(x) else round(float(x), 3) for x in (v - np.nanmean(v)) / (np.nanstd(v) + 1e-9)]
    return r1, r2, dict(chrom=c, zone=z(e1[m])[:800], timing=z(rt["k562"][m])[:800])


# ---------------------------------------------------------------- fit, evaluate
def fit():
    t0 = time.time(); D = load(); rng = np.random.default_rng(SEED + 1); P, P1 = f2.params(); P0 = dict(P, kappa=0.0); M = measured(D, "k562"); X = chan(D, "k562")
    base = f2.maps(D, "k562", DEV, P0, rng, R_=10, snaps=100, max_snaps=600); v2 = med(scores({r: m * f2.zfac(D, "k562", r, P) for r, m in base.items()}, M)); kap = [0.0, 0.0, 0.0]; best = med(scores(base, M)); log = []
    for _ in range(2):
        for m in range(3):
            for v in GRID3:
                q = list(kap); q[m] = v; sc = med(scores(with_zone(D, base, X, q), M)); log.append(dict(kap=q, map=sc))
                if sc > best + 1e-4:
                    best, kap = sc, q
        print("fit pass", kap, round(best, 4), f"({time.time() - t0:.0f}s)", flush=True)
    json.dump(dict(kap=kap, tracks=TRACKS, v2=v2, v3=best, log=log, fitted_on="DEV (odd autosomes), K562", seed=SEED + 1), open(FIT3, "w"), indent=1); print("chosen", dict(zip(TRACKS, kap)), "v3", round(best, 4), "v2", round(v2, 4))


def evaluate(dev, exam, rng):
    D = load(); P, P0, kap = params(); out, rep, Xk = zone_claims(D, dev, exam, rng, P, P0, kap); rep.update(params=P)
    out["G23-L1"] = l1(D, exam, rng); out["G23-M1"] = m1(D, dev, exam, rng); out["G23-M2"] = m2(D, exam, rng); S = sites(D)
    out["G23-P1"] = p1(S, dev, exam, rng); out["G23-P2"] = p2(S, exam, rng); out["G23-P3"] = p3(D, S, dev, exam, rng, P, P0, kap, Xk)
    out["G23-R1"], out["G23-R2"], rep["example_track"] = r_claims(D, dev, exam, rng)
    for cid in CLAIMS:
        ok = out[cid]["controls"]["ok"]; out[cid]["gate"] = dict(real=out[cid]["passed"], controls_ok=ok, verdict=("PASS" if out[cid]["passed"] else "FAIL") if ok else "VOID (controls)")
    return out, rep


def preview():
    """DEV only: six DEV chromosomes for fitting, the other five scored -- to set the thresholds."""
    out, rep = evaluate(DEV[:6], DEV[6:], np.random.default_rng(SEED + 2))
    for cid in CLAIMS:
        print(cid, json.dumps({k: (round(v, 3) if isinstance(v, float) else v) for k, v in out[cid].items() if k != "gate"}, default=float)[:1500])
    print(json.dumps({k: v for k, v in rep.items() if k != "example_track"}, default=float)[:900])


def _read():
    return [json.loads(x) for x in open(LEDGER)] if os.path.exists(LEDGER) else []


def claim_text(cid):
    doc = __doc__.format(T_M2=T_M2, T_P3=T_P3, T_R1=T_R1, T_R2=T_R2)
    t = doc.split(" " + cid)[1].split(" G23-")[0].split(" REPORTED:")[0]
    for h in ("MARKS AND METHYLATION SET THE ZONES", "LOOPS WITHOUT STOP SIGNS", "MASKED GENES", "HOW PROTEIN AND DNA BIND", "WHERE AND WHEN DNA IS COPIED"):
        t = t.split("\n " + h)[0]
    return t.strip()[:1500]


def declare():
    assert None not in (T_M2, T_P3, T_R1, T_R2), "set the thresholds first"
    have = {r["id"] for r in _read() if r["op"] == "declare"}
    with open(LEDGER, "a") as f:
        for cid in CLAIMS:
            if cid in have:
                print(cid, "already declared"); continue
            f.write(json.dumps(dict(op="declare", id=cid, at=cbb.now(), code_sha=code_sha(), commit=gx._git("rev-parse", "HEAD").stdout.strip(), claim=claim_text(cid), trial=TRIAL),
                               sort_keys=True) + "\n"); print(cid, "declared")


def test():
    if not TRIAL:
        head = gx._git("show", "HEAD:rem/atlas/cellbrain_ledger.jsonl").stdout
        dec = {json.loads(x)["id"]: json.loads(x) for x in head.splitlines() if x.strip() and json.loads(x)["op"] == "declare"}
        for cid in CLAIMS:
            if cid not in dec or dec[cid]["code_sha"] != code_sha():
                raise SystemExit(f"{cid}: not declared in HEAD, or the code changed since")
        if any(r["op"] == "result" and r["id"] in CLAIMS for r in _read()):
            raise SystemExit("G23 already tested")
    t0 = time.time(); out, rep = evaluate(*((DEV[:6], DEV[6:]) if TRIAL else (DEV, EXAM)), np.random.default_rng(SEED))
    if TRIAL:
        for cid in CLAIMS:
            print(cid, "controls", "ok" if out[cid]["gate"]["controls_ok"] else "NOT ok", json.dumps(out[cid]["controls"]))
        print("trial ran on DEV chromosomes; outcomes not shown", f"({time.time() - t0:.0f}s)"); return
    json.dump(dict(out, reported=rep), open(os.path.join(OUT, "epi_tests.json"), "w"), indent=1, default=float)
    t = cbb.now(); src = {"name": "epitest:G23", "code_sha": code_sha()}; inp = tuple(sorted(gx.USED))
    cbb.bank().add_many([Fact(f"CLAIM-{cid}", "epi_test", out[cid], t[:10], t, "derived", src, inputs=inp) for cid in CLAIMS])
    for cid in CLAIMS:
        with open(LEDGER, "a") as f:
            f.write(json.dumps(dict(op="result", id=cid, at=cbb.now(), code_sha=code_sha(), inputs=sorted(gx.USED), **out[cid]), sort_keys=True, default=float) + "\n")
        print(cid, out[cid]["gate"]["verdict"], flush=True)
    print(f"({time.time() - t0:.0f}s)")


if __name__ == "__main__":
    a = [x for x in sys.argv[1:] if x != "--trial"]
    {"fit": fit, "preview": preview, "declare": declare, "test": test}[a[0]]()

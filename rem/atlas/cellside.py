"""CELLSIDE -- the side measurements of the Perturb-seq screen go into the brain, and the brain is tested with them over the whole cell.

Asked by the user: "add these side data to the brain and test it along with all the other data and major data we have."

THE SIDE DATA (Replogle 2022 genome-wide Perturb-seq, K562; the pseudo-bulk release, one row per switch-off; definitions
from the paper's methods, see outputs/cellfluid/perturbseq_side_measurements.json). Kept in the bank as layer
PERTURBSIDE_K562 (one row per switched-off gene: the first row of the release for that gene).
  cells_captured          how many cells carried the switch-off (log10; fewer = the cells grew slower or died)
  knockdown_left          how much of the target gene's RNA was left (column fold_expr; not defined in the paper, read
                          here as target RNA in perturbed / control cells)
  rna_per_cell            RNA per cell (total UMIs, z-scored to the control cells of the same lane)
  mito_share              share of the cell's RNA from the mitochondria (mitopercent)
  chromosome_instability  the paper's chromosome gain / loss score (CIN, inferCNV, z-scored to controls)
  te_share                share of RNA from transposable elements (TE_ratio)
  response_size           how far the cells moved from normal cells (mean leverage score)
  response_spread         how different those cells were from each other (std of the leverage scores)

PART A -- THE SIDE DATA AS NEW ANSWERS. For a switch-off the brain never saw, can it say what the side measurements
will be? One block answers all eight at once (each answer as the normal score of its rank among the training
switch-offs; 0 = typical). Rows: every switched-off gene in the bank's gene list on chromosomes 1-22 and X.
  chromosome inputs  as cellfluid.py: 7 start tracks, RNA level, copy timing, loop anchors within 10 kb, bound CTCF and
                     CTCF motifs within 50 kb.
  all data           + the gene's whole-cell facts (GENEWHOLE_K562 without the columns made from this screen), its 32
                     membership numbers, and THE SIDE DATA OF ITS PARTNERS: the mean side measurements of the training
                     switch-offs that share a complex, a pathway (1 / size) or are interaction partners (never itself).
  NRN-SD-<code>  WITH ALL DATA THE BRAIN PREDICTS SIDE MEASUREMENT <answer> OF SWITCH-OFFS IT NEVER SAW BETTER THAN WITH
                 CHROMOSOME INPUTS ONLY. PASS: gain rule (one-sided sign test p < 0.05 AND median gain >= +0.01) on the
                 per-chromosome Spearman correlation (all data minus chromosome only) over the 23 chromosomes.
                 Controls (locked in every fold): the added inputs shuffled among the switch-offs of each chromosome
                 must not pass; a planted answer (the answer's normal score + the gene's number of enhancer links,
                 standardised, + noise) must pass.
PART B -- THE MAJOR DATA WITH THE SIDE DATA. The whole cell's response to a switch-off (8,248 measured genes, 998
processes; the knockdowns of cellfluid.py), predicted by the brain with ALL inputs (chromosome + whole cell, as the
fluid brain locked in the last whole-cell test) + THE SWITCH-OFF'S OWN SIDE READOUTS: cells captured, knockdown left,
RNA per cell, mitochondrial share, TE share. These readouts are measured in the same experiment, so this part asks
"do these cheap extra numbers about a switch-off let the brain fill in its full response better?", not "can the brain
predict a switch-off nobody has made". Left out as inputs: the CIN score and the leverage scores (computed from the
transcriptome response itself). No mitochondrial gene is among the 8,248 measured genes, and the target gene is left
out of every score, so no readout is a piece of the scored answer.
  NRN-CELLS-G  WITH THE SWITCH-OFF'S SIDE READOUTS ADDED TO ALL ITS OTHER INPUTS, THE BRAIN PREDICTS THE
               TRANSCRIPTOME'S RESPONSE BETTER THAN WITHOUT THEM. PASS: gain rule on the per-chromosome median Pearson r
               over the measured genes (with readouts minus the locked cellfluid 'whole' block of the same fold) over
               the 23 chromosomes.
  NRN-CELLS-P  ... AND THE RESPONSE OF THE CELL'S PROCESSES (r over the 998 processes).
               Controls (locked in every fold): the readouts shuffled among the switch-offs of each chromosome must not
               pass; a planted answer (the response + a fixed pattern scaled by the switch-off's RNA per cell) must pass.
  The comparison block is the one locked in cellfluid.py's 23-fold test (fold files checked against their shas), not
  retrained. The block with readouts is trained on the same knockdowns with the same response patterns.
THE BLOCK (both parts, as cellfluid.py): plain weights started from ridge + 16 hh2 neurons of He et al. 2024; every
number fluid (with the ridge restraint) until validation stops improving; then locked and only run in the test.
THE LOOP
  build: the side layer into the bank, the lesson tables. 1 fit (DEV, two halves; learning rates chosen on half 0).
  2 gate: a claim goes on only if its rule passes on DEV. 3 trial (DEV halves): controls only, outcomes hidden.
  4 declare + commit. 5 cv: 23 folds (chromosomes 1-22, X), each trained on the other 22 and locked (sha).
  6 test: numpy only, the locked folds run on their held-out chromosome; BH over the cycle's claims.
  7 write: parts with a claim that PASSES with its controls (BH q < 0.10) are trained once more on all chromosomes,
  locked and written into the network (neuro.cell.side: trusted for the answers that passed; neuro.cell.response_readouts).
  Reported with the claims: the ridge versions, the Spearman of every side answer, and the same rule over the 12
  chromosomes that are not DEV (2, 4, ..., 22, X).
NOT: the DEV chromosomes are in the 23-fold test (as in cellfluid.py; the design was fixed on DEV halves); one cell line;
the side measurements are per switch-off averages from one screen; knockdown_left is my reading of an undefined column.

Run: python3 -I rem/atlas/cellside.py build | fit | trial | declare | cv | test | write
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


fx = _load("cellfluid"); cl = fx.cl; nl = fx.nl; nc = nl.nc; et, fl, cbb, gx, Fact = nl.et, nl.fl, nl.cbb, nl.gx, nl.Fact
chrom_gain, ctl = nl.chrom_gain, nl.ctl
LEDGER = nl.LEDGER
OUT = R("outputs", "cellside"); CACHE = os.path.join(cbb.HOME, "cellside")
FITJ, LOCKJ, TESTJ, STATE, BUILDJ = (os.path.join(OUT, f) for f in ("side_fit.json", "side_locks.json", "side_tests.json", "side_state.json", "side_build.json"))
DEV, EXAM, ALLCH = cl.DEV, cl.EXAM, fx.ALLCH
NOTDEV = [c for c in ALLCH if c not in DEV]
SEED, WORKERS = 20261218, 4
SIDE = [  # answer, code, column of the release, transform
    ("cells_captured", "CELLN", "num_cells_unfiltered", "log10"), ("knockdown_left", "KD", "fold_expr", None), ("rna_per_cell", "RNA", "z_gemgroup_UMI", None),
    ("mito_share", "MITO", "mitopercent", None), ("chromosome_instability", "CIN", "cnv_score_z", None), ("te_share", "TE", "TE_ratio", None),
    ("response_size", "SIZE", "mean_leverage_score", None), ("response_spread", "SPREAD", "std_leverage_score", None)]
NAMES = [s[0] for s in SIDE]
EXTRA = ["num_cells_filtered", "UMI_count_unfiltered", "control_expr", "pct_expr", "energy_test_p_value", "anderson_darling_counts", "mann_whitney_counts"]
READOUTS = ["cells_captured", "knockdown_left", "rna_per_cell", "mito_share", "te_share"]
PLANT_RO = "rna_per_cell"
SD = {s[0]: f"NRN-SD-{s[1]}" for s in SIDE}
CLAIMS = list(SD.values()) + ["NRN-CELLS-G", "NRN-CELLS-P"]
LAYERS = ["PERTURBSIDE_K562"] + fx.LAYERS
WORDS = dict(cells_captured="how many cells carried the switch-off (log10)", knockdown_left="how much of the target gene's RNA was left", rna_per_cell="RNA per cell (z to same-lane controls)",
             mito_share="share of the cell's RNA from the mitochondria", chromosome_instability="the chromosome gain / loss (CIN) score", te_share="share of RNA from transposable elements",
             response_size="how far the cells moved from normal (mean leverage score)", response_spread="how different the cells were from each other (std of leverage scores)")


def text(cid):
    if cid.startswith("NRN-SD-"):
        a = next(k for k, v in SD.items() if v == cid)
        return (f"WITH ALL DATA THE BRAIN PREDICTS SIDE MEASUREMENT {a} ({WORDS[a]}) OF SWITCH-OFFS IT NEVER SAW BETTER THAN WITH CHROMOSOME INPUTS ONLY (K562, Replogle 2022 genome-wide Perturb-seq, side measurements of the "
                "pseudo-bulk release, bank layer PERTURBSIDE_K562). Every switch-off is predicted by a block locked after training on the other 22 chromosomes (23 folds: 1-22, X). Block: plain weights + 16 hh2 neurons, every "
                "number fluid until validation stops improving, then locked; one block answers the 8 side measurements at once. Chromosome inputs: 7 start tracks, RNA level, copy timing, loop anchors within 10 kb, bound CTCF "
                "and CTCF motifs within 50 kb. All data: + GENEWHOLE facts (without the columns made from this screen), 32 membership numbers, the side measurements of complex / pathway / interaction partners (training "
                "switch-offs only). PASS: gain rule (one-sided sign test p < 0.05, median gain >= +0.01) on the per-chromosome Spearman correlation, all data minus chromosome only, over the 23 chromosomes. Controls (locked in "
                "every fold): the added inputs shuffled among the switch-offs of each chromosome must not pass; a planted answer (normal score of the answer + standardised number of enhancer links + noise) must pass.")
    lvl = "the measured genes (the target gene left out)" if cid.endswith("G") else "the 998 Reactome processes with 15-300 measured genes"
    return (f"WITH THE SWITCH-OFF'S SIDE READOUTS (cells captured, knockdown left, RNA per cell, mitochondrial share, TE share; measured in the same experiment) ADDED TO ALL ITS OTHER INPUTS (chromosome + whole cell, as "
            f"cellfluid.py), THE BRAIN PREDICTS THE {'TRANSCRIPTOME' if cid.endswith('G') else 'CELL PROCESSES'}' RESPONSE TO THE SWITCH-OFF BETTER THAN WITHOUT THEM (K562, Replogle 2022, knockdowns with >= 50 measured genes at "
            f"-log10 p > 3). Comparison: the block locked in cellfluid.py's 23-fold test (same folds, same response patterns). PASS: gain rule on the per-chromosome median Pearson r over {lvl}, with readouts minus without, over "
            f"the 23 chromosomes. Controls (locked in every fold): readouts shuffled among the switch-offs of each chromosome must not pass; a planted answer (response + a fixed pattern scaled by the switch-off's RNA per cell) "
            f"must pass. Not used as inputs: the CIN score and the leverage scores (made from the response itself).")


def code_sha():
    h = hashlib.sha256()
    for f in ("cellside.py", "cellfluid.py", "celllearn.py", "neurocell.py", "neurolearn.py", "genewhole.py", "foldlearn.py", "epitest.py"):
        h.update(open(os.path.join(HERE, f), "rb").read())
    for f in (FITJ, fx.FITJ, fx.LOCKJ):
        if os.path.exists(f):
            h.update(open(f, "rb").read())
    for n in LAYERS:
        fs = cbb.bank().facts(f"LAYER-{n}", "layer")
        if fs:
            h.update(fs[-1].value["sha256"].encode())
    return h.hexdigest()[:16]


# ---------------------------------------------------------------- build: the side layer, the lesson table, the readouts of the response knockdowns
def chrom_numbers(ch, tss):
    """copy timing of the 100 kb bin, log1p loop anchors within 10 kb, bound CTCF sites and CTCF motifs within 50 kb (as cellfluid.build)."""
    D = et.load(); A = D["A"]; key = {(str(c), int(s)): i for i, (c, s) in enumerate(zip(A["bin_chrom"], A["bin_start"]))}; rt = D["EP"]["rt_k562"].astype(float)
    b = np.array([key.get((c, int(t) // 100000 * 100000), -1) for c, t in zip(ch, tss)]); copy = np.where(b >= 0, rt[np.maximum(b, 0)], np.nan)
    Z = np.load(cbb.layer("K562_PMA_3D")[1]); an = Z["loop_anchor"]; ac = np.r_[an[:, 0], an[:, 3]].astype(str); am = np.r_[an[:, 1].astype(np.int64), an[:, 4].astype(np.int64)] + 5000
    S = et.sites(D); sc, sp_, sb = S["chrom"].astype(str), S["pos"].astype(np.int64), S["bound_k562"].astype(bool); srt = {}

    def near(cs, ps, c, t, w, tag):
        if (tag, c) not in srt:
            srt[(tag, c)] = np.sort(ps[cs == c])
        p = srt[(tag, c)]; return int(np.searchsorted(p, t + w, "right") - np.searchsorted(p, t - w, "left")) if len(p) else 0
    loops = np.array([near(ac, am, c, t, 10_000, "l") for c, t in zip(ch, tss)], float); bound = np.array([near(sc[sb], sp_[sb], c, t, 50_000, "b") for c, t in zip(ch, tss)], float)
    motifs = np.array([near(sc, sp_, c, t, 50_000, "m") for c, t in zip(ch, tss)], float)
    return np.c_[copy, np.log1p(loops), np.log1p(bound), np.log1p(motifs)]


def build():
    import h5py
    import scipy.sparse as sp
    from sklearn.decomposition import TruncatedSVD
    t0 = time.time(); os.makedirs(CACHE, exist_ok=True); os.makedirs(OUT, exist_ok=True)
    hf, hpath = cbb.layer("GWPS_K562_H5AD"); o = h5py.File(hpath, "r")["obs"]; gt = np.array([x.decode() for x in o["gene_transcript"][:]]); ctrl = o["core_control"][:].astype(bool)
    ens = np.array([x.split("_")[-1] for x in gt]); sym = np.array([x.split("_")[1] for x in gt]); idx = np.nonzero(~ctrl)[0]; _, first = np.unique(ens[idx], return_index=True); keep = np.sort(idx[first])
    cols = {}
    for name, code, col, tr in SIDE:
        v = o[col][:].astype(float)[keep]; cols[name] = np.log10(v) if tr == "log10" else v
    V = np.stack([cols[n] for n in NAMES], 1).astype(np.float32); E = np.stack([o[c][:].astype(float)[keep] for c in EXTRA], 1).astype(np.float32)
    lay = os.path.join(cbb.LAY, "perturbside_k562.npz")
    np.savez_compressed(lay, gene=ens[keep], symbol=sym[keep], transcript=gt[keep], V=V, names=np.array(NAMES), extra=E, extra_names=np.array(EXTRA), switch_offs_in_release=np.array(int((~ctrl).sum())))
    f = cbb.layer_fact("PERTURBSIDE_K562", 1, "replogle2022", lay, f"{len(keep)} switched-off genes (first row of the release per gene)", f"{len(NAMES)} side measurements + {len(EXTRA)} more columns of the release",
                       "log10 cells / ratio / z / share / CIN z / leverage", inputs=(hf.ref,), tier="derived", extra=dict(answers=NAMES, extra=EXTRA, definitions="outputs/cellfluid/perturbseq_side_measurements.json"))
    cbb.bank().add_many([f])
    # the lesson table (part A)
    W = np.load(cbb.layer("GENEWHOLE_K562")[1]); wg = W["gene"].astype(str); wi_of = {g: i for i, g in enumerate(wg)}; wc = [str(c) for c in W["cols"]]; WX = W["X"].astype(float); wch = W["chrom"].astype(str)
    sg = ens[keep]; ok = np.array([g in wi_of and wch[wi_of[g]] in ALLCH for g in sg]); genes = sg[ok]; Y = V[ok].astype(float); wi = np.array([wi_of[g] for g in genes]); ch = wch[wi]; tss = W["tss"][wi].astype(np.int64)
    D = et.load(); G = fl.gene_table(D); assert (G["chrom"] == W["chrom"]).all() and (G["tss"] == W["tss"]).all()
    S = np.c_[fl.mx(G, list(fl.OFFER)), G["zone"]]; before = np.c_[S[wi], WX[wi, wc.index("rna_level")]]; C = chrom_numbers(ch, tss)
    fnames = [c for c in wc if c not in cl.EXCL and c != "rna_level"]; facts = WX[wi][:, [wc.index(c) for c in fnames]]
    sets = {}
    for name in ("SETS_COMPLEX", "SETS_PATHWAY"):
        for k, v in json.load(open(cbb.layer(name)[1])).items():
            sets[name[5:].lower() + ":" + k] = [m for m in v["members"] if m in wi_of]
    sets = {k: v for k, v in sets.items() if len(v) >= 2}; keys = sorted(sets); rr, cc = [], []
    for j, k in enumerate(keys):
        rr += [wi_of[m] for m in sets[k]]; cc += [j] * len(sets[k])
    M = sp.csr_matrix((np.ones(len(rr)), (rr, cc)), shape=(len(wg), len(keys))); emb = TruncatedSVD(cl.NEMB, random_state=cl.SEED).fit_transform(M)[wi]
    kin = {g: i for i, g in enumerate(genes)}; n = len(genes)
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
        sp.save_npz(os.path.join(CACHE, f"partners_{kind}.npz"), sp.csr_matrix((ws, (rows, colz)), shape=(n, n)).tocsr())
    pz = np.load(cbb.layer("PPI_HPA")[1]); a_, b_ = pz["a"].astype(str), pz["b"].astype(str); m = np.array([x in kin and y in kin and x != y for x, y in zip(a_, b_)])
    ai, bi = np.array([kin[x] for x in a_[m]]), np.array([kin[x] for x in b_[m]]); Pp = sp.csr_matrix((np.ones(2 * len(ai)), (np.r_[ai, bi], np.r_[bi, ai])), shape=(n, n)); Pp.data[:] = 1.0
    sp.save_npz(os.path.join(CACHE, "partners_partner.npz"), Pp.tocsr())
    np.savez(os.path.join(CACHE, "side.npz"), genes=genes, chrom=ch, Y=Y.astype(np.float32), before=before.astype(np.float32), C=C.astype(np.float32), facts=facts.astype(np.float32), emb=emb.astype(np.float32),
             bnames=np.array(list(fl.OFFER) + ["zone", "rna_level"]), fnames=np.array(fnames))
    # the readouts of the response knockdowns (part B)
    d = fx.data(); li = {g: i for i, g in enumerate(ens[keep])}; ri = np.array([li.get(g, -1) for g in d["genes"]]); RO = np.where(ri[:, None] >= 0, V[np.maximum(ri, 0)][:, [NAMES.index(r) for r in READOUTS]], np.nan)
    np.savez(os.path.join(CACHE, "readouts.npz"), RO=RO.astype(np.float32), names=np.array(READOUTS))
    c0 = np.load(os.path.join(cl.CACHE, "cell.npz")); ci = {g: i for i, g in enumerate(c0["genes"])}; both = np.array([g in ci for g in genes])
    emb_same = float(np.max(np.abs(np.abs(emb[both]) - np.abs(c0["emb"][[ci[g] for g in genes[both]]])))) if both.any() else None
    info = dict(release_switch_offs=int((~ctrl).sum()), genes_in_layer=int(len(keep)), lesson_rows=int(n), by_chromosome={c: int((ch == c).sum()) for c in ALLCH}, dev=int(np.isin(ch, DEV).sum()),
                measured={a: int(np.isfinite(Y[:, j]).sum()) for j, a in enumerate(NAMES)}, answer_medians={a: float(np.nanmedian(Y[:, j])) for j, a in enumerate(NAMES)},
                answers_spearman_between=dict(zip(NAMES, np.round(__import__("scipy.stats", fromlist=["spearmanr"]).spearmanr(Y, nan_policy="omit")[0], 3).tolist())),
                response_knockdowns=int(len(d["genes"])), response_knockdowns_with_readouts=int((ri >= 0).sum()), readouts=READOUTS,
                membership_numbers_match_celllearn_max_abs_diff=emb_same, partner_links={k: int(__import__("scipy.sparse", fromlist=["load_npz"]).load_npz(os.path.join(CACHE, f"partners_{k}.npz")).nnz) for k in ("complex", "pathway", "partner")},
                inputs=dict(chrom=list(fl.OFFER) + ["zone", "rna_level"] + fx.CNAMES, added=fnames + [f"membership_{j}" for j in range(cl.NEMB)] + [f"{k}_{a}" for k in ("complex", "pathway", "partner") for a in NAMES + ["count"]]),
                layer_fact=f.ref, layer_facts=[cbb.layer(x)[0].ref for x in LAYERS], seconds=round(time.time() - t0))
    json.dump(info, open(BUILDJ, "w"), indent=1, default=float); print(json.dumps({k: v for k, v in info.items() if k not in ("inputs", "layer_facts")}, indent=1, default=float))


# ---------------------------------------------------------------- part A: data, inputs, block, score
def sdata():
    import scipy.sparse as sp
    z = np.load(os.path.join(CACHE, "side.npz")); s = {k: z[k] for k in z.files}; s["Y"] = s["Y"].astype(float); s["P"] = {k: sp.load_npz(os.path.join(CACHE, f"partners_{k}.npz")) for k in ("complex", "pathway", "partner")}; return s


def nscore(Y, rows):
    """each answer as the normal score of its rank among `rows` (0 = typical); missing -> 0."""
    from scipy.stats import norm, rankdata
    out = np.zeros((len(rows), Y.shape[1]))
    for j in range(Y.shape[1]):
        v = Y[rows, j]; m = np.isfinite(v)
        if m.sum():
            out[m, j] = norm.ppf((rankdata(v[m]) - 0.5) / m.sum())
    return out


def partner_side(s, T, YT, rows):
    """for `rows`: the mean side answers (normal scores) of the training switch-offs T that are their partners, and how many there are. The partner
    tables have no self links, so a gene is never its own partner (sparse: 9,000 x 9,000 dense tables would not fit four workers)."""
    out = []
    for k in ("complex", "pathway", "partner"):
        Wk = s["P"][k][rows][:, T].tocsr(); Wk.eliminate_zeros(); den = np.asarray(Wk.sum(1)); num = np.asarray(Wk @ YT)
        out += [np.where(den > 0, num / np.maximum(den, 1e-12), 0.0), np.log1p(Wk.getnnz(axis=1))[:, None].astype(float)]
    return np.concatenate(out, 1)


def s_inputs(s, which, rows, T, YT, perm=None):
    X = np.c_[s["before"][rows].astype(float), s["C"][rows].astype(float)]
    if which == "chrom":
        return X
    src = rows if perm is None else perm[rows]
    return np.c_[X, s["facts"][src].astype(float), s["emb"][src].astype(float), partner_side(s, T, YT, src)]


def s_plant(s, rng):
    """the answer's normal score (over all rows) + the standardised number of enhancer links (only the all-data block sees it) + noise; missing stays missing."""
    z = nscore(s["Y"], np.arange(len(s["genes"]))); e = s["facts"][:, list(s["fnames"]).index("enhancer_links")].astype(float); e = np.nan_to_num((e - np.nanmean(e)) / (np.nanstd(e) + 1e-9))
    y = z + e[:, None] + rng.normal(0, 0.5, z.shape); return np.where(np.isfinite(s["Y"]), y, np.nan)


def s_perm(s, seed):
    rng = np.random.default_rng(seed); perm = np.arange(len(s["genes"]))
    for c in np.unique(s["chrom"]):
        m = np.nonzero(s["chrom"] == c)[0]; perm[m] = m[rng.permutation(len(m))]
    return perm


def s_train(s, T, which, Y, lr=None, perm=None):
    YT = nscore(Y, T); blk, lr, r = fx.fluid_fit(s_inputs(s, which, T, T, YT, perm), YT, lr); return dict(blk=blk, lr=lr, ridge=r, T=np.asarray(T), YT=YT)


def s_pred(s, m, which, rows, perm=None, ridge=False):
    X = s_inputs(s, which, rows, m["T"], m["YT"], perm); return cl.ridge_run(m["ridge"], X) if ridge else fx.fluid_run(m["blk"], X)


def s_score(P, Y, chrom, rows, chroms):
    """Spearman per answer per chromosome: {answer: {chromosome: rho}}."""
    from scipy.stats import spearmanr
    out = {a: {} for a in NAMES}; ch = chrom[rows]
    for j, a in enumerate(NAMES):
        for c in chroms:
            m = (ch == c) & np.isfinite(Y[rows, j]); out[a][c] = float(np.nan_to_num(spearmanr(P[m, j], Y[rows][m, j])[0])) if m.sum() > 10 else 0.0
    return out


def s_sha(m):
    return cl.arr_sha([np.asarray(nc.flat_block(m["blk"])[1]), m["T"], m["YT"]])


# ---------------------------------------------------------------- part B: the response with the switch-off's own readouts
def rdata():
    d = fx.data(); d["RO"] = np.load(os.path.join(CACHE, "readouts.npz"))["RO"].astype(float); return d


def r_inputs(d, which, rows, T, PT, perm=None):
    X = fx.inputs(d, "whole", rows, T, PT)
    return X if which == "whole" else np.c_[X, d["RO"][rows if perm is None else perm[rows]]]


def r_plant(d, rng):
    e = d["RO"][:, READOUTS.index(PLANT_RO)]; e = np.nan_to_num((e - np.nanmean(e)) / (np.nanstd(e) + 1e-9)); v = rng.normal(0, 1, d["R"].shape[1]); v = v / v.std() * float(np.median(d["R"].std(1)))
    return d["R"] + e[:, None] * v[None, :]


def r_train(d, T, which, Y, lr, perm=None):
    tide, V = fx.basis(Y, T); PT = (Y[T] - tide) @ V.T; blk, lr, r = fx.fluid_fit(r_inputs(d, which, T, T, PT, perm), PT, lr); return dict(blk=blk, tide=tide, V=V, PT=PT, T=np.asarray(T), lr=lr, ridge=r)


def r_pred(d, m, which, rows, perm=None, ridge=False):
    X = r_inputs(d, which, rows, m["T"], m["PT"], perm); P = cl.ridge_run(m["ridge"], X) if ridge else fx.fluid_run(m["blk"], X); return m["tide"] + P @ m["V"]


def r_sha(m):
    return cl.arr_sha([np.asarray(nc.flat_block(m["blk"])[1]), np.asarray(m["tide"], np.float32), np.asarray(m["V"], np.float32), np.asarray(m["PT"], np.float32), m["T"]])


# ---------------------------------------------------------------- 1 + 2: fit and gate (DEV halves)
def s_halves(s):
    A, B = DEV[::2], DEV[1::2]; rows = lambda cs: np.nonzero(np.isin(s["chrom"], cs))[0]; return [(rows(A), rows(B), B), (rows(B), rows(A), A)]


def w_fit(part, i):
    fx._threads(); t0 = time.time(); lrs = json.load(open(os.path.join(CACHE, f"lrs_{part}.json"))) if i == 1 else {}; out = {}
    if part == "side":
        s = sdata(); T, E, cs = s_halves(s)[i]
        for which in ("chrom", "whole"):
            m = s_train(s, T, which, s["Y"], lrs.get(which)); lrs[which] = m["lr"]
            out["fluid_" + which] = s_score(s_pred(s, m, which, E), s["Y"], s["chrom"], E, cs); out["ridge_" + which] = s_score(s_pred(s, m, which, E, ridge=True), s["Y"], s["chrom"], E, cs)
            out.setdefault("passes", {})[which] = m["blk"]["passes"]
    else:
        d = rdata(); T, E, cs = cl.halves(d)[i]; lrs.setdefault("whole", json.load(open(fx.FITJ))["learning_rates"]["whole"])
        for which in ("whole", "readout"):
            m = r_train(d, T, which, d["R"], lrs.get(which)); lrs[which] = m["lr"]
            for kind, p in (("fluid", r_pred(d, m, which, E)), ("ridge", r_pred(d, m, which, E, ridge=True))):
                g, pp = cl.rscore(p, d, E); out[f"{kind}_{which}"] = dict(genes=cl.per_chrom(g, d, E, cs), processes=cl.per_chrom(pp, d, E, cs))
            out.setdefault("passes", {})[which] = m["blk"]["passes"]
    if i == 0:
        json.dump(lrs, open(os.path.join(CACHE, f"lrs_{part}.json"), "w"))
    return (part, i), dict(scores=out, lrs=lrs, seconds=round(time.time() - t0))


def fit():
    t0 = time.time(); res = {}
    for i in (0, 1):                                          # half 0 chooses the learning rates, half 1 uses them
        with cf.ProcessPoolExecutor(2) as ex:
            for f in cf.as_completed([ex.submit(w_fit, p, i) for p in ("side", "cells")]):
                k, v = f.result(); res[k] = v; print(k, "done", f"({time.time() - t0:.0f}s)", flush=True)
    med = lambda x: float(np.median(list(x.values()))); side = {}
    for a in NAMES:
        g = {arm: {**res[("side", 0)]["scores"][arm][a], **res[("side", 1)]["scores"][arm][a]} for arm in ("fluid_chrom", "fluid_whole", "ridge_chrom", "ridge_whole")}; x = chrom_gain(g["fluid_whole"], g["fluid_chrom"], DEV)
        side[a] = dict(dev_median={k: med(v) for k, v in g.items()}, whole_vs_chrom=dict(sign_p=x["sign_p"], median_gain=x["median_gain"]), fluid_vs_ridge_whole=nl.diff(g["fluid_whole"], g["ridge_whole"], DEV), gate=bool(x["passed"]))
    cells = {}
    for lvl in ("genes", "processes"):
        g = {arm: {**res[("cells", 0)]["scores"][arm][lvl], **res[("cells", 1)]["scores"][arm][lvl]} for arm in ("fluid_whole", "fluid_readout", "ridge_whole", "ridge_readout")}; x = chrom_gain(g["fluid_readout"], g["fluid_whole"], DEV)
        cells[lvl] = dict(dev_median={k: med(v) for k, v in g.items()}, readout_vs_whole=dict(sign_p=x["sign_p"], median_gain=x["median_gain"]), fluid_vs_ridge_readout=nl.diff(g["fluid_readout"], g["ridge_readout"], DEV), gate=bool(x["passed"]))
    F = dict(fitted_on="DEV (odd autosomes); two halves cross-check each other", unit=fx.ARM, learning_rates=dict(side=res[("side", 0)]["lrs"], cells=res[("cells", 0)]["lrs"]),
             passes={f"{p}_{i}": res[(p, i)]["scores"]["passes"] for p in ("side", "cells") for i in (0, 1)}, side=side, cells=cells, seconds=round(time.time() - t0))
    json.dump(F, open(FITJ, "w"), indent=1, default=float); print(json.dumps({k: v for k, v in F.items() if k != "passes"}, indent=1, default=float))


def gates():
    F = json.load(open(FITJ)); g = {SD[a]: bool(F["side"][a]["gate"] and not F["side"][a].get("closed")) for a in NAMES}
    g.update({"NRN-CELLS-G": bool(F["cells"]["genes"]["gate"] and not F["cells"]["genes"].get("closed")), "NRN-CELLS-P": bool(F["cells"]["processes"]["gate"] and not F["cells"]["processes"].get("closed"))}); return g


def parts_open():
    g = gates(); return [p for p, ok in (("side", any(g[SD[a]] for a in NAMES)), ("cells", g["NRN-CELLS-G"] or g["NRN-CELLS-P"])) if ok]


# ---------------------------------------------------------------- the blocks of a fold, and their scores
S_BLOCKS = ("chrom", "whole", "shuffled", "planted_chrom", "planted_whole")
R_BLOCKS = ("readout", "shuffled", "planted_whole", "planted_readout")


def s_fold_blocks(s, T, lrs, perm, Yp):
    return dict(chrom=s_train(s, T, "chrom", s["Y"], lrs["chrom"]), whole=s_train(s, T, "whole", s["Y"], lrs["whole"]), shuffled=s_train(s, T, "whole", s["Y"], lrs["whole"], perm),
                planted_chrom=s_train(s, T, "chrom", Yp, lrs["chrom"]), planted_whole=s_train(s, T, "whole", Yp, lrs["whole"]))


def s_fold_scores(s, M, E, perm, Yp, chroms):
    out = {}
    for name, which, Y, pm in (("chrom", "chrom", s["Y"], None), ("whole", "whole", s["Y"], None), ("shuffled", "whole", s["Y"], perm), ("planted_chrom", "chrom", Yp, None), ("planted_whole", "whole", Yp, None)):
        out[name] = s_score(s_pred(s, M[name], which, E, pm), Y, s["chrom"], E, chroms)
    return out


def r_fold_blocks(d, T, lrs, perm, Yp, whole=None):
    M = dict(readout=r_train(d, T, "readout", d["R"], lrs["readout"]), shuffled=r_train(d, T, "readout", d["R"], lrs["readout"], perm),
             planted_whole=r_train(d, T, "whole", Yp, lrs["whole"]), planted_readout=r_train(d, T, "readout", Yp, lrs["readout"]))
    if whole is not None:
        M["whole"] = whole
    return M


def r_fold_scores(d, M, E, perm, Yp, chroms):
    dp = dict(d, R=Yp); out = {}
    for name, which, dd, pm in (("whole", "whole", d, None), ("readout", "readout", d, None), ("shuffled", "readout", d, perm), ("planted_whole", "whole", dp, None), ("planted_readout", "readout", dp, None)):
        g, p = cl.rscore(r_pred(dd, M[name], which, E, pm), dd, E); out[name] = (cl.per_chrom(g, dd, E, chroms), cl.per_chrom(p, dd, E, chroms), g.tolist(), p.tolist())
    return out


def judge_side(acc, chroms):
    res = {}
    for a in NAMES:
        g = chrom_gain(acc["whole"][a], acc["chrom"][a], chroms); neg = chrom_gain(acc["shuffled"][a], acc["chrom"][a], chroms); pl = chrom_gain(acc["planted_whole"][a], acc["planted_chrom"][a], chroms)
        nd = chrom_gain(acc["whole"][a], acc["chrom"][a], [c for c in NOTDEV if c in chroms]) if set(NOTDEV) <= set(chroms) else None
        o = dict(answer=a, asked=WORDS[a], score="Spearman over the chromosome's switch-offs", chromosomes=g["chromosomes"], median_whole=g["median"], median_chrom=g["median_comparison"], sign_p=g["sign_p"], median_gain=g["median_gain"],
                 passed=g["passed"], chromosomes_whole_above_zero=int(sum(acc["whole"][a][c] > 0 for c in chroms)), per_chromosome={k: acc[k][a] for k in ("chrom", "whole")},
                 not_dev_only=(dict(chromosomes=nd["chromosomes"], median_gain=nd["median_gain"], sign_p=nd["sign_p"]) if nd else None),
                 control_detail=dict(shuffled=dict(median_gain=neg["median_gain"], sign_p=neg["sign_p"]), planted=dict(median_gain=pl["median_gain"], sign_p=pl["sign_p"])))
        o = ctl(o, neg["passed"], pl["passed"]); o["gate"] = dict(real=o["passed"], controls_ok=o["controls"]["ok"], verdict=("PASS" if o["passed"] else "FAIL") if o["controls"]["ok"] else "VOID (controls)"); res[SD[a]] = o
    return res


def judge_cells(acc, chroms):
    res = {}
    for i, cid in ((0, "NRN-CELLS-G"), (1, "NRN-CELLS-P")):
        g = chrom_gain(acc["readout"][i], acc["whole"][i], chroms); neg = chrom_gain(acc["shuffled"][i], acc["whole"][i], chroms); pl = chrom_gain(acc["planted_readout"][i], acc["planted_whole"][i], chroms)
        nd = chrom_gain(acc["readout"][i], acc["whole"][i], NOTDEV) if set(NOTDEV) <= set(chroms) else None
        o = dict(score="Pearson r over " + ("measured genes" if i == 0 else "processes"), chromosomes=g["chromosomes"], median_readout=g["median"], median_whole=g["median_comparison"], sign_p=g["sign_p"], median_gain=g["median_gain"],
                 passed=g["passed"], per_chromosome={k: acc[k][i] for k in ("whole", "readout")}, not_dev_only=(dict(chromosomes=nd["chromosomes"], median_gain=nd["median_gain"], sign_p=nd["sign_p"]) if nd else None),
                 control_detail=dict(shuffled=dict(median_gain=neg["median_gain"], sign_p=neg["sign_p"]), planted=dict(median_gain=pl["median_gain"], sign_p=pl["sign_p"])))
        o = ctl(o, neg["passed"], pl["passed"]); o["gate"] = dict(real=o["passed"], controls_ok=o["controls"]["ok"], verdict=("PASS" if o["passed"] else "FAIL") if o["controls"]["ok"] else "VOID (controls)"); res[cid] = o
    return res


def merge_s(parts):
    acc = {}
    for o in parts:
        for k, v in o.items():
            for a, x in v.items():
                acc.setdefault(k, {}).setdefault(a, {}).update(x)
    return acc


def merge_r(parts):
    acc = {}
    for o in parts:
        for k, v in o.items():
            a = acc.setdefault(k, [{}, {}]); a[0].update(v[0]); a[1].update(v[1])
    return acc


# ---------------------------------------------------------------- 3: trial (DEV halves, controls only)
def w_trial(part, i):
    fx._threads(); lrs = json.load(open(FITJ))["learning_rates"][part]
    if part == "side":
        s = sdata(); T, E, cs = s_halves(s)[i]; perm = s_perm(s, SEED + 1); Yp = s_plant(s, np.random.default_rng(SEED + 1)); return (part, i), s_fold_scores(s, s_fold_blocks(s, T, lrs, perm, Yp), E, perm, Yp, cs)
    d = rdata(); T, E, cs = cl.halves(d)[i]; perm = fx.perm_of(d, SEED + 1); Yp = r_plant(d, np.random.default_rng(SEED + 1))
    whole = r_train(d, T, "whole", d["R"], lrs["whole"]); return (part, i), r_fold_scores(d, r_fold_blocks(d, T, lrs, perm, Yp, whole), E, perm, Yp, cs)


def trial():
    todo = parts_open(); F = json.load(open(FITJ)); F["trial"] = {}
    with cf.ProcessPoolExecutor(WORKERS) as ex:
        out = dict(f.result() for f in [ex.submit(w_trial, p, i) for p in todo for i in (0, 1)])
    res = {}
    if "side" in todo:
        res.update(judge_side(merge_s([out[("side", 0)], out[("side", 1)]]), DEV))
    if "cells" in todo:
        res.update(judge_cells(merge_r([out[("cells", 0)], out[("cells", 1)]]), DEV))
    for cid, o in res.items():
        if not gates().get(cid):
            continue
        F["trial"][cid] = dict(controls=o["controls"], control_detail=o["control_detail"]); print(cid, "controls", "ok" if o["controls"]["ok"] else "NOT ok", json.dumps(F["trial"][cid]))
        if not o["controls"]["ok"]:
            (F["side"][next(a for a in NAMES if SD[a] == cid)] if cid.startswith("NRN-SD-") else F["cells"]["genes" if cid.endswith("G") else "processes"])["closed"] = "a control failed in the trial"
    json.dump(F, open(FITJ, "w"), indent=1, default=float); print("trial ran inside DEV; outcomes not shown. open:", [k for k, v in gates().items() if v])


# ---------------------------------------------------------------- 4-6: declare, cv (train + lock every fold), test (run the locked folds)
def _read():
    return [json.loads(x) for x in open(LEDGER)] if os.path.exists(LEDGER) else []


def declare():
    have = {r["id"] for r in _read() if r["op"] == "declare"}; F = json.load(open(FITJ)); new = []
    with open(LEDGER, "a") as f:
        for cid, ok in gates().items():
            if ok and cid not in have:
                fitted = F["side"][next(a for a in NAMES if SD[a] == cid)] if cid.startswith("NRN-SD-") else F["cells"]["genes" if cid.endswith("G") else "processes"]
                f.write(json.dumps(dict(op="declare", id=cid, at=cbb.now(), code_sha=code_sha(), commit=gx._git("rev-parse", "HEAD").stdout.strip(), claim=text(cid), folds=ALLCH,
                                        fitted=dict(fitted, trial=F.get("trial", {}).get(cid), learning_rates=F["learning_rates"])), sort_keys=True, default=float) + "\n"); new.append(cid)
    print("declared", new)


def fold_path(part, c):
    return os.path.join(CACHE, f"fold_{part}_{c}.npz")


def w_cv(part, c):
    fx._threads(); t0 = time.time(); lrs = json.load(open(FITJ))["learning_rates"][part]; Z = {}
    if part == "side":
        s = sdata(); perm = s_perm(s, SEED + 2); Yp = s_plant(s, np.random.default_rng(SEED + 2)); T = np.nonzero(s["chrom"] != c)[0]; M = s_fold_blocks(s, T, lrs, perm, Yp)
        Z.update(T=T, perm=perm); shas = {n: s_sha(m) for n, m in M.items()}
        for n, m in M.items():
            Z[n + ".blk"] = np.array(json.dumps(m["blk"])); Z[n + ".YT"] = m["YT"]
    else:
        d = rdata(); perm = fx.perm_of(d, SEED + 2); Yp = r_plant(d, np.random.default_rng(SEED + 2)); T = np.nonzero(d["chrom"] != c)[0]; M = r_fold_blocks(d, T, lrs, perm, Yp); Z.update(T=T, perm=perm)
        for b, src in (("real", "readout"), ("planted", "planted_whole")):   # the response basis is stored once per answer (real, planted), in float32; the shas are of what is stored
            for k in ("tide", "V", "PT"):
                Z[f"{b}.{k}"] = np.asarray(M[src][k], np.float32)
        for n, m in M.items():
            b = "planted" if n.startswith("planted") else "real"; m.update(tide=Z[b + ".tide"], V=Z[b + ".V"], PT=Z[b + ".PT"]); Z[n + ".blk"] = np.array(json.dumps(m["blk"]))
        shas = {n: r_sha(m) for n, m in M.items()}
    np.savez_compressed(fold_path(part, c), **Z); return (part, c), dict(sha=hashlib.sha256(open(fold_path(part, c), "rb").read()).hexdigest()[:16], blocks=shas, trained_on=int(len(T)), seconds=round(time.time() - t0))


def cv():
    head = gx._git("show", "HEAD:rem/atlas/cellbrain_ledger.jsonl").stdout; dec = {json.loads(x)["id"]: json.loads(x) for x in head.splitlines() if x.strip() and json.loads(x)["op"] == "declare"}
    for cid, ok in gates().items():
        if ok and (cid not in dec or dec[cid]["code_sha"] != code_sha()):
            raise SystemExit(f"{cid}: not declared in HEAD, or the code changed since")
    todo = parts_open(); t0 = time.time(); L = json.load(open(LOCKJ)) if os.path.exists(LOCKJ) else dict(what="23 folds of the side-data test: each trained on the other 22 chromosomes (fluid until learnt) and locked here; the test only runs them", folds={})
    jobs = [(p, c) for p in todo for c in ALLCH if f"{p}_{c}" not in L["folds"]]
    with cf.ProcessPoolExecutor(WORKERS) as ex:
        for f in cf.as_completed([ex.submit(w_cv, p, c) for p, c in jobs]):
            (p, c), v = f.result(); L["folds"][f"{p}_{c}"] = v; json.dump(L, open(LOCKJ, "w"), indent=1); print(f"  {p} fold {c} locked {v['sha']} ({time.time() - t0:.0f}s)", flush=True)
    L["at"] = cbb.now(); json.dump(L, open(LOCKJ, "w"), indent=1); t = cbb.now()
    cbb.bank().add_many([Fact("LOCK-CELLSIDE-folds", "weights_lock", dict(state="locked", folds={k: v["sha"] for k, v in L["folds"].items()}, file=os.path.relpath(LOCKJ, R())), t[:10], t, "derived", {"name": "cellside:cv"},
                              inputs=tuple(json.load(open(BUILDJ))["layer_facts"]))])


def _whole_locked(c, T):
    """the comparison block of part B: the 'whole' block locked in cellfluid.py's fold c, checked against its locks."""
    L = json.load(open(fx.LOCKJ))["folds"][c]
    if hashlib.sha256(open(fx.fold_path(c), "rb").read()).hexdigest()[:16] != L["sha"]:
        raise RuntimeError(f"cellfluid fold {c}: the locked file changed")
    z = np.load(fx.fold_path(c)); m = dict(blk=json.loads(str(z["whole.blk"])), tide=z["whole.tide"], V=z["whole.V"], PT=z["whole.PT"], T=z["T"])
    if fx.sha_blk(m) != L["blocks"]["whole"] or not np.array_equal(z["T"], T):
        raise RuntimeError(f"cellfluid fold {c}: the whole block does not match its lock")
    return m


def w_test(part, c):
    """numpy only: run the locked blocks of fold c on chromosome c."""
    L = json.load(open(LOCKJ))["folds"][f"{part}_{c}"]
    if hashlib.sha256(open(fold_path(part, c), "rb").read()).hexdigest()[:16] != L["sha"]:
        raise RuntimeError(f"{part} fold {c}: the locked file changed")
    z = np.load(fold_path(part, c)); T, perm = z["T"], z["perm"]
    if part == "side":
        s = sdata(); Yp = s_plant(s, np.random.default_rng(SEED + 2)); E = np.nonzero(s["chrom"] == c)[0]; M = {n: dict(blk=json.loads(str(z[n + ".blk"])), T=T, YT=z[n + ".YT"]) for n in S_BLOCKS}
        bad = [n for n, m in M.items() if s_sha(m) != L["blocks"][n]]; out = s_fold_scores(s, M, E, perm, Yp, [c]); n_ = int(len(E))
    else:
        d = rdata(); Yp = r_plant(d, np.random.default_rng(SEED + 2)); E = np.nonzero(d["chrom"] == c)[0]; M = {}
        for n in R_BLOCKS:
            b = "planted" if n.startswith("planted") else "real"; M[n] = dict(blk=json.loads(str(z[n + ".blk"])), tide=z[b + ".tide"], V=z[b + ".V"], PT=z[b + ".PT"], T=T)
        bad = [n for n, m in M.items() if r_sha(m) != L["blocks"][n]]; M["whole"] = _whole_locked(c, T); out = r_fold_scores(d, M, E, perm, Yp, [c]); n_ = int(len(E))
    if bad:
        raise RuntimeError(f"{part} fold {c}: blocks {bad} do not match their locks")
    return (part, c), dict(scores=out, torch_loaded="torch" in sys.modules, rows=n_)


def test():
    claims = [c for c, ok in gates().items() if ok]; head = gx._git("show", "HEAD:rem/atlas/cellbrain_ledger.jsonl").stdout
    dec = {json.loads(x)["id"]: json.loads(x) for x in head.splitlines() if x.strip() and json.loads(x)["op"] == "declare"}
    for cid in claims:
        if cid not in dec or dec[cid]["code_sha"] != code_sha():
            raise SystemExit(f"{cid}: not declared in HEAD, or the code changed since")
    if any(r["op"] == "result" and r["id"] in claims for r in _read()):
        raise SystemExit("already tested")
    t0 = time.time(); parts = {}; todo = parts_open()
    with cf.ProcessPoolExecutor(WORKERS) as ex:
        for f in cf.as_completed([ex.submit(w_test, p, c) for p in todo for c in ALLCH]):
            k, v = f.result(); parts[k] = v
    if any(v["torch_loaded"] for v in parts.values()):
        raise SystemExit("the training library was loaded while testing")
    res = {}
    if "side" in todo:
        res.update(judge_side(merge_s([parts[("side", c)]["scores"] for c in ALLCH]), ALLCH))
    if "cells" in todo:
        res.update(judge_cells(merge_r([parts[("cells", c)]["scores"] for c in ALLCH]), ALLCH))
    res = {c: res[c] for c in claims}; q = nl.bh([res[c]["sign_p"] for c in claims]); locks = {k: v["sha"] for k, v in json.load(open(LOCKJ))["folds"].items()}
    for c, x in zip(claims, q):
        p = "side" if c.startswith("NRN-SD-") else "cells"; res[c].update(bh_q=float(x), counts_for_learning=bool(res[c]["gate"]["verdict"] == "PASS" and x < 0.10), rows_scored=int(sum(parts[(p, ch)]["rows"] for ch in ALLCH)),
                                                                       locks={k: v for k, v in locks.items() if k.startswith(p + "_")})
    per_knock = {c: dict(genes={k: parts[("cells", c)]["scores"][k][2] for k in ("whole", "readout")}, processes={k: parts[("cells", c)]["scores"][k][3] for k in ("whole", "readout")}) for c in ALLCH} if "cells" in todo else {}
    json.dump(dict(res, per_knockdown=per_knock, tested_at=cbb.now()), open(TESTJ, "w"), default=float); t = cbb.now(); refs = tuple(json.load(open(BUILDJ))["layer_facts"])
    cbb.bank().add_many([Fact(f"CLAIM-{cid}", "cellside_test", res[cid], t[:10], t, "derived", {"name": "cellside", "code_sha": code_sha()}, inputs=refs) for cid in claims])
    with open(LEDGER, "a") as f:
        for cid in claims:
            f.write(json.dumps(dict(op="result", id=cid, at=cbb.now(), code_sha=code_sha(), inputs=LAYERS, **res[cid]), sort_keys=True, default=float) + "\n")
            print(cid, res[cid]["gate"]["verdict"], "gain", round(res[cid]["median_gain"], 4), "p", round(res[cid]["sign_p"], 5), "q", round(res[cid]["bh_q"], 4), flush=True)
    print(f"({time.time() - t0:.0f}s; locked folds only, nothing trained)")


# ---------------------------------------------------------------- 7: write
def w_final(part):
    fx._threads(); lrs = json.load(open(FITJ))["learning_rates"][part]
    if part == "side":
        s = sdata(); T = np.arange(len(s["genes"])); m = s_train(s, T, "whole", s["Y"], lrs["whole"]); return part, m
    d = rdata(); T = np.arange(len(d["genes"])); return part, r_train(d, T, "readout", d["R"], lrs["readout"])


def write():
    T_ = json.load(open(TESTJ)); ok = [c for c in CLAIMS if T_.get(c, {}).get("counts_for_learning")]; fb = _load("foldbrain"); before = json.load(open(fb.WJSON))["entity"]; after = before; parts = []
    if any(c.startswith("NRN-SD-") for c in ok):
        parts.append("side")
    if any(c.startswith("NRN-CELLS-") for c in ok):
        parts.append("cells")
    written = {}
    if parts:
        with cf.ProcessPoolExecutor(len(parts)) as ex:
            M = dict(f.result() for f in [ex.submit(w_final, p) for p in parts])
        d = json.load(open(nl.BLOCKS)); info = json.load(open(BUILDJ))
        if "side" in M:
            m = M["side"]; s = sdata(); trusted = [a for a in NAMES if SD[a] in ok]; qs = {a: np.nanquantile(s["Y"][:, j], np.linspace(0, 1, 101)).tolist() for j, a in enumerate(NAMES)}
            b = dict(m["blk"], lesson="cell.side", inputs=info["inputs"]["chrom"] + info["inputs"]["added"], answers=NAMES, task="reg", time=False, K=nc.K_STATIC, trusted_answers=trusted, answer_quantiles=qs,
                     answer_scale="normal score of the rank among the training switch-offs (0 = typical); answer_quantiles turn it back into the measured units",
                     locked_sha=nc.block_sha({k: v for k, v in m["blk"].items() if k in ("members", "x_mean", "x_sd", "y_mean", "y_sd")}), partners_from_layer="PERTURBSIDE_K562")
            names, vals = nc.flat_block(b)
            blk = dict(name="neuro.cell.side", claims=[SD[a] for a in trusted], names=names, values=vals, neuro=b,
                       how=f"learnt by the side-data learner (cellside.py): plain weights + 16 hh2 neurons, fluid until validation stopped improving, trained on all chromosomes after the 23-fold test and locked (sha {b['locked_sha']}); "
                           f"answers the 8 side measurements of a switch-off (Replogle 2022) from its chromosome + whole-cell inputs and its partners' side measurements; trusted for: {', '.join(trusted)}")
            d["blocks"] = [x for x in d["blocks"] if x["name"] != blk["name"]] + [blk]; written["side"] = dict(locked_sha=b["locked_sha"], trusted=trusted)
        if "cells" in M:
            m = M["cells"]; lv = ["genes" if c.endswith("G") else "processes" for c in ok if c.startswith("NRN-CELLS-")]
            lay = os.path.join(cbb.LAY, "cellresp3_k562.npz"); c0 = np.load(os.path.join(cl.CACHE, "cell.npz")); S = __import__("scipy.sparse", fromlist=["load_npz"]).load_npz(os.path.join(cl.CACHE, "processes.npz"))
            np.savez_compressed(lay, tide=m["tide"], V=m["V"], PT=m["PT"], T=m["T"], genes=c0["genes"], measured=c0["measured"], proc_data=S.data, proc_indices=S.indices, proc_indptr=S.indptr, proc_shape=np.array(S.shape))
            f = cbb.layer_fact("CELLRESP3_K562", 1, "genewhole", lay, "the response-with-readouts brain's basis: tide + 50 patterns over 8,248 measured genes, the pattern strengths of every knockdown, the process table", "-", "log2 fold change",
                               inputs=tuple(info["layer_facts"]), tier="derived"); cbb.bank().add_many([f])
            b = dict(m["blk"], lesson="cell.response_readouts", inputs=fx.input_names() + ["readout_" + r for r in READOUTS], task="reg", time=False, K=nc.K_STATIC,
                     locked_sha=nc.block_sha({k: v for k, v in m["blk"].items() if k in ("members", "x_mean", "x_sd", "y_mean", "y_sd")}), basis_layer="CELLRESP3_K562", basis_sha=f.value["sha256"], trusted_levels=lv,
                     needs="the switch-off's own side readouts (measured in the same experiment)")
            names, vals = nc.flat_block(b)
            blk = dict(name="neuro.cell.response_readouts", claims=[c for c in ok if c.startswith("NRN-CELLS-")], names=names, values=vals, neuro=b,
                       how=f"learnt by the side-data learner (cellside.py): as neuro.cell.response + the switch-off's side readouts ({', '.join(READOUTS)}); trained on all chromosomes after the 23-fold test and locked (sha {b['locked_sha']}); "
                           f"trusted for: {', '.join(lv)}")
            d["blocks"] = [x for x in d["blocks"] if x["name"] != blk["name"]] + [blk]; written["cells"] = dict(locked_sha=b["locked_sha"], trusted=lv)
        json.dump(d, open(nl.BLOCKS, "w"), indent=1, default=float); fb.build(); after = json.load(open(fb.WJSON))["entity"]
    json.dump(dict(at=cbb.now(), written=written, passed=ok, network_before=before, network_after=after), open(STATE, "w"), indent=1); print("passed:", ok, "written:", list(written), "network", before, "->", after)


if __name__ == "__main__":
    {"build": build, "fit": fit, "trial": trial, "declare": declare, "cv": cv, "test": test, "write": write}[sys.argv[1]]()

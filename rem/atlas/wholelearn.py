"""WHOLELEARN -- the brain learns from the whole cell, not only from the DNA.

Asked by the user: "how about you also add the other cell data we have about the whole cell, and also let brain work and
learn on it. and then test".

WHAT IS NEW. Until now every gene lesson of the brain saw only the gene's start on the DNA (7 tracks: is the start open,
its methylation, CpGs, methylation x CpGs, Polycomb mark, H3K9me3 mark, the zone of its bin) and, where asked, its RNA.
The memory bank also holds the rest of the K562 cell, gene by gene: layer GENEWHOLE_K562 (genewhole.py) with seven
groups -- gene_body, rna, protein, function, switches, network, elsewhere (see genewhole.py for every column). The
learner reads it through the bank (checksum-checked) and asks, lesson by lesson: does seeing the whole cell let the
brain answer better than it could before?

LESSONS (answers measured in K562; a lesson never sees its own answer, nor the group it comes from)
  cell_gene_on       is a gene on (TPM >= 1, 0 h)?        before: 7 start tracks      added: gene_body, switches, network, elsewhere
  cell_gene_wakes    does a sleeping gene (TPM < 0.5) wake up after 72 h of PMA?   same inputs as cell_gene_on
  cell_protein       how much protein does the cell make (ProCan, log2 intensity)?
                                                       before: start + RNA level    added: gene_body, rest of rna, switches,
                                                                                    network, elsewhere, function
  cell_essential     does the cell need the gene to grow (DepMap Chronos < -0.5)?
                                                       before: start + RNA level    added: gene_body, rest of rna, protein,
                                                                                    switches, network, elsewhere
  cell_ko_influence  how many genes change when this gene is knocked down (log count, Replogle 2022)?
                                                       same inputs as cell_essential
  cell_rna_time      a gene's RNA level at 7 time points after PMA (as lesson rna_k562 of neurolearn)
                                                       before: how strongly it is read at that time point + time since the
                                                       previous point     added (the same at every time point): start,
                                                       gene_body, the gene's nuclear share and reading/made ratio (replicate
                                                       1 only), protein, function, switches, network, elsewhere
  (Leaks shut: gene on / wakes never see RNA, protein or function -- a gene that is off has no protein and is not in the
  knockdown screen; the RNA time course never sees the 0 h RNA level, which is the denominator of its answer.)
  Missing values are filled with the median of the DEV genes; every partly measured source has a 'measured' column.

THE BLOCK (as cycle 3 of neurolearn): plain weighted sum + 16 neurons of He et al. 2024 (control-task version hh2),
every number fluid until validation stops improving, then LOCKED (sha of its numbers) and only run in the test. The
same block is trained on the inputs BEFORE and on the inputs WITH THE WHOLE CELL; only the inputs differ.

THE LOOP (house rules; DEV = genes on odd autosomes, EXAM = even autosomes; BETTER = one-sided sign test p < 0.05 over
the 11 chromosomes AND median gain >= +0.01; score = AUC for yes / no, Spearman for an amount, mean over time points for
a time course)
  1 fit     DEV only, two halves of the DEV chromosomes cross-check each other.
  2 gate    the whole-cell block must be BETTER than the before block on DEV, else the lesson stops (nothing touches EXAM).
  3 trial   inside DEV (locked on six DEV chromosomes, run on the other five), outcomes hidden: controls must behave.
  4 lock    blocks trained once on all DEV chromosomes and locked; 5 declare (with the locks) and commit;
  6 test    EXAM once, locked numbers only, numpy only; 7 write the whole-cell block into the network on PASS with
            Benjamini-Hochberg q < 0.10 over the cycle's claims.
  NRN-<L>-W  WITH THE WHOLE CELL THE BRAIN ANSWERS LESSON <L> BETTER THAN BEFORE. PASS: gain rule on score(locked
             whole-cell block) - score(locked before block) over the 11 EXAM chromosomes.
             Controls (blocks trained and locked on DEV like the real ones): the added whole-cell columns shuffled among
             the genes of each chromosome must not pass; a planted answer (the true answer + the gene's number of
             enhancer links, which only the whole-cell block sees; noise added) must pass.
  `fit` also reports, on DEV (a description, not a claim), what each group of the whole cell adds on its own to the
  before inputs and what is lost when it is left out (plain weights, fast), and what the neurons add on top of the plain
  weights.
CYCLE 2 -- a stronger safety check for the two lessons closed in the trial (cell_gene_wakes, cell_essential). In cycle 1
  their planted check found the planted signal (median gain +0.032, +0.042) but on 3 of 5 trial chromosomes only (sign p
  0.5): about 1 gene in 10 says yes in both, and five chromosomes are too few. Two changes, stated before re-running
  (`reopen`, ledger note WHOLELEARN-2):
   (a) the trial uses all 11 DEV chromosomes, as many as the test: blocks are locked on one half of the DEV chromosomes
       (1, 5, 9, 13, 17, 21) and run on the other (3, 7, 11, 15, 19), then the other way round, and the controls are
       judged by the gain rule over all 11 (`trial2`);
   (b) in the planted answer the true answer enters as its rank; for a yes / no answer the ties were broken by gene
       order -- now every yes gets the same rank and every no the same rank (average ranks).
  Claims, thresholds and the rest of the loop are those of cycle 1 (NRN-WAKE2-W, NRN-ESS-W; never declared before).
NOT: one cell line; the whole cell here is what the bank measured (RNA, protein, growth, knockdowns, links, partners,
rooms) -- no metabolites, no fluxes; the EXAM genes' measurements were used before by other families with other splits
(the earlier whole-cell test, wholecell.py, used DepMap and the knockdown screen with a hash split of genes).

Run: python3 -I rem/atlas/wholelearn.py tables | fit | trial | trial2 | lock | declare | test | write | status | reopen LESSON WHY
"""

from __future__ import annotations
import concurrent.futures as cf
import hashlib
import importlib.util
import json
import os
import subprocess
import sys
import time
import zlib

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
R = lambda *p: os.path.normpath(os.path.join(HERE, "..", "..", *p))


def _load(name):
    argv = sys.argv; sys.argv = [sys.argv[0]]
    s = importlib.util.spec_from_file_location(name, os.path.join(HERE, name + ".py")); m = importlib.util.module_from_spec(s); s.loader.exec_module(m)
    sys.argv = argv; return m


nl = _load("neurolearn"); nc, fl, et, cbb, gx, Fact = nl.nc, nl.fl, nl.et, nl.cbb, nl.gx, nl.Fact
chrom_gain, ctl, med = nl.chrom_gain, nl.ctl, nl.med
LEDGER = nl.LEDGER
OUT = R("outputs", "genewhole")
CACHE = os.path.join(cbb.HOME, "genewhole")
FITJ, LOCKJ, TESTJ, STATE = (os.path.join(OUT, f) for f in ("whole_fit.json", "whole_locked.json", "whole_tests.json", "whole_state.json"))
DEV, EXAM, AUTO = nl.DEV, nl.EXAM, nl.AUTO
SEED, ARM, WORKERS = 20261212, "hh2", 4
START = list(fl.OFFER) + ["zone"]
ALL = ["gene_body", "rna", "protein", "function", "switches", "network", "elsewhere"]
RNA_STATIC = ["nuclear_share", "nuclear_share_measured", "reading_over_made", "reading_measured"]
LAYERS = ["GENEWHOLE_K562", "K562_PMA_3D", "LOOPCODE_K562", "EPI_ENCODE"]
LESSONS = {
    "cell_gene_on": dict(code="ON2", task="bin", time=False, before="start", add=["gene_body", "switches", "network", "elsewhere"], held="K562 genes", ask="is a K562 gene on (TPM >= 1)?"),
    "cell_gene_wakes": dict(code="WAKE2", task="bin", time=False, before="start", add=["gene_body", "switches", "network", "elsewhere"], held="K562 genes", ask="does a sleeping K562 gene (TPM < 0.5) wake up after 72 h of PMA?"),
    "cell_protein": dict(code="PROT", task="reg", time=False, before="start + rna_level", add=["gene_body", "rna", "switches", "network", "elsewhere", "function"], held="K562 protein (ProCan)",
                         ask="how much of the gene's protein does K562 make (ProCan, log2 intensity)?"),
    "cell_essential": dict(code="ESS", task="bin", time=False, before="start + rna_level", add=["gene_body", "rna", "protein", "switches", "network", "elsewhere"], held="K562 DepMap gene effect",
                           ask="does K562 need the gene to grow (DepMap Chronos < -0.5)?"),
    "cell_ko_influence": dict(code="KOI", task="reg", time=False, before="start + rna_level", add=["gene_body", "rna", "protein", "switches", "network", "elsewhere"], held="K562 knockdown screen",
                              ask="how many genes change when the gene is knocked down in K562 (log count)?"),
    "cell_rna_time": dict(code="RNAT2", task="reg", time=True, before="reading", add=["start", "gene_body", "rna_static", "protein", "function", "switches", "network", "elsewhere"], held="K562 gene time course",
                          ask="a gene's RNA level at 7 time points after PMA (30 min to 72 h)"),
}
CID = {les: f"NRN-{L['code']}-W" for les, L in LESSONS.items()}
TEXT = ("WITH THE WHOLE CELL THE BRAIN ANSWERS LESSON {les} BETTER THAN BEFORE. Asked: {ask} Before: {before}. Added from the bank's whole-cell layer (GENEWHOLE_K562): {add}. Both blocks = plain weighted sum + 16 neurons of He et al. 2024 "
        "(hh2), every number fluid until validation stopped improving, trained on the DEV chromosomes, then locked (before {sha_b}, whole cell {sha_w}) and only run in the test. PASS: gain rule (one-sided sign test p < 0.05 and median "
        "gain >= +0.01) on score(whole-cell block) - score(before block) over the 11 EXAM chromosomes; score = {metric}. Controls (locked on DEV like the real blocks): the added columns shuffled among the genes of each chromosome "
        "must not pass; a planted answer (true answer + the gene's number of enhancer links; noise added) must pass.")


def code_sha():
    h = hashlib.sha256()
    for f in ("wholelearn.py", "genewhole.py", "neurolearn.py", "neurocell.py", "foldlearn.py", "epitest.py"):
        h.update(open(os.path.join(HERE, f), "rb").read())
    for f in (FITJ, LOCKJ):
        if os.path.exists(f):
            h.update(open(f, "rb").read())
    for n in LAYERS:
        h.update(cbb.bank().facts(f"LAYER-{n}", "layer")[-1].value["sha256"].encode())
    return h.hexdigest()[:16]


# ---------------------------------------------------------------- lesson tables from the bank
def tables():
    os.makedirs(CACHE, exist_ok=True); refs = [cbb.layer(n)[0].ref for n in LAYERS]; W = np.load(cbb.layer("GENEWHOLE_K562")[1]); wc = [str(c) for c in W["cols"]]; wg = [str(g) for g in W["groups"]]; WX = W["X"].astype(float)
    grp = lambda g: [c for c, x in zip(wc, wg) if x == g]; col = lambda names: WX[:, [wc.index(c) for c in names]]
    D = et.load(); G = fl.gene_table(D); assert (G["chrom"] == W["chrom"]).all() and (G["tss"] == W["tss"]).all(); S = fl.mx(G, list(fl.OFFER)); S = np.c_[S, G["zone"]]; meta = {}

    def save(les, X0, names0, Xa, namesa, Y, chrom):
        X0 = X0[:, None, :] if X0.ndim == 2 else X0; Xa = np.broadcast_to(Xa[:, None, :], (len(Xa), X0.shape[1], Xa.shape[1])) if Xa.ndim == 2 else Xa
        np.savez(os.path.join(CACHE, les + ".npz"), X0=X0.astype(np.float32), Xa=np.ascontiguousarray(Xa).astype(np.float32), Y=np.asarray(Y, np.float32).reshape(len(Y), X0.shape[1], 1), chrom=np.asarray(chrom).astype(str))
        meta[les] = dict(items=int(len(Y)), items_dev=int(np.isin(chrom, DEV).sum()), before=names0, added=namesa, time_points=int(X0.shape[1]), layer_facts=refs, **({"share_yes": float(np.mean(Y))} if LESSONS[les]["task"] == "bin" else {}))
        print(les, X0.shape, Xa.shape[-1], "added", flush=True)

    def added(les):
        names = [c for g in LESSONS[les]["add"] if g not in ("start", "rna_static", "rna") for c in grp(g)]
        if "rna" in LESSONS[les]["add"]:
            names = [c for c in grp("rna") if c != "rna_level"] + names
        if "rna_static" in LESSONS[les]["add"]:
            names = RNA_STATIC + names
        return names
    ok = G["ok"]
    for les in ("cell_gene_on", "cell_gene_wakes"):
        m = ok if les == "cell_gene_on" else ok & (G["tpm0"] < 0.5); Y = G["on"] if les == "cell_gene_on" else G["tpm72"] >= 1; n = added(les)
        save(les, S[m], START, col(n)[m], n, Y[m], G["chrom"][m])
    rl = col(["rna_level"])
    for les, ans in (("cell_protein", "protein_procan"), ("cell_essential", "chronos"), ("cell_ko_influence", "ko_influence")):
        a = col([ans])[:, 0]; m = ok & np.isfinite(a); Y = (a < -0.5) if les == "cell_essential" else a; n = added(les)
        save(les, np.c_[S, rl][m], START + ["rna_level"], col(n)[m], n, Y[m], G["chrom"][m])
    Z = np.load(cbb.layer("K562_PMA_3D")[1]); C = nl._course(Z); A_, B_ = C["reps"][:len(C["reps"]) // 2], C["reps"][len(C["reps"]) // 2:]; m = np.isin(C["ch"], AUTO) & C["fin"] & (C["tp"].mean(1) >= 1) & (C["it"].mean(1) >= C["c"])
    x = np.stack([C["lfc"](C["it"], t, A_, C["c"]) for t in C["later"]], 1); y = np.stack([C["lfc"](C["tp"], t, B_, 1.0) for t in C["later"]], 1); X0 = np.stack([x, np.broadcast_to(C["gap"], x.shape)], 2)
    n = added("cell_rna_time"); stat = np.c_[S, col([c for c in n if c not in START])]; save("cell_rna_time", X0[m], ["reading_now", "log10_minutes_since_previous_point"], stat[m], START + [c for c in n if c not in START], y[m], C["ch"][m])
    json.dump(meta, open(os.path.join(CACHE, "tables.json"), "w"), indent=1); return meta


def load_tab(les):
    z = np.load(os.path.join(CACHE, les + ".npz")); L = LESSONS[les]; chrom = z["chrom"].astype(str); X0, Xa = z["X0"], z["Xa"]; d = np.isin(chrom, DEV)
    fill = lambda X: np.where(np.isfinite(X), X, np.nanmedian(np.where(np.isfinite(X[d]), X[d], np.nan).reshape(-1, X.shape[2]), 0)[None, None, :]).astype(np.float32)
    X0, Xa = fill(X0), fill(Xa); base = dict(Y=z["Y"], chrom=chrom, time=L["time"], task=L["task"], name=les)
    return dict(base, X=X0), dict(base, X=np.concatenate([X0, Xa], 2), n_before=X0.shape[2]), Xa


def fills(les):
    """the medians of the DEV genes, per input column (before, added): what a missing value is replaced with."""
    z = np.load(os.path.join(CACHE, les + ".npz")); d = np.isin(z["chrom"].astype(str), DEV)
    f = lambda X: np.nanmedian(X[d].reshape(-1, X.shape[2]).astype(float), 0).tolist(); return f(z["X0"]), f(z["Xa"])


def plant(tab, Xa_enh, rng):
    """true answer (ranked, standardised) + the number of enhancer links (standardised) + noise; yes / no answers keep their share of yes."""
    from scipy.stats import rankdata
    Y = tab["Y"][:, :, 0].astype(float); r = rankdata(Y, axis=0); z = (r - r.mean(0)) / (r.std(0) + 1e-9); e = (Xa_enh - Xa_enh.mean()) / (Xa_enh.std() + 1e-9)   # ties share one rank (cycle 2)
    y = z + 1.0 * e[:, None] + rng.normal(0, 0.5, z.shape)
    if tab["task"] == "bin":
        share = float(tab["Y"].mean()); y = (y > np.quantile(y, 1 - share)).astype(float)
    return y[:, :, None].astype(np.float32)


def shuffled(tab, Xa, rng):
    """the whole-cell table with the added columns shuffled among the genes of each chromosome (the before columns untouched)."""
    X = tab["X"].copy(); nb = tab["n_before"]
    for c in np.unique(tab["chrom"]):
        m = np.nonzero(tab["chrom"] == c)[0]; X[m, :, nb:] = X[rng.permutation(m), :, nb:]
    return dict(tab, X=X)


def _threads():
    import torch
    torch.set_num_threads(1)


def pool(fn, args):
    out = {}; t0 = time.time()
    with cf.ProcessPoolExecutor(WORKERS) as ex:
        for f in cf.as_completed([ex.submit(fn, *a) for a in args]):
            k, v = f.result(); out[k] = v; print(f"  {k} done ({time.time() - t0:.0f}s)", flush=True)
    return out


def sc_of(tab, te, pred, chroms):
    return nl.score(tab, te, pred, tab["Y"], chroms)


# ---------------------------------------------------------------- 1 + 2: fit and gate (DEV)
def w_fit(les):
    _threads(); t0 = time.time(); tb, tw, Xa = load_tab(les); Y = tb["Y"]; half = (DEV[::2], DEV[1::2]); sc = {}; lrs = {}; groups = {}
    nb = tb["X"].shape[2]; meta = json.load(open(os.path.join(CACHE, "tables.json")))[les]; names = meta["added"]; gof = {}
    for g in LESSONS[les]["add"]:
        gnames = (RNA_STATIC if g == "rna_static" else START if g == "start" else [c for c in names if c in set(json.load(open(R("outputs", "genewhole", "genewhole_report.json")))["groups"].get(g, []))])
        gof[g] = [nb + names.index(c) for c in gnames if c in names]
    for tr_c, te_c in (half, half[::-1]):
        tr, te = nl.cap(nl.rows(tb, tr_c), SEED), nl.rows(tb, te_c); s = {}
        for name, tab in (("before", tb), ("whole", tw)):
            base = nl.plain(tab, tr, te, Y); s["plain_" + name] = sc_of(tab, te, base[0], te_c)
            blk, lrs[name] = nl.fluid_block(tab, tr, Y, ARM, base, lrs.get(name)); s[name] = sc_of(tab, te, nc.run_block(blk, tab["X"][te]), te_c)
        for g, idx in gof.items():                          # plain weights: before + this group alone; whole cell without this group
            keep_add = list(range(nb)) + idx; keep_drop = [j for j in range(tw["X"].shape[2]) if j not in idx]
            for tag, keep in (("add_" + g, keep_add), ("drop_" + g, keep_drop)):
                t2 = dict(tw, X=tw["X"][:, :, keep]); s[tag] = sc_of(t2, te, nl.plain(t2, tr, te, Y)[0], te_c)
        for a, v in s.items():
            sc.setdefault(a, {}).update(v)
    g = chrom_gain(sc["whole"], sc["before"], DEV); d = lambda a, b: dict(sign_p=(x := chrom_gain(sc[a], sc[b], DEV))["sign_p"], median_gain=x["median_gain"], better=x["passed"])
    return les, dict(items_dev=int(len(nl.rows(tb, DEV))), dev_median={a: med(v) for a, v in sc.items() if not a.startswith(("add_", "drop_"))}, learning_rate=lrs,
                     whole_vs_before=dict(sign_p=g["sign_p"], median_gain=g["median_gain"]), plain_whole_vs_plain_before=d("plain_whole", "plain_before"), neurons_on_top=dict(before=d("before", "plain_before"), whole=d("whole", "plain_whole")),
                     each_group_added_alone={k[4:]: nl.diff(sc[k], sc["plain_before"], DEV) for k in sc if k.startswith("add_")}, each_group_left_out={k[5:]: nl.diff(sc[k], sc["plain_whole"], DEV) for k in sc if k.startswith("drop_")},
                     gate=bool(g["passed"]), seconds=round(time.time() - t0))


def fit():
    meta = tables(); res = pool(w_fit, [(les,) for les in sorted(LESSONS, key=lambda k: -int(LESSONS[k]["time"]))])
    F = dict(fitted_on="DEV (odd autosomes); two halves cross-check each other", unit=ARM, design="plain + 16 neurons, every number fluid until validation stops improving; locked before the test", seed=SEED,
             lessons={les: dict(meta[les], **res[les]) for les in LESSONS})
    os.makedirs(OUT, exist_ok=True); json.dump(F, open(FITJ, "w"), indent=1, default=float); print("gates:", {k: v["gate"] for k, v in F["lessons"].items()})


def open_lessons():
    F = json.load(open(FITJ)); return [k for k in LESSONS if F["lessons"][k].get("gate") and not F["lessons"][k].get("done")], F


# ---------------------------------------------------------------- 3 + 4: trial and lock
def w_lock(les, chroms, tag):
    _threads(); t0 = time.time(); tb, tw, Xa = load_tab(les); Y = tb["Y"]; F = json.load(open(FITJ))["lessons"][les]; lrs = F["learning_rate"]; rng = np.random.default_rng(SEED + zlib.crc32(les.encode()))
    tr = nl.cap(nl.rows(tb, chroms), SEED); one = tr[:1]; enh = Xa[:, 0, F["added"].index("enhancer_links")]; Yp = plant(tb, enh, rng); tsh = shuffled(tw, Xa, rng); B = {}
    for name, tab, Yx, lr in (("before", tb, Y, lrs["before"]), ("whole", tw, Y, lrs["whole"]), ("shuffled_whole", tsh, Y, lrs["whole"]), ("planted_before", tb, Yp, lrs["before"]), ("planted_whole", tw, Yp, lrs["whole"])):
        B[name] = nl.fluid_block(tab, tr, Yx, ARM, nl.plain(tab, tr, one, Yx), lr)[0]
    for name, tab in (("plain_before", tb), ("plain_whole", tw)):
        B[name] = nl.plain_block(tab, tr, nl.plain(tab, tr, one, Y))
    rec = dict(lesson=les, trained_on=list(chroms), items_trained_on=int(len(tr)), locked_at=cbb.now(), inputs_before=F["before"], inputs_added=F["added"], K=nc.K_TIME if tb["time"] else nc.K_STATIC, task=tb["task"], time=tb["time"],
               fill=sum(fills(les), []),
               shas={k: nc.block_sha(b) for k, b in B.items()}, blocks=B, seconds=round(time.time() - t0))
    json.dump(rec, open(os.path.join(CACHE, f"locked_{tag}_{les}.json"), "w"), default=float); return les, dict(shas=rec["shas"], seconds=rec["seconds"])


def w_score(les, chroms, tag):
    """the test: locked blocks are only RUN (numpy); no training code may be loaded here."""
    t0 = time.time(); rec = json.load(open(os.path.join(CACHE, f"locked_{tag}_{les}.json"))) if tag.startswith("trial") else json.load(open(LOCKJ))["lessons"][les]; B = rec["blocks"]
    bad = [k for k, b in B.items() if nc.block_sha(b) != rec["shas"][k]]
    if bad:
        raise RuntimeError(f"{les}: locked blocks {bad} no longer match their names")
    tb, tw, Xa = load_tab(les); Y = tb["Y"]; rng = np.random.default_rng(SEED + zlib.crc32(les.encode())); enh = Xa[:, 0, rec["inputs_added"].index("enhancer_links")]; Yp = plant(tb, enh, rng); tsh = shuffled(tw, Xa, rng)
    te = nl.rows(tb, chroms); run = lambda k, tab: nc.run_block(B[k], tab["X"][te]); S = lambda k, tab, Yx=Y: nl.score(tab, te, run(k, tab), Yx, chroms)
    sc = dict(before=S("before", tb), whole=S("whole", tw), plain_before=S("plain_before", tb), plain_whole=S("plain_whole", tw)); g = chrom_gain(sc["whole"], sc["before"], chroms)
    neg = chrom_gain(S("shuffled_whole", tsh), sc["before"], chroms); pl = chrom_gain(S("planted_whole", tw, Yp), S("planted_before", tb, Yp), chroms); d = lambda a, b: dict(sign_p=(x := chrom_gain(sc[a], sc[b], chroms))["sign_p"], median_gain=x["median_gain"], better=x["passed"])
    out = dict(lesson=les, asked=LESSONS[les]["ask"], score="AUC" if tb["task"] == "bin" else "Spearman", items_trained_on=rec["items_trained_on"], items_scored=int(len(te)), chromosomes=g["chromosomes"],
               median_whole=g["median"], median_before=g["median_comparison"], sign_p=g["sign_p"], median_gain=g["median_gain"], passed=g["passed"], median={a: med(v) for a, v in sc.items()}, per_chromosome=sc,
               plain_whole_vs_plain_before=d("plain_whole", "plain_before"), neurons_on_top=dict(before=d("before", "plain_before"), whole=d("whole", "plain_whole")),
               control_scores=dict(shuffled_whole=S("shuffled_whole", tsh), planted_whole=S("planted_whole", tw, Yp), planted_before=S("planted_before", tb, Yp)),
               control_detail=dict(shuffled_added_columns=dict(median_gain=neg["median_gain"], sign_p=neg["sign_p"]), planted_answer=dict(median_gain=pl["median_gain"], sign_p=pl["sign_p"], whole=pl["median"], before=pl["median_comparison"])),
               locked=dict(whole_sha=rec["shas"]["whole"], before_sha=rec["shas"]["before"], all_shas=rec["shas"], trained_on=rec["trained_on"], locked_at=rec["locked_at"], training_library_loaded_in_test="torch" in sys.modules), seconds=round(time.time() - t0))
    if out["locked"]["training_library_loaded_in_test"]:
        raise RuntimeError(f"{les}: the training library was loaded in the scoring process")
    return les, ctl(out, neg["passed"], pl["passed"])


def score_all(chroms, tag):
    todo, _ = open_lessons(); res = pool(w_score, [(les, chroms, tag) for les in todo]); out = {CID[les]: res[les] for les in todo}
    for v in out.values():
        ok = v["controls"]["ok"]; v["gate"] = dict(real=v["passed"], controls_ok=ok, verdict=("PASS" if v["passed"] else "FAIL") if ok else "VOID (controls)")
    return out, todo


def trial():
    todo, F = open_lessons()
    if not todo:
        print("no lesson passed the gate"); return
    pool(w_lock, [(les, DEV[:6], "trial") for les in todo]); out, _ = score_all(DEV[6:], "trial")
    for les in todo:
        v = out[CID[les]]; print(CID[les], "controls", "ok" if v["gate"]["controls_ok"] else "NOT ok", json.dumps(v["controls"]))
        if not v["gate"]["controls_ok"]:
            F["lessons"][les].update(gate=False, closed="a control of this lesson failed in the trial")
    json.dump(F, open(FITJ, "w"), indent=1, default=float); print("trial ran inside DEV; outcomes not shown. open:", open_lessons()[0])


def reopen(les, why):
    """a lesson closed in the trial or at the gate may run again only with a stated change of design."""
    F = json.load(open(FITJ)); L_ = F["lessons"][les]; L_.setdefault("history", []).append(dict(done=L_.pop("done", None), closed=L_.pop("closed", None))); L_.update(gate=True, reopened=why)
    json.dump(F, open(FITJ, "w"), indent=1, default=float); print(les, "reopened:", why)


def trial2():
    """the stronger trial: locked on one half of the DEV chromosomes, run on the other, both ways; controls judged over all 11 DEV chromosomes."""
    todo, F = open_lessons()
    if not todo:
        print("no open lesson"); return
    A, B = DEV[::2], DEV[1::2]; pool(w_lock, [(les, A, "trialA") for les in todo] + [(les, B, "trialB") for les in todo])
    ra = pool(w_score, [(les, B, "trialA") for les in todo]); rb = pool(w_score, [(les, A, "trialB") for les in todo]); out = {}
    for les in todo:
        m = lambda k: {**ra[les]["control_scores"].get(k, ra[les]["per_chromosome"].get(k, {})), **rb[les]["control_scores"].get(k, rb[les]["per_chromosome"].get(k, {}))}
        bef = {**ra[les]["per_chromosome"]["before"], **rb[les]["per_chromosome"]["before"]}
        neg = chrom_gain(m("shuffled_whole"), bef, DEV); pl = chrom_gain(m("planted_whole"), m("planted_before"), DEV); v = ctl(dict(lesson=les), neg["passed"], pl["passed"])
        v["control_detail"] = dict(chromosomes=len(bef), shuffled_added_columns=dict(median_gain=neg["median_gain"], sign_p=neg["sign_p"]), planted_answer=dict(median_gain=pl["median_gain"], sign_p=pl["sign_p"]))
        out[les] = v; print(CID[les], "controls", "ok" if v["controls"]["ok"] else "NOT ok", json.dumps(v["controls"]), json.dumps(v["control_detail"]))
        F["lessons"][les]["trial2"] = dict(controls=v["controls"], control_detail=v["control_detail"])
        if not v["controls"]["ok"]:
            F["lessons"][les].update(gate=False, closed="a control of this lesson failed in the stronger trial (cycle 2)")
    json.dump(F, open(FITJ, "w"), indent=1, default=float); print("trial ran inside DEV on all 11 chromosomes; outcomes not shown. open:", open_lessons()[0])


def lock():
    todo, F = open_lessons(); res = pool(w_lock, [(les, DEV, "exam") for les in todo]); L = json.load(open(LOCKJ)) if os.path.exists(LOCKJ) else dict(what="blocks locked before the test of the whole-cell lessons: trained on the DEV chromosomes, named by the sha of their numbers; the test only runs them", lessons={})
    for les in todo:
        L["lessons"][les] = json.load(open(os.path.join(CACHE, f"locked_exam_{les}.json")))
    json.dump(L, open(LOCKJ, "w"), default=float); t = cbb.now()
    cbb.bank().add_many([Fact(f"LOCK-WHOLE-{les}", "weights_lock", dict(state="locked", whole_sha=res[les]["shas"]["whole"], before_sha=res[les]["shas"]["before"], all_shas=res[les]["shas"], trained_on="DEV chromosomes", file=os.path.relpath(LOCKJ, R())),
                              t[:10], t, "derived", {"name": "wholelearn:lock"}, inputs=tuple(F["lessons"][les]["layer_facts"])) for les in todo])
    for les in todo:
        print(les, "locked: before", res[les]["shas"]["before"], "whole cell", res[les]["shas"]["whole"], f"({res[les]['seconds']}s)")


# ---------------------------------------------------------------- 5-7: declare, test, write
def _read():
    return [json.loads(x) for x in open(LEDGER)] if os.path.exists(LEDGER) else []


def text(les):
    L = LESSONS[les]; F = json.load(open(FITJ))["lessons"][les]; K = json.load(open(LOCKJ))["lessons"][les]
    return TEXT.format(les=les, ask=L["ask"], before=", ".join(F["before"]), add=", ".join(L["add"]) + f" ({len(F['added'])} columns)", sha_b=K["shas"]["before"], sha_w=K["shas"]["whole"],
                       metric="AUC" if L["task"] == "bin" else ("Spearman correlation, mean over the time points" if L["time"] else "Spearman correlation"))


def declare():
    todo, F = open_lessons(); have = {r["id"] for r in _read() if r["op"] == "declare"}; new = []; K = json.load(open(LOCKJ))["lessons"]
    with open(LEDGER, "a") as f:
        for les in todo:
            if CID[les] in have:
                continue
            f.write(json.dumps(dict(op="declare", id=CID[les], at=cbb.now(), code_sha=code_sha(), commit=gx._git("rev-parse", "HEAD").stdout.strip(), claim=text(les), lesson=les, weights_locked=K[les]["shas"],
                                    fitted={k: v for k, v in F["lessons"][les].items() if k != "layer_facts"}, trial=False), sort_keys=True, default=float) + "\n"); new.append(CID[les])
    print("declared", new); return new


def test():
    todo, F = open_lessons(); claims = [CID[les] for les in todo]
    head = gx._git("show", "HEAD:rem/atlas/cellbrain_ledger.jsonl").stdout; dec = {json.loads(x)["id"]: json.loads(x) for x in head.splitlines() if x.strip() and json.loads(x)["op"] == "declare"}
    for cid in claims:
        if cid not in dec or dec[cid]["code_sha"] != code_sha():
            raise SystemExit(f"{cid}: not declared in HEAD, or the code or the locked weights changed since")
    if any(r["op"] == "result" and r["id"] in claims for r in _read()):
        raise SystemExit("already tested")
    t0 = time.time(); out, todo = score_all(EXAM, "exam"); q = nl.bh([out[c]["sign_p"] for c in claims])
    for c, x in zip(claims, q):
        out[c]["bh_q"] = float(x); out[c]["counts_for_learning"] = bool(out[c]["gate"]["verdict"] == "PASS" and x < 0.10)
    allr = json.load(open(TESTJ)) if os.path.exists(TESTJ) else {}; allr.update(out); json.dump(allr, open(TESTJ, "w"), indent=1, default=float)
    t = cbb.now(); src = {"name": "wholelearn", "code_sha": code_sha()}; refs = tuple(sorted({r for les in todo for r in F["lessons"][les]["layer_facts"]}))
    cbb.bank().add_many([Fact(f"CLAIM-{cid}", "wholelearn_test", out[cid], t[:10], t, "derived", src, inputs=refs) for cid in claims])
    with open(LEDGER, "a") as f:
        for cid in claims:
            f.write(json.dumps(dict(op="result", id=cid, at=cbb.now(), code_sha=code_sha(), inputs=LAYERS, **out[cid]), sort_keys=True, default=float) + "\n"); print(cid, out[cid]["gate"]["verdict"], "q", round(out[cid]["bh_q"], 4), flush=True)
    print(f"({time.time() - t0:.0f}s; locked weights only, nothing trained)")


def write():
    T = json.load(open(TESTJ)) if os.path.exists(TESTJ) else {}; Fall = json.load(open(FITJ)); F = Fall["lessons"]; K = json.load(open(LOCKJ))["lessons"] if os.path.exists(LOCKJ) else {}
    d = json.load(open(nl.BLOCKS)); blocks = d["blocks"]; learnt, failed = [], []
    for les in LESSONS:
        L_ = F[les]
        if L_.get("done"):
            continue
        if not L_["gate"]:
            st = "trial on DEV" if L_.get("closed") else "gate on DEV"; failed.append(dict(lesson=les, stage=st, why=L_.get("closed", "the whole-cell block was not better than the before block on DEV chromosomes it was not trained on"))); L_["done"] = f"not taken to EXAM ({st})"; continue
        r = T[CID[les]]
        if not r["counts_for_learning"]:
            failed.append(dict(lesson=les, stage="confirm on EXAM", claims=[CID[les]], why=f"{CID[les]} {r['gate']['verdict']} (whole cell {r['median_whole']:.3f}, before {r['median_before']:.3f}, q {r['bh_q']:.3f})")); L_["done"] = "failed on EXAM"; continue
        k = K[les]; b = dict(k["blocks"]["whole"], lesson=les, inputs=k["inputs_before"] + k["inputs_added"], fill=k["fill"], K=k["K"], task=k["task"], time=k["time"], locked_sha=k["shas"]["whole"])
        names, vals = nc.flat_block(b)
        new = dict(name="neuro." + les, claims=[CID[les]], names=names, values=vals, neuro=b, how=f"learnt by the whole-cell learner (wholelearn.py): plain weighted sum + three nets of 16 neurons of He et al. 2024 (hh2), fluid until validation "
                   f"stopped improving on the DEV chromosomes, then locked (sha {b['locked_sha']}); inputs: the gene's start on the DNA and the whole K562 cell from the bank ({len(b['inputs'])} columns); asked: {LESSONS[les]['ask']}; "
                   f"on EXAM {r['score']} {r['median_whole']:.3f} against {r['median_before']:.3f} before ({CID[les]})")
        blocks = [x for x in blocks if x["name"] != new["name"]] + [new]; learnt.append(les); L_["done"] = "learnt"
    d["blocks"] = blocks; json.dump(d, open(nl.BLOCKS, "w"), indent=1, default=float); json.dump(Fall, open(FITJ, "w"), indent=1, default=float)
    fb = _load("foldbrain"); before = json.load(open(fb.WJSON))["entity"]; fb.build(); after = json.load(open(fb.WJSON))["entity"]; net = fb.FoldBrain.load(); checks = {}
    for les in learnt:
        tb, tw, Xa = load_tab(les); te = nl.rows(tb, EXAM); z = np.load(os.path.join(CACHE, les + ".npz")); Xraw = np.concatenate([z["X0"], z["Xa"]], 2)[te]
        checks[les] = dict(recorded=T[CID[les]]["median_whole"], brain_numpy=med(nl.score(tw, te, net.neuro(les, Xraw), tb["Y"], EXAM)))
    t = cbb.now(); bank = cbb.bank(); facts = []
    for les in learnt + [f["lesson"] for f in failed]:
        cl = bank.facts("CLAIM-" + CID[les], "wholelearn_test"); st = "learnt" if les in learnt else next(f for f in failed if f["lesson"] == les)
        facts.append(Fact(f"LESSON-WHOLE-{les}", "whole_lesson", dict(asked=LESSONS[les]["ask"], outcome=st, dev={x: F[les][x] for x in ("dev_median", "whole_vs_before", "each_group_added_alone", "each_group_left_out", "gate")}, network=after if les in learnt else None),
                          t[:10], t, "derived", {"name": "wholelearn:write"}, inputs=tuple(F[les]["layer_facts"]) + ((cl[-1].ref,) if cl else ())))
    bank.add_many(facts); old = json.load(open(STATE)) if os.path.exists(STATE) else dict(cycles=[]); old = old if "cycles" in old else dict(cycles=[dict(old, cycle=1)])
    old["cycles"].append(dict(cycle=len(old["cycles"]) + 1, at=t, learnt=learnt, failed=failed, network_before=before, network_after=after, numpy_check=checks)); json.dump(old, open(STATE, "w"), indent=1, default=float)
    print(f"\nlearnt: {learnt}\nnot learnt: {[(f['lesson'], f['stage']) for f in failed]}\nnetwork {before} -> {after}\nnumpy check: {json.dumps(checks)}")


def status():
    print(json.dumps(json.load(open(STATE)), indent=1) if os.path.exists(STATE) else "no cycle finished yet")


if __name__ == "__main__":
    {"tables": lambda: print(json.dumps({k: {x: y for x, y in v.items() if x not in ("layer_facts", "added")} for k, v in tables().items()}, indent=1)), "fit": fit, "trial": trial, "lock": lock, "declare": declare, "test": test, "write": write, "status": status, "trial2": trial2, "reopen": lambda: reopen(sys.argv[2], sys.argv[3])}[sys.argv[1]]()

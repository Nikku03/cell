"""NEUROLEARN -- the hybrid: the cell brain with the neurons of He et al. 2024, learning by itself from the memory bank.

Asked by the user: "lets make the model more advanced by using the brain model we have and this models neurons
https://pubmed.ncbi.nlm.nih.gov/39152312/. so i want best of both worlds and now that we have self learning program,
connect it to memory bank and let it run. see what it learns(the new hybrid that you will build)."

BEST OF BOTH
  from the brain    the memory bank (every dataset is a LAYER fact with a checksum; what is learnt is written back as
                    facts that cite what they were learnt from), the network as an entity named by its weights
                    (NN-<sha>), and the rule that a weight changes only through evidence (foldlearn.py).
  from the paper    the neuron with an inner state (neurocell.py, re-written from the authors' code: `hh` as in the
                    paper's image-task networks, `hh2` as in its control-task networks), trained as in the paper, and
                    the paper's comparison: H such neurons against H simple neurons (`lif`) and against 4 x H simple
                    neurons (`lif4`).
THE HYBRID BLOCK: the brain's plain weighted sum of the bank's inputs, PLUS a layer of H = 16 paper neurons that learns
what the plain sum misses (trained on top of the plain answer; three nets with different random starts, mean). The
brain's weights stay; the neurons are added. Which of the paper's two versions a lesson uses is picked on DEV.
DESIGN 1 (tried first, DEV only, nothing declared; outputs/foldbrain/neuro_fit_design1.json): the 16 neurons REPLACED
the plain weights (hh only). On DEV that beat the plain weights in 1 of 10 lessons (copy_timing) and was worse on the
gene time courses (0.54 against 0.61, 0.58 against 0.63): a neuron that never forgets cannot follow a changing signal.
Design 2 above is what is fitted, declared and tested.

CONNECTED TO THE MEMORY BANK: a LESSON is a question the bank can pose AND answer: inputs and the true answer are both
read from the bank's layers (through cellbrain_bank.layer, which refuses a file whose checksum changed). The learner
asks the bank which layers it holds; a lesson whose layers are missing waits. What is learnt goes back into the bank:
the claim records, a record per lesson, and the weights of every block that earned its place.

THE LOOP (the house rules of foldlearn.py; DEV = odd autosomes, EXAM = even autosomes)
  1 fit      on DEV only. Two halves of the DEV chromosomes cross-check each other; every unit type is trained on one
             half and scored on the other (learning rate picked on a validation part of the first half, then frozen).
  2 gate     the hybrid block (the better of hh / hh2 on DEV) must be BETTER than the plain weights alone on DEV (gain rule below); otherwise the
             lesson stops here, the brain keeps its plain weights, and EXAM is not touched for it.
  3 trial    the lesson's test is run inside DEV with outcomes hidden: its two safety checks must behave.
  4 declare  the claims go into the ledger with the DEV record and the code sha; committed by the loop.
  5 confirm  scored ONCE on the EXAM chromosomes (trained on all DEV chromosomes), with controls.
  6 write    only a lesson whose claim PASSED, whose controls held and which survives Benjamini-Hochberg q < 0.10 over
             the cycle's claims writes its neurons into the network (new name NN-<sha>). Else nothing changes.
Gain rule (BETTER), as everywhere: one-sided sign test p < 0.05 over the chromosomes AND median gain >= +0.01.
Score of a chromosome: AUC for a yes / no answer, Spearman correlation for an amount; for a time course the mean over
the time points.

LESSONS (what is asked / what is given; all read from the bank)
  static, one answer per item, each input held for 15 steps (the paper's number)
   gene_on      is a K562 gene on (TPM >= 1)?  / seven tracks at its start (open, methylation, CpG count, methylation x
                CpGs, share under H3K27me3, share under H3K9me3) and the zone value of its bin
   gene_wakes   does a sleeping gene (TPM < 0.5) wake up (TPM >= 1) after 72 h of PMA?  / the same seven
   sign_in_use  is a possible stop sign (CTCF motif) bound in K562?  / motif score, methylation at the site, six
                histone marks of its 25 kb bin
   copy_timing  when is a 100 kb stretch copied (Repli-seq)?  / six histone marks and methylation
   zone         which large zone is a 100 kb stretch in (compartment value)?  / the same seven
  over time, each measured time point held for 5 steps, the neurons keep their state between time points
   rna_k562, rna_thp1, rna_a549    a gene's RNA level (log2 change from 0 h) at each later time point, measured in one
                set of replicates  / how strongly the gene is being read at that time point (intron signal, the OTHER
                replicates), and the time since the previous point. RNA piles up from reading, so the past matters.
   fold_thp1, fold_a549            how strongly a gene is read at each later time point  / the change of the loops
                at its start and of the zone value of its bin at that time point, and the time since the previous one.
  The plain weights: a logistic / ridge model on the same inputs. For a time course the plain model gets a memory made
  by hand (per time point: the inputs now, at the previous point, and their running mean): the strongest plain rival.
  `plain_now` (no memory) is reported next to it.

CLAIMS (one per lesson that passes the gate; two on the paper's statement)
   NRN-<L>-A  THE HYBRID BLOCK (PLAIN WEIGHTS + NEURONS) ANSWERS LESSON <L> BETTER THAN THE PLAIN WEIGHTS ALONE. PASS: gain
              rule on score(hybrid) - score(plain) over the 11 EXAM chromosomes.
              Controls: with the answers shuffled among the items of each chromosome (both nets re-trained) the claim
              must not pass; with a planted answer that no weighted sum can give (static: the product of the first two
              inputs; time course: the size of the running sum of the first input; noise added) it must pass.
   (in P1 and P2 every unit type sits on top of the same plain weights; 'the paper's neuron' is the version the
   lesson's hybrid block uses)
   NRN-P1     AT THE SAME SIZE THE PAPER'S NEURON BEATS THE SIMPLE NEURON. PASS: it is BETTER than lif (gain rule over
              the EXAM chromosomes) in more than half of the lessons taken to EXAM (at least 3 lessons).
              Controls: the paper's neuron against itself with other random starts must not pass by the same count; on
              the planted memory answer (rna_k562 inputs, DEV chromosomes only) hh must be BETTER than lif.
   NRN-P2     ONE OF THE PAPER'S NEURONS DOES THE WORK OF FOUR SIMPLE ONES. PASS: 16 of them are not worse than lif4
              (64 units) -- median over the EXAM chromosomes of score(paper's) - score(lif4) >= -0.01 -- in more than half
              of the lessons taken to EXAM (at least 3). Reported with it: in how many lessons size matters at all
              (lif4 BETTER than lif).
              Controls: on the planted product answer (gene_on inputs, DEV only) the plain weights must NOT count as
              'not worse' than lif4 (the check can tell a weaker unit); the paper's neuron against itself with other
              random starts must count as 'not worse' by the same count.
   NRN-P1 and NRN-P2 write no weights; they are judged by their rule and controls and stay out of the
   Benjamini-Hochberg family, which is the A claims.
CYCLE 2 -- does what the neurons learnt hold in other cell types? (lesson copy_timing_other_cells)
   The block neuro.copy_timing was trained on K562 only. It is now run, unchanged, on the same seven tracks of GM12878,
   IMR-90 and HepG2 (each standardised within its cell type, as always) and scored against those cells' own Repli-seq.
   Gate on DEV chromosomes (the claim's rule there); trial: controls on DEV; then
   NRN-COPY-T  THE K562-TRAINED HYBRID BLOCK TELLS COPY TIMING IN OTHER CELL TYPES BETTER THAN ITS OWN PLAIN WEIGHTS.
               Per cell type: gain rule on Spearman(hybrid) - Spearman(plain part of the same block) over the 11 EXAM
               chromosomes. PASS: in at least 2 of the 3 cell types.
               Controls (same count rule): tracks moved 10 Mb along the chromosome must not pass; a planted answer
               (the hybrid block's own answer + noise of the same spread) must pass.
CYCLE 3 -- FLUID UNTIL IT HAS LEARNT, LOCKED FOR THE TEST (asked by the user: "Also make weights fluid unit it learns
   and lock for test"; `fluid fit | trial | lock | declare | test | write`).
   FLUID: while a block learns, every number in it may move (neurocell.py): the plain weights under the neurons, the
   neurons' weights, and each neuron's own inner numbers (gate rates and time step of the paper's neuron; leak and
   threshold of the simple neuron). In cycles 1-2 the plain weights and the inner numbers were fixed. Training runs
   until the block has stopped learning (15 passes over the data without a better validation loss).
   LOCKED: after the gate and the trial, `lock` trains each block once on all DEV chromosomes and freezes it: the block
   (and its control blocks) is written to outputs/foldbrain/neuro_locked.json with a name = sha of its numbers; the
   declaration carries those names and is committed. `test` then only RUNS the locked numbers on the EXAM chromosomes
   with numpy: it refuses a block whose numbers no longer match its name, and it checks that the training library was
   never loaded in the scoring processes. (In cycles 1-2 the test run itself trained on DEV and then scored EXAM.)
   All ten lessons are posed again, because the design changed. Gate on DEV (two halves cross-check; the better of
   hh / hh2): a lesson not yet learnt -- the fluid block must be BETTER than the plain weights alone; a lesson already
   learnt (copy_timing, zone) -- the fluid block must be BETTER than the frozen design of cycle 1 trained on the same
   schedule, else the stored block stays and EXAM is not touched.
   NRN-<L>-F  THE FLUID BLOCK, LOCKED BEFORE THE TEST, ANSWERS LESSON <L> BETTER THAN THE PLAIN WEIGHTS ALONE (for a
              lesson already learnt: BETTER THAN THE BLOCK STORED IN THE NETWORK). PASS: gain rule over the 11 EXAM
              chromosomes. Controls (blocks trained and locked on DEV like the real one): answers shuffled among the
              items of each chromosome must not pass; the planted answer (as in cycle 1) must pass.
   NRN-P1 / NRN-P2 (the paper's statement, wording of cycle 1; never declared before) are declared if at least 3
              lessons reach EXAM: every unit type fluid and locked. P1 controls: the paper's neuron against itself
              with other random starts must not pass by the same count; on the planted memory answer (rna_k562
              inputs, DEV only) the fluid paper's neuron must be BETTER than the simple neuron with the paper's fixed
              leak. P2 controls as in cycle 1 (plain against fluid lif4 on the planted product answer; twin).
   On a PASS the locked block itself goes into the network (it is not trained again). A lesson that does not pass the
   gate stays FLUID (not learnt, nothing locked); it can be posed again when the design or the data change.
   `fluid drill` (DEV chromosomes only, no claim): the lock is exercised end to end -- blocks of two lessons are trained
   on six DEV chromosomes and locked, then only run on the other five; a locked block with one number nudged by
   0.000001 must be refused. `fluid seal` gives the blocks already in the network their lock name.
`inside` (DEV chromosomes, a description, no claim): what the neuron layer adds to the plain sum -- the correction is
   regressed on every squared input and every product of two inputs; the terms that explain most of it are reported.
NOT: the full Hodgkin-Huxley neuron with voltage-dependent gates is not used (the paper's learning networks do not use
it either; see neurocell.py). One layer of 16 units, no search over sizes. The EXAM chromosomes are the ones used since
G16; `status` counts the uses.

Run: python3 -I rem/atlas/neurolearn.py tables | fit | trial | declare | test | write | status | cycle | inside | transfer fit|declare|test | fluid fit|trial|lock|declare|test|write|drill|seal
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
TRIAL = "--trial" in sys.argv


def _load(name):
    argv = sys.argv; sys.argv = [sys.argv[0]]
    s = importlib.util.spec_from_file_location(name, os.path.join(HERE, name + ".py")); m = importlib.util.module_from_spec(s); s.loader.exec_module(m)
    sys.argv = argv; return m


fl = _load("foldlearn"); nc = _load("neurocell")
et = fl.et; gx, cbb, Fact, spearman, chrom_gain, ctl = et.gx, et.cbb, et.Fact, et.spearman, et.chrom_gain, et.ctl
LEDGER = gx.LEDGER
OUT = R("outputs", "foldbrain")
FITJ, TESTJ, BLOCKS, STATE = (os.path.join(OUT, f) for f in ("neuro_fit.json", "neuro_tests.json", "neuro_blocks.json", "neuro_state.json"))
CACHE = os.path.join(cbb.HOME, "neuro")              # lesson tables and candidate blocks: local only (some layers have no licence)
DEV, EXAM, AUTO = et.DEV, et.EXAM, et.AUTO
SEED = 20261210
H, BIG, SEEDS, TWIN, CAP, WORKERS = 16, 64, (0, 1, 2), (3, 4, 5), 8000, 4
KIND = {"ann": ("ann", H), "lif": ("lif", H), "hh": ("hh", H), "hh2": ("hh2", H), "lif4": ("lif", BIG)}
ARMS = ("plain", "ann", "lif", "hh", "hh2", "lif4")          # every neural arm sits on top of the plain weights
PAPER = ("hh", "hh2")
G7 = "seven tracks at the gene's start (open, methylation, CpG count, methylation x CpGs, share under H3K27me3, share under H3K9me3) and the zone value of its bin"
B7 = "six histone marks and methylation"
LESSONS = {
    "gene_on": dict(code="ON", time=False, task="bin", layers=["K562_PMA_3D", "LOOPCODE_K562", "EPI_ENCODE"], held="K562 genes", ask="is a K562 gene on (TPM >= 1)?", given=G7),
    "gene_wakes": dict(code="WAKE", time=False, task="bin", layers=["K562_PMA_3D", "LOOPCODE_K562", "EPI_ENCODE"], held="K562 genes", ask="does a sleeping K562 gene (TPM < 0.5) wake up (TPM >= 1) after 72 h of PMA?", given=G7),
    "sign_in_use": dict(code="SIGN", time=False, task="bin", layers=["EPI_ENCODE", "LOOPCODE_K562"], held="K562 stop-sign sites", ask="is a possible stop sign (CTCF motif) bound in K562?",
                        given="motif score, methylation at the site, six histone marks of its 25 kb bin"),
    "copy_timing": dict(code="COPY", time=False, task="reg", layers=["EPI_ENCODE", "LOOPCODE_K562"], held="K562 copy timing (100 kb)", ask="when is a 100 kb stretch copied in K562 (Repli-seq)?", given=B7),
    "zone": dict(code="ZONE", time=False, task="reg", layers=["EPI_ENCODE", "LOOPCODE_K562", "K562_PMA_3D"], held="K562 large zones (100 kb)", ask="which large zone is a 100 kb stretch in (K562 compartment value)?", given=B7),
    "rna_k562": dict(code="RNAK", time=True, task="reg", layers=["K562_PMA_3D"], held="K562 gene time course", ask="a gene's RNA level at 7 time points after PMA (30 min to 72 h)",
                     given="how strongly the gene is being read (intron signal, other replicate) at that time point, and the time since the previous point"),
    "rna_thp1": dict(code="RNAT", time=True, task="reg", layers=["THP1_LPIF_3D"], held="THP-1 gene time course", ask="a gene's RNA level at 7 time points after LPS + interferon (30 min to 24 h)",
                     given="how strongly the gene is being read (intron signal, other replicate) at that time point, and the time since the previous point"),
    "rna_a549": dict(code="RNAA", time=True, task="reg", layers=["A549_DEX_3D"], held="A549 gene time course", ask="a gene's RNA level at 4 time points after dexamethasone (1 to 12 h)",
                     given="how strongly the gene is being read (intron signal, other replicates) at that time point, and the time since the previous point"),
    "fold_thp1": dict(code="FOLDT", time=True, task="reg", layers=["THP1_LPIF_3D"], held="THP-1 gene time course", ask="how strongly a gene is read at 7 time points after LPS + interferon",
                      given="the change of the loops at the gene's start and of the zone value of its bin at that time point, and the time since the previous point"),
    "fold_a549": dict(code="FOLDA", time=True, task="reg", layers=["A549_DEX_3D"], held="A549 gene time course", ask="how strongly a gene is read at 4 time points after dexamethasone",
                      given="the change of the loops at the gene's start and of the zone value of its bin at that time point, and the time since the previous point"),
}
CID = {les: f"NRN-{L['code']}-A" for les, L in LESSONS.items()}
LAYERS = sorted({n for L in LESSONS.values() for n in L["layers"]})
TEXT_A = ("THE HYBRID BLOCK (the brain's plain weighted sum + 16 neurons of He et al. 2024, version {ver}, trained on top of it) ANSWERS LESSON {les} BETTER THAN THE PLAIN WEIGHTS ALONE. Asked: {ask} Given: {given}. "
          "Trained on the DEV chromosomes. PASS: gain rule (one-sided sign test p < 0.05 and median gain >= +0.01) on score(hybrid) - score(plain) over the 11 EXAM chromosomes; score = {metric}. "
          "Controls: answers shuffled among the items of each chromosome (both re-trained) must not pass; a planted answer no weighted sum can give ({plant}; noise added) must pass.")
TEXT_P = {"NRN-P1": "AT THE SAME SIZE THE PAPER'S NEURON BEATS THE SIMPLE NEURON (every unit type on top of the same plain weights; the paper's neuron = the version the lesson's hybrid block uses). PASS: 16 of them are BETTER than "
                    "lif (16 units) by the gain rule over the EXAM chromosomes in more than half of the lessons taken to EXAM (at least 3 lessons). Controls: the paper's neuron against itself with other random starts must not pass by "
                    "the same count; on the planted memory answer (rna_k562 inputs, DEV chromosomes only) hh must be BETTER than lif.",
          "NRN-P2": "ONE OF THE PAPER'S NEURONS DOES THE WORK OF FOUR SIMPLE ONES. PASS: 16 of them are not worse than lif4 (64 units): median over the EXAM chromosomes of score(paper's) - score(lif4) >= -0.01, in more than half of "
                    "the lessons taken to EXAM (at least 3). Reported: in how many lessons lif4 is BETTER than lif. Controls: on the planted product answer (gene_on inputs, DEV only) the plain weights must NOT count as 'not worse' "
                    "than lif4; the paper's neuron against itself with other random starts must count as 'not worse' by the same count."}


def code_sha():
    h = hashlib.sha256()
    for f in ("neurolearn.py", "neurocell.py", "foldlearn.py", "epitest.py"):
        h.update(open(os.path.join(HERE, f), "rb").read())
    h.update(open(FITJ, "rb").read())
    for n in LAYERS:
        h.update(cbb.bank().facts(f"LAYER-{n}", "layer")[-1].value["sha256"].encode())
    return h.hexdigest()[:16]


# ---------------------------------------------------------------- the bank poses the lessons
def ask_bank():
    """which lessons can the bank pose? (every layer present and unchanged)"""
    out = {}
    for les, L in LESSONS.items():
        try:
            out[les] = dict(available=True, layer_facts=[cbb.layer(n)[0].ref for n in L["layers"]])
        except (KeyError, RuntimeError) as e:
            out[les] = dict(available=False, why=str(e))
    return out


def _genes(D):
    G = fl.gene_table(D); names = list(fl.OFFER) + ["zone"]; X = np.c_[fl.mx(G, list(fl.OFFER)), G["zone"]]; ok = G["ok"]; s = ok & (G["tpm0"] < 0.5)
    return names, dict(X=X[ok], Y=G["on"][ok], chrom=G["chrom"][ok]), dict(X=X[s], Y=G["tpm72"][s] >= 1, chrom=G["chrom"][s])


def _sites(D):
    S = et.sites(D); key = {(str(c), int(s)): i for i, (c, s) in enumerate(zip(D["bc"], D["bs"]))}; b = np.array([key.get((c, int(p) // 25000 * 25000), -1) for c, p in zip(S["chrom"], S["pos"])])
    ok = (b >= 0) & np.isfinite(S["meth_k562"]) & np.isin(S["chrom"], AUTO); X = np.c_[S["score"], S["meth_k562"], D["X6"]["k562"][np.maximum(b, 0)]]
    return ["motif_score", "methylation_at_site"] + [m + "_25kb" for m in D["marks"]], dict(X=X[ok], Y=S["bound_k562"][ok], chrom=S["chrom"][ok])


def _bins(D):
    bc = D["A"]["bin_chrom"].astype(str); X = et.x100(D, et.x7(D, "k562")); rt = D["EP"]["rt_k562"].astype(float); e1 = D["e1_100"]; base = np.isin(bc, AUTO) & np.isfinite(X).all(1); a, b = base & np.isfinite(rt), base & np.isfinite(e1)
    return D["marks"] + ["methylation"], dict(X=X[a], Y=rt[a], chrom=bc[a]), dict(X=X[b], Y=e1[b], chrom=bc[b])


def _course(Z):
    cols = [str(c) for c in Z["rna_cols"]]; times = sorted({int(c.split("_")[0]) for c in cols}); reps = sorted({c.split("_")[1] for c in cols}); ch = Z["chrom"].astype(str)
    mean = lambda arr, t, rs: arr[:, [cols.index(f"{t}_{r}") for r in rs]].mean(1); it, tp = Z["intron"].astype(float), Z["tpm"].astype(float); fin = np.isfinite(it).all(1)
    d = fin & np.isin(ch, DEV); c = float(np.median(it[d][it[d] > 0])); itz = np.where(fin[:, None], it, 0.0)             # pseudo-count from DEV chromosomes
    lfc = lambda arr, t, rs, pc: np.log2((mean(arr, t, rs) + pc) / (mean(arr, 0, rs) + pc)); gap = np.log10(np.diff(times))
    return dict(cols=cols, times=times, reps=reps, ch=ch, it=itz, tp=tp, fin=fin, c=c, lfc=lfc, gap=gap, later=times[1:])


def _rna(Z):
    C = _course(Z); A_, B_ = C["reps"][:len(C["reps"]) // 2], C["reps"][len(C["reps"]) // 2:]; ok = np.isin(C["ch"], AUTO) & C["fin"] & (C["tp"].mean(1) >= 1) & (C["it"].mean(1) >= C["c"])
    x = np.stack([C["lfc"](C["it"], t, A_, C["c"]) for t in C["later"]], 1); y = np.stack([C["lfc"](C["tp"], t, B_, 1.0) for t in C["later"]], 1); X = np.stack([x, np.broadcast_to(C["gap"], x.shape)], 2)
    return ["reading_now", "log10_minutes_since_previous_point"], dict(X=X[ok], Y=y[ok], chrom=C["ch"][ok]), dict(times_min=C["later"], replicates_given=A_, replicates_asked=B_)


def _fold(Z):
    C = _course(Z); ch, tss = C["ch"], Z["tss"].astype(np.int64); assert [int(c) for c in Z["e1_cols"]] == C["times"] and Z["loop_lfc"].shape[1] == len(C["times"])
    an, lf = Z["loop_anchor"], Z["loop_lfc"].astype(float); idx = {}
    for j, a in enumerate(an):
        idx.setdefault((str(a[0]), int(a[1]) // 10000), []).append(j); idx.setdefault((str(a[3]), int(a[4]) // 10000), []).append(j)
    key = {(str(c), int(s)): i for i, (c, s) in enumerate(zip(Z["bin_chrom"], Z["bin_start"]))}; e1 = Z["e1"].astype(float); n = len(tss); L_ = np.full((n, len(C["times"])), np.nan); E = np.full_like(L_, np.nan)
    for i in range(n):
        js = sorted({j for k in (-1, 0, 1) for j in idx.get((ch[i], int(tss[i]) // 10000 + k), [])}); b = key.get((ch[i], int(tss[i]) // 100000 * 100000), -1)
        if js:
            L_[i] = lf[js].mean(0)
        if b >= 0:
            E[i] = e1[b]
    ok = np.isin(ch, AUTO) & C["fin"] & (C["it"].mean(1) >= C["c"]) & np.isfinite(L_).all(1) & np.isfinite(E).all(1)
    y = np.stack([C["lfc"](C["it"], t, C["reps"], C["c"]) for t in C["later"]], 1); X = np.stack([L_[:, 1:] - L_[:, :1], E[:, 1:] - E[:, :1], np.broadcast_to(C["gap"], y.shape)], 2)
    return ["loop_change_at_start", "zone_change_of_bin", "log10_minutes_since_previous_point"], dict(X=X[ok], Y=y[ok], chrom=ch[ok]), dict(times_min=C["later"])


def tables():
    """every lesson's table (inputs, true answers, chromosome of each item), built from the bank's layers; cached locally."""
    os.makedirs(CACHE, exist_ok=True); av = ask_bank(); T = {}; meta = {}; t0 = time.time()
    if any(av[les]["available"] for les in ("gene_on", "gene_wakes", "sign_in_use", "copy_timing", "zone")):
        D = et.load(); n, T["gene_on"], T["gene_wakes"] = _genes(D); meta["gene_on"] = meta["gene_wakes"] = dict(inputs=n)
        n, T["sign_in_use"] = _sites(D); meta["sign_in_use"] = dict(inputs=n); n, T["copy_timing"], T["zone"] = _bins(D); meta["copy_timing"] = meta["zone"] = dict(inputs=n); del D
    for cell, layer in (("k562", "k562_pma_3d"), ("thp1", "thp1_lpif_3d"), ("a549", "a549_dex_3d")):
        les = "rna_" + cell
        if av[les]["available"]:
            Z = np.load(os.path.join(cbb.LAY, layer + ".npz")); n, T[les], m = _rna(Z); meta[les] = dict(inputs=n, **m)
            if "fold_" + cell in LESSONS and av["fold_" + cell]["available"]:
                n, T["fold_" + cell], m = _fold(Z); meta["fold_" + cell] = dict(inputs=n, **m)
    for les, t in T.items():
        X = np.asarray(t["X"], np.float32); X = X[:, None, :] if X.ndim == 2 else X; Y = np.asarray(t["Y"], np.float32); Y = Y.reshape(len(Y), -1, 1)
        np.savez(os.path.join(CACHE, les + ".npz"), X=X, Y=Y, chrom=np.asarray(t["chrom"]).astype(str)); av[les].update(meta[les], items=int(len(X)), items_dev=int(np.isin(t["chrom"], DEV).sum()), time_points=int(X.shape[1]))
        if LESSONS[les]["task"] == "bin":
            av[les]["share_yes"] = float(Y.mean())
        print(les, X.shape, Y.shape, f"({time.time() - t0:.0f}s)", flush=True)
    json.dump(av, open(os.path.join(CACHE, "tables.json"), "w"), indent=1); return av


def load_tab(les):
    z = np.load(os.path.join(CACHE, les + ".npz")); return dict(LESSONS[les], name=les, X=z["X"], Y=z["Y"], chrom=z["chrom"].astype(str))


# ---------------------------------------------------------------- the unit types on one lesson
def rows(tab, chroms):
    return np.nonzero(np.isin(tab["chrom"], chroms))[0]


def cap(idx, seed):
    return np.sort(np.random.default_rng(seed).choice(idx, CAP, replace=False)) if len(idx) > CAP else idx


def scale(tab, tr, Y):
    X = tab["X"][tr]; mu = X.mean((0, 1)); sd = X.std((0, 1)) + 1e-6; reg = tab["task"] == "reg"; return mu, sd, (float(Y[tr].mean()) if reg else 0.0), (float(Y[tr].std() + 1e-6) if reg else 1.0)


def plain(tab, tr, te, Y, now=False):
    """the brain's plain weights on the lesson: answers for the rows te and tr, and the weights (for a time course: with the hand-made memory)."""
    from sklearn.linear_model import LogisticRegression, Ridge
    mu, sd, _, _ = scale(tab, tr, Y); Ztr, Zte = (tab["X"][tr] - mu) / sd, (tab["X"][te] - mu) / sd; T = Ztr.shape[1]; binary = tab["task"] == "bin"; out, ins = np.zeros((len(te), T, 1)), np.zeros((len(tr), T, 1))
    mk = (lambda: LogisticRegression(max_iter=500)) if binary else (lambda: Ridge(alpha=1.0)); pr = lambda f, A: f.decision_function(A) if binary else f.predict(A); co, ic = [], []
    if tab["time"] and not now:
        Ltr, Lte = nc.lag(Ztr), nc.lag(Zte)
        for t in range(T):
            f = mk().fit(Ltr[:, t], Y[tr][:, t, 0]); out[:, t, 0] = pr(f, Lte[:, t]); ins[:, t, 0] = pr(f, Ltr[:, t]); co.append(np.ravel(f.coef_).tolist()); ic.append(float(np.ravel(f.intercept_)[0]))
    else:
        f = mk().fit(Ztr.reshape(-1, Ztr.shape[2]), Y[tr].reshape(-1)); out[:, :, 0] = pr(f, Zte.reshape(-1, Zte.shape[2])).reshape(len(te), T); ins[:, :, 0] = pr(f, Ztr.reshape(-1, Ztr.shape[2])).reshape(len(tr), T)
        co, ic = [np.ravel(f.coef_).tolist()], [float(np.ravel(f.intercept_)[0])]
    return out, ins, dict(lag=bool(tab["time"] and not now), coef=co, intercept=ic)


def neural(tab, tr, te, Y, arm, base, lr=None, seeds=SEEDS, keep=False):
    """a layer of units trained ON TOP of the plain answer `base` = (answers for te, answers for tr, weights): returns plain + what the layer adds."""
    kind, h = KIND[arm]; mu, sd, ym, ys = scale(tab, tr, Y); Ztr = ((tab["X"][tr] - mu) / sd).astype(np.float32); Yt = ((Y[tr] - ym) / ys).astype(np.float32); Zte = ((tab["X"][te] - mu) / sd).astype(np.float32)
    Bt = ((base[1] - ym) / ys).astype(np.float32); K = nc.K_TIME if tab["time"] else nc.K_STATIC; go = lambda s, l: nc.train(kind, h, Ztr, Yt, tab["task"], s, l, K, Bt)
    if lr is None:
        tries = {l: go(seeds[0], l) for l in nc.LRS}; lr = min(tries, key=lambda l: tries[l][1]); nets = [tries[lr][0]]
    else:
        nets = [go(seeds[0], lr)[0]]
    nets += [go(s, lr)[0] for s in seeds[1:]]; pred = base[0] + np.mean([nc.predict(n, Zte) for n in nets], 0) * ys
    return pred, lr, (dict(plain=base[2], members=[nc.export(n) for n in nets], x_mean=mu.tolist(), x_sd=sd.tolist(), y_sd=ys, version=arm) if keep else None)


def score(tab, te, pred, Y, chroms):
    ch = tab["chrom"][te]; out = {}; binary = tab["task"] == "bin"
    for c in chroms:
        m = ch == c; v = [(et.auc(Y[te][m, t, 0] > 0.5, pred[m, t, 0]) if binary else spearman(pred[m, t, 0], Y[te][m, t, 0])) for t in range(Y.shape[1])] if m.sum() > 10 else [0.5 if binary else 0.0]
        out[c] = float(np.nanmean(np.nan_to_num(v)))
    return out


def run(tab, tr, te, Y, chroms, lrs=None, arms=ARMS, keep=()):
    """the plain weights, and every unit type on top of them, trained on rows tr and scored on rows te: {arm: {chromosome: score}}, learning rates, kept blocks."""
    base = plain(tab, tr, te, Y); sc, lrs, blocks = {"plain": score(tab, te, base[0], Y, chroms)}, dict(lrs or {}), {}
    if tab["time"]:
        sc["plain_now"] = score(tab, te, plain(tab, tr, te, Y, now=True)[0], Y, chroms)
    for a in arms:
        if a != "plain":
            p, lrs[a], b = neural(tab, tr, te, Y, a, base, lrs.get(a), keep=a in keep); sc[a] = score(tab, te, p, Y, chroms)
            if b:
                blocks[a] = b
    return sc, lrs, blocks


def permute(tab, rng):
    Y = tab["Y"].copy()
    for c in np.unique(tab["chrom"]):
        m = np.nonzero(tab["chrom"] == c)[0]; Y[m] = Y[rng.permutation(m)]
    return Y


def plant(tab, rng):
    """an answer no weighted sum of the inputs can give: static = product of the first two inputs; course = size of the running sum of the first."""
    X = tab["X"].astype(float); z = np.clip((X - X.mean((0, 1))) / (X.std((0, 1)) + 1e-6), -3, 3)
    y = np.abs(np.cumsum(z[:, :, 0], 1)) if tab["time"] else z[:, :, 0] * z[:, :, 1]; y = (y - y.mean()) / (y.std() + 1e-9) + rng.normal(0, 0.3 if tab["time"] else 0.5, y.shape)
    return ((y > np.median(y)).astype(np.float32) if tab["task"] == "bin" else y.astype(np.float32))[:, :, None]


def med(d):
    return float(np.median(list(d.values())))


def diff(a, b, chroms):
    return float(np.median([a[c] - b[c] for c in chroms]))


def _threads():
    import torch
    torch.set_num_threads(1)


# ---------------------------------------------------------------- step 1 + 2: fit and gate (DEV)
def w_fit(les):
    _threads(); t0 = time.time(); tab = load_tab(les); half = (DEV[::2], DEV[1::2]); sc = {}; lrs = None
    for tr_c, te_c in (half, half[::-1]):
        s, lrs, _ = run(tab, cap(rows(tab, tr_c), SEED), rows(tab, te_c), tab["Y"], te_c, lrs)
        for a, v in s.items():
            sc.setdefault(a, {}).update(v)
    hyb = max(PAPER, key=lambda a: med(sc[a])); g = chrom_gain(sc[hyb], sc["plain"], DEV); d = lambda a, b: dict(sign_p=(x := chrom_gain(sc[a], sc[b], DEV))["sign_p"], median_gain=x["median_gain"], better=x["passed"])
    return les, dict(items_dev=int(len(rows(tab, DEV))), dev_median={a: med(v) for a, v in sc.items()}, learning_rate=lrs, paper_neuron=hyb, hybrid_vs_plain=dict(sign_p=g["sign_p"], median_gain=g["median_gain"]),
                     on_top_of_plain={a: d(a, "plain") for a in ARMS[1:]}, hybrid_vs_lif=d(hyb, "lif"), hybrid_minus_lif4=diff(sc[hyb], sc["lif4"], DEV), hybrid_minus_ann=diff(sc[hyb], sc["ann"], DEV), gate=bool(g["passed"]), seconds=round(time.time() - t0))


def w_gates():
    _threads(); return nc.gate_report()


def pool(fn, args):
    order = sorted(args, key=lambda a: -int(LESSONS[a[0]]["time"])); out = {}; t0 = time.time()
    with cf.ProcessPoolExecutor(WORKERS) as ex:
        for f in cf.as_completed([ex.submit(fn, *a) for a in order]):
            k, v = f.result(); out[k] = v; print(f"  {k} done ({time.time() - t0:.0f}s)" + (f" gate {v['gate']} dev {json.dumps({a: round(x, 3) for a, x in v['dev_median'].items()})}" if "dev_median" in v else ""), flush=True)
    return out


def fit():
    av = tables(); todo = [les for les in LESSONS if av[les]["available"]]; old = json.load(open(FITJ))["lessons"] if os.path.exists(FITJ) else {}
    todo = [les for les in todo if not old.get(les, {}).get("done")]; res = pool(w_fit, [(les,) for les in todo])
    with cf.ProcessPoolExecutor(1) as ex:
        gates = ex.submit(w_gates).result()
    F = dict(fitted_on="DEV (odd autosomes); two halves cross-check each other", design="2: the neurons are added on top of the plain weights", seed=SEED, units=dict(hh=H, hh2=H, lif=H, lif4=BIG, ann=H, nets_per_block=len(SEEDS)),
             paper_gates=gates, lessons=dict(old))
    for les in LESSONS:
        if les in res:
            F["lessons"][les] = dict(av[les], **res[les])
        elif not av[les]["available"]:
            F["lessons"][les] = dict(av[les], gate=False, waiting=av[les]["why"])
    os.makedirs(OUT, exist_ok=True); json.dump(F, open(FITJ, "w"), indent=1, default=float); print("gates:", {k: v["gate"] for k, v in F["lessons"].items()})


def open_lessons():
    F = json.load(open(FITJ))["lessons"]; return [k for k in LESSONS if F.get(k, {}).get("gate") and not F[k].get("done")], F


# ---------------------------------------------------------------- steps 3 + 5: trial / confirm
def w_eval(les, dev, exam, lrs, hyb, tag):
    _threads(); t0 = time.time(); tab = load_tab(les); rng = np.random.default_rng(SEED + zlib.crc32(les.encode())); tr, te, Y = cap(rows(tab, dev), SEED), rows(tab, exam), tab["Y"]
    sc, _, blocks = run(tab, tr, te, Y, exam, lrs, keep=(hyb,)); g = chrom_gain(sc[hyb], sc["plain"], exam)

    def pair(Yx, seeds=SEEDS):                              # plain weights and the hybrid block, both trained on the answers Yx
        base = plain(tab, tr, te, Yx); return score(tab, te, neural(tab, tr, te, Yx, hyb, base, lrs[hyb], seeds)[0], Yx, exam), score(tab, te, base[0], Yx, exam)
    tw = pair(Y, TWIN)[0]; neg = chrom_gain(*pair(permute(tab, rng)), exam); pl = chrom_gain(*pair(plant(tab, rng)), exam); vl, v4 = chrom_gain(sc[hyb], sc["lif"], exam), chrom_gain(sc["lif4"], sc["lif"], exam)
    out = dict(lesson=les, asked=tab["ask"], given=tab["given"], score="AUC" if tab["task"] == "bin" else "Spearman", paper_neuron=hyb, items_trained_on=int(len(tr)), items_scored=int(len(te)), chromosomes=g["chromosomes"],
               median_hybrid=g["median"], median_plain=g["median_comparison"], sign_p=g["sign_p"], median_gain=g["median_gain"], passed=g["passed"], median={a: med(v) for a, v in sc.items()}, per_chromosome=sc,
               on_top_of_plain={a: dict(sign_p=(x := chrom_gain(sc[a], sc["plain"], exam))["sign_p"], median_gain=x["median_gain"], better=x["passed"]) for a in ARMS[1:]},
               hybrid_vs_lif=dict(sign_p=vl["sign_p"], median_gain=vl["median_gain"], better=vl["passed"]), lif4_vs_lif=dict(sign_p=v4["sign_p"], median_gain=v4["median_gain"], better=v4["passed"]),
               hybrid_minus_lif4=diff(sc[hyb], sc["lif4"], exam), hybrid_minus_ann=diff(sc[hyb], sc["ann"], exam),
               twin=dict(better_either_way=bool(chrom_gain(tw, sc[hyb], exam)["passed"] or chrom_gain(sc[hyb], tw, exam)["passed"]), median_difference=diff(tw, sc[hyb], exam)),
               control_detail=dict(shuffled_answers=dict(median_gain=neg["median_gain"], sign_p=neg["sign_p"]), planted_answer=dict(median_gain=pl["median_gain"], sign_p=pl["sign_p"], hybrid=pl["median"], plain=pl["median_comparison"])),
               learning_rate=lrs, seconds=round(time.time() - t0))
    json.dump(dict(blocks[hyb], lesson=les, inputs=json.load(open(os.path.join(CACHE, "tables.json")))[les]["inputs"], K=nc.K_TIME if tab["time"] else nc.K_STATIC, task=tab["task"], time=tab["time"]),
              open(os.path.join(CACHE, f"block_{les}_{tag}.json"), "w"))
    return les, ctl(out, neg["passed"], pl["passed"])


def w_global(_name):
    """controls of the two claims on the paper's statement; planted answers on DEV chromosomes only."""
    _threads(); a, b = DEV[:6], DEV[6:]; rng = np.random.default_rng(SEED + 7); out = {}
    tab = load_tab("rna_k562"); Ys = plant(tab, rng); tr, te = cap(rows(tab, a), SEED), rows(tab, b); base = plain(tab, tr, te, Ys); s = {arm: score(tab, te, neural(tab, tr, te, Ys, arm, base)[0], Ys, b) for arm in ("hh", "lif")}
    g = chrom_gain(s["hh"], s["lif"], b); out["memory_plant"] = dict(hh=g["median"], lif=g["median_comparison"], plain=med(score(tab, te, base[0], Ys, b)), sign_p=g["sign_p"], hh_better=g["passed"])
    tab = load_tab("gene_on"); Ys = plant(tab, rng); tr, te = cap(rows(tab, a), SEED), rows(tab, b); base = plain(tab, tr, te, Ys); p = score(tab, te, base[0], Ys, b); l4 = score(tab, te, neural(tab, tr, te, Ys, "lif4", base)[0], Ys, b)
    out["product_plant"] = dict(plain=med(p), lif4=med(l4), plain_minus_lif4=diff(p, l4, b), plain_counts_as_not_worse=bool(diff(p, l4, b) >= -0.01)); return "paper", out


def paper_claims(out, todo, G):
    n = len(todo); A = [out[CID[les]] for les in todo]; better = [x["hybrid_vs_lif"]["better"] for x in A]; notworse = [x["hybrid_minus_lif4"] >= -0.01 for x in A]; half = n / 2
    tw_b = sum(x["twin"]["better_either_way"] for x in A); tw_nw = sum(abs(x["twin"]["median_difference"]) <= 0.01 for x in A); per = {x["lesson"]: dict(paper_neuron=x["paper_neuron"], **x["median"]) for x in A}
    p1 = ctl(dict(lessons=n, paper_neuron_better_than_lif_in=int(sum(better)), which=[x["lesson"] for x, b in zip(A, better) if b], per_lesson=per, passed=bool(n >= 3 and sum(better) > half),
                  control_detail=dict(twin_better_in=int(tw_b), memory_plant=G["memory_plant"])), tw_b > half, G["memory_plant"]["hh_better"])
    p2 = ctl(dict(lessons=n, paper_neuron_not_worse_than_lif4_in=int(sum(notworse)), size_matters_in=int(sum(x["lif4_vs_lif"]["better"] for x in A)), median_paper_minus_lif4={x["lesson"]: x["hybrid_minus_lif4"] for x in A}, passed=bool(n >= 3 and sum(notworse) > half),
                  control_detail=dict(twin_not_worse_in=int(tw_nw), product_plant=G["product_plant"])), G["product_plant"]["plain_counts_as_not_worse"], tw_nw > half)
    return {"NRN-P1": p1, "NRN-P2": p2}


def claims_of(todo):
    closed = json.load(open(FITJ)).get("paper_claims_closed", []) if os.path.exists(FITJ) else []
    return [CID[les] for les in todo] + ([c for c in ("NRN-P1", "NRN-P2") if c not in closed] if len(todo) >= 3 else [])


def evaluate(dev, exam, tag):
    todo, F = open_lessons(); res = pool(w_eval, [(les, dev, exam, F[les]["learning_rate"], F[les]["paper_neuron"], tag) for les in todo]); out = {CID[les]: res[les] for les in todo}
    if len(todo) >= 3:
        with cf.ProcessPoolExecutor(1) as ex:
            pc = paper_claims(out, todo, ex.submit(w_global, "paper").result()[1])
        out.update({c: pc[c] for c in claims_of(todo) if c in pc})
    for v in out.values():
        ok = v["controls"]["ok"]; v["gate"] = dict(real=v["passed"], controls_ok=ok, verdict=("PASS" if v["passed"] else "FAIL") if ok else "VOID (controls)")
    return out, todo


def _read():
    return [json.loads(x) for x in open(LEDGER)] if os.path.exists(LEDGER) else []


def claim_text(cid):
    if cid in TEXT_P:
        return TEXT_P[cid]
    les = next(k for k, v in CID.items() if v == cid); L = LESSONS[les]
    return TEXT_A.format(les=les, ver=json.load(open(FITJ))["lessons"][les]["paper_neuron"], ask=L["ask"], given=L["given"], metric="AUC" if L["task"] == "bin" else ("Spearman correlation, mean over the time points" if L["time"] else "Spearman correlation"),
                         plant="the size of the running sum of the first input" if L["time"] else "the product of the first two inputs")


def declare():
    todo, F = open_lessons(); have = {r["id"] for r in _read() if r["op"] == "declare"}; new = []
    with open(LEDGER, "a") as f:
        for cid in claims_of(todo):
            if cid in have:
                continue
            les = next((k for k, v in CID.items() if v == cid), None)
            f.write(json.dumps(dict(op="declare", id=cid, at=cbb.now(), code_sha=code_sha(), commit=gx._git("rev-parse", "HEAD").stdout.strip(), claim=claim_text(cid), lesson=les or "the paper's statement",
                                    fitted={k: v for k, v in F[les].items() if k != "layer_facts"} if les else dict(lessons=todo), trial=TRIAL), sort_keys=True, default=float) + "\n"); new.append(cid)
    print("declared", new); return new


def bh(ps):
    return fl.bh(np.asarray(ps, float))


def test():
    todo, F = open_lessons(); claims = claims_of(todo)
    if not todo:
        print("no lesson passed the gate: nothing to test"); return {}
    if not TRIAL:
        head = gx._git("show", "HEAD:rem/atlas/cellbrain_ledger.jsonl").stdout; dec = {json.loads(x)["id"]: json.loads(x) for x in head.splitlines() if x.strip() and json.loads(x)["op"] == "declare"}
        for cid in claims:
            if cid not in dec or dec[cid]["code_sha"] != code_sha():
                raise SystemExit(f"{cid}: not declared in HEAD, or the code changed since")
        if any(r["op"] == "result" and r["id"] in claims for r in _read()):
            raise SystemExit("this cycle was already tested")
    t0 = time.time(); out, todo = evaluate(*((DEV[:6], DEV[6:], "trial") if TRIAL else (DEV, EXAM, "exam")))
    if TRIAL:
        for cid in claims:
            print(cid, "controls", "ok" if out[cid]["gate"]["controls_ok"] else "NOT ok", json.dumps(out[cid]["controls"]))
        print("trial ran on DEV chromosomes; outcomes not shown", f"({time.time() - t0:.0f}s)"); return {cid: bool(out[cid]["gate"]["controls_ok"]) for cid in claims}
    A = [CID[les] for les in todo]; q = bh([out[c]["sign_p"] for c in A])
    for c, x in zip(A, q):
        out[c]["bh_q"] = float(x); out[c]["counts_for_learning"] = bool(out[c]["gate"]["verdict"] == "PASS" and x < 0.10)
    for c in claims:
        out[c].setdefault("counts_for_learning", bool(out[c]["gate"]["verdict"] == "PASS"))
    allr = json.load(open(TESTJ)) if os.path.exists(TESTJ) else {}; allr.update(out); json.dump(allr, open(TESTJ, "w"), indent=1, default=float)
    t = cbb.now(); src = {"name": "neurolearn", "code_sha": code_sha()}; refs = tuple(sorted({r for les in todo for r in F[les]["layer_facts"]}))
    cbb.bank().add_many([Fact(f"CLAIM-{cid}", "neurolearn_test", out[cid], t[:10], t, "derived", src, inputs=refs) for cid in claims])
    with open(LEDGER, "a") as f:
        for cid in claims:
            f.write(json.dumps(dict(op="result", id=cid, at=cbb.now(), code_sha=code_sha(), inputs=LAYERS, **out[cid]), sort_keys=True, default=float) + "\n"); print(cid, out[cid]["gate"]["verdict"], "q", round(out[cid].get("bh_q", float("nan")), 4), flush=True)
    print(f"({time.time() - t0:.0f}s)"); return out


# ---------------------------------------------------------------- step 6: write the neurons into the brain, and the record into the bank
def flat(block):
    return nc.flat_block(block)


def write():
    T = json.load(open(TESTJ)) if os.path.exists(TESTJ) else {}; Fall = json.load(open(FITJ)); F = Fall["lessons"]; hist = json.load(open(STATE)) if os.path.exists(STATE) else dict(cycles=[], exam_uses={}); cyc = len(hist["cycles"]) + 1
    blocks = json.load(open(BLOCKS))["blocks"] if os.path.exists(BLOCKS) else []; learnt, failed, waiting = [], [], {}
    for les in LESSONS:
        L_ = F[les]
        if L_.get("done"):
            continue
        if not L_.get("available", True):
            waiting[les] = L_["waiting"]; continue
        if not L_["gate"]:
            st = "trial on DEV" if L_.get("closed") else "gate on DEV"; failed.append(dict(lesson=les, stage=st, why=L_.get("closed", "plain weights + neurons were not better than the plain weights alone on DEV chromosomes they were not trained on"))); L_["done"] = f"not taken to EXAM in cycle {cyc} ({st})"; continue
        r = T[CID[les]]; hist["exam_uses"][LESSONS[les]["held"]] = hist["exam_uses"].get(LESSONS[les]["held"], 0) + 1
        if not r["counts_for_learning"]:
            failed.append(dict(lesson=les, stage="confirm on EXAM", claims=[CID[les]], why=f"{CID[les]} {r['gate']['verdict']} (hybrid {r['median_hybrid']:.3f}, plain {r['median_plain']:.3f}, q {r['bh_q']:.3f})")); L_["done"] = f"failed on EXAM in cycle {cyc}"; continue
        b = json.load(open(os.path.join(CACHE, f"block_{les}_exam.json"))); names, vals = flat(b)
        new = dict(name="neuro." + les, claims=[CID[les]], names=names, values=vals, neuro=b, how=f"learnt by the hybrid learner (neurolearn.py): the plain weighted sum plus three nets of {H} neurons of He et al. 2024 (version {b['version']}) trained on top of it, on the DEV chromosomes; "
                   f"asked: {LESSONS[les]['ask']} given: {LESSONS[les]['given']}; on EXAM {r['score']} {r['median_hybrid']:.3f} against {r['median_plain']:.3f} for the plain weights ({CID[les]})")
        blocks = [x for x in blocks if x["name"] != new["name"]] + [new]; learnt.append(les); L_["done"] = f"learnt in cycle {cyc}"
    json.dump(dict(blocks=blocks, through_cycle=cyc), open(BLOCKS, "w"), indent=1, default=float); json.dump(Fall, open(FITJ, "w"), indent=1, default=float)
    fb = _load("foldbrain"); before = json.load(open(fb.WJSON))["entity"] if os.path.exists(fb.WJSON) else None; fb.build(); after = json.load(open(fb.WJSON))["entity"]; net = fb.FoldBrain.load(); checks = {}
    for les in learnt:                                      # the stored block, run by the brain with numpy only, must give the recorded EXAM score
        tab = load_tab(les); te = rows(tab, EXAM); checks[les] = dict(recorded=T[CID[les]]["median_hybrid"], brain_numpy=med(score(tab, te, net.neuro(les, tab["X"][te]), tab["Y"], EXAM)))
    t = cbb.now(); bank = cbb.bank(); src = {"name": "neurolearn:write", "code_sha": code_sha()}; facts = []
    for les in learnt + [f["lesson"] for f in failed]:
        cl = bank.facts("CLAIM-" + CID[les], "neurolearn_test"); st = "learnt" if les in learnt else next(f for f in failed if f["lesson"] == les)
        facts.append(Fact(f"LESSON-NEURO-{les}", "neuro_lesson", dict(cycle=cyc, asked=LESSONS[les]["ask"], given=LESSONS[les]["given"], outcome=st, dev={k: v for k, v in F[les].items() if k in ("dev_median", "hybrid_vs_plain", "paper_neuron", "gate", "learning_rate")},
                                                                       network=after if les in learnt else None), t[:10], t, "derived", src, inputs=tuple(F[les]["layer_facts"]) + ((cl[-1].ref,) if cl else ())))
    bank.add_many(facts)
    hist["cycles"].append(dict(cycle=cyc, at=t, learnt=learnt, failed=failed, waiting=waiting, network_before=before, network_after=after, numpy_check=checks,
                               verdicts={c: T[c]["gate"]["verdict"] for c in T if c in claims_of(learnt + [f["lesson"] for f in failed if f["stage"] == "confirm on EXAM"])}))
    json.dump(hist, open(STATE, "w"), indent=1, default=float); print(f"\nlearnt: {learnt}\nnot learnt: {[(f['lesson'], f['stage']) for f in failed]}\nwaiting: {list(waiting)}\nnetwork {before} -> {after}\nnumpy check: {json.dumps(checks)}")


# ---------------------------------------------------------------- a look inside (DEV; description only)
def inside():
    fb = _load("foldbrain"); net = fb.FoldBrain.load(); out = {}
    for les in net.neuron_blocks():
        tab = load_tab(les); d = rows(tab, DEV); b = next(x for x in net.blocks if x["name"] == "neuro." + les)["neuro"]; names = b["inputs"]
        Z = (tab["X"][d] - np.asarray(b["x_mean"], np.float32)) / np.asarray(b["x_sd"], np.float32); pl = nc.plain_np(b["plain"], Z)[:, 0, 0]; c = nc.run_block(b, tab["X"][d])[:, 0, 0] - pl; z = Z[:, 0, :].astype(float)
        terms = {f"{names[i]} squared": z[:, i] ** 2 for i in range(len(names))}; terms.update({f"{names[i]} x {names[j]}": z[:, i] * z[:, j] for i in range(len(names)) for j in range(i + 1, len(names))})

        def r2(cols):
            A = np.c_[np.ones(len(c)), z, np.stack(cols, 1)] if cols else np.c_[np.ones(len(c)), z]; return 1 - ((c - A @ np.linalg.lstsq(A, c, rcond=None)[0]) ** 2).sum() / ((c - c.mean()) ** 2).sum()
        base = r2([]); chosen = []
        for _ in range(3):                                 # forward selection of the three curved terms that explain most of the correction
            best = max((k for k in terms if k not in chosen), key=lambda k: r2([terms[x] for x in chosen + [k]])); chosen.append(best)
        A = np.c_[np.ones(len(c)), z, np.stack([terms[k] for k in chosen], 1)]; w = np.linalg.lstsq(A, c, rcond=None)[0][-3:]
        prof = {}
        for i, n in enumerate(names):                      # the answer along one input (five equal groups of the DEV items): plain sum and hybrid
            g = np.argsort(np.argsort(z[:, i], kind="stable"), kind="stable") * 5 // len(c); prof[n] = dict(plain=[float(pl[g == k].mean()) for k in range(5)], hybrid=[float((pl + c)[g == k].mean()) for k in range(5)], truth=[float(tab["Y"][d][g == k].mean()) for k in range(5)])
        out[les] = dict(items=int(len(d)), spread_of_answer=float(np.std(pl + c)), spread_of_correction=float(np.std(c)), share_of_correction_straight_line=float(base), share_with_three_curved_terms=float(r2([terms[k] for k in chosen])),
                        curved_terms=[dict(term=k, weight=float(x)) for k, x in zip(chosen, w)], along_each_input=prof)
    json.dump(out, open(os.path.join(OUT, "neuro_inside.json"), "w"), indent=1); print(json.dumps({k: {x: y for x, y in v.items() if x != "along_each_input"} for k, v in out.items()}, indent=1))


# ---------------------------------------------------------------- cycle 2: the K562-trained block in other cell types
T_CELLS = ("gm12878", "imr90", "hepg2")
T_CID = "NRN-COPY-T"
T_TEXT = ("THE K562-TRAINED HYBRID BLOCK neuro.copy_timing TELLS COPY TIMING IN OTHER CELL TYPES BETTER THAN ITS OWN PLAIN WEIGHTS. The block is run unchanged on the seven tracks of GM12878, IMR-90 and HepG2 (standardised within each cell type) "
          "and scored against each cell type's Repli-seq per 100 kb. Per cell type: gain rule (one-sided sign test p < 0.05 and median gain >= +0.01) on Spearman(hybrid) - Spearman(plain part of the same block) over the 11 EXAM chromosomes. "
          "PASS: at least 2 of the 3 cell types. Controls (same count rule): tracks moved 10 Mb along the chromosome must not pass; a planted answer (the block's own answer + noise of the same spread) must pass.")


def transfer_eval(chroms):
    fb = _load("foldbrain"); net = fb.FoldBrain.load(); b = next(x for x in net.blocks if x["name"] == "neuro.copy_timing")["neuro"]; D = et.load(); bc = D["A"]["bin_chrom"].astype(str); rng = np.random.default_rng(SEED + 11)
    roll = lambda v: np.concatenate([np.roll(v[bc == c], 100, axis=0) for c in dict.fromkeys(bc)]); cells, neg, pl = {}, 0, 0

    def both(X):
        Z = (X.astype(np.float32)[:, None, :] - np.asarray(b["x_mean"], np.float32)) / np.asarray(b["x_sd"], np.float32); return nc.run_block(b, X[:, None, :])[:, 0, 0], nc.plain_np(b["plain"], Z)[:, 0, 0]
    for k in T_CELLS:
        X = et.x100(D, et.x7(D, k)); rt = D["EP"][f"rt_{k}"].astype(float); h, p = both(X); g = chrom_gain(et.per_chrom_r(h, rt, bc, chroms), et.per_chrom_r(p, rt, bc, chroms), chroms)
        cells[k] = dict(median_hybrid=g["median"], median_plain=g["median_comparison"], sign_p=g["sign_p"], median_gain=g["median_gain"], passed=g["passed"])
        hr, pr = both(roll(X)); neg += chrom_gain(et.per_chrom_r(hr, rt, bc, chroms), et.per_chrom_r(pr, rt, bc, chroms), chroms)["passed"]
        fake = np.where(np.isfinite(rt), h + rng.normal(0, h.std(), len(h)), np.nan); pl += chrom_gain(et.per_chrom_r(h, fake, bc, chroms), et.per_chrom_r(p, fake, bc, chroms), chroms)["passed"]
    n = sum(c["passed"] for c in cells.values()); ps = sorted(c["sign_p"] for c in cells.values())
    out = ctl(dict(lesson="copy_timing_other_cells", cells=cells, cell_types_better=int(n), passed=bool(n >= 2), p_second_best=ps[1], control_detail=dict(moved_tracks_pass_in=int(neg), planted_pass_in=int(pl))), neg >= 2, pl >= 2)
    out["gate"] = dict(real=out["passed"], controls_ok=out["controls"]["ok"], verdict=("PASS" if out["passed"] else "FAIL") if out["controls"]["ok"] else "VOID (controls)"); return out


def transfer(step):
    Fall = json.load(open(FITJ)); L_ = Fall["lessons"].setdefault("copy_timing_other_cells", {})
    if step == "fit":                                       # gate and trial on DEV chromosomes
        r = transfer_eval(DEV); L_.update(asked="when is a 100 kb stretch copied in GM12878, IMR-90, HepG2?", given="the K562-trained block neuro.copy_timing, unchanged, on that cell type's seven tracks", dev={k: dict(hybrid=v["median_hybrid"], plain=v["median_plain"], gain=v["median_gain"]) for k, v in r["cells"].items()},
                                        dev_cell_types_better=r["cell_types_better"], gate=bool(r["passed"]), trial_controls_ok=bool(r["controls"]["ok"]), layer_facts=[cbb.layer(n)[0].ref for n in ("EPI_ENCODE", "LOOPCODE_K562")])
        if not r["controls"]["ok"]:
            L_.update(gate=False, closed="a control of this lesson failed in the trial")
        json.dump(Fall, open(FITJ, "w"), indent=1, default=float); print(json.dumps(L_, indent=1)); return
    if step == "declare":
        assert L_.get("gate") and not L_.get("done")
        with open(LEDGER, "a") as f:
            f.write(json.dumps(dict(op="declare", id=T_CID, at=cbb.now(), code_sha=code_sha(), commit=gx._git("rev-parse", "HEAD").stdout.strip(), claim=T_TEXT, lesson="copy_timing_other_cells", fitted={k: v for k, v in L_.items() if k != "layer_facts"}, trial=False), sort_keys=True, default=float) + "\n")
        print("declared", T_CID); return
    head = gx._git("show", "HEAD:rem/atlas/cellbrain_ledger.jsonl").stdout; dec = {json.loads(x)["id"]: json.loads(x) for x in head.splitlines() if x.strip() and json.loads(x)["op"] == "declare"}
    if T_CID not in dec or dec[T_CID]["code_sha"] != code_sha() or any(r["op"] == "result" and r["id"] == T_CID for r in _read()):
        raise SystemExit(f"{T_CID}: not declared in HEAD, the code changed since, or already tested")
    r = transfer_eval(EXAM); r["bh_q"] = r["p_second_best"]; r["counts_for_learning"] = bool(r["gate"]["verdict"] == "PASS" and r["bh_q"] < 0.10); allr = json.load(open(TESTJ)); allr[T_CID] = r; json.dump(allr, open(TESTJ, "w"), indent=1, default=float)
    t = cbb.now(); cbb.bank().add_many([Fact(f"CLAIM-{T_CID}", "neurolearn_test", r, t[:10], t, "derived", {"name": "neurolearn", "code_sha": code_sha()}, inputs=tuple(L_["layer_facts"]))])
    with open(LEDGER, "a") as f:
        f.write(json.dumps(dict(op="result", id=T_CID, at=cbb.now(), code_sha=code_sha(), inputs=["EPI_ENCODE", "LOOPCODE_K562"], **r), sort_keys=True, default=float) + "\n")
    L_["done"] = ("held" if r["counts_for_learning"] else "failed") + " on EXAM in cycle 2"; json.dump(Fall, open(FITJ, "w"), indent=1, default=float); hist = json.load(open(STATE))
    hist["cycles"].append(dict(cycle=2, at=t, learnt=[], failed=[] if r["counts_for_learning"] else [dict(lesson="copy_timing_other_cells", stage="confirm on EXAM", claims=[T_CID], why=r["gate"]["verdict"])], held_in_other_cells=["copy_timing"] if r["counts_for_learning"] else [],
                               waiting={}, network_before=hist["cycles"][-1]["network_after"], network_after=hist["cycles"][-1]["network_after"], verdicts={T_CID: r["gate"]["verdict"]}))
    hist["exam_uses"]["GM12878 / IMR-90 / HepG2 copy timing (100 kb)"] = hist["exam_uses"].get("GM12878 / IMR-90 / HepG2 copy timing (100 kb)", 0) + 1; json.dump(hist, open(STATE, "w"), indent=1, default=float)
    print(T_CID, r["gate"]["verdict"], json.dumps(r["cells"], indent=1), r["controls"])


# ---------------------------------------------------------------- cycle 3: fluid until it has learnt, locked for the test
FIT3J, LOCKJ = os.path.join(OUT, "neuro_fit3.json"), os.path.join(OUT, "neuro_locked.json")
FLUID = ("ann", "lif", "hh", "hh2", "lif4")
CID3 = {les: f"NRN-{L['code']}-F" for les, L in LESSONS.items()}
TEXT_F = ("THE FLUID BLOCK, LOCKED BEFORE THE TEST, ANSWERS LESSON {les} BETTER THAN {against}. The block = the plain weighted sum + 16 neurons of He et al. 2024 (version {ver}); while it learnt on the DEV chromosomes every number in it could "
          "move (plain weights, neuron weights, each neuron's gate rates and time step), until validation stopped improving. It was then locked (sha {sha}) and is only run in the test. Asked: {ask} Given: {given}. "
          "PASS: gain rule (one-sided sign test p < 0.05 and median gain >= +0.01) on score(locked fluid block) - score({against_short}) over the 11 EXAM chromosomes; score = {metric}. Controls (blocks trained and locked on DEV like the real one): "
          "answers shuffled among the items of each chromosome must not pass; a planted answer no weighted sum can give ({plant}; noise added) must pass.")
TEXT_P3 = {"NRN-P1": "AT THE SAME SIZE THE PAPER'S NEURON BEATS THE SIMPLE NEURON (every unit type fluid on top of the plain weights, trained on DEV and locked before the test; the paper's neuron = the version the lesson's block uses). PASS: 16 of "
                     "them are BETTER than lif (16 units) by the gain rule over the EXAM chromosomes in more than half of the lessons taken to EXAM (at least 3). Controls: the paper's neuron against itself with other random starts must not "
                     "pass by the same count; on the planted memory answer (rna_k562 inputs, DEV chromosomes only) the fluid paper's neuron (hh) must be BETTER than the simple neuron with the paper's fixed leak.",
           "NRN-P2": "ONE OF THE PAPER'S NEURONS DOES THE WORK OF FOUR SIMPLE ONES (all fluid, locked before the test). PASS: 16 of them are not worse than lif4 (64 units): median over the EXAM chromosomes of score(paper's) - score(lif4) >= -0.01, in "
                     "more than half of the lessons taken to EXAM (at least 3). Reported: in how many lessons lif4 is BETTER than lif. Controls: on the planted product answer (gene_on inputs, DEV only) the plain weights must NOT count as "
                     "'not worse' than fluid lif4; the paper's neuron against itself with other random starts must count as 'not worse' by the same count."}


def code_sha3():
    h = hashlib.sha256()
    for f in ("neurolearn.py", "neurocell.py", "foldlearn.py", "epitest.py"):
        h.update(open(os.path.join(HERE, f), "rb").read())
    for f in (FIT3J, LOCKJ):
        h.update(open(f, "rb").read())
    for n in LAYERS:
        h.update(cbb.bank().facts(f"LAYER-{n}", "layer")[-1].value["sha256"].encode())
    return h.hexdigest()[:16]


def plain_block(tab, tr, base):
    mu, sd, _, _ = scale(tab, tr, tab["Y"]); return dict(plain=base[2], x_mean=mu.tolist(), x_sd=sd.tolist())


def fluid_block(tab, tr, Y, arm, base, lr=None, seeds=SEEDS):
    """a FLUID block trained on rows tr: starts from the plain weights `base`, every number may move, until it has stopped learning."""
    kind, h = KIND[arm]; mu, sd, ym, ys = scale(tab, tr, Y); Ztr = ((tab["X"][tr] - mu) / sd).astype(np.float32); Yt = ((Y[tr] - ym) / ys).astype(np.float32); K = nc.K_TIME if tab["time"] else nc.K_STATIC
    skip = dict(lag=base[2]["lag"], coef=np.asarray(base[2]["coef"]) / ys, intercept=(np.asarray(base[2]["intercept"]) - ym) / ys); go = lambda s, l: nc.train(kind, h, Ztr, Yt, tab["task"], s, l, K, fluid=skip, until_learnt=True)
    if lr is None:
        tries = {l: go(seeds[0], l) for l in nc.LRS}; lr = min(tries, key=lambda l: tries[l][1]); nets = [tries[lr][0]]
    else:
        nets = [go(seeds[0], lr)[0]]
    nets += [go(s, lr)[0] for s in seeds[1:]]
    return dict(fluid=True, members=[nc.export(n) for n in nets], x_mean=mu.tolist(), x_sd=sd.tolist(), y_mean=ym, y_sd=ys, version=arm, passes=[int(n.passes) for n in nets]), lr


def frozen_pred(tab, tr, te, Y, arm, base, lr, seeds=SEEDS):
    """the design of cycle 1 (plain weights and inner numbers fixed) on the training schedule of cycle 3."""
    kind, h = KIND[arm]; mu, sd, ym, ys = scale(tab, tr, Y); Ztr = ((tab["X"][tr] - mu) / sd).astype(np.float32); Yt = ((Y[tr] - ym) / ys).astype(np.float32); Zte = ((tab["X"][te] - mu) / sd).astype(np.float32)
    Bt = ((base[1] - ym) / ys).astype(np.float32); K = nc.K_TIME if tab["time"] else nc.K_STATIC
    return base[0] + np.mean([nc.predict(nc.train(kind, h, Ztr, Yt, tab["task"], s, lr, K, Bt, until_learnt=True)[0], Zte) for s in seeds], 0) * ys


def inner(block):
    """where the neurons' inner numbers ended up (over all neurons of the block's nets)."""
    out = {}
    for k in ("dts", "rates", "decay", "thresh"):
        v = np.concatenate([np.ravel(m[k]) for m in block["members"] if k in m]) if any(k in m for m in block["members"]) else None
        if v is not None:
            out[k] = dict(low=float(np.quantile(v, 0.1)), middle=float(np.median(v)), high=float(np.quantile(v, 0.9)))
    return out


def w_fit3(les, old):
    _threads(); t0 = time.time(); tab = load_tab(les); half = (DEV[::2], DEV[1::2]); sc = {}; lrs = {}; Y = tab["Y"]; learnt = str(old.get("done", "")).startswith("learnt"); ob, last = old["paper_neuron"], {}
    for tr_c, te_c in (half, half[::-1]):
        tr, te = cap(rows(tab, tr_c), SEED), rows(tab, te_c); base = plain(tab, tr, te, Y); s = {"plain": score(tab, te, base[0], Y, te_c), "frozen": score(tab, te, frozen_pred(tab, tr, te, Y, ob, base, old["learning_rate"][ob]), Y, te_c)}
        if tab["time"]:
            s["plain_now"] = score(tab, te, plain(tab, tr, te, Y, now=True)[0], Y, te_c)
        for a in FLUID:
            b, lrs[a] = fluid_block(tab, tr, Y, a, base, lrs.get(a)); s[a] = score(tab, te, nc.run_block(b, tab["X"][te]), Y, te_c); last[a] = b
        for a, v in s.items():
            sc.setdefault(a, {}).update(v)
    hyb = max(PAPER, key=lambda a: med(sc[a])); against = "frozen" if learnt else "plain"; g = chrom_gain(sc[hyb], sc[against], DEV); d = lambda a, b: dict(sign_p=(x := chrom_gain(sc[a], sc[b], DEV))["sign_p"], median_gain=x["median_gain"], better=x["passed"])
    return les, dict(items_dev=int(len(rows(tab, DEV))), already_learnt=learnt, dev_median={a: med(v) for a, v in sc.items()}, learning_rate=lrs, paper_neuron=hyb, frozen_design=ob, gate_against=against,
                     fluid_vs=dict(sign_p=g["sign_p"], median_gain=g["median_gain"]), on_top_of_plain={a: d(a, "plain") for a in ("frozen",) + FLUID}, fluid_vs_frozen={a: d(a, "frozen") for a in PAPER}, fluid_vs_lif=d(hyb, "lif"),
                     passes={a: last[a]["passes"] for a in FLUID}, inner_numbers={a: inner(last[a]) for a in ("hh", "hh2", "lif")}, gate=bool(g["passed"]), seconds=round(time.time() - t0))


def fit3():
    av = tables(); F1 = json.load(open(FITJ))["lessons"]; todo = [les for les in LESSONS if av[les]["available"]]; res = pool(w_fit3, [(les, {k: F1[les][k] for k in ("paper_neuron", "learning_rate", "done") if k in F1[les]}) for les in todo])
    F = dict(fitted_on="DEV (odd autosomes); two halves cross-check each other", design="3: every number of a block is fluid until it has learnt; the block is locked before the test", seed=SEED, units=dict(hh=H, hh2=H, lif=H, lif4=BIG, ann=H, nets_per_block=len(SEEDS)),
             schedule=dict(batch=nc.BATCH, stop_after_passes_without_gain=nc.PATIENCE_PASSES, cap=nc.PASSES), bounds=nc.BOUNDS, lessons={les: dict({k: v for k, v in av[les].items()}, **res[les]) for les in todo})
    json.dump(F, open(FIT3J, "w"), indent=1, default=float); print("gates:", {k: v["gate"] for k, v in F["lessons"].items()})


def open3():
    F = json.load(open(FIT3J)); return [k for k in LESSONS if F["lessons"].get(k, {}).get("gate") and not F["lessons"][k].get("done")], F


def claims3(todo):
    closed = json.load(open(FIT3J)).get("paper_claims_closed", []); return [CID3[les] for les in todo] + ([c for c in ("NRN-P1", "NRN-P2") if c not in closed] if len(todo) >= 3 else [])


def w_lock3(les, chroms, tag):
    """train once on the rows of `chroms` and lock: the real block, the other unit types, a twin, and the two control pairs."""
    _threads(); t0 = time.time(); tab = load_tab(les); F = json.load(open(FIT3J))["lessons"][les]; hyb, lrs = F["paper_neuron"], F["learning_rate"]; rng = np.random.default_rng(SEED + 3 + zlib.crc32(les.encode()))
    tr, Y = cap(rows(tab, chroms), SEED), tab["Y"]; Yp, Ys = permute(tab, rng), plant(tab, rng); one = tr[:1]; base = plain(tab, tr, one, Y); B = {"plain": plain_block(tab, tr, base), "hybrid": fluid_block(tab, tr, Y, hyb, base, lrs[hyb])[0]}
    for a in ("lif", "lif4", "ann"):
        B[a] = fluid_block(tab, tr, Y, a, base, lrs[a])[0]
    B["twin"] = fluid_block(tab, tr, Y, hyb, base, lrs[hyb], TWIN)[0]
    for name, Yx in (("shuffled", Yp), ("planted", Ys)):
        bx = plain(tab, tr, one, Yx); B[name + "_plain"] = plain_block(tab, tr, bx); B[name + "_hybrid"] = fluid_block(tab, tr, Yx, hyb, bx, lrs[hyb])[0]
    rec = dict(lesson=les, paper_neuron=hyb, trained_on=list(chroms), items_trained_on=int(len(tr)), locked_at=cbb.now(), inputs=json.load(open(os.path.join(CACHE, "tables.json")))[les]["inputs"], K=nc.K_TIME if tab["time"] else nc.K_STATIC,
               task=tab["task"], time=tab["time"], shas={k: nc.block_sha(b) for k, b in B.items()}, inner_numbers=inner(B["hybrid"]), blocks=B, seconds=round(time.time() - t0))
    json.dump(rec, open(os.path.join(CACHE, f"locked_{tag}_{les}.json"), "w")); return les, dict(shas=rec["shas"], seconds=rec["seconds"])


def w_paper3(_name):
    """controls of the two claims on the paper's statement; planted answers, DEV chromosomes only; computed at lock time."""
    _threads(); a, b = DEV[:6], DEV[6:]; rng = np.random.default_rng(SEED + 37); out = {}
    tab = load_tab("rna_k562"); Ys = plant(tab, rng); tr, te = cap(rows(tab, a), SEED), rows(tab, b); base = plain(tab, tr, te, Ys); hh = score(tab, te, nc.run_block(fluid_block(tab, tr, Ys, "hh", base)[0], tab["X"][te]), Ys, b)
    lif = score(tab, te, frozen_pred(tab, tr, te, Ys, "lif", base, 0.01), Ys, b); g = chrom_gain(hh, lif, b); out["memory_plant"] = dict(hh_fluid=g["median"], lif_fixed_leak=g["median_comparison"], plain=med(score(tab, te, base[0], Ys, b)), sign_p=g["sign_p"], hh_better=g["passed"])
    tab = load_tab("gene_on"); Ys = plant(tab, rng); tr, te = cap(rows(tab, a), SEED), rows(tab, b); base = plain(tab, tr, te, Ys); p = score(tab, te, base[0], Ys, b); l4 = score(tab, te, nc.run_block(fluid_block(tab, tr, Ys, "lif4", base)[0], tab["X"][te]), Ys, b)
    out["product_plant"] = dict(plain=med(p), lif4=med(l4), plain_minus_lif4=diff(p, l4, b), plain_counts_as_not_worse=bool(diff(p, l4, b) >= -0.01)); return "paper", out


def w_score3(les, chroms, tag, stored):
    """the test: locked blocks are only RUN (numpy). No training; the training library must not even be loaded here."""
    t0 = time.time(); rec = json.load(open(os.path.join(CACHE, f"locked_{tag}_{les}.json"))) if tag == "trial" else json.load(open(LOCKJ))["lessons"][les]; B = rec["blocks"]
    bad = [k for k, b in B.items() if nc.block_sha(b) != rec["shas"][k]]
    if bad:
        raise RuntimeError(f"{les}: locked blocks {bad} no longer match their names")
    tab = load_tab(les); rng = np.random.default_rng(SEED + 3 + zlib.crc32(les.encode())); te, Y = rows(tab, chroms), tab["Y"]; Yp, Ys = permute(tab, rng), plant(tab, rng); X = tab["X"][te]; S = lambda k, Yx=Y: score(tab, te, nc.run_block(B[k], X), Yx, chroms)
    sc = {k: S(k) for k in ("plain", "hybrid", "lif", "lif4", "ann", "twin")}; against = "plain"
    if stored is not None:                                  # a lesson already learnt: the comparison is the block stored in the network
        sc["stored"] = score(tab, te, nc.run_block(stored, X), Y, chroms); against = "stored"
    g = chrom_gain(sc["hybrid"], sc[against], chroms); neg = chrom_gain(S("shuffled_hybrid", Yp), S("shuffled_plain", Yp), chroms); pl = chrom_gain(S("planted_hybrid", Ys), S("planted_plain", Ys), chroms)
    vl, v4 = chrom_gain(sc["hybrid"], sc["lif"], chroms), chrom_gain(sc["lif4"], sc["lif"], chroms); d = lambda a, b: dict(sign_p=(x := chrom_gain(sc[a], sc[b], chroms))["sign_p"], median_gain=x["median_gain"], better=x["passed"])
    out = dict(lesson=les, asked=tab["ask"], given=tab["given"], score="AUC" if tab["task"] == "bin" else "Spearman", paper_neuron=rec["paper_neuron"], compared_with=against, items_trained_on=rec["items_trained_on"], items_scored=int(len(te)), chromosomes=g["chromosomes"],
               median_hybrid=g["median"], median_comparison=g["median_comparison"], median_plain=med(sc["plain"]), sign_p=g["sign_p"], median_gain=g["median_gain"], passed=g["passed"], median={a: med(v) for a, v in sc.items()}, per_chromosome=sc,
               on_top_of_plain={a: d(a, "plain") for a in ("hybrid", "lif", "lif4", "ann")}, hybrid_vs_lif=dict(sign_p=vl["sign_p"], median_gain=vl["median_gain"], better=vl["passed"]),
               lif4_vs_lif=dict(sign_p=v4["sign_p"], median_gain=v4["median_gain"], better=v4["passed"]), hybrid_minus_lif4=diff(sc["hybrid"], sc["lif4"], chroms), hybrid_minus_ann=diff(sc["hybrid"], sc["ann"], chroms),
               twin=dict(better_either_way=bool(chrom_gain(sc["twin"], sc["hybrid"], chroms)["passed"] or chrom_gain(sc["hybrid"], sc["twin"], chroms)["passed"]), median_difference=diff(sc["twin"], sc["hybrid"], chroms)),
               control_detail=dict(shuffled_answers=dict(median_gain=neg["median_gain"], sign_p=neg["sign_p"]), planted_answer=dict(median_gain=pl["median_gain"], sign_p=pl["sign_p"], hybrid=pl["median"], plain=pl["median_comparison"])),
               locked=dict(weights_sha=rec["shas"]["hybrid"], all_shas=rec["shas"], trained_on=rec["trained_on"], locked_at=rec["locked_at"], training_library_loaded_in_test="torch" in sys.modules), inner_numbers=rec["inner_numbers"], seconds=round(time.time() - t0))
    if out["locked"]["training_library_loaded_in_test"]:
        raise RuntimeError(f"{les}: the training library was loaded in the scoring process")
    return les, ctl(out, neg["passed"], pl["passed"])


def stored_block(les, F):
    if not F["lessons"][les]["already_learnt"]:
        return None
    return next(b for b in json.load(open(BLOCKS))["blocks"] if b["name"] == "neuro." + les)["neuro"]


def score3(chroms, tag):
    todo, F = open3(); res = pool(w_score3, [(les, chroms, tag, stored_block(les, F)) for les in todo]); out = {CID3[les]: res[les] for les in todo}
    if len(todo) >= 3:
        G = json.load(open(os.path.join(CACHE, "paper3_trial.json") if tag == "trial" else LOCKJ))["paper_controls"]; A = {CID[les]: res[les] for les in todo}; pc = paper_claims(A, todo, dict(memory_plant=G["memory_plant"], product_plant=G["product_plant"]))
        out.update({c: pc[c] for c in claims3(todo) if c in pc})
    for v in out.values():
        ok = v["controls"]["ok"]; v["gate"] = dict(real=v["passed"], controls_ok=ok, verdict=("PASS" if v["passed"] else "FAIL") if ok else "VOID (controls)")
    return out, todo


def run_pool1(fn, *a):
    with cf.ProcessPoolExecutor(1) as ex:
        return ex.submit(fn, *a).result()


def trial3():
    """lock inside DEV (six chromosomes), run on the other five, outcomes hidden: the safety checks must behave."""
    todo, F = open3()
    if not todo:
        print("no lesson passed the gate"); return
    pool(w_lock3, [(les, DEV[:6], "trial") for les in todo])
    if len(todo) >= 3:
        json.dump(dict(paper_controls=run_pool1(w_paper3, "paper")[1]), open(os.path.join(CACHE, "paper3_trial.json"), "w"))
    out, _ = score3(DEV[6:], "trial")
    for cid, v in out.items():
        print(cid, "controls", "ok" if v["gate"]["controls_ok"] else "NOT ok", json.dumps(v["controls"]))
    for les in todo:
        if not out[CID3[les]]["gate"]["controls_ok"]:
            F["lessons"][les].update(gate=False, closed="a control of this lesson failed in the trial")
    F["paper_claims_closed"] = [c for c in ("NRN-P1", "NRN-P2") if c in out and not out[c]["gate"]["controls_ok"]]; json.dump(F, open(FIT3J, "w"), indent=1, default=float)
    print("trial ran inside DEV; outcomes not shown. open:", open3()[0], "| closed claims on the paper's statement:", F["paper_claims_closed"])


def lock3():
    """train each open lesson's blocks once on all DEV chromosomes and LOCK them (written with their names; nothing is trained after this)."""
    todo, F = open3(); res = pool(w_lock3, [(les, DEV, "exam") for les in todo]); L = dict(what="blocks locked before the test of cycle 3: trained on the DEV chromosomes, named by the sha of their numbers; the test only runs them", lessons={})
    for les in todo:
        L["lessons"][les] = json.load(open(os.path.join(CACHE, f"locked_exam_{les}.json")))
    if len(todo) >= 3:
        L["paper_controls"] = run_pool1(w_paper3, "paper")[1]
    json.dump(L, open(LOCKJ, "w"), default=float); t = cbb.now()
    cbb.bank().add_many([Fact(f"LOCK-NEURO-{les}", "weights_lock", dict(cycle=3, state="locked", weights_sha=res[les]["shas"]["hybrid"], all_shas=res[les]["shas"], trained_on="DEV chromosomes", file=os.path.relpath(LOCKJ, R())), t[:10], t, "derived",
                              {"name": "neurolearn:lock"}, inputs=tuple(F["lessons"][les]["layer_facts"])) for les in todo])
    for les in todo:
        print(les, "locked", res[les]["shas"]["hybrid"], f"({res[les]['seconds']}s)")


def text3(cid):
    if cid in TEXT_P3:
        return TEXT_P3[cid]
    les = next(k for k, v in CID3.items() if v == cid); L = LESSONS[les]; F = json.load(open(FIT3J))["lessons"][les]; K = json.load(open(LOCKJ))["lessons"][les]
    return TEXT_F.format(les=les, ver=K["paper_neuron"], sha=K["shas"]["hybrid"], ask=L["ask"], given=L["given"], against="THE BLOCK STORED IN THE NETWORK (cycle 1)" if F["already_learnt"] else "THE PLAIN WEIGHTS ALONE",
                         against_short="stored block" if F["already_learnt"] else "plain weights, locked too", metric="AUC" if L["task"] == "bin" else ("Spearman correlation, mean over the time points" if L["time"] else "Spearman correlation"),
                         plant="the size of the running sum of the first input" if L["time"] else "the product of the first two inputs")


def declare3():
    todo, F = open3(); have = {r["id"] for r in _read() if r["op"] == "declare"}; new = []; K = json.load(open(LOCKJ))["lessons"]
    with open(LEDGER, "a") as f:
        for cid in claims3(todo):
            if cid in have:
                continue
            les = next((k for k, v in CID3.items() if v == cid), None)
            f.write(json.dumps(dict(op="declare", id=cid, at=cbb.now(), code_sha=code_sha3(), commit=gx._git("rev-parse", "HEAD").stdout.strip(), claim=text3(cid), lesson=les or "the paper's statement", cycle=3,
                                    weights_locked={les: K[les]["shas"]} if les else {x: K[x]["shas"] for x in todo}, fitted={k: v for k, v in F["lessons"][les].items() if k != "layer_facts"} if les else dict(lessons=todo), trial=False), sort_keys=True, default=float) + "\n"); new.append(cid)
    print("declared", new); return new


def test3():
    todo, F = open3(); claims = claims3(todo)
    head = gx._git("show", "HEAD:rem/atlas/cellbrain_ledger.jsonl").stdout; dec = {json.loads(x)["id"]: json.loads(x) for x in head.splitlines() if x.strip() and json.loads(x)["op"] == "declare"}
    for cid in claims:
        if cid not in dec or dec[cid]["code_sha"] != code_sha3():
            raise SystemExit(f"{cid}: not declared in HEAD, or the code or the locked weights changed since")
    if any(r["op"] == "result" and r["id"] in claims for r in _read()):
        raise SystemExit("this cycle was already tested")
    t0 = time.time(); out, todo = score3(EXAM, "exam"); A = [CID3[les] for les in todo]; q = bh([out[c]["sign_p"] for c in A])
    for c, x in zip(A, q):
        out[c]["bh_q"] = float(x); out[c]["counts_for_learning"] = bool(out[c]["gate"]["verdict"] == "PASS" and x < 0.10)
    for c in claims:
        out[c].setdefault("counts_for_learning", bool(out[c]["gate"]["verdict"] == "PASS"))
    allr = json.load(open(TESTJ)); allr.update(out); json.dump(allr, open(TESTJ, "w"), indent=1, default=float)
    t = cbb.now(); src = {"name": "neurolearn", "code_sha": code_sha3()}; refs = tuple(sorted({r for les in todo for r in F["lessons"][les]["layer_facts"]}))
    cbb.bank().add_many([Fact(f"CLAIM-{cid}", "neurolearn_test", out[cid], t[:10], t, "derived", src, inputs=refs) for cid in claims])
    with open(LEDGER, "a") as f:
        for cid in claims:
            f.write(json.dumps(dict(op="result", id=cid, at=cbb.now(), code_sha=code_sha3(), inputs=LAYERS, **out[cid]), sort_keys=True, default=float) + "\n"); print(cid, out[cid]["gate"]["verdict"], "q", round(out[cid].get("bh_q", float("nan")), 4), flush=True)
    print(f"({time.time() - t0:.0f}s; locked weights only, nothing trained)")


def write3():
    T = json.load(open(TESTJ)); Fall = json.load(open(FIT3J)); F = Fall["lessons"]; hist = json.load(open(STATE)); cyc = len(hist["cycles"]) + 1; blocks = json.load(open(BLOCKS))["blocks"]; K = json.load(open(LOCKJ))["lessons"] if os.path.exists(LOCKJ) else {}
    learnt, failed = [], []
    for les in LESSONS:
        L_ = F.get(les)
        if L_ is None or L_.get("done"):
            continue
        if not L_["gate"]:
            st = "trial on DEV" if L_.get("closed") else "gate on DEV"; why = L_.get("closed", "the fluid block was not better than " + ("the frozen design of cycle 1" if L_["already_learnt"] else "the plain weights alone") + " on DEV chromosomes it was not trained on")
            failed.append(dict(lesson=les, stage=st, why=why)); L_["done"] = f"not taken to EXAM in cycle {cyc} ({st})"; L_["state"] = "the block kept in cycle 1 stays, locked" if L_["already_learnt"] else "still fluid: not learnt, nothing locked"; continue
        r = T[CID3[les]]; hist["exam_uses"][LESSONS[les]["held"]] = hist["exam_uses"].get(LESSONS[les]["held"], 0) + 1
        if not r["counts_for_learning"]:
            failed.append(dict(lesson=les, stage="confirm on EXAM", claims=[CID3[les]], why=f"{CID3[les]} {r['gate']['verdict']} (locked fluid block {r['median_hybrid']:.3f}, {r['compared_with']} {r['median_comparison']:.3f}, q {r['bh_q']:.3f})")); L_["done"] = f"failed on EXAM in cycle {cyc}"; continue
        k = K[les]; b = dict(k["blocks"]["hybrid"], lesson=les, inputs=k["inputs"], K=k["K"], task=k["task"], time=k["time"], locked_sha=k["shas"]["hybrid"]); names, vals = flat(b)
        new = dict(name="neuro." + les, claims=[CID3[les]], names=names, values=vals, neuro=b, how=f"learnt by the hybrid learner, cycle {cyc} (neurolearn.py): the plain weighted sum plus three nets of {H} neurons of He et al. 2024 (version {b['version']}); "
                   f"every number was fluid while it learnt on the DEV chromosomes, then the block was locked (sha {b['locked_sha']}) and only run in the test; asked: {LESSONS[les]['ask']} given: {LESSONS[les]['given']}; "
                   f"on EXAM {r['score']} {r['median_hybrid']:.3f} against {r['median_comparison']:.3f} for the {r['compared_with']} ({CID3[les]})")
        blocks = [x for x in blocks if x["name"] != new["name"]] + [new]; learnt.append(les); L_["done"] = f"learnt in cycle {cyc}"
    json.dump(dict(blocks=blocks, through_cycle=cyc), open(BLOCKS, "w"), indent=1, default=float); json.dump(Fall, open(FIT3J, "w"), indent=1, default=float)
    fb = _load("foldbrain"); before = json.load(open(fb.WJSON))["entity"]; fb.build(); after = json.load(open(fb.WJSON))["entity"]; net = fb.FoldBrain.load(); checks = {}
    for les in learnt:
        tab = load_tab(les); te = rows(tab, EXAM); checks[les] = dict(recorded=T[CID3[les]]["median_hybrid"], brain_numpy=med(score(tab, te, net.neuro(les, tab["X"][te]), tab["Y"], EXAM)))
    t = cbb.now(); bank = cbb.bank(); facts = []
    for les in learnt + [f["lesson"] for f in failed]:
        cl = bank.facts("CLAIM-" + CID3[les], "neurolearn_test"); st = "learnt" if les in learnt else next(f for f in failed if f["lesson"] == les)
        facts.append(Fact(f"LESSON-NEURO-{les}", "neuro_lesson", dict(cycle=cyc, design="fluid until learnt, locked for the test", asked=LESSONS[les]["ask"], given=LESSONS[les]["given"], outcome=st,
                                                                       dev={k: v for k, v in F[les].items() if k in ("dev_median", "fluid_vs", "gate_against", "paper_neuron", "gate", "learning_rate")}, network=after if les in learnt else None),
                          t[:10], t, "derived", {"name": "neurolearn:write"}, inputs=tuple(F[les]["layer_facts"]) + ((cl[-1].ref,) if cl else ())))
    bank.add_many(facts)
    hist["cycles"].append(dict(cycle=cyc, at=t, design="fluid until learnt, locked for the test", learnt=learnt, failed=failed, waiting={}, network_before=before, network_after=after, numpy_check=checks,
                               verdicts={c: T[c]["gate"]["verdict"] for c in T if c in claims3(learnt + [f["lesson"] for f in failed if f["stage"] == "confirm on EXAM"])}))
    json.dump(hist, open(STATE, "w"), indent=1, default=float); print(f"\nlearnt: {learnt}\nnot learnt: {[(f['lesson'], f['stage']) for f in failed]}\nnetwork {before} -> {after}\nnumpy check: {json.dumps(checks)}")


def drill(lessons=("copy_timing", "zone")):
    """the lock, end to end, inside DEV: train on six DEV chromosomes and lock; run the locked numbers on the other five; refuse a tampered block."""
    locks = pool(w_lock3, [(les, DEV[:6], "trial") for les in lessons]); res = pool(w_score3, [(les, DEV[6:], "trial", None) for les in lessons]); out = dict(chromosomes="DEV only: locked on " + ", ".join(DEV[:6]) + "; run on " + ", ".join(DEV[6:]), lessons={})
    for les in lessons:
        r = res[les]; out["lessons"][les] = dict(locked_as=r["locked"]["weights_sha"], blocks_locked=len(r["locked"]["all_shas"]), training_library_loaded_when_run=r["locked"]["training_library_loaded_in_test"], paper_neuron=r["paper_neuron"],
                                                 plain=r["median_plain"], locked_fluid_block=r["median_hybrid"], controls=r["controls"], inner_numbers=r["inner_numbers"], seconds_to_lock=locks[les]["seconds"], seconds_to_run=r["seconds"])
    les = lessons[0]; path = os.path.join(CACHE, f"locked_trial_{les}.json"); raw = open(path).read(); rec = json.loads(raw); rec["blocks"]["hybrid"]["members"][0]["fc_w"][0][0] += 1e-6; json.dump(rec, open(path, "w"))
    try:
        run_pool1(w_score3, les, DEV[6:], "trial", None); refused = False; msg = "the tampered block was run"
    except Exception as e:
        refused = True; msg = str(e)
    open(path, "w").write(raw); out["tamper_check"] = dict(what=f"one input weight of the locked {les} block changed by 0.000001", refused=refused, message=msg)
    json.dump(out, open(os.path.join(OUT, "neuro_lock_drill.json"), "w"), indent=1, default=float); print(json.dumps(out, indent=1, default=float))


def seal():
    """the neuron blocks already in the network get their lock name (sha of their numbers); the network's own name must not change."""
    d = json.load(open(BLOCKS)); fb = _load("foldbrain"); before = json.load(open(fb.WJSON))["entity"]
    for b in d["blocks"]:
        b["neuro"].setdefault("locked_sha", nc.block_sha({k: v for k, v in b["neuro"].items() if k in ("plain", "members", "x_mean", "x_sd", "y_mean", "y_sd")}))
    json.dump(d, open(BLOCKS, "w"), indent=1, default=float); fb.build(); after = json.load(open(fb.WJSON))["entity"]; assert after == before, "sealing changed the network"
    print({b["name"]: b["neuro"]["locked_sha"] for b in d["blocks"]}, "network", after)


def fluid(step):
    {"fit": fit3, "trial": trial3, "lock": lock3, "declare": declare3, "test": test3, "write": write3, "drill": drill, "seal": seal}[step]()


def status():
    if not os.path.exists(STATE):
        print("no cycle finished yet"); return
    h = json.load(open(STATE))
    for c in h["cycles"]:
        print(f"cycle {c['cycle']} ({c['at'][:10]}): learnt {c['learnt']}; not learnt {[(f['lesson'], f['stage']) for f in c['failed']]}; network {c['network_before']} -> {c['network_after']}")
    print("times the hybrid learner used each held-out set (earlier uses by G16-G23 and foldlearn are counted there):", json.dumps(h["exam_uses"], indent=1))


def trial():
    """step 3: the tests of the lessons that passed the gate, inside DEV, outcomes hidden; a lesson (or a claim on the paper's statement) whose safety checks misbehave is closed."""
    global TRIAL
    TRIAL = True; okc = test(); TRIAL = False; F = json.load(open(FITJ))
    for les in LESSONS:
        if F["lessons"][les].get("gate") and not F["lessons"][les].get("done") and not okc.get(CID[les], True):
            F["lessons"][les].update(gate=False, closed="a control of this lesson failed in the trial")
    F["paper_claims_closed"] = [c for c in ("NRN-P1", "NRN-P2") if not okc.get(c, True)]; json.dump(F, open(FITJ, "w"), indent=1, default=float)
    print("after the trial, open:", open_lessons()[0], "| closed claims on the paper's statement:", F["paper_claims_closed"])


def cycle():
    """steps 1-6 in one go; the declaration is committed by the loop itself before the EXAM run."""
    fit(); trial()
    if declare():
        subprocess.run(["git", "-C", R(), "add", "rem/atlas/cellbrain_ledger.jsonl", os.path.relpath(FITJ, R())], check=True)
        subprocess.run(["git", "-C", R(), "commit", "-q", "-m", "Neurolearn: declarations of a learning cycle of the hybrid (written by the loop)"], check=True)
    test(); write()


if __name__ == "__main__":
    a = [x for x in sys.argv[1:] if x != "--trial"]
    {"tables": lambda: print(json.dumps({k: {x: y for x, y in v.items() if x != "layer_facts"} for k, v in tables().items()}, indent=1)), "fit": fit, "trial": trial, "declare": declare, "test": test, "write": write, "status": status, "cycle": cycle, "inside": inside, "transfer": lambda: transfer(a[1]), "fluid": lambda: fluid(a[1])}[a[0]]()

"""FOLDBRAIN -- the folding rules, written into the brain as a network whose weights are set by hand. Nothing is trained.

Asked by the user: "ok, add this to brain directly by adding weights no training."
In the brain's own terms (Nikku03/money, docs/NEURO.md and brain/neuro/subjects.py) this is a PLANTED network: "a
network written from that construction by hand, never trained". Here the construction is what G19-G23 tested: every
weight below is a number that is already on record in a results file of a claim that PASSED on unseen chromosomes
(or a number computed from such records by the one-line formula given). No gradient step, no fit, no new data.
A claim that failed writes no weight; what was left out is listed in the network's own record.

THE NETWORK (blocks of weights; `card` prints the numbers and the claims each block rests on)
  stop_sign.direction         which leg of the motor a stop sign holds: + site the leg moving left, - site the leg moving
                              right (so a loop sits between two signs that face each other)            G19-R1
  stop_sign.strength          a motif counts as clear from relative score 0.8; a clear sign holds with its strength
                              rank, a weak one (no clear motif) with 0.3 x rank                         G19-R1, G22-U1, U2
  stop_sign.methylation_gate  chance that a possible site is in use = sigmoid(bias + w x methylation); the two numbers
                              follow from the recorded bound shares of unmethylated and methylated sites  G23-P1, P2
  sign_from_dna               with no protein measurement: the top 6% of clear motifs (ranked by the gate) are signs  G23-P3
  motor                       a motor reels 400 kb, one motor per 150 kb; contact = (distance along the looped
                              chain + 1)^-0.75, a motor counts as 0.3 of a step                         G21-S1, G22-U1, U2
  zone.like_with_like         contact x exp(0.06 z z' of H3K4me1 + 0.06 z z' of methylation)             G23-Z2, Z3
  zone.one_mark               where methylation is not measured: contact x exp(0.1 z z' of H3K27ac)      G22-U1, E1
  zone.large_from_marks       the large zones (100 kb) as a weighted sum of twelve tracks                G19-M1, G22-Z1
  chain3d                     the 3D chain: motor spring 3, contact radius 1.5, zone spring 0.001        G22-D1, E2
  gene.mask *                 learnt by the brain (foldlearn.py): can a gene be on / wake up? from 'its start is open'
                              and 'it lies under the Polycomb mark'                                      LRN-M1, M2
  motor.dose *                learnt: how much of the motor's effect is present when cohesin is destroyed and 20, 40,
                              60, 180 min after it returns                                               LRN-B1, B2
  copy_timing.from_marks      when DNA is copied (early = high) as a weighted sum of seven tracks        G23-R1, R2
  time.rate_per_hour          how fast each layer follows a signal: activity mark, loops, zones; rate =
                              -ln(1 - share of the 72 h change reached at 6 h) / 6                       G20-D2, M3
  loop_to_gene                how closely a gene follows a distant switch: looped / same distance, not looped  G20-E1
  motor_removal               share of loop signal lost without cohesin; time constant of its return =
                              -60 / ln(1 - share back after 60 min)                                      G19-K1, K2
  neuro.<lesson> **           blocks of neurons with an inner state (He et al. 2024), trained by the hybrid learner
                              (neurolearn.py) and written only after their claim passed on unseen chromosomes  NRN-...
Its name in the bank is NN-<sha of its weights>, as for every network of the brain; a `subject` fact says it is planted
and each block is a derived fact citing the CLAIM facts it was read from (cellbrain bank, local cache). The numbers
are also kept in outputs/foldbrain/foldbrain_weights.json.

`check` (DEV chromosomes only, nothing new is claimed): the hand-written weights must behave like the rules they were
read from -- the methylation gate against bound sites, copy timing from marks in four cell types, folded maps of K562
and HCT116 against the measured maps.

Run: python3 -I rem/atlas/foldbrain.py build | card | check
"""

from __future__ import annotations
import hashlib
import importlib.util
import json
import math
import os
import subprocess
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
R = lambda *p: os.path.normpath(os.path.join(HERE, "..", "..", *p))
OUT = R("outputs", "foldbrain")
WJSON = os.path.join(OUT, "foldbrain_weights.json")
LEARNED = os.path.join(OUT, "learned.json")
NEURO = os.path.join(OUT, "neuro_blocks.json")
FILES = {"LRN": ("foldbrain", "learn_tests.json", "foldlearn_test"), "NRN": ("foldbrain", "neuro_tests.json", "neurolearn_test"), "G16": ("k562_3d", "k562_3d_tests.json", "k562_3d_test"), "G17": ("thp1_3d", "thp1_3d_tests.json", "thp1_3d_test"), "G19": ("loopcode", "loopcode_tests.json", "loopcode_test"),
         "G20": ("loopcode", "loopdyn_tests.json", "loopdyn_test"), "G21": ("foldsim", "foldsim_tests.json", "foldsim_test"), "G22": ("foldsim", "foldsim2_tests.json", "foldsim2_test"),
         "G23": ("foldsim", "epi_tests.json", "epi_test")}
LEFT_OUT = [
    ("masked genes (a methylated or silenced gene start keeps the gene off)", ["G23-M1", "G23-M2"], "both claims failed: the mask barely beat the zone and masked genes woke almost as often"),
    ("predicting a cell whose motor or stop signs were destroyed", ["G22-B1", "G22-B2", "G23-Z4", "G23-Z5"], "failed four times: the broken cell is not matched best by the network with that part removed"),
    ("a gain from the methylation term in K562 itself", ["G23-Z1"], "failed: 0.603 against 0.602; the term is kept because it helps in the other cell types (G23-Z2, Z3)"),
    ("the 3D chain against microscope distances", ["G22-D3", "G22-D2"], "HCT116 failed (G22-D3); the K562 pass (G22-D2) did not survive a stricter control (audit 2026-11-30: the chain also 'matches' 29% of other regions); "
     "the 3D block rests on maps (G22-D1) and single-chromosome borders (G22-E2) only"),
    ("zone tracks not rescaled inside each window; springs between beads in proportion to how alike they are", ["LRN-Z1"], "tried by the learner: LRN-Z1 failed on EXAM (no gain in any of 5 cell types); "
     "the spring lesson was closed in its trial twice (its microscope claim cannot tell the right region from others)"),
    ("leaky stop signs, anchors without direction, motors landing on active DNA, one term per histone mark", [], "tried on practice chromosomes only and dropped there (ledger notes G22, G23)"),
    ("which change comes first, marks or folding", [], "methylation was measured at one time point; no weight can be written for it"),
]


def _load(name):
    argv = sys.argv; sys.argv = [sys.argv[0]]
    s = importlib.util.spec_from_file_location(name, os.path.join(HERE, name + ".py")); m = importlib.util.module_from_spec(s); s.loader.exec_module(m)
    sys.argv = argv; return m


QKEYS = ("th1", "ls1", "b", "ph2", "ls2", "Wp", "bp", "lsig")


def where(cid):
    """(folder, results file, fact type) of a claim; the whole-cell claims of wholelearn.py end in -W."""
    if cid.startswith("NRN-QB-"):
        return ("qubitbrain", "qb_tests.json", "qubitbrain_test")
    if cid.startswith(("NRN-SD-", "NRN-CELLS-")):
        return ("cellside", "side_tests.json", "cellside_test")
    if cid.startswith("NRN-CELLF-"):
        return ("cellfluid", "fluid_tests.json", "cellfluid_test")
    if cid.startswith("NRN-CELL-"):
        return ("celllearn", "cell_tests.json", "celllearn_test")
    return ("genewhole", "whole_tests.json", "wholelearn_test") if cid.startswith("NRN-") and cid.endswith("-W") else FILES[cid.split("-")[0]]


def results(cid):
    d, f, _ = where(cid); return json.load(open(R("outputs", d, f)))[cid]


def passed(cid):
    r = results(cid); return r["gate"]["verdict"] == "PASS" and r.get("counts_for_learning", True)


def logit(p):
    return math.log(p / (1 - p))


def blocks():
    """every block of weights, read from the results files; a block is written only when all its claims passed."""
    P1 = json.load(open(R("outputs", "foldsim", "fit.json")))["params"]; P2 = json.load(open(R("outputs", "foldsim", "fit2.json")))["params"]; K3 = json.load(open(R("outputs", "foldsim", "fit3.json")))
    r = results; bs = r("G23-P1")["bound_share"]; w = (logit(bs["methylated"]) - logit(bs["unmethylated"])) / 0.8; b = logit(bs["unmethylated"]) - 0.1 * w
    rate = lambda f: -math.log(1 - f) / 6.0; m1 = r("G19-M1")["weights"]; r2 = r("G23-R2")["weights"]; k2 = r("G19-K2")["R_by_time"]
    B = [
        dict(name="stop_sign.direction", claims=["G19-R1"], names=["plus_site_holds_leg_moving_left", "plus_site_holds_leg_moving_right", "minus_site_holds_leg_moving_left", "minus_site_holds_leg_moving_right"],
             values=[1, 0, 0, 1], how=f"the rule tested in G19-R1 ({r('G19-R1')['share_convergent'] * 100:.0f}% of loops sit between two signs facing each other); wired into foldsim.capture_p"),
        dict(name="stop_sign.strength", claims=["G19-R1", "G22-U1", "G22-U2"], names=["clear_motif_bar", "capture_clear", "capture_weak"], values=[0.8, P2["c"], P2["w"]],
             how="0.8 is the bar of every test since G19; the two capture scales are the recorded numbers of version 2 (outputs/foldsim/fit2.json); capture = scale x strength rank"),
        dict(name="stop_sign.methylation_gate", claims=["G23-P1", "G23-P2"], names=["bias", "methylation"], values=[b, w],
             how=f"from the recorded bound shares {bs['unmethylated']:.4f} (methylation < 0.2, taken at 0.1) and {bs['methylated']:.4f} (> 0.8, taken at 0.9): w = (logit - logit) / 0.8, bias = logit(unmethylated) - 0.1 w; "
                 f"at 0.5 this gives {1 / (1 + math.exp(-(b + 0.5 * w))):.4f}, recorded for partly methylated sites: {bs['partly']:.4f}"),
        dict(name="sign_from_dna", claims=["G23-P3"], names=["share_of_clear_motifs_that_are_signs"], values=[r("G23-P3")["share_of_motifs_bound_dev"]], how="the recorded share of clear motifs that are bound (K562)"),
        dict(name="motor", claims=["G21-S1", "G22-U1", "G22-U2"], names=["reach_kb", "one_motor_per_kb", "site_bp", "motor_tie", "contact_exponent"],
             values=[P2["processivity_kb"], P2["separation_kb"], 5000, 0.3, P2["alpha"]], how=f"the recorded numbers of version 2 (fit2.json); version 1 had reach {P1['processivity_kb']} kb"),
        dict(name="zone.like_with_like", claims=["G23-Z2", "G23-Z3"], names=["H3K27ac", "H3K4me1", "methylation", "smooth_bins_each_side"], values=[float(x) for x in K3["kap"]] + [4],
             how="the recorded strengths of version 3 (outputs/foldsim/fit3.json); tracks per 25 kb bin, running mean, standardised in the cell type and in the window"),
        dict(name="zone.one_mark", claims=["G22-U1", "G22-E1"], names=["H3K27ac_signal", "smooth_bins_each_side"], values=[P2["kappa"], P2["smooth"]], how="the recorded zone strength of version 2 (fit2.json), for cells without methylation data"),
        dict(name="zone.large_from_marks", claims=["G19-M1", "G22-Z1"], names=list(m1), values=[float(m1[k]) for k in m1], how="the recorded weights of G19-M1 (tracks per 100 kb bin, standardised)"),
        dict(name="chain3d", claims=["G22-D1", "G22-E2"], names=["motor_spring", "contact_radius", "zone_spring"], values=[P2["k_loop"], P2["radius"], P2["k_zone"]], how="the recorded numbers of the 3D chain (fit2.json)"),
        dict(name="copy_timing.from_marks", claims=["G23-R1", "G23-R2"], names=list(r2), values=[float(r2[k]) for k in r2], how="the recorded weights of G23-R2 (tracks per 100 kb bin, smoothed, standardised in the cell type); high = copied early"),
        dict(name="time.rate_per_hour", claims=["G20-D2", "G20-M3"], names=["activity_mark", "loops", "zones"], values=[rate(r("G20-D2")["F_act"]), rate(r("G20-D2")["F_loop"]), rate(r("G20-M3")["F_zone"])],
             how=f"rate = -ln(1 - F) / 6 with the recorded shares of the 72 h change reached at 6 h: activity {r('G20-D2')['F_act']:.3f}, loops {r('G20-D2')['F_loop']:.3f}, zones {r('G20-M3')['F_zone']:.3f}"),
        dict(name="loop_to_gene", claims=["G20-E1"], names=["looped_switch", "same_distance_not_looped"], values=[r("G20-E1")["r_looped"], r("G20-E1")["r_control"]], how="the recorded correlations of G20-E1"),
        dict(name="motor_removal", claims=["G19-K1", "G19-K2"], names=["share_of_loop_signal_lost", "return_time_constant_min"], values=[r("G19-K1")["share_lost"], -60.0 / math.log(1 - k2["60"])],
             how=f"share lost: recorded in G19-K1; time constant = -60 / ln(1 - {k2['60']:.3f}), the recorded share back 60 min after cohesin returns"),
    ]
    if os.path.exists(LEARNED):                            # blocks the brain learnt by itself (foldlearn.py): they replace a block of the same name, or are added
        for x in json.load(open(LEARNED))["blocks"]:
            B = [b for b in B if b["name"] != x["name"]] + [dict(x, learnt=True)]
    if os.path.exists(NEURO):                              # blocks of neurons with an inner state, trained by the hybrid learner (neurolearn.py)
        B += [dict(x, learnt=True) for x in json.load(open(NEURO))["blocks"]]
    out, skipped = [], []
    for x in B:
        bad = [c for c in x["claims"] if not passed(c)]
        (skipped if bad else out).append(dict(x, values=[float(v) for v in x["values"]], **({"failed_claims": bad} if bad else {})))
    return out, skipped


def sha(arrays):
    """as brain.neuro.subjects.sha: the network is named by its weights."""
    h = hashlib.sha256()
    for a in arrays:
        h.update(np.ascontiguousarray(a, dtype=np.float64).tobytes())
    return h.hexdigest()[:16]


class FoldBrain:
    """the planted network: named blocks of weights and the rules that use them."""
    kind = "planted"

    def __init__(self, blocks_):
        self.blocks = blocks_; self.w = {b["name"]: dict(zip(b["names"], b["values"])) for b in blocks_}; self.weights = [np.array(b["values"], float) for b in blocks_]
        self.entity = "NN-" + sha(self.weights)[:12].upper()
        for w in self.weights:                              # a network in use is LOCKED: its numbers cannot be written to; only `build` makes a new one
            w.setflags(write=False)
        nc = _load("neurocell") if any("neuro" in b for b in blocks_) else None
        for b in blocks_:                                   # a neuron block is run from its structured copy: that copy must be the numbers the name was made from
            if "qubit" in b:                                # a qubit block (qubitbrain.py): its flat numbers must be its members' numbers
                q = b["qubit"]; assert [float(x) for m in q["members"] for k in QKEYS for x in np.ravel(m[k])] == [float(x) for x in b["values"]], f"{b['name']}: the block's numbers were changed after it was locked"
            if "neuro" in b:
                assert nc.flat_block(b["neuro"])[1] == list(b["values"]), f"{b['name']}: the block's numbers were changed after it was locked"
                assert b["neuro"].get("locked_sha") in (None, nc.block_sha({k: v for k, v in b["neuro"].items() if k in ("plain", "members", "x_mean", "x_sd", "y_mean", "y_sd")})), f"{b['name']}: does not match its lock"

    @classmethod
    def load(cls):
        d = json.load(open(WJSON)); n = cls(d["blocks"]); assert n.entity == d["entity"], "the weights file was changed by hand: its name no longer matches its weights"; return n

    # ---- the rules
    def stop_sign_in_use(self, methylation):
        g = self.w["stop_sign.methylation_gate"]; return 1.0 / (1.0 + np.exp(-(g["bias"] + g["methylation"] * np.asarray(methylation, float))))

    def capture(self, strength_rank, clear=True):
        s = self.w["stop_sign.strength"]; return np.clip(np.where(clear, s["capture_clear"], s["capture_weak"]) * np.asarray(strength_rank, float), 0, 1)

    def zone_strengths(self):
        z = self.w["zone.like_with_like"]; return [z["H3K27ac"], z["H3K4me1"], z["methylation"]]

    def gene_unmasked(self, tracks):
        """learnt mask: tracks = {name: array}; returns a score, high = the gene can be on / can wake up."""
        m, sc = self.w["gene.mask"], self.w["gene.mask.scale"]
        return m["bias"] + sum(m[n] * (np.asarray(tracks[n], float) - sc[n + "_mean"]) / sc[n + "_sd"] for n in m if n != "bias")

    def neuro(self, lesson, X):
        """a block of neurons (He et al. 2024) trained by the hybrid learner: raw inputs (items x time points x inputs) -> answer.
        Runs on numpy alone (neurocell.run_block); for a yes / no lesson the answer is a score, higher = yes."""
        b = next(b for b in self.blocks if b["name"] == "neuro." + lesson); X = np.asarray(X, float); X = X[:, None, :] if X.ndim == 2 else X
        if "fill" in b["neuro"]:                            # a whole-cell block: a value the bank has not measured is replaced by the median it was trained with
            X = np.where(np.isfinite(X), X, np.asarray(b["neuro"]["fill"], float)[None, None, :])
        return _load("neurocell").run_block(b["neuro"], X)

    def qubit(self, lesson, X):
        """a qubit block (qubitbrain.py) on raw inputs X (rows x inputs): (average, spread) of its answer over all measurements of its qubit weights and neurons."""
        q = next(b for b in self.blocks if b["name"] == "qubit." + lesson)["qubit"]; X = np.asarray(X, float); X = np.where(np.isfinite(X), X, np.asarray(q["fill"])); Z = (X - np.asarray(q["x_mean"])) / np.asarray(q["x_sd"]); out = []
        for m in q["members"]:
            m = {k: np.asarray(v, float) for k, v in m.items()}; s1 = np.exp(m["ls1"])[:, None]; m1 = s1 * np.cos(m["th1"]); v1 = (s1 * np.sin(m["th1"])) ** 2
            mua = Z @ m1.T + m["b"]; mn = np.cos(mua) * np.exp(-((Z * Z) @ v1.T) / 2); s2 = np.exp(m["ls2"])[None, :]; m2 = s2 * np.cos(m["ph2"])
            out.append((Z @ m["Wp"] + m["bp"] + mn @ m2, np.exp(2 * m["lsig"])[None, :] + np.maximum(m["th1"].shape[0] * s2 ** 2 - (mn ** 2) @ (m2 ** 2), 0) + 1e-6))
        mus = np.stack([o[0] for o in out]); var = np.mean([o[1] for o in out], 0) + mus.var(0); return mus.mean(0) * q["y_sd"], np.sqrt(var) * q["y_sd"]

    def neuron_blocks(self):
        return [b["name"][6:] for b in self.blocks if b["name"].startswith("neuro.")]

    def cell_response(self, X, level="processes"):
        """the cell's response to switching a gene off, from the gene's whole-cell inputs X (rows x inputs; see celllearn.inputs):
        level 'genes' -> change of the 8,248 measured genes; 'processes' -> change of the 998 processes. Basis read from the bank (checksum-checked)."""
        import scipy.sparse as sp
        cbb = _load("cellbrain_bank")
        fluid = next((b for b in self.blocks if b["name"] == "neuro.cell.response"), None)
        if fluid is not None:                               # the fluid whole-cell brain (cellfluid.py): chromosome + whole-cell inputs, trusted for the levels it passed
            z = np.load(cbb.layer(fluid["neuro"]["basis_layer"])[1]); P = self.neuro("cell.response", X)[:, 0, :]; Y = z["tide"] + P @ z["V"]
            if level == "genes":
                return Y
            S = sp.csr_matrix((z["proc_data"], z["proc_indices"], z["proc_indptr"]), shape=tuple(z["proc_shape"])); return np.asarray((S @ Y.T).T)
        b = next(b for b in self.blocks if b["name"] == "cell.process_response"); f, path = cbb.layer(b["linear"]["basis_layer"]); z = np.load(path)
        v = np.asarray(b["values"], float); F = (len(v) - 50) // 53; o = 0; part = {}
        for k, n in (("coef", F * 50), ("intercept", 50), ("x_mean", F), ("x_sd", F), ("fill", F)):
            part[k] = v[o:o + n]; o += n
        X = np.asarray(X, float); X = np.where(np.isfinite(X), X, part["fill"]); Y = z["tide"] + (((X - part["x_mean"]) / part["x_sd"]) @ part["coef"].reshape(F, 50) + part["intercept"]) @ z["V"]
        if level == "genes":
            return Y
        S = sp.csr_matrix((z["proc_data"], z["proc_indices"], z["proc_indptr"]), shape=tuple(z["proc_shape"])); return np.asarray((S @ Y.T).T)

    def motor_share(self, condition):
        """learnt: how much of the motor part's effect is present (cohesin_destroyed_6h, back_20_min, ... back_180_min)."""
        return self.w["motor.dose"][condition]

    def copy_timing(self, Z7):
        return np.asarray(Z7, float) @ self.weights[[b["name"] for b in self.blocks].index("copy_timing.from_marks")]

    def large_zone(self, Z12):
        return np.asarray(Z12, float) @ self.weights[[b["name"] for b in self.blocks].index("zone.large_from_marks")]

    def share_after(self, layer, hours):
        """share of its final change that a layer (activity_mark, loops, zones) has made `hours` after a signal."""
        return 1.0 - np.exp(-self.w["time.rate_per_hour"][layer] * np.asarray(hours, float))

    def loops_back(self, minutes):
        return 1.0 - np.exp(-np.asarray(minutes, float) / self.w["motor_removal"]["return_time_constant_min"])

    def params(self):
        """the numbers the folding simulator (foldsim.py) runs on, taken from this network's weights."""
        m, s, c, z1 = self.w["motor"], self.w["stop_sign.strength"], self.w["chain3d"], self.w["zone.one_mark"]
        return dict(processivity_kb=m["reach_kb"], separation_kb=m["one_motor_per_kb"], c=s["capture_clear"], w=s["capture_weak"], alpha=m["contact_exponent"], release=0.0, e=0.0, beta=0.0,
                    kappa=z1["H3K27ac_signal"], smooth=int(z1["smooth_bins_each_side"]), k_loop=c["motor_spring"], radius=c["contact_radius"], k_zone=c.get("zone_spring", 0.0), like_spring=c.get("like_spring", 0.0))

    def fold(self, D, cell, chroms, rng, quick=True):
        """contact maps of the fixed regions of a cell type on `chroms`: motors and stop signs, then the zone terms."""
        et = _load("epitest") if "et" not in D else D["et"]; f2 = et.f2; P = self.params(); kw = dict(R_=10, snaps=100, max_snaps=600) if quick else {}
        base = f2.maps(D, cell, chroms, dict(P, kappa=0.0), rng, **kw)
        if cell not in D["XM"]:
            return {r: M * f2.zfac(D, cell, r, P) for r, M in base.items()}
        if self.w["zone.like_with_like"].get("rescale_in_window", 1):
            return et.with_zone(D, base, et.chan(D, cell), self.zone_strengths())
        X = et.chan(D, cell); out = {}                         # learnt: zone tracks centred in the window, not rescaled
        for r, M in base.items():
            c, b0 = D["reg"][r]; Z = X[D["boff"][c] + b0:D["boff"][c] + b0 + et.NB]; Z = Z - Z.mean(0); out[r] = M * np.exp((Z * np.asarray(self.zone_strengths())) @ Z.T)
        return out


def card(n, left_out=LEFT_OUT):
    nb = n.neuron_blocks(); L = [f"{n.entity}   " + ("hybrid network: weights written by hand, blocks learnt by the loop, and blocks of trained neurons" if nb else "planted network (weights written by hand, never trained)") + ": how a chromosome folds, and the marks above it", ""]
    for b in n.blocks:
        if "neuro" in b:
            L.append(f"  {b['name'] + ' **':28s} plain weights + {len(b['neuro']['members'])} nets x {b['neuro']['members'][0]['H']} neurons ({b['neuro']['version']}), {len(b['neuro']['inputs'])} inputs, {len(b['values'])} numbers"
                     + ("; fluid while learning" if b["neuro"].get("fluid") else "") + (f"; locked as {b['neuro']['locked_sha']}" if b["neuro"].get("locked_sha") else ""))
        else:
            L.append(f"  {b['name'] + (' *' if b.get('learnt') else ''):28s} " + ", ".join(f"{k} {v:.4g}" for k, v in zip(b["names"], b["values"]))[:150])
        L.append(f"  {'':28s} from {', '.join(b['claims'])}")
    L += ["", "  * = learnt by the brain itself (foldlearn.py)   ** = neurons with an inner state (He et al. 2024), trained by the hybrid learner (neurolearn.py)", "", "  left out (no weight written):"] + [f"    - {w}" + (f" [{', '.join(c)}]" if c else "") + f": {why}" for w, c, why in left_out]
    return "\n".join(L)


def build():
    B, skipped = blocks(); n = FoldBrain(B); os.makedirs(OUT, exist_ok=True); cbb = _load("cellbrain_bank"); Fact = cbb.Fact if hasattr(cbb, "Fact") else _load("epitest").Fact
    commit = subprocess.run(["git", "-C", R(), "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip(); t = cbb.now(); bank = cbb.bank()
    prev = json.load(open(WJSON))["entity"] if os.path.exists(WJSON) else None; prev = None if prev == n.entity else prev
    left = [dict(what=w, claims=c, why=why) for w, c, why in LEFT_OUT] + [dict(what=x["name"], claims=x["failed_claims"], why="a claim this block needs did not pass") for x in skipped]
    nb = n.neuron_blocks(); kind = "hybrid: planted weights, blocks learnt by the loop, and blocks of trained neurons (He et al. 2024)" if nb else "planted"
    json.dump(dict(entity=n.entity, kind=kind, trained="the neuron blocks only" if nb else False, weights_sha=sha(n.weights), written=t, supersedes=prev, blocks=B, left_out=left), open(WJSON, "w"), indent=1)
    subj = Fact(n.entity, "subject", dict(task="fold a chromosome from its stop signs and marks; say which stop signs are in use, when DNA is copied, how fast each layer follows a signal",
                                          kind=kind, trained="the neuron blocks only" if nb else False, construction="every hand-written weight is a recorded number of a claim that passed on unseen chromosomes (G19-G23), or computed from such "
                                          "numbers by a stated formula; a neuron block is written only after its claim passed on unseen chromosomes (neurolearn.py)",
                                          weights_sha=sha(n.weights), blocks=[b["name"] for b in B], learnt_blocks=[b["name"] for b in B if b.get("learnt")], neuron_blocks=["neuro." + x for x in nb], supersedes=prev, left_out=left), t[:10], t, "reported", {"name": "rem.atlas.foldbrain", "commit": commit})

    def refs(claims):
        out = []
        for c in claims:
            f = bank.facts("CLAIM-" + c, where(c)[2])
            if f:
                out.append(f[-1].ref)
        return tuple(out)
    facts = [subj] + [Fact(n.entity, "weights/" + b["name"], dict(names=b["names"], values=b["values"], how=b["how"], claims=b["claims"], **({"neuro": {k: v for k, v in b["neuro"].items() if k not in ("members", "plain", "x_mean", "x_sd", "y_mean", "y_sd")}} if "neuro" in b else {})), t[:10], t, "derived", {"name": "foldbrain:write", "commit": commit},
                           inputs=refs(b["claims"]) + (subj.ref,)) for b in B]
    k = bank.add_many(facts); print(card(n)); print(f"\n{k} facts written to the brain's bank as {n.entity}; weights in {os.path.relpath(WJSON, R())}")


def check():
    """DEV chromosomes only: do the hand-written weights behave like the rules they were read from?"""
    n = FoldBrain.load(); et = _load("epitest"); f2 = et.f2; D = et.load(); D["et"] = et; DEV = et.DEV; rng = np.random.default_rng(20261206); out = dict(entity=n.entity, chromosomes="DEV (odd autosomes)"); t0 = time.time()
    S = et.sites(D); d = np.isin(S["chrom"], DEV) & np.isfinite(S["meth_k562"]); p = n.stop_sign_in_use(S["meth_k562"][d]); y = S["bound_k562"][d]; me = S["meth_k562"][d]
    cls = {"unmethylated": me < 0.2, "partly": (me >= 0.2) & (me <= 0.8), "methylated": me > 0.8}
    out["methylation_gate"] = dict(sites=int(d.sum()), auc=et.auc(y, p), said_by_gate={k: float(p[m].mean()) for k, m in cls.items()}, measured={k: float(y[m].mean()) for k, m in cls.items()})
    bc = D["A"]["bin_chrom"].astype(str); out["copy_timing"] = {}
    for k in et.WG:
        pr = n.copy_timing(et.x100(D, et.x7(D, k))); out["copy_timing"][k] = float(np.median(list(et.per_chrom_r(pr, D["EP"][f"rt_{k}"].astype(float), bc, DEV).values())))
    out["fold"] = {}
    for k in ("k562", "hct116"):
        M = et.measured(D, k); m = n.fold(D, k, DEV, rng); P = n.params(); v2 = {r: x * f2.zfac(D, k, r, P) / (et.zf3(D, r, et.chan(D, k), n.zone_strengths())) for r, x in m.items()}
        out["fold"][k] = dict(regions=len(et.scores(m, M)), match=et.med(et.scores(m, M)), match_one_mark_zone=et.med(et.scores(v2, M)))
    out["time"] = {k: [round(float(n.share_after(k, h)), 3) for h in (1, 6, 24, 72)] for k in ("activity_mark", "loops", "zones")}; out["loops_back_min"] = {str(m): round(float(n.loops_back(m)), 3) for m in (20, 40, 60, 180)}
    json.dump(out, open(os.path.join(OUT, "check_dev.json"), "w"), indent=1); print(json.dumps(out, indent=1)); print(f"({time.time() - t0:.0f}s)")


if __name__ == "__main__":
    {"build": build, "card": lambda: print(card(FoldBrain.load())), "check": check}[sys.argv[1]]()

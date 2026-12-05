"""FOLDPAGE -- builds the final page 'How a chromosome folds' (rules, an in-browser simulator, measured vs simulated maps,
the evidence) from the recorded test outputs, so every number on the page comes from a results file.

Reads: outputs/k562_3d, thp1_3d, a549_3d (G16-G18), outputs/loopcode (G19, G20), outputs/foldsim (G21, G22 + example maps,
ENCODE-derived, and medians of the microscope traces). Template: rem/atlas/pages/foldpage.html. Writes index.html +
maps.json to the folder given.

Run: python3 -I rem/atlas/foldpage.py OUT_DIR [folder with practice G22 outputs, for layout previews only]
"""

from __future__ import annotations
import base64
import importlib.util
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
R = lambda *p: os.path.normpath(os.path.join(HERE, "..", "..", *p))
_s = importlib.util.spec_from_file_location("foldsim", os.path.join(HERE, "foldsim.py")); fs = importlib.util.module_from_spec(_s); _s.loader.exec_module(fs)
J = lambda *p: json.load(open(R("outputs", *p)))


RANGES = dict(meas=(-1.5, 1.5), sim=(-1.0, 1.0))          # log2 range stored in a byte
WINDOWS = dict(meas=(-0.7, 1.1), sim=(-0.45, 0.7))         # log2 range shown (each kind its own)
TRANGE = (-0.6, 0.6)                                       # microscope: log2(usual distance / distance)
CELLS = dict(hct116="HCT116", gm12878="GM12878", imr90="IMR-90", hepg2="HepG2")


def b64(q):
    return base64.b64encode(q.astype(np.uint8).tobytes()).decode()


def oe8(M, kind):
    if kind != "sim":
        Mb, valid = fs.balance(M); S = np.where(valid[:, None] & valid[None, :], Mb, np.nan); P = np.pad(S, 1, constant_values=np.nan)
        with np.errstate(all="ignore"):                                              # 3 x 3 mean for display only
            Mb = np.nan_to_num(np.nanmean(np.stack([P[1 + a:1 + a + len(M), 1 + b:1 + b + len(M)] for a in (-1, 0, 1) for b in (-1, 0, 1)]), 0))
        O = fs.obs_over_exp(Mb, valid)
    else:
        O = fs.obs_over_exp(M)
    with np.errstate(divide="ignore", invalid="ignore"):
        L = np.log2(np.where(O > 0, O, np.nan))
    lo, hi = RANGES[kind]; q = np.clip((L - lo) / (hi - lo), 0, 1) * 254 + 1; q[~np.isfinite(L)] = 0
    return b64(q)


def dist8(M):
    """median distances between segments -> log2(mean distance at that spacing / distance): closer than usual = high."""
    n = len(M); O = np.full((n, n), np.nan); i = np.arange(n)
    with np.errstate(all="ignore"):
        for k in range(1, n):
            d = np.diag(M, k).astype(float); mu = np.nanmean(d)
            if np.isfinite(mu) and mu > 0:
                O[i[:n - k], i[:n - k] + k] = O[i[:n - k] + k, i[:n - k]] = -np.log2(d / mu)
    lo, hi = TRANGE; q = np.clip((O - lo) / (hi - lo), 0, 1) * 254 + 1; q[~np.isfinite(O)] = 0
    return b64(q)


def score(P, M):
    """the map score of the tests (foldsimtest.region_score)."""
    from scipy.stats import spearmanr
    Mb, valid = fs.balance(M); Pb, v2 = fs.balance(np.where(valid[:, None] & valid[None, :], P, 0.0)); valid = valid & v2
    Om, Os = fs.obs_over_exp(Mb, valid), fs.obs_over_exp(Pb, valid); iu = np.triu_indices(len(M), 2); sep = iu[1] - iu[0]
    m = (sep <= 60) & np.isfinite(Om[iu]) & np.isfinite(Os[iu])
    return float(spearmanr(Os[iu][m], Om[iu][m])[0])


def build(out, g22dir=None):
    g22dir = g22dir or R("outputs", "foldsim")                # a second folder only for layout previews with practice numbers
    g16, g17, g18 = J("k562_3d", "k562_3d_tests.json"), J("thp1_3d", "thp1_3d_tests.json"), J("a549_3d", "a549_3d_tests.json")
    g19, g20, g21 = J("loopcode", "loopcode_tests.json"), J("loopcode", "loopdyn_tests.json"), J("foldsim", "foldsim_tests.json")
    r1, r2, k1, k2, k3, m1 = (g19[f"G19-{k}"] for k in ("R1", "R2", "K1", "K2", "K3", "M1"))
    d2, e1, m3 = g20["G20-D2"], g20["G20-E1"], g20["G20-M3"]; s1, s2, s3, s4, s5 = (g21[f"G21-S{k}"] for k in range(1, 6)); rep = g21["reported"]
    n = r1["loops"]; t = r1["table"]; E = k1["E_by_condition"]
    charts = [
        dict(title="Stop signs at the two ends of a loop", fmt="pct", max=1, ref=0.25, refLabel="chance",
             items=[dict(label="Facing each other ▶ ◀", v=t["convergent"] / n), dict(label="Same direction", v=(t["both_plus"] + t["both_minus"]) / n),
                    dict(label="Facing away ◀ ▶", v=t["divergent"] / n)],
             note=f"{n:,} loops with one clear stop sign at each end (K562). Chance for facing each other is 25%."),
        dict(title="Take the motor away, then give it back", fmt="num", max=3, ref=1, refLabel="no loop",
             items=[dict(label="Motor present", v=E["untreated"]), dict(label="Motor destroyed (6 h)", v=E["auxin_6h"], alt=True), dict(label="20 min after it returns", v=E["washout_20"]),
                    dict(label="40 min", v=E["washout_40"]), dict(label="60 min", v=E["washout_60"]), dict(label="3 hours", v=E["washout_180"])],
             note=f"Loop strength at {k1['loops']:,} loops in HCT116 cells. 1.0 means no loop at all."),
        dict(title="What has already changed after 6 hours", fmt="pct", max=1,
             items=[dict(label="Gene activity", v=g16["G16-T1"]["FY"]), dict(label="Activity mark at loop ends", v=d2["F_act"]),
                    dict(label="DNA opening", v=d2["other_marks_share_at_6h"]["atac"]["F_mark"]), dict(label="Switch protein (JUN)", v=d2["other_marks_share_at_6h"]["jun"]["F_mark"]),
                    dict(label="Stop-sign protein (CTCF)", v=d2["other_marks_share_at_6h"]["ctcf"]["F_mark"]), dict(label="Loops", v=d2["F_loop"], alt=True),
                    dict(label="Zones", v=m3["F_zone"], alt=True)],
             note="K562 cells after a signal. Share of each one's 72-hour change made by 6 hours. Orange bars are the 3D map; blue bars are activity."),
        dict(title="How well each recipe finds real loops", fmt="num", max=0.5, ref=r2["base_rate"], refLabel="chance",
             items=[dict(label="Distance only", v=r2["ap_pooled"]["M0"]), dict(label="+ stop-sign strength", v=r2["ap_pooled"]["M1"]),
                    dict(label="+ stop-sign direction", v=r2["ap_pooled"]["M2"]), dict(label="The simulator", v=s2["ap_simulator"], alt=True)],
             note="Average precision over all pairs of stop signs on unseen chromosomes (K562). The first three are fitted formulas; the simulator only plays out the rules."),
        dict(title="What sets the zones", fmt="num", max=1,
             items=[dict(label="Gene positions alone", v=m1["median_r_baseline"]), dict(label="Chromatin marks", v=m1["median_r"]),
                    dict(label="Same cells, motor destroyed", v=k3["median_r"], alt=True)],
             note="Match (0 to 1) between predicted and measured zones on unseen chromosomes; the last bar compares zones with and without the motor."),
        dict(title="Genes follow their zone, in three cell types", fmt="pct", max=1, ref=0.5, refLabel="chance",
             items=[dict(label="K562 (slow change)", v=g16["G16-C1"]["share_positive"]), dict(label="THP-1 (immune alarm)", v=g17["G17-C1"]["share_positive"]),
                    dict(label="A549 (steroid)", v=g18["G18-C1"]["share_positive"])],
             note="Share of genes that went up when their stretch of DNA moved toward the open zone, or down when it moved toward the closed zone."),
        dict(title="Does a loop pass activity on to a gene?", fmt="num", max=0.3,
             items=[dict(label="Switch looped to the gene", v=e1["r_looped"]), dict(label="Same distance, not looped", v=e1["r_control"], alt=True)],
             note=f"How closely a gene's change follows the change of a distant switch ({e1['pairs']:,} pairs, K562)."),
    ]
    v = lambda x: "PASS" if x["gate"]["verdict"] == "PASS" else ("FAIL" if x["gate"]["verdict"] == "FAIL" else "void")
    void = lambda x, t: t + (" (not counted: a safety check on this test itself failed)" if v(x) == "void" else "")
    g22 = json.load(open(os.path.join(g22dir, "foldsim2_tests.json"))); U1, U2, B1, B2, B3, B4, D1, D2, D3, E1, E2, Z1 = (g22[f"G22-{k}"] for k in ("U1", "U2", "B1", "B2", "B3", "B4", "D1", "D2", "D3", "E1", "E2", "Z1"))
    if os.path.exists(R("outputs", "foldbrain", "audit_g22_d2.json")):       # a later, stricter control: the K562 microscope pass is no longer counted
        D2 = dict(D2, gate=dict(D2["gate"], verdict="VOID (audit)"))
    rp = g22["reported"]; P, ce = rp["params"], rp["ceiling"]; bare = U2["auc_loops_without_clear_signs"]; ec = E1["cells"]; pct = lambda x: f"{x * 100:.0f}%"
    sim = [
        dict(q="Version 1: does the simulated map look like the measured one? (K562)", verdict=v(s1),
             n=f"match {s1['median_score']:.2f} with real stop signs, {s1['median_comparison']:.2f} with the signs at random places ({s1['regions']} regions)"),
        dict(q="Version 1: does it find the real loops? (K562)", verdict=v(s2),
             n=f"precision {s2['ap_simulator']:.2f} against {s2['ap_distance']:.2f} for distance alone; {s2['ap_simulator_shuffled_directions']:.2f} with directions shuffled"),
        dict(q="Version 1: does it predict which loops get stronger or weaker over 72 hours? (K562)", verdict=v(s3),
             n=f"match {s3['median_r']:.2f} ({s3['loops_used']:,} loops); stop signs alone {s3['stop_signs_only']:.2f}"),
        dict(q="Version 1: does it work in another cell type, and only when the motor is there? (HCT116)", verdict=v(s5),
             n=f"match {s5['median_score']:.2f} with the motor, {s5['median_score_vs_no_cohesin_map']:.2f} after the motor is destroyed ({s5['regions']} regions)"),
        dict(q="Does the zone rule draw the large-scale pattern? (K562; first try was not counted, repeated with a sound safety check)", verdict=v(Z1),
             n=void(Z1, f"match {Z1['median_r']:.2f} on {Z1['chromosomes']} unseen chromosomes")),
        dict(q="Version 2: does putting zones and weak stop signs in draw better maps than version 1? (K562)", verdict=v(U1),
             n=void(U1, f"match {U1['median_v2']:.2f} against {U1['median_v1']:.2f}; zones alone {U1['median_zones_alone']:.2f}; everything at random places {U1['median_random_places']:.2f} ({U1['regions']} regions)")),
        dict(q="Version 2: does it find loops better than version 1? (K562)", verdict=v(U2),
             n=void(U2, f"a real loop beats a shifted copy {pct(U2['auc_v2'])} of the time against {pct(U2['auc_v1'])}; loops with no clear stop sign {pct(bare['v2'])} (chance 50%)")),
        dict(q="Destroy the stop signs: does each simulator match its own cell best? (HCT116)", verdict=v(B1),
             n=void(B1, f"whole cell: whole simulator {B1['whole_vs_before']:.2f}, without signs {B1['broken_vs_before']:.2f}; cell without CTCF: without signs {B1['broken_vs_after']:.2f}, whole {B1['whole_vs_after']:.2f}")),
        dict(q="Destroy the motor: does each simulator match its own cell best? (HCT116)", verdict=v(B2),
             n=void(B2, f"whole cell: whole simulator {B2['whole_vs_before']:.2f}, without motors {B2['broken_vs_before']:.2f}; cell without cohesin: without motors {B2['broken_vs_after']:.2f}, whole {B2['whole_vs_after']:.2f}")),
        dict(q="Does removing the gene-reading machine change the folding less than removing CTCF? (HCT116)", verdict=v(B3),
             n=void(B3, f"the match drops by {B3['median_drop_ctcf']:.2f} without CTCF and by {B3['median_drop_pol2']:.2f} without RNA polymerase II ({B3['regions']} regions)")),
        dict(q="3D model: do its maps look like the measured ones? (K562)", verdict=v(D1),
             n=void(D1, f"match {D1['median_score']:.2f}, {D1['median_random_places']:.2f} with everything at random places ({D1['regions']} regions)")),
        dict(q="3D model: does it predict how contacts change with distance when the motor is removed? (HCT116)", verdict=v(B4),
             n=void(B4, f"curve match {B4['r']:.2f}; the predicted change is {pct(B4['amplitude_predicted_over_measured'])} the size of the measured one")),
        dict(q="3D model against distances seen under the microscope (K562)", verdict=v(D2),
             n=void(D2, f"match {D2['r']:.2f}; random sites do as well {pct(D2['p_mc'])} of the time")),
        dict(q="Under the microscope, does the match need the motor? (HCT116)", verdict=v(D3),
             n=void(D3, f"match {D3['r_untreated']:.2f} with the motor, {D3['r_auxin']:.2f} after it is destroyed; random sites give this gap {pct(D3['p_mc'])} of the time")),
        dict(q="Do single chromosomes put their borders where the model does? (K562)", verdict=v(E2),
             n=void(E2, f"match {E2['r']:.2f}; random sites do as well {pct(E2['p_mc'])} of the time")),
        dict(q="Does version 2 work in three more cell types with no new tuning?", verdict=v(E1),
             n=void(E1, "; ".join(f"{CELLS[k]} {ec[k]['median_score']:.2f} (random places {ec[k]['median_random_places']:.2f})" for k in ec))),
    ]
    g23 = J("foldsim", "epi_tests.json"); eZ1, eZ2, eZ3, eZ4, eZ5, eL1, eM1, eM2, eP1, eP2, eP3, eR1, eR2 = (g23[f"G23-{k}"] for k in ("Z1", "Z2", "Z3", "Z4", "Z5", "L1", "M1", "M2", "P1", "P2", "P3", "R1", "R2"))
    EC = dict(k562="K562", gm12878="GM12878", imr90="IMR-90", hepg2="HepG2", hct116="HCT116"); z2c, z3c, r2c = eZ2["cells"], eZ3["cells"], eR2["cells"]; bs = eP1["bound_share"]; lo = eM2["looped_to_a_rising_switch"]
    half = lambda x: f"whole cell: whole simulator {x['whole_vs_before']:.2f}, part removed {x['broken_vs_before']:.2f}; broken cell: part removed {x['broken_vs_after']:.2f}, whole {x['whole_vs_after']:.2f}"
    sim += [
        dict(q="Version 3: do terms for activity and methylation draw better maps than version 2? (K562)", verdict=v(eZ1), n=void(eZ1, f"match {eZ1['median_v3']:.2f} against {eZ1['median_v2']:.2f} ({eZ1['regions']} regions)")),
        dict(q="Version 3 in four other cell types, strengths taken from K562", verdict=v(eZ2),
             n=void(eZ2, "; ".join(f"{EC[k]} {z2c[k]['median_v3']:.2f} vs {z2c[k]['median_v2']:.2f}" for k in z2c) + f" (clearly better in {eZ2['cells_passed']} of 4)")),
        dict(q="Does the methylation term add to the maps?", verdict=v(eZ3),
             n=void(eZ3, "; ".join(f"{EC[k]} {z3c[k]['median_with']:.2f} vs {z3c[k]['median_without']:.2f} without" for k in z3c) + f" (clearly in {eZ3['cells_passed']} of 5)")),
        dict(q="Destroy the motor, again with version 3 (HCT116)", verdict=v(eZ4), n=void(eZ4, half(eZ4))),
        dict(q="Destroy the stop signs, again with version 3 (HCT116)", verdict=v(eZ5), n=void(eZ5, half(eZ5))),
        dict(q="Do loops without stop signs join stretches with the same marks? (K562)", verdict=v(eL1),
             n=void(eL1, f"they beat a shifted copy {pct(eL1['auc'])} of the time, chance is 50%: real but small ({eL1['loops']:,} loops)")),
        dict(q="Does the mask on a gene's start say more about on / off than its zone? (K562)", verdict=v(eM1),
             n=void(eM1, f"mask {eM1['auc_mask']:.2f}, zone {eM1['auc_zone']:.2f} (0.5 = guessing); not consistent across chromosomes")),
        dict(q="Does a masked gene stay asleep when the cell gets a signal? (K562, 72 h)", verdict=v(eM2),
             n=void(eM2, f"woken: {eM2['woken_unmasked'] * 100:.1f}% of unmasked off genes, {eM2['woken_masked'] * 100:.1f}% of masked ones; chance gives this {pct(eM2['perm_p'])} of the time")),
        dict(q="Does methylation on a stop-sign site go with an empty site? (K562)", verdict=v(eP1),
             n=void(eP1, f"bound: {bs['unmethylated'] * 100:.1f}% of unmethylated sites, {bs['methylated'] * 100:.1f}% of methylated ones ({eP1['sites']:,} sites)")),
        dict(q="Between cell types, is a site more methylated where it is empty?", verdict=v(eP2), n=void(eP2, f"by {eP2['mean_d'] * 100:.0f} points on average, in all six pairs of four cell types")),
        dict(q="Can the simulator run without measuring the stop-sign protein? (K562)", verdict=v(eP3),
             n=void(eP3, f"match {eP3['median_marks_signs']:.2f} with signs read from DNA and marks, {eP3['median_no_signs']:.2f} with none, {eP3['median_measured_strong_signs']:.2f} with measured signs: "
                         f"{pct(eP3['share_of_measured_gain_kept'])} of the gain kept; DNA sequence alone {eP3['median_sequence_signs']:.2f}")),
        dict(q="Is the open zone copied first? (K562)", verdict=v(eR1), n=void(eR1, f"zone and copy timing match at {eR1['median_r_zone']:.2f}; the number of genes alone {eR1['median_r_genes']:.2f}")),
        dict(q="Do the marks say when DNA is copied, in other cell types too?", verdict=v(eR2), n=void(eR2, "; ".join(f"{EC[k]} {r2c[k]['median_r']:.2f}" for k in r2c) + " (recipe learned in K562)")),
    ]
    LT = J("foldbrain", "learn_tests.json"); LS = J("foldbrain", "learn_state.json"); NW = J("foldbrain", "foldbrain_weights.json"); lM1, lM2, lB1, lB2, lZ1 = (LT[k] for k in ("LRN-M1", "LRN-M2", "LRN-B1", "LRN-B2", "LRN-Z1"))
    sh = lB1["share_of_untreated"]; zc = lZ1["cells"]; nice = dict(open_start="its start is open", polycomb_cover="it lies under the Polycomb mark", methylation="methylation of its start", cpg_count="the number of CpGs",
                                                               methylation_x_cpg="methylation of a CpG-rich start", h3k9me3_cover="it lies under H3K9me3")
    sim += [
        dict(q="Learning cycle 1: does the mask the brain learnt say more about on / off than the zone? (K562)", verdict=v(lM1), n=void(lM1, f"mask {lM1['auc_mask']:.2f}, zone {lM1['auc_zone']:.2f} ({lM1['genes']:,} genes; all 11 chromosomes)")),
        dict(q="Learning cycle 1: does a masked gene stay asleep after a signal? (K562, 72 h)", verdict=v(lM2),
             n=void(lM2, f"woken: {pct(lM2['woken_most_unmasked_third'])} of the least masked third, {pct(lM2['woken_most_masked_third'])} of the most masked ({lM2['off_genes']:,} genes that were off)")),
        dict(q="Learning cycle 1: does the motor part's effect come back when the motor comes back? (HCT116, fresh maps)", verdict=v(lB1),
             n=void(lB1, f"effect {lB1['advantage']['auxin']:.3f} without cohesin, {lB1['advantage']['back_180']:.3f} three hours after it returns, {lB1['advantage']['untreated']:.3f} in untreated cells ({lB1['regions']} regions)")),
        dict(q="Learning cycle 1: and does it come back step by step?", verdict=v(lB2), n=void(lB2, f"rising with time in {pct(lB2['share_rising'])} of regions (rank match {lB2['median_rho']:.1f})")),
        dict(q="Learning cycle 1: do zone tracks that are not rescaled per window draw better maps?", verdict=v(lZ1),
             n=void(lZ1, "; ".join(f"{EC[k]} {zc[k]['median_not_rescaled']:.2f} vs {zc[k]['median_version3']:.2f}" for k in zc) + f" (better in {lZ1['cells_passed']} of 5)")),
    ]
    cyc = LS["cycles"]; learnt = [l for c in cyc for l in c["learnt"]]; uses = LS["exam_uses"]
    lessons = [
        dict(lesson="Masked genes", result="Learnt" if "gene_mask" in learnt else "Failed",
             what=f"The brain chose the signals itself: {' and '.join(nice[t] for t in lM1['tracks'])}. On / off is predicted at {lM1['auc_mask']:.2f} (the zone alone: {lM1['auc_zone']:.2f}). "
                  f"Of genes that were off, {pct(lM2['woken_most_unmasked_third'])} of the least masked third woke after the signal and {pct(lM2['woken_most_masked_third'])} of the most masked."),
        dict(lesson="The motor, on fresh maps", result="Learnt" if "motor_dose" in learnt else "Failed",
             what=f"The motor part's effect falls to {pct(sh['auxin'])} of normal when the motor is destroyed and returns step by step: {pct(sh['back_20'])}, {pct(sh['back_40'])}, {pct(sh['back_60'])}, {pct(sh['back_180'])} "
                  f"at 20, 40, 60 and 180 minutes. It rises with time in {pct(lB2['share_rising'])} of regions."),
        dict(lesson="Zone scale", result="Failed", what=f"Not rescaling the zone tracks inside each window gave a clear gain in {lZ1['cells_passed']} of 5 cell types. The old weights stay."),
        dict(lesson="3D springs", result="Not testable", what="Closed before testing, twice: with only two imaged regions the microscope check cannot tell the right region from a wrong one. The old weights stay. "
                                                               "The same stricter check also removed an earlier pass (K562 microscope distances)."),
        dict(lesson="Removing the stop signs", result="Waiting", what="Needs maps of cells with another amount of the stop-sign protein. On practice data no version of the network matches the cell without it better than any other."),
        dict(lesson="Marks or folding first", result="Waiting", what="Needs methylation measured over time. No such series exists for our cell lines."),
    ]
    lsteps = [
        dict(k="How it learns", v="Try, predict, test, write", t="A change is tried on practice chromosomes. If it helps there, a prediction is written down and tested once on held-out chromosomes. Only a pass changes the weights."),
        dict(k="Learnt", v=f"{len(learnt)} lessons", t=f"Gene masks and the motor's dose. The network took a new name: {cyc[0]['network_before']} became {cyc[-1]['network_after']}."),
        dict(k="Not learnt", v="2 lessons", t="Zone scale failed its test. The 3D lesson could not be tested fairly. In both cases the old weights stay."),
        dict(k="Waiting", v="2 lessons need data", t="Removing the stop signs needs fresh maps. 'Marks or folding first' needs methylation measured over time."),
    ]
    charts4 = [
        dict(title="How much of the motor's effect is there?", fmt="pct", max=1,
             items=[dict(label="Untreated cells", v=1.0), dict(label="Motor destroyed (6 h)", v=max(sh["auxin"], 0), alt=True)] + [dict(label=f"{t} min after it returns", v=max(sh["back_" + t], 0)) for t in ("20", "40", "60", "180")],
             note=f"Advantage of the whole network over the network without motors, on each measured map, as a share of untreated ({lB1['regions']} held-out regions; the four maps after the motor's return had never been used)."),
        dict(title="On or off: mask against zone", fmt="num", max=1, ref=0.5, refLabel="guessing",
             items=[dict(label="Mask the brain learnt", v=lM1["auc_mask"]), dict(label="Our first mask (failed)", v=eM1["auc_mask"], alt=True), dict(label="Zone alone", v=lM1["auc_zone"], alt=True)],
             note="How well each one tells genes that are on from genes that are off (1 = perfectly), on held-out chromosomes."),
        dict(title="Which sleeping genes wake after a signal?", fmt="pct", max=0.3,
             items=[dict(label="Least masked third", v=lM2["woken_most_unmasked_third"]), dict(label="Most masked third", v=lM2["woken_most_masked_third"], alt=True)],
             note=f"{lM2['off_genes']:,} genes that were off before the signal, ranked by the learnt mask."),
    ]
    NT = J("foldbrain", "neuro_tests.json"); NF = J("foldbrain", "neuro_fit.json")["lessons"]; NS = J("foldbrain", "neuro_state.json"); NI = J("foldbrain", "neuro_inside.json"); nC, nZ, nT = NT["NRN-COPY-A"], NT["NRN-ZONE-A"], NT["NRN-COPY-T"]
    dv = lambda les: (NF[les]["dev_median"]["plain"], NF[les]["dev_median"][NF[les]["paper_neuron"]]); tc = nT["cells"]; unit = dict(hh="the paper's neuron, image-task version", hh2="the paper's neuron, control-task version")
    sim += [
        dict(q="Hybrid: do the brain's weights plus a layer of neurons tell when DNA is copied better than the weights alone? (K562)", verdict=v(nC), n=void(nC, f"{nC['median_hybrid']:.3f} vs {nC['median_plain']:.3f} (all 11 chromosomes)")),
        dict(q="Hybrid: and the large zones? (K562)", verdict=v(nZ), n=void(nZ, f"{nZ['median_hybrid']:.3f} vs {nZ['median_plain']:.3f}")),
        dict(q="Hybrid: does the copy-timing block, trained in K562, also help in other cell types?", verdict=v(nT), n=void(nT, "; ".join(f"{EC[k]} {tc[k]['median_hybrid']:.3f} vs {tc[k]['median_plain']:.3f}" for k in tc) + f" (better in {nT['cell_types_better']} of 3)")),
    ]
    kept = NS["cycles"][0]["learnt"]; stopped = [f for f in NS["cycles"][0]["failed"]]; g2 = lambda les: f"{dv(les)[0]:.3f} to {dv(les)[1]:.3f}"
    hlessons = [
        dict(lesson="When is a stretch of DNA copied? (K562)", result="Learnt", what=f"From six histone marks and methylation. On held-out chromosomes the brain's weights alone match the measurement at {nC['median_plain']:.3f}; with the neurons on top, {nC['median_hybrid']:.3f}. Better on all 11 chromosomes."),
        dict(lesson="Which large zone is a stretch in? (K562)", result="Learnt", what=f"From the same seven tracks: {nZ['median_plain']:.3f} with the weights alone, {nZ['median_hybrid']:.3f} with the neurons on top."),
        dict(lesson="Copy timing in other cell types", result="Held in 2 of 3" if nT["cell_types_better"] == 2 else f"Held in {nT['cell_types_better']} of 3",
             what="The block was trained in K562 only and run unchanged. " + "; ".join(f"{EC[k]} {tc[k]['median_plain']:.3f} to {tc[k]['median_hybrid']:.3f}" + ("" if tc[k]["passed"] else " (not a clear gain)") for k in tc) + "."),
        dict(lesson="Is a gene on?", result="Not kept", what=f"A small, steady gain on practice chromosomes ({g2('gene_on')}), under the bar of +0.01. The plain weights stay."),
        dict(lesson="Is a stop sign in use?", result="Not kept", what=f"Same: {g2('sign_in_use')} on practice chromosomes, under the bar."),
        dict(lesson="Does a sleeping gene wake after a signal?", result="Not kept", what=f"No gain ({g2('gene_wakes')})."),
        dict(lesson="A gene's RNA over time, from how strongly it is read (three cell lines)", result="Not kept",
             what=f"No gain: {g2('rna_k562')}, {g2('rna_thp1')}, {g2('rna_a549')}. Plain weights with a simple hand-made memory (now, the time point before, the running mean) were already as good."),
        dict(lesson="How strongly a gene is read over time, from its loops and zone (two cell lines)", result="Not kept", what=f"No steady gain ({g2('fold_thp1')}; {g2('fold_a549')}). Loops say little about reading to begin with."),
    ]
    hsteps = [
        dict(k="Kept", v=f"{len(kept)} of 10 lessons", t=f"When DNA is copied, and which large zone it lies in. Both passed on held-out chromosomes. The network is now {NW['entity']}."),
        dict(k="Carried over", v=f"{nT['cell_types_better']} of 3 cell types", t="The copy-timing neurons were trained in one cell line. Unchanged, they also helped in GM12878 and IMR-90, not clearly in HepG2."),
        dict(k="Not kept", v=f"{len(stopped)} lessons", t="Genes, stop signs and everything over time. The neurons added nothing worth keeping on practice chromosomes, so these never went to the final test and the plain weights stay."),
        dict(k="The inner state", v="Made no difference", t="On top of the brain's weights, the paper's neuron, a simple neuron, four times more simple neurons and an ordinary unit all scored the same."),
    ]
    arm = [("hh2", "Paper's neuron (control-task version)"), ("hh", "Paper's neuron (image-task version)"), ("lif", "Simple neuron"), ("lif4", "Four times more simple neurons"), ("ann", "Ordinary unit, no inner state")]
    gainchart = lambda r, title: dict(title=title, fmt="num", max=3,
                                      items=[dict(label=lab, v=100 * r["on_top_of_plain"][a]["median_gain"], alt=a != r["paper_neuron"], tip=("the block that was kept" if a == r["paper_neuron"] else "for comparison")) for a, lab in arm],
                                      note=f"Gain over the brain's own weights on held-out chromosomes, in hundredths of the match score (weights alone: {r['median_plain']:.3f}). The bar in its own colour is the block that was kept.")
    pm = NI["copy_timing"]["along_each_input"]["methylation"]; pk = NI["copy_timing"]["along_each_input"]["H3K27me3"]
    charts5 = [
        gainchart(nC, "Copy timing: what each kind of neuron adds"), gainchart(nZ, "Large zones: what each kind of neuron adds"),
        dict(type="line", title="What the neurons learnt: the link is curved", xlab="from least to most methylated DNA", x=["least", "", "middle", "", "most"],
             series=[dict(name="weights alone: error", y=[p_ - t_ for p_, t_ in zip(pm["plain"], pm["truth"])]), dict(name="with neurons: error", y=[h_ - t_ for h_, t_ in zip(pm["hybrid"], pm["truth"])])],
             note=(f"Predicted minus measured copy time (scale 0 to 100, high = early), for five equal groups of DNA stretches on practice chromosomes. A straight-line sum says {pm['plain'][0]:.0f} for the least methylated fifth; measured is {pm['truth'][0]:.0f}; "
                   f"with the neurons {pm['hybrid'][0]:.0f}. The same bend shows along the Polycomb mark.")),
        dict(title="The K562 block in other cell types", fmt="num", max=4, ref=1.0, refLabel="bar for 'better'",
             items=[dict(label=EC[k], v=100 * tc[k]["median_gain"], alt=not tc[k]["passed"]) for k in tc], note="Gain of the unchanged block over its own plain weights, in hundredths of the match score, on held-out chromosomes of each cell type."),
    ]
    N3 = J("foldbrain", "neuro_fit3.json")["lessons"]; DR = J("foldbrain", "neuro_lock_drill.json"); NB = {x["name"]: x["neuro"] for x in J("foldbrain", "neuro_blocks.json")["blocks"] if "neuro" in x}; gv = lambda les: round(100 * N3[les]["fluid_vs"]["median_gain"], 2) + 0.0
    dl = DR["lessons"]; tm = N3["copy_timing"]["inner_numbers"]; n3pass = sum(x["gate"] for x in N3.values())
    fsteps = [
        dict(k="While it learns", v="Every number is free", t="The brain's own weights under the neurons, the neurons' weights, and each neuron's inner settings (how fast it reacts, how fast it forgets) can all move. "
                                                             "Training goes on until the block stops getting better, not for a set time."),
        dict(k="Before a test", v="Frozen and named", t=f"A block that passes practice is trained once, frozen, and named by a fingerprint of its numbers. The test only runs the frozen numbers. "
                                                         f"In a dry run a block changed by one millionth was {'refused' if DR['tamper_check']['refused'] else 'NOT refused'}."),
        dict(k="What it gave", v=f"{n3pass} of 10 lessons passed practice", t="Letting more numbers move did not make the brain learn more. Nothing new went to a final test; the two blocks kept earlier stay, now with a fingerprint each "
                                                                              f"({NB['neuro.copy_timing']['locked_sha'][:8]}, {NB['neuro.zone']['locked_sha'][:8]})."),
    ]
    charts6 = [
        dict(title="Fluid weights on practice chromosomes: gain", fmt="num", max=2, ref=1.0, refLabel="bar for 'better'",
             items=[dict(label="Is a gene on? (over plain weights)", v=gv("gene_on"), alt=True), dict(label="Stop sign in use? (over plain weights)", v=gv("sign_in_use"), alt=True),
                    dict(label="Large zones (over the kept design)", v=gv("zone"), alt=True), dict(label="Copy timing (over the kept design)", v=gv("copy_timing"), alt=True),
                    dict(label="RNA over time, K562 (over plain weights)", v=gv("rna_k562"), alt=True)],
             note="Gain of the fluid block in hundredths of the match score, on practice chromosomes it was not trained on. None reaches the bar, so none was frozen for a final test."),
        dict(title="The lock, tried out on practice chromosomes", fmt="num", max=1,
             items=[dict(label="Copy timing: weights alone", v=dl["copy_timing"]["plain"], alt=True), dict(label="Copy timing: frozen block", v=dl["copy_timing"]["locked_fluid_block"]),
                    dict(label="Zones: weights alone", v=dl["zone"]["plain"], alt=True), dict(label="Zones: frozen block", v=dl["zone"]["locked_fluid_block"])],
             note=f"Blocks trained on six practice chromosomes, frozen, then only run on five others. Running took {dl['copy_timing']['seconds_to_run']} second and no training code was loaded. Not a final test."),
    ]
    WT = J("genewhole", "whole_tests.json"); WF = J("genewhole", "whole_fit.json")["lessons"]; WS = J("genewhole", "whole_state.json")
    wq = [("cell_gene_on", "NRN-ON2-W", "Is a gene on?", "AUC"), ("cell_protein", "NRN-PROT-W", "How much protein does the cell make?", "Spearman"),
          ("cell_ko_influence", "NRN-KOI-W", "How much does knocking the gene down change the cell?", "Spearman"), ("cell_rna_time", "NRN-RNAT2-W", "A gene's RNA over 72 hours after a signal", "Spearman"),
          ("cell_gene_wakes", "NRN-WAKE2-W", "Does a sleeping gene wake after a signal?", "AUC"), ("cell_essential", "NRN-ESS-W", "Does the cell need the gene to grow?", "AUC")]
    wq = [x for x in wq if x[1] in WT]
    up = lambda r: sum(r["per_chromosome"]["whole"][c] > r["per_chromosome"]["before"][c] for c in r["per_chromosome"]["whole"])
    sim += [dict(q=f"Whole cell: {q} (K562)", verdict=v(WT[c]), n=void(WT[c], f"{WT[c]['median_before']:.3f} before, {WT[c]['median_whole']:.3f} with the whole cell (better on {up(WT[c])} of 11 chromosomes)")) for les, c, q, m in wq]
    nice = dict(gene_body="gene length", rna="RNA (second measurement, nuclear share)", protein="protein level", function="growth need, knockdown effects", switches="enhancer links, regulators",
                network="partners, complexes, rooms", elsewhere="open in other cells", start="the gene's start on the DNA", rna_static="where its RNA sits")

    def top(les, n=2):
        a = WF[les]["each_group_added_alone"]; return ", ".join(nice[g] for g in sorted(a, key=a.get, reverse=True)[:n])
    wlessons = [dict(lesson=q, result="Learnt", what=f"{WT[c]['median_before']:.2f} before, {WT[c]['median_whole']:.2f} with the whole cell; better on {up(WT[c])} of 11 held-out chromosomes. What helped most: {top(les)}.") for les, c, q, m in wq]
    wlessons += [] if "NRN-WAKE2-W" in WT else [dict(lesson="Does a sleeping gene wake after a signal?", result="Waiting", what=f"Better on practice data ({WF['cell_gene_wakes']['dev_median']['before']:.2f} to {WF['cell_gene_wakes']['dev_median']['whole']:.2f}), but its safety check "
                      "found a planted signal on only 3 of 5 trial chromosomes. Only 1 gene in 10 says yes; five chromosomes are too few. Not tested yet.")]
    wlessons += [] if "NRN-ESS-W" in WT else [dict(lesson="Does the cell need the gene to grow?", result="Waiting", what=f"Same: {WF['cell_essential']['dev_median']['before']:.2f} to {WF['cell_essential']['dev_median']['whole']:.2f} on practice data; the safety check was too weak "
                      "on five chromosomes. Not tested yet.")]
    wsteps = [
        dict(k="What was added", v="43 facts per gene", t="From 18 datasets in the memory bank: RNA, protein, whether the cell needs the gene, what a knockdown does, enhancer links, partners and machines, where in the cell the protein sits."),
        dict(k="Final test", v=f"{sum(v(WT[c]) == 'PASS' for _, c, _, _ in wq)} of {len(wq)} better", t="On genes of held-out chromosomes, with weights frozen before the test. The two questions where only 1 gene in 10 says yes "
             "first got a stronger safety check (all 11 practice chromosomes instead of 5)."),
        dict(k="What did the work", v="The data, not the neurons", t=f"On top of the brain's plain weights the neurons added almost nothing here. The network is now {(WS['cycles'][-1] if 'cycles' in WS else WS)['network_after']}."),
    ]
    charts7 = [dict(title=q, fmt="num", max=1, items=[dict(label="What it saw before", v=WT[c]["median_before"], alt=True), dict(label="With the whole cell", v=WT[c]["median_whole"])],
                    note=f"{m} on held-out chromosomes (1 = perfect{', 0.5 = guessing' if m == 'AUC' else ', 0 = no relation'}). Before: " + {"cell_gene_on": "the gene's start on the DNA.", "cell_gene_wakes": "the gene's start on the DNA.", "cell_rna_time": "how strongly the gene is read at each time point."}.get(les, "the gene's start on the DNA and its RNA level.")) for les, c, q, m in wq]
    CT = J("celllearn", "cell_tests.json"); cg, cp = CT["NRN-CELL-G"], CT["NRN-CELL-P"]; cx = CT.get("NRN-CELL-PX")
    sim += [dict(q="Whole cell at once: switch a gene off -- which of the cell's processes go up or down? (K562)", verdict=v(cp), n=void(cp, f"{cp['median_before']:.3f} before, {cp['median_whole']:.3f} with the whole cell ({cp['knockdowns_scored']:,} knockdowns)")),
            dict(q="Whole cell at once: and every one of the 8,248 measured genes?", verdict=v(cg), n=void(cg, f"{cg['median_before']:.3f} before, {cg['median_whole']:.3f} with the whole cell; every knockdown alike: {cg['median_tide']:.3f}"))]
    if cx:
        sim += [dict(q="Whole cell at once, fresh test: the cell's processes after switching off genes on chromosome X (never used before)", verdict=v(cx),
                     n=void(cx, f"{cx['median_before']:.3f} before, {cx['median_whole']:.3f} with the whole cell; better for {cx['better_in']} of {cx['knockdowns_scored']} switch-offs"))]
    charts8 = [dict(title=t, fmt="num", max=0.5, items=[dict(label="Every knockdown alike", v=r["median_tide"], alt=True), dict(label="What it saw before", v=r["median_before"], alt=True), dict(label="With the whole cell", v=r["median_whole"])],
                    note=f"Match between predicted and measured response (Pearson r) for {r['knockdowns_scored']:,} genes of held-out chromosomes. {'Passed: better on all 11.' if v(r) == 'PASS' else 'Not passed: the gain is under the bar of +0.01.'}")
               for t, r in (("The cell's 998 processes", cp), ("All 8,248 measured genes", cg))]
    FT = J("cellfluid", "fluid_tests.json"); fv = FT.get("NRN-CELLF-P")
    if fv:
        fup = sum(fv["per_chromosome"]["whole"][c] > fv["per_chromosome"]["chrom"][c] for c in fv["per_chromosome"]["whole"])
        sim += [dict(q="Whole cell, every chromosome: fluid brain with chromosome + whole-cell data, each chromosome held out in turn -- the cell's processes", verdict=v(fv),
                     n=void(fv, f"{fv['median_chrom']:.3f} chromosome only, {fv['median_whole']:.3f} with the whole cell; better on {fup} of 23 chromosomes ({fv['knockdowns_scored']:,} switch-offs)"))]
        charts8.insert(0, dict(title="The whole cell, every chromosome (fluid brain)", fmt="num", max=0.5, items=[dict(label="Every knockdown alike", v=fv["median_tide"], alt=True), dict(label="Chromosome data only", v=fv["median_chrom"], alt=True),
                                                                                                                 dict(label="Chromosome + whole cell", v=fv["median_whole"])],
                               note=f"All {fv['knockdowns_scored']:,} switch-offs, each predicted by a frozen brain that never saw its chromosome (23 brains). Better on {fup} of 23 chromosomes. This brain is now part of the network."))
    HG = J("cellfluid", "how_good.json") if os.path.exists(R("outputs", "cellfluid", "how_good.json")) else None
    if HG:
        cm = HG["clear_moves"]["direction_right"]
        charts8.insert(1 if fv else 0, dict(title="How good: does it call the direction right?", fmt="pct", max=1, ref=0.5, refLabel="coin flip",
                                            items=[dict(label="Average guess", v=cm["average"], alt=True), dict(label="Chromosome data only", v=cm["chromosome"], alt=True), dict(label="Chromosome + whole cell", v=cm["whole"])],
                                            note=f"When one of the cell's processes clearly goes up or down after a switch-off ({HG['clear_moves']['count']:,} such moves in {HG['clear_moves']['switchoffs_with_any']:,} switch-offs), how often the frozen brain "
                                                 f"says the right direction. Across switch-offs it follows each process at a median r of {HG['processes_tracked']['median_r']:.2f} (chromosome data alone {HG['processes_tracked']['chromosome_only_median_r']:.2f})."))
    if cx:
        charts8.insert(1, dict(title="Processes, fresh test on chromosome X", fmt="num", max=0.5, items=[dict(label="Every knockdown alike", v=cx["median_tide"], alt=True), dict(label="What it saw before", v=cx["median_before"], alt=True),
                                                                                                        dict(label="With the whole cell", v=cx["median_whole"])],
                               note=f"The same frozen weights on {cx['knockdowns_scored']} switch-offs of genes on chromosome X, never used before. Better for {cx['better_in']} of them. This skill is now part of the brain."))
    charts9 = []; SDT = J("cellside", "side_tests.json") if os.path.exists(R("outputs", "cellside", "side_tests.json")) else None
    if SDT:
        SH = J("cellside", "how_good.json"); SFT = J("cellside", "side_fit.json")
        sdn = dict(response_size=("SIZE", "How far the cells move from normal"), knockdown_left=("KD", "How much of the target's RNA is left"), te_share=("TE", "RNA from jumping genes"),
                   mito_share=("MITO", "Share of RNA from mitochondria"), rna_per_cell=("RNA", "RNA per cell"), chromosome_instability=("CIN", "Chromosome gain or loss"), response_spread=("SPREAD", "How different the cells are"))
        for a, (code, q) in sdn.items():
            r = SDT["NRN-SD-" + code]; up = sum(r["per_chromosome"]["whole"][c] > r["per_chromosome"]["chrom"][c] for c in r["per_chromosome"]["whole"])
            sim += [dict(q=f"Side data, every chromosome: after a gene it never saw is switched off -- {q.lower()}?", verdict=v(r), n=void(r, f"{r['median_chrom']:.3f} chromosome only, {r['median_whole']:.3f} with all data; better on {up} of 23 chromosomes"))]
            charts9.append(dict(title=q, fmt="num", max=0.5, items=[dict(label="Chromosome data only", v=r["median_chrom"], alt=True), dict(label="All data", v=r["median_whole"])],
                                note=f"Spearman on held-out chromosomes (0 = no relation). Better on {up} of 23. Of the switch-offs the brain ranks top 10%, {SH['side'][a]['whole']['top10_right']:.0%} really are (chance 10%)."))
        g_, p_ = SDT["NRN-CELLS-G"], SDT["NRN-CELLS-P"]; rw = SH["response_with_readouts"]
        for t, r, lvl in (("The cell's processes, with the side numbers", p_, "processes"), ("All 8,248 genes, with the side numbers", g_, "genes")):
            up = sum(r["per_chromosome"]["readout"][c] > r["per_chromosome"]["whole"][c] for c in r["per_chromosome"]["whole"])
            sim += [dict(q=f"Whole cell with the side data: the {lvl}' response when a switch-off's few side numbers are measured too", verdict=v(r), n=void(r, f"{r['median_whole']:.3f} without, {r['median_readout']:.3f} with the side numbers; better on {up} of 23 chromosomes"))]
            charts9.append(dict(title=t, fmt="num", max=0.6, items=[dict(label="All data, no side numbers", v=r["median_whole"], alt=True), dict(label="+ the switch-off's side numbers", v=r["median_readout"])],
                                note=f"Pearson r, every switch-off predicted by a frozen brain that never saw its chromosome. Better on {up} of 23." + (f" Clear process moves called right: {rw['direction_right']['readout']:.0%} (without: {rw['direction_right']['whole']:.0%})." if lvl == "processes" else "")))
    charts10 = []; QBT = J("qubitbrain", "qb_tests.json") if os.path.exists(R("outputs", "qubitbrain", "qb_tests.json")) else None
    if QBT:
        QD = J("qubitbrain", "qb_description.json"); qbc = QBT["NRN-QB-CELL-C"]; qbs = QD["by_share"]
        sim += [dict(q="Qubit-style neurons: does the brain know when it is sure about a switch-off's effect on the cell's processes?", verdict=v(qbc),
                     n=void(qbc, f"the half it is surer about is predicted better by r {qbc['median_gain']:+.2f}, on {qbc['better_on']} of 23 chromosomes"))]
        charts10 = [dict(title="Does it know when it is sure?", fmt="num", max=1, items=[dict(label="Least sure 10%", v=qbs["0.1"]["least_sure"], alt=True), dict(label="Least sure half", v=qbs["0.5"]["least_sure"], alt=True),
                                                                                      dict(label="Surest half", v=qbs["0.5"]["surest"]), dict(label="Surest 10%", v=qbs["0.1"]["surest"])],
                         note=f"How well the cell's process response is predicted (median r), for the 3,740 switch-offs sorted by how sure the frozen qubit brain says it is. Passed on {qbc['better_on']} of 23 chromosomes."),
                    dict(title="Is it more accurate?", fmt="num", max=0.6, items=[dict(label="Current brain", v=QD["accuracy"]["current"], alt=True), dict(label="Qubit brain", v=QD["accuracy"]["qubit"])],
                         note=f"The cell's processes, every chromosome held out in turn. No: better on {QD['accuracy']['qubit_better_on']} of 23 chromosomes only (stopped on practice data, so not a tested claim)."),
                    dict(title="Who knows better when it is sure?", fmt="num", max=0.6, items=[dict(label="Simple stand-in", v=QD["spearman_sureness_quality"]["stand_in"], alt=True), dict(label="Qubit brain", v=QD["spearman_sureness_quality"]["qubit"])],
                         note="How closely each one's sureness follows how good its prediction turned out (rank correlation). The stand-in is the current brain plus a plain model of where it is usually wrong.")]
        if os.path.exists(R("outputs", "qubitbrain", "qb_hit10.json")):
            QH = J("qubitbrain", "qb_hit10.json"); qa = QH["all_genes"]
            charts10 += [dict(title="Is the biggest mover in its top 10?", fmt="pct", max=0.5, items=[dict(label="Random 10", v=QH["random_top10"], alt=True), dict(label="Qubit brain, 10 surest", v=qa["qubit_surest"]["share_top10"]),
                                                                                                    dict(label="Qubit brain, 10 biggest", v=qa["qubit_biggest"]["share_top10"]), dict(label="Current brain, 10 biggest", v=qa["current_brain"]["share_top10"], alt=True),
                                                                                                    dict(label="Same 10 every time", v=qa["same_10_every_time"]["share_top10"], alt=True)],
                              note=f"For each of 3,740 switched-off genes: is the process that really moved most among the 10 it names? Far above chance, but below simply naming the same 10 jumpy processes every time "
                                   f"(only {QH['right_answers']['different_processes']} different processes are ever the biggest mover).")]
        if os.path.exists(R("outputs", "qubitbrain", "qb_top10.json")):
            QT = J("qubitbrain", "qb_top10.json")["overall"]
            charts10 += [dict(title="Out of its 10 guesses, how many come true?", fmt="num", max=10, items=[dict(label="10 least sure guesses", v=QT["least_sure"]["average_right"], alt=True), dict(label="10 random guesses", v=QT["random"]["average_right"], alt=True),
                                                                                                         dict(label="10 surest guesses", v=QT["surest"]["average_right"]), dict(label="Current brain, 10 biggest", v=QT["current"]["average_right"], alt=True)],
                              note="For each of 3,740 switched-off genes: which of the cell's processes go up or down (against their usual change). Average number right out of 10; a coin flip gets 5. The surest 10 do as well as simply taking the 10 biggest predicted moves."),
                         dict(title="How often, for its 10 surest guesses", fmt="pct", max=1, items=[dict(label="All 10 right", v=QT["surest"]["share_10_of_10"]), dict(label="9 or more right", v=QT["surest"]["share_9_or_more"]),
                                                                                                   dict(label="8 or more right", v=QT["surest"]["share_8_or_more"]), dict(label="5 or fewer right", v=QT["surest"]["share_5_or_less"], alt=True)],
                              note=f"Share of the 3,740 genes. Often all or nothing: all 10 right for {QT['surest']['how_often']['10']:,} genes, none right for {QT['surest']['how_often']['0']:,}, because its top guesses are related processes that move together.")]
    n23 = sum(v(x) == "PASS" for x in (eZ1, eZ2, eZ3, eZ4, eZ5, eL1, eM1, eM2, eP1, eP2, eP3, eR1, eR2)); oz = eM1["on_share_in_open_zone"]
    r2txt = ", ".join(f"{r2c[k]['median_r']:.2f}" for k in r2c)
    esteps = [
        dict(k="Zones", v=("Methylation helps, outside K562" if v(eZ2) == "PASS" and v(eZ1) != "PASS" else ("Methylation helps" if v(eZ2) == "PASS" else "No clear gain")),
             t=f"A term for methylation lifts the match in {eZ2['cells_passed']} of 4 other cell types (HCT116 {z2c['hct116']['median_v2']:.2f} to {z2c['hct116']['median_v3']:.2f}). In K562 nothing changes "
               f"({eZ1['median_v2']:.2f} to {eZ1['median_v3']:.2f}). Blending all six histone marks into the zones did not help on practice data. The destroy-a-part tests fail again."),
        dict(k="Masked genes", v=("Masks hold" if v(eM1) == "PASS" and v(eM2) == "PASS" else "Weaker than expected"),
             t=f"In open zones {pct(oz['unmasked'])} of unmasked genes are on, and {pct(oz['masked'])} of masked ones. But the mask does not clearly beat the zone ({eM1['auc_mask']:.2f} vs {eM1['auc_zone']:.2f}), "
               f"and after a signal masked genes wake only a little less often ({eM2['woken_masked'] * 100:.1f}% vs {eM2['woken_unmasked'] * 100:.1f}%). Our mask is too simple."),
        dict(k="Protein on DNA", v="Methylation keeps stop signs empty" if v(eP1) == "PASS" else "No clear link",
             t=f"Of {eP1['n']['unmethylated']:,} unmethylated stop-sign sites {pct(bs['unmethylated'])} are bound; of {eP1['n']['methylated']:,} methylated ones {bs['methylated'] * 100:.1f}%. "
               f"Between cell types a site is more methylated where it is empty. The simulator can run on signs read from DNA and marks alone and keeps {pct(eP3['share_of_measured_gain_kept'])} of the gain."),
        dict(k="Copying DNA", v="Open zones are copied first" if v(eR1) == "PASS" else "No clear link",
             t=f"Zone and copy timing match at {eR1['median_r_zone']:.2f}. A recipe from marks, learned in K562, predicts copy timing in three other cell types ({r2txt}). "
               "DNA with little methylation and few active marks is copied last."),
    ]
    ex = g23["reported"]["example_track"]; nx = len(ex["zone"])
    charts3 = [
        dict(title="Version 3 against version 2", fmt="num", max=0.75,
             items=[x for k in ("k562",) + tuple(z2c) for x in (dict(label=f"{EC[k]}: version 3", v=(eZ1["median_v3"] if k == "k562" else z2c[k]["median_v3"])),
                                                                 dict(label=f"{EC[k]}: version 2", v=(eZ1["median_v2"] if k == "k562" else z2c[k]["median_v2"]), alt=True))],
             note="Match with the measured map on unseen chromosomes. Version 3 swaps the one-mark zone for two terms: an activity mark and methylation, strengths fitted once in K562."),
        dict(title="Is a possible stop-sign site bound?", fmt="pct", max=0.12,
             items=[dict(label="Unmethylated", v=bs["unmethylated"]), dict(label="Partly methylated", v=bs["partly"]), dict(label="Methylated", v=bs["methylated"], alt=True)],
             note=f"K562, {eP1['sites']:,} sites that carry a clear motif for the stop-sign protein and have measured methylation. Most sites are empty either way; methylated ones almost always."),
        dict(title="Running without measuring the protein", fmt="num", max=0.75,
             items=[dict(label="Measured stop signs", v=eP3["median_measured_strong_signs"]), dict(label="Read from DNA + marks", v=eP3["median_marks_signs"]), dict(label="Read from DNA alone", v=eP3["median_sequence_signs"]),
                    dict(label="Random motif sites", v=eP3["median_random_motif_signs"], alt=True), dict(label="No stop signs", v=eP3["median_no_signs"], alt=True)],
             note="Match of version 3 with the K562 map when the stop signs come from each source. Marks = methylation and openness of the site."),
        dict(title="Masked genes", fmt="pct", max=1,
             items=[dict(label="On, in an open zone: unmasked", v=oz["unmasked"]), dict(label="On, in an open zone: masked", v=oz["masked"], alt=True),
                    dict(label="Woken by the signal: unmasked", v=eM2["woken_unmasked"]), dict(label="Woken by the signal: masked", v=eM2["woken_masked"], alt=True),
                    dict(label="Woken, looped to a rising switch: unmasked", v=lo["woken_unmasked"] or 0), dict(label="Woken, looped to a rising switch: masked", v=lo["woken_masked"] or 0, alt=True)],
             note=f"Masked = the gene's start is methylated or carries a silencing mark. The last pair is small ({lo['unmasked']} and {lo['masked']} genes) and was not a formal test."),
        dict(type="line", title=f"Zone and copy timing along chromosome {ex['chrom']}", xlab="position (Mb)", x=[f"{i / 10:.0f}" for i in range(nx)], unit=" Mb",
             series=[dict(name="zone (open is up)", y=ex["zone"]), dict(name="copied early (up) or late", y=ex["timing"])],
             note=f"K562, first {nx // 10} Mb, both on a common scale. Over all unseen chromosomes the two match at {eR1['median_r_zone']:.2f}."),
        dict(title="Copy timing read from the marks", fmt="num", max=1,
             items=[dict(label="K562", v=eR2["k562_exam_r"])] + [x for k in r2c for x in (dict(label=EC[k], v=r2c[k]["median_r"]), dict(label=f"{EC[k]}: gene count alone", v=r2c[k]["median_r_genes"], alt=True))],
             note="Match between predicted and measured copy timing on unseen chromosomes. The recipe was learned in K562 only."),
        dict(title="Destroy the motor, version 3", fmt="num", max=0.75,
             items=[dict(label="Whole cell · whole simulator", v=eZ4["whole_vs_before"]), dict(label="Whole cell · no motors", v=eZ4["broken_vs_before"], alt=True),
                    dict(label="No cohesin · no motors", v=eZ4["broken_vs_after"]), dict(label="No cohesin · whole simulator", v=eZ4["whole_vs_after"], alt=True)],
             note="Blue should be longer in both pairs. The second pair still goes the wrong way."),
        dict(title="Loops without stop signs", fmt="pct", max=1, ref=0.5, refLabel="chance",
             items=[dict(label="Same mark at both ends", v=eL1["auc"]), dict(label="Activity mark only", v=eL1["auc_by_mark"]["H3K27ac"]), dict(label="Polycomb mark only", v=eL1["auc_by_mark"]["H3K27me3"], alt=True)],
             note=f"How often a loop's two ends share a mark more than the same span moved 100 kb aside ({eL1['loops']:,} loops). Above chance, but far from an explanation."),
    ]
    rule5 = ["A second layer steers the first.", ("A methylated stop-sign site stays empty. " if v(eP1) == "PASS" else "") + ("Open zones are copied first, closed ones last. " if v(eR1) == "PASS" else "") +
             ("Methylation also sharpens the zones in most cell types." if v(eZ2) == "PASS" else "")]
    yes = lambda x: v(x) == "PASS"; n_break = sum(yes(x) for x in (B1, B2, B3)); n_cells = sum(ec[k]["passed"] for k in ec)
    steps = [
        dict(k="1 · Best possible", v=f"The ceiling is {ce['ceiling_full_map']:.2f}", t=f"Two repeats of the same measurement agree at {ce['half_vs_half']:.2f}, so no simulator can score above about {ce['ceiling_full_map']:.2f}. "
             f"Version 1 reached {pct(ce['v1_share'])} of that, version 2 {pct(ce['v2_share'])}."),
        dict(k="2 · Missing parts", v="Zones were the big gap" if yes(U1) else "No clear gain", t=f"Writing the zone rule into the map lifts the match from {U1['median_v1']:.2f} to {U1['median_v2']:.2f}. "
             "Weak stop signs helped a little. Leaky signs, anchors without direction and landing on active DNA did not help and were left out."),
        dict(k="3 · Destroy a part", v=f"{n_break} of 3 predictions held",
             t=(f"Take the stop signs or the motors out of the simulator and its match with the whole cell falls ({B1['whole_vs_before']:.2f} to {B1['broken_vs_before']:.2f}; {B2['whole_vs_before']:.2f} to {B2['broken_vs_before']:.2f}): both parts are needed. "
                if B1["before"]["passed"] and B2["before"]["passed"] else "Taking a part out of the simulator did not clearly cost it its match with the whole cell. ") +
               ("The cells that really lost the part are matched best by the simulator without it. " if B1["after"]["passed"] and B2["after"]["passed"] else
                "But cells that really lost a part still look a little more like the whole simulator than the broken one, so the broken cell is not predicted yet. ") +
               ("Removing the gene-reading machine barely changes the fold, as the rules say." if yes(B3) else "The gene-reading machine test did not come out as expected.")),
        dict(k="4 · Real 3D", v=("Matches the microscope" if yes(D2) and yes(D3) else ("Matches the microscope in K562, not in HCT116" if yes(D2) else "Mixed against the microscope")),
             t=f"A chain of beads and springs draws maps at {D1['median_score']:.2f}. " +
               (f"In K562 its distances match the microscope images ({D2['r']:.2f}). " if yes(D2) else (f"In K562 the match ({D2['r']:.2f}) could not be told from a match to other regions, so it is not counted. " if v(D2) == "void"
                                                                                                         else f"In K562 its distances do not clearly match the microscope images ({D2['r']:.2f}). ")) +
               (f"In HCT116 they match with the motor ({D3['r_untreated']:.2f}) and less without ({D3['r_auxin']:.2f})." if yes(D3) else f"In HCT116 they do not ({D3['r_untreated']:.2f}).")),
        dict(k="5 · More cells", v=f"{n_cells} of 3 new cell types", t="Same numbers, each cell's own stop signs and activity marks: " + ", ".join(f"{CELLS[k]} {ec[k]['median_score']:.2f}" for k in ec) +
             (f". Single chromosomes put borders where the model does (match {E2['r']:.2f})." if yes(E2) else ".")),
    ]
    kb = lambda x: f"{x} kb" if x < 1000 else f"{x / 1000:.1f} Mb"
    charts2 = [
        dict(title="How close to the best possible score?", fmt="num", max=1, ref=ce["ceiling_full_map"], refLabel="best possible",
             items=[dict(label="Version 2: loops + zones", v=U1["median_v2"]), dict(label="3D model", v=D1["median_score"]), dict(label="Version 1: loops only", v=U1["median_v1"]),
                    dict(label="Zones alone", v=U1["median_zones_alone"], alt=True), dict(label="Motors alone", v=U1["median_v2_motors_alone"], alt=True),
                    dict(label="Everything at random places", v=max(U1["median_random_places"], 0), alt=True)],
             note=f"Match with the measured K562 map on {U1['regions']} unseen regions. The dashed line is what two repeats of the measurement allow."),
        dict(title="Destroy the stop signs (CTCF)", fmt="num", max=0.6,
             items=[dict(label="Whole cell · whole simulator", v=B1["whole_vs_before"]), dict(label="Whole cell · no stop signs", v=B1["broken_vs_before"], alt=True),
                    dict(label="No CTCF · no stop signs", v=B1["broken_vs_after"]), dict(label="No CTCF · whole simulator", v=B1["whole_vs_after"], alt=True)],
             note="Each pair: the blue bar is the simulator that fits that cell, the orange one the wrong simulator. Blue should be longer in both pairs."),
        dict(title="Destroy the motor (cohesin)", fmt="num", max=0.6,
             items=[dict(label="Whole cell · whole simulator", v=B2["whole_vs_before"]), dict(label="Whole cell · no motors", v=B2["broken_vs_before"], alt=True),
                    dict(label="No cohesin · no motors", v=B2["broken_vs_after"]), dict(label="No cohesin · whole simulator", v=B2["whole_vs_after"], alt=True)],
             note="Same reading. Without motors the simulator is zones only."),
        dict(title="Destroy the gene-reading machine", fmt="num", max=0.6,
             items=[dict(label="CTCF line, untouched", v=B1["whole_vs_before"]), dict(label="CTCF destroyed", v=B1["whole_vs_after"], alt=True),
                    dict(label="Polymerase line, untouched", v=B3["median_score_pol2_untreated"]), dict(label="Polymerase destroyed", v=B3["median_score_pol2_removed"], alt=True)],
             note="Match of the whole simulator. The rules say folding does not need RNA polymerase II, so its removal should cost little."),
        dict(type="line", title="Contacts gained or lost because of the motor", xlab="distance between two places on the DNA", x=[kb(x) for x in B4["curve_kb"]], fmt="spct",
             series=[dict(name="measured", y=[float(np.exp(x) - 1) for x in B4["measured"]]), dict(name="3D model", y=[float(np.exp(x) - 1) for x in B4["predicted"]])],
             note=f"Cell with motor compared with cell without, relative to the average. The model gets the shape ({B4['r']:.2f}) but only {pct(B4['amplitude_predicted_over_measured'])} of the size."),
        dict(title="Finding loops", fmt="pct", max=1, ref=0.5, refLabel="chance",
             items=[dict(label="Version 2, all loops", v=U2["auc_v2"]), dict(label="Version 1, all loops", v=U2["auc_v1"]),
                    dict(label="Version 2, loops with no stop sign", v=bare["v2"], alt=True), dict(label="Version 1, loops with no stop sign", v=bare["v1"], alt=True)],
             note=f"How often the simulator holds a real loop more than the same span moved 100 kb aside. {bare['loops']:,} loops have no clear stop sign at either end."),
        dict(title="Three more cell types, no new tuning", fmt="num", max=0.6,
             items=[x for k in ec for x in (dict(label=f"{CELLS[k]}: version 2", v=ec[k]["median_score"]), dict(label=f"{CELLS[k]}: version 1", v=ec[k]["median_v1"], alt=True))],
             note="Match with each cell type's measured map on unseen chromosomes. With everything at random places: " + ", ".join(f"{max(ec[k]['median_random_places'], 0):.2f}" for k in ec) + "."),
    ]
    fitnote = (f"Version 2 has seven numbers, set once on the odd-numbered chromosomes of K562: a motor reels about {P['processivity_kb']} kb, there is one motor per {P['separation_kb']} kb, "
               f"a strong stop sign holds with probability {P['c']:.1f} and a weak one {P['w']:.1f} times its rank, contact falls with distance to the power {P['alpha']}, "
               f"like zones touch more by a factor set by {P['kappa']}, and a zone is read from the activity mark averaged over {2 * P['smooth'] + 1} bins of 25 kb. The 3D model adds three: a motor's spring is {P['k_loop']:.0f} times a link of the chain, two beads touch within {P['radius']} links, "
               f"and beads of the same zone pull with {P['k_zone']} of a link. Every other cell type uses the same numbers. The simulator is given stop signs and an activity mark and never sees a measured contact. "
               "'Match' is a rank correlation between simulated and measured maps (0 = none, 1 = identical).")
    Z = np.load(os.path.join(g22dir, "foldsim2_page.npz")); labels = ("Best match", "Typical"); cells = []
    def region(name, i, views):
        b0 = int(Z[f"{name}_bin0"][i]); return dict(label=labels[i], chrom=str(Z[f"{name}_chrom"][i]), start_mb=b0 * 0.025, end_mb=(b0 + 120) * 0.025, views=views)
    def view(sim_, meas_, cross=None):
        d = dict(meas=oe8(meas_.astype(float), "meas"), sim=oe8(sim_.astype(float), "sim"), score=score(sim_.astype(float), meas_.astype(float)))
        if cross is not None:
            d["cross"] = score(cross.astype(float), meas_.astype(float))
        return d
    hr = [region("hct116", i, dict(none=view(Z["hct116_sim"][i], Z["hct116_ctcf_untreated_measured"][i]), ctcf=view(Z["hct116_nosign"][i], Z["hct116_ctcf_auxin_measured"][i], Z["hct116_sim"][i]),
                                   motor=view(Z["hct116_nomotor"][i], Z["hct116_cohesin_auxin_measured"][i], Z["hct116_sim"][i]))) for i in range(2)]
    cells.append(dict(id="hct116", label="HCT116", regions=hr, breaks=[dict(id="none", label="Nothing", meas="Measured, whole cell", sim="Simulated, whole"),
                                                                      dict(id="ctcf", label="Stop signs (CTCF)", meas="Measured, CTCF destroyed", sim="Simulated, stop signs removed"),
                                                                      dict(id="motor", label="Motor (cohesin)", meas="Measured, cohesin destroyed", sim="Simulated, motors removed")]))
    for k in ("gm12878", "imr90", "hepg2"):
        cells.append(dict(id=k, label=CELLS[k], regions=[region(k, i, dict(none=view(Z[f"{k}_sim"][i], Z[f"{k}_measured"][i]))) for i in range(2)],
                          breaks=[dict(id="none", label="Nothing", meas="Measured in the cell", sim="Simulated")]))
    info = J("cellbrain", "foldsim2_report.json")["build"]["traces"]; nn = lambda a: [None if not np.isfinite(x) else float(x) for x in a]
    def trace(label, key, model, r, start):
        M = Z[f"trace_{key}_measured_nm"]; n = len(M)
        return dict(label=label, n=n, start_mb=start, chromosomes=info[key]["chromosomes"], r=float(r), meas=dist8(M), sim=dist8(Z[f"trace_{model}_model_nm"]),
                    border_x=[f"{start + i * 0.03:.1f}" for i in range(n)], border_meas=nn(Z[f"trace_{key}_measured_border"]), border_sim=nn(Z[f"trace_{model}_model_border"]))
    traces = [trace("K562", "k562_28", "k562", D2["r"], 28.0), trace("HCT116, motor present", "hct116_34_untreated", "hct116", D3["r_untreated"], 34.6),
              trace("HCT116, motor destroyed", "hct116_34_auxin", "hct116", D3["r_auxin"], 34.6)]
    kap = g23["reported"]["strengths"]
    fitnote += f" Version 3 swaps the zone term for two: H3K4me1 ({kap['H3K4me1']}) and methylation ({kap['methylation']})."
    charts11 = []; BRT = R("outputs", "brain10", "br10_tests.json")
    if os.path.exists(BRT):
        BR = json.load(open(BRT)); D10 = BR["description"]; C10 = BR["claims"]; CLT = R("outputs", "celltype10", "cl10_tests.json"); CL = json.load(open(CLT)) if os.path.exists(CLT) else dict(description={}, claims={})
        def v10(c):
            x = C10.get(c, {}); return x.get("verdict", "").split(" (")[0].lower() or "not run"
        for E, title, what in (("NADIG_K562", "K562, gene switched off (the brain's own cell)", "a second K562 screen"), ("NADIG_HEPG2", "Liver cells (HepG2), gene switched off", "K562"),
                               ("NADIG_JURKAT", "T cells (Jurkat), gene switched off", "K562"), ("NADIG_RPE1", "Retina cells (RPE1), gene switched off", "K562"),
                               ("VCC", "Stem cells (H1), gene switched off", "K562"), ("NORMAN", "K562, gene switched ON", "K562 switch-off, sign flipped"),
                               ("TAHOE", "Drugs on ~50 cancer cell lines", "K562 switch-off of the drug's targets"), ("PARSE", "Cytokines on blood cells (12 donors)", None)):
            d = D10[E]; items = [dict(label="Repeat of the experiment", v=d["r_rep"], alt=True), dict(label="Usual response", v=d["r_usual"], alt=True)]
            if what:
                items += [dict(label="Memory bank (K562)", v=d["r_bank"] if d["r_bank"] is not None else 0.0), dict(label="Brain (K562 only)", v=d["r_brain"] if d["r_brain"] is not None else 0.0)]
            lt = CL["description"].get(E, {}).get("r_learnt")
            if lt is not None:
                items.append(dict(label="Brain, learnt this cell type", v=lt))
            note = (f"Median r over {d['units']} test perturbations. Memory bank = the measured response in {what} ({d['with_bank']} with one); brain = the frozen brain's forecast ({d['with_brain']} with one). "
                    f"Beats the usual response: bank {v10(f'BR10-{E}-BANK-MS')}, brain {v10(f'BR10-{E}-BRAIN-MS')}." if what else
                    f"Median r over {d['units']} test perturbations. The brain has no way in for cytokines yet: no forecast, only the repeat and the usual response.")
            cv = CL["claims"].get(f"CL10-{E}-MS", {}).get("verdict", "")
            if cv:
                note += f" After learning this cell type: beats the usual response: {cv.split(' (')[0].lower()}."
            charts11.append(dict(title=title, fmt="num", max=1, items=[dict(x, v=max(0.0, float(x["v"]))) for x in items], note=note))
    ATLAS_NOTE = ("Result: the atlas does not help. Across eleven datasets it moved the score by about 0.01 or less, and in eight of them a wrong cell line's atlas did just as well, "
                  "so none of the eleven 'atlas helps' claims passed. What the brain learnt from each cell type's own experiments (its usual response and related perturbations) "
                  "already carries what makes that cell line different. The good news is from the same test, on about 900 switch-offs per screen never scored before: "
                  "the learnt brain beats the usual response in K562 (0.23 vs 0.16) and, new, in T cells (0.21 vs 0.19). In liver and retina cells it still only matches it.")
    charts12 = []; C11T = R("outputs", "celltype11", "cl11_tests.json"); K11 = {}
    if os.path.exists(C11T):
        C11 = json.load(open(C11T)); D11 = C11["description"]; K11 = C11["claims"]
        def v11(c):
            x = K11.get(c, {}); return x.get("verdict", "").split(" (")[0].lower() or "not run"
        for E, title in (("NADIG_K562", "K562, gene switched off"), ("NADIG_HEPG2", "Liver cells (HepG2), gene switched off"),
                         ("NADIG_JURKAT", "T cells (Jurkat), gene switched off"), ("NADIG_RPE1", "Retina cells (RPE1), gene switched off")):
            d = D11[E]
            items = [dict(label="Usual response", v=d["r_usual"], alt=True), dict(label="Brain, learnt this cell type", v=d["r_v0"]),
                     dict(label="Same + the cell line's atlas", v=d["r_v1"]), dict(label="Same + a wrong cell line's atlas", v=d["r_v1_wrong"], alt=True)]
            note = (f"Median r over {d['n']} switch-offs never scored before. Atlas helps: {v11(f'CL11-{E}-ATLAS')}; "
                    f"beats the usual response: {v11(f'CL11-{E}-USUAL')}.")
            charts12.append(dict(title=title, fmt="num", max=1, items=[dict(x, v=max(0.0, float(x["v"]))) for x in items], note=note))
        names = (("NORMAN", "K562 switch-ON"), ("VCC", "Stem cells (H1)"), ("SCIPLEX", "sci-Plex drugs"), ("L1000", "L1000 drugs"),
                 ("TAHOE", "Tahoe drugs"), ("EMERALDBAY", "EmeraldBay drugs"), ("PARSE", "Parse cytokines"))
        items = []
        for E, lab in names:
            if E in D11:
                d = D11[E]; items += [dict(label=f"{lab}: learnt", v=d["r_v0"], alt=True, tip=f"{d['n']} perturbations"),
                                      dict(label=f"{lab}: + atlas", v=d["r_v1"], tip=f"atlas helps: {v11(f'CL11-{E}-ATLAS')}")]
        if items:
            charts12.append(dict(title="The other datasets (third look at the test half)", fmt="num", max=1,
                                 items=[dict(x, v=max(0.0, float(x["v"]))) for x in items],
                                 note="Orange bar: the brain that learnt the cell type; blue bar: the same with the cell line's atlas. " +
                                      "; ".join(f"{lab} {v11(f'CL11-{E}-ATLAS')}" for E, lab in names if E in D11) + "."))
    charts13 = []; A1 = R("outputs", "brainai", "ai1_tests.json"); AB = R("outputs", "brainai", "ai1_ablate.json")
    if os.path.exists(A1):
        T1 = json.load(open(A1)); DA = T1["description"]; KA = T1["claims"]; ABL = json.load(open(AB))["results"] if os.path.exists(AB) else {}
        def va(c):
            x = KA.get(c, {}); return x.get("verdict", "").split(" (")[0].lower() or "not run"
        for E, title in (("NADIG_K562", "K562, gene switched off"), ("NADIG_HEPG2", "Liver cells (HepG2)"), ("NADIG_JURKAT", "T cells (Jurkat)"), ("NADIG_RPE1", "Retina cells (RPE1)")):
            d = DA[E]; items = [dict(label="Usual response", v=d["r_usual"], alt=True), dict(label="Current brain", v=d["r_v0"], alt=True), dict(label="AI brain", v=d["r_ai"])]
            if E in ABL:
                items.append(dict(label="AI brain without other cells' data", v=ABL[E]["ai_without_other_screens"], alt=True))
            charts13.append(dict(title=title, fmt="num", max=1, items=[dict(x, v=max(0.0, float(x["v"]))) for x in items],
                                 note=f"Median r over {d['n']} switch-offs it never learnt from. AI brain beats the current brain: {va(f'AI1-{E}-BRAIN')}."))
        items = []
        for E, cell in (("NADIG_HEPG2", "HepG2"), ("NADIG_JURKAT", "Jurkat"), ("NADIG_RPE1", "RPE1")):
            d = DA[E]; items += [dict(label=f"{cell}: copy the other cells", v=d["r_carry"], alt=True), dict(label=f"{cell}: AI that never saw it", v=d["r_new"]),
                                 dict(label=f"{cell}: same, wrong cell's atlas", v=d["r_new_wrong_atlas"], alt=True)]
        charts13.append(dict(title="A cell type the AI never saw", fmt="num", max=1, items=[dict(x, v=max(0.0, float(x["v"]))) for x in items],
                             note="Beats copying the other cells: " + "; ".join(f"{c} {va(f'AI1-NEW-{c}')}" for c in ("HepG2", "Jurkat", "RPE1")) + " (void = a wrong cell's atlas did as well)."))
        items = []
        for E, lab in (("NORMAN", "K562 switch-ON"), ("VCC", "Stem cells (H1)"), ("SCIPLEX", "sci-Plex drugs"), ("L1000", "L1000 drugs"), ("TAHOE", "Tahoe drugs"), ("EMERALDBAY", "EmeraldBay drugs"), ("PARSE", "Parse cytokines")):
            d = DA[E]; items += [dict(label=f"{lab}: current brain", v=d["r_v0"], alt=True), dict(label=f"{lab}: AI brain", v=d["r_ai"])]
        charts13.append(dict(title="The other datasets", fmt="num", max=1, items=[dict(x, v=max(0.0, float(x["v"]))) for x in items],
                             note="Orange: the current brain; blue: the AI brain. " + "; ".join(f"{lab} {va(f'AI1-{E}-BRAIN')}" for E, lab in (("NORMAN", "switch-ON"), ("VCC", "stem cells"), ("SCIPLEX", "sci-Plex"), ("L1000", "L1000"), ("TAHOE", "Tahoe"), ("EMERALDBAY", "EmeraldBay"), ("PARSE", "Parse"))) + "."))
    charts14 = []; A2 = R("outputs", "brainai2", "ai2_tests.json")
    if os.path.exists(A2):
        T2 = json.load(open(A2)); D2_ = T2["description"]; K2 = T2["claims"]
        def v2(c):
            x = K2.get(c, {}); return x.get("verdict", "").split(" (")[0].lower() or "not run"
        for E, title in (("GW", "K562 genome-wide (never tested before)"), ("NADIG_K562", "K562 screen"), ("NADIG_HEPG2", "Liver cells (HepG2)"), ("NADIG_JURKAT", "T cells (Jurkat)"), ("NADIG_RPE1", "Retina cells (RPE1)")):
            d = D2_[E]; items = [dict(label="AI as it is", v=d["r_ai1"], alt=True), dict(label="+ the brain's learnt neurons", v=d["r_T"]), dict(label="  same, a wrong gene's neurons", v=d["r_T_wrong"], alt=True),
                                 dict(label="+ neurons of the brain's kind", v=d["r_N"]), dict(label="+ ordinary neurons", v=d["r_A"], alt=True), dict(label="The brain alone", v=d["r_brain"], alt=True)]
            charts14.append(dict(title=title, fmt="num", max=1, items=[dict(x, v=max(0.0, float(x["v"]))) for x in items],
                                 note=f"Median r over {d['n']} switch-offs. Learnt neurons beat the AI as it is: {v2(f'AI2-T-{E}')}; the brain's kind of neurons: {v2(f'AI2-N-{E}')}."))
    charts15 = []; M1 = R("outputs", "markov", "mc1_results.json")
    if os.path.exists(M1):
        T3 = json.load(open(M1)); D3_ = T3["description"]; K3 = T3["claims"]
        def v3(c):
            x = K3.get(c, {}); return x.get("verdict", "").split(" (")[0].lower() or "not run"
        for E, title, cell in (("K562GW", "K562 genome-wide (never tested before)", None), ("K562ESS", "K562 screen", "K562"), ("HEPG2ESS", "Liver cells (HepG2)", "HepG2"),
                               ("JURKATESS", "T cells (Jurkat)", "Jurkat"), ("RPE1ESS", "Retina cells (RPE1)", "RPE1")):
            d = D3_[E]; items = [dict(label="Hand-built learner", v=d["r_base"], alt=True), dict(label="Learner + Markov chain", v=d["r_add"]),
                                 dict(label="Markov chain alone", v=d["r_chain"]), dict(label="Chain on a scrambled network", v=d["r_chain_scrambled"], alt=True),
                                 dict(label="Textbook links only", v=d["r_chain_knowledge_only"], alt=True)]
            note = f"Median r over {d['n']} switch-offs. Chain adds to the learner: {v3(f'MC1-ADD-{E}')}."
            if cell:
                note += f" Right vs wrong cell type: {v3(f'MC1-CELL-{cell}')}."
            charts15.append(dict(title=title, fmt="num", max=1, items=[dict(x, v=max(0.0, float(x["v"]))) for x in items], note=note))
    M2 = R("outputs", "markov", "mc2_results.json")
    if os.path.exists(M2):
        T4 = json.load(open(M2)); D4 = T4["description"]; K4 = T4["claims"]
        def v4(c):
            x = K4.get(c, {}); return x.get("verdict", "").split(" (")[0].lower() or "not run"
        items = []
        for E, lab in (("K562GW", "K562 genome-wide"), ("K562ESS", "K562"), ("HEPG2ESS", "HepG2"), ("JURKATESS", "Jurkat"), ("RPE1ESS", "RPE1")):
            items += [dict(label=f"{lab}: one walker", v=D4[E]["r_mc1"], alt=True), dict(label=f"{lab}: whole-cell chains", v=D4[E]["r_mc2"])]
        charts15.append(dict(title="Whole-cell chains vs one walker", fmt="num", max=1, items=[dict(x, v=max(0.0, float(x["v"]))) for x in items],
                             note="Orange: the first chain (one walker). Blue: every gene its own chain, starting from the cell's own state. Beats one walker: "
                                  + "; ".join(f"{lab} {v4(f'MC2-VSMC1-{E}')}" for E, lab in (("K562GW", "K562 genome-wide"), ("K562ESS", "K562"), ("HEPG2ESS", "HepG2"), ("JURKATESS", "Jurkat"), ("RPE1ESS", "RPE1"))) + "."))
        items = []
        for E, cell in (("HEPG2ESS", "HepG2"), ("JURKATESS", "Jurkat"), ("RPE1ESS", "RPE1")):
            d = D4[E]; items += [dict(label=f"{cell}: copy the other cells", v=d["r_carry"], alt=True), dict(label=f"{cell}: start from its own state", v=d["r_new"]),
                                 dict(label=f"{cell}: start from a wrong cell's state", v=d["r_new_wrong_start"], alt=True)]
        charts15.append(dict(title="A cell type the chains never saw", fmt="num", max=1, items=[dict(x, v=max(0.0, float(x["v"]))) for x in items],
                             note="Own start beats a wrong start: " + "; ".join(f"{c} {v4(f'MC2-NEW-{c}')}" for c in ("HepG2", "Jurkat", "RPE1")) + "."))
    data = dict(charts=charts, charts2=charts2, charts3=charts3, charts4=charts4, charts5=charts5, charts6=charts6, charts7=charts7, charts8=charts8, charts9=charts9, charts10=charts10, charts11=charts11, charts12=charts12, charts13=charts13, charts14=charts14, charts15=charts15, wsteps=wsteps,
                ten_intro=("Ten more datasets, the ones Google's CellGemma learnt from: genes switched off in four more cell types, genes switched on, drugs on many cancer lines, cytokines on blood "
                           "cells, patients before and after treatment. For each perturbation the experiment was measured twice, so we know how well a repeat agrees (r, 1 = the same). "
                           "Our brain and memory bank only know K562, so for every other cell type this asks: does knowing K562 help?"),
                ten_note=("First test, K562 knowledge only: forty claims, none passed. Each dataset's own usual response beat anything carried over from K562; drugs do not act like switching off "
                          "their target genes in K562. Second test: the brain learnt each cell type from its own training half (its usual response, related perturbations it had seen there, "
                          "K562 as a minor helper). It now beats the usual response in K562 and EmeraldBay (passed); in HepG2, Jurkat, RPE1 and stem cells it only matches it; for most drug and "
                          "cytokine sets the gain came from knowing the cell line, not the perturbation, so those claims were void. Nothing reaches a repeat of the experiment. The test half was "
                          "seen once before (first test). Bars below 0 are shown as 0."),
                atlas_intro=("Then we gathered what is known about each cell line: which genes are on (RNA), which promoters are open or marked (DNase, ATAC, histone marks), "
                             "DNA methylation, chromosome folding (Hi-C), copy number and mutations. The question: if the brain also knows what the cell line is like, "
                             "does it predict that cell's responses better? Control: the right cell line's atlas has to beat another cell line's atlas."),
                atlas_note=ATLAS_NOTE,
                ai_intro=("Then the brain became one AI model: a neural network that learns from all of it at once -- the K562 genome-wide screen, the four cell-type screens, "
                          "the drug and cytokine sets and the cell-line atlas. For each perturbation it sees what the perturbed gene or drug is linked to, how K562 responded, "
                          "how the other cell types responded, and gene by gene what the cell is like. It learnt only from the practice half and was then locked. "
                          "Three extra copies never saw HepG2, Jurkat or RPE1, to ask whether it can predict a cell type it has never met."),
                mc_intro=("Instead of heavy physics, a Markov chain: when a gene is switched off, a signal walks from it along known biology -- control proteins and the "
                          "genes they switch, protein partners, protein complexes, pathways -- one random step at a time. Genes that are off in the cell cannot pass it on. "
                          "Where the walk reaches a gene whose switch-off was measured, that measured response counts. How likely each step is was learnt from the practice "
                          "half; the test ran once in Colab on a GPU, on switch-offs the chain never saw."),
                mc_note=("Result: one claim of nine passed. The chain finds real biology: walking through the real links tracks the measured response, while the same "
                         "walk on a scrambled network finds nothing. But it mostly repeats what the brain already gets from related switch-offs: it adds 0.01 in K562 "
                         "(passed) and less elsewhere. Textbook links alone predict nothing measurable, and which genes are on in a cell did not change the result. "
                         "Second try, every gene its own chain with each step starting where the whole cell got to, and each cell starting from its own state: "
                         "none of 13 claims passed. It was about half as good as the single walker, added nothing, and a cell type it never saw was predicted "
                         "no better from its own starting state than from another cell's."),
                ai2_intro=("Then the brain's own neurons went into the AI, two ways. First, the brain's learnt neurons as they are (frozen): for each switched-off gene the AI sees "
                           "how the brain's 48 neurons fire and what the brain forecasts. Second, the AI got 16 neurons of the brain's kind (He et al. 2024) that learn inside it; "
                           "as a control, the same AI got 16 ordinary neurons instead. Tested on switch-offs none of them learnt from."),
                ai2_note=("Result: no claim passed. The AI does use the brain's learnt neurons gene by gene (a wrong gene's neurons score lower), but they add only 0.01 in "
                          "K562 genome-wide, the cell the brain learnt in, and nothing in the other cell types: the AI already knows what they know. Neurons of the "
                          "brain's kind did no better than ordinary neurons of the same number."),
                ai_note=("Result: the AI brain beats the current brain in all four cell types, on about 900 switch-offs each that it never learnt from (passed, all four). "
                         "Part of that comes from the network and part from using what the other cell types measured (last bar in each panel: without that, the lead shrinks). "
                         "On the drug, cytokine, switch-on and stem-cell sets it gains nothing: with 40-79 training examples each there is too little to learn from. "
                         "A cell type it never saw is predicted much better than by copying the other cells (HepG2 0.18 vs 0.13, RPE1 0.30 vs 0.19), but another cell's "
                         "atlas works just as well, so the atlas is still not what makes the difference."),
                qubit_intro=("A different kind of neuron, built on a question: what if every neuron and every weight were like a qubit, 1 and 0 at once, and only took a value when data reached it? "
                             "Here each one is 'both' with a chance the learning sets, and the incoming gene turns each neuron. Measured many times, the brain gives an answer and a spread: how sure it is. "
                             "It runs on an ordinary computer, as a simulation of the idea."),
                qubit_note=("Tested on the two whole-cell skills with the same inputs as the current brain, so only the neurons differ. Six questions were written down first: more accurate, knows when it is sure, "
                            "and better at that than a simple stand-in, each for the side measurements and for the cell's response. Only 'knows when it is sure' for the cell's response got through the practice "
                            "data and its safety checks, and it passed. Its spread is too wide there: 85% of true answers fall inside one spread, where 68% would be right. Found on the way: in earlier cycles "
                            "the starting weights had seen the rows used to check learning; fixed here."),
                side_intro=("The same experiment measured more than RNA changes: how many cells survived each switch-off, how much RNA each cell had, its share of mitochondrial RNA and of RNA from "
                            "jumping genes, a score for cells gaining or losing a chromosome, and how far and how unevenly the cells moved from normal. All of it is now in the memory bank. "
                            "The brain learnt two things from it. First, to forecast these numbers for a gene it never saw switched off. Second, to use them: given a switch-off's few side numbers, "
                            "fill in its full response."),
                side_note=("Every chart: each chromosome held out in turn, 23 frozen brains. 'All data' = what the bank knows about the gene before any experiment (its chromosome, its whole-cell facts, "
                           "its machines and processes, and its partners' side numbers). 'Cells captured' could not be forecast (stopped on practice data). The side numbers in the last two charts come "
                           "from the same experiment as the response, so they help fill in a measured switch-off; they cannot forecast one nobody has made. The chromosome score and the 'how far the cells "
                           "moved' scores were not given to the brain there, because they are made from the response itself. Data: Replogle et al. 2022 (K562)."),
                cell_intro=("The questions above are about one gene at a time. This one is about the whole cell: when one gene is switched off, what happens to everything else? "
                            "The brain predicts the change of all 8,248 measured genes, and from them the change of the cell's 998 processes, for genes it never saw switched off. "
                            "In the latest version its weights stay fluid while it learns, it sees the gene's chromosome and the whole cell together, and it is tested on every chromosome in turn."),
                cell_note=("Knockdown data: Replogle et al. 2022 (K562, genome-wide). Only knockdowns that visibly change the cell are scored (at least 50 genes move). 'Every knockdown alike' is what you get by always "
                           "predicting the average response. The process skill was kept after a fresh test on chromosome X. Gene by gene it was not: one switch-off measured in two experiments agrees at only r 0.23, "
                           "so single measurements are mostly noise. Using the responses of the gene's partners did not help either. Fluid weights: set free, every number moved while learning, but with this much data "
                           "learning settled exactly on the plain weights; the neurons found nothing extra."), wlessons=wlessons, fsteps=fsteps,
                whole_intro=("Until now the brain's questions about genes saw only the DNA: marks and methylation at the gene's start and how the DNA folds. The memory bank holds much more about the same cell. "
                             "We gave all of it to the brain, let it learn on practice chromosomes, froze its weights, and tested it once on genes it had never seen."),
                whole_note=("Limits: one cell line (K562). 'Is a gene on' may see a faint trace of its answer through the enhancer-link map, which was built with expression data that includes K562. "
                            "The held-out genes' measurements were used before by other tests with other splits. A question never sees its own answer: for example 'is a gene on' is never shown RNA, protein or knockdown data."), hlessons=hlessons, hsteps=hsteps,
                fluid_intro=("A later change to how the hybrid learns. Before, some numbers could never move: the brain's own weights under the neurons, and each neuron's inner settings. Now everything is free while a block learns, "
                             "and frozen before it is tested. All ten questions were tried again this way."), lessons=lessons, lsteps=lsteps,
                hyb_intro=("A 2024 paper argues that a few neurons with an inner state can do the work of many simple ones. We gave the brain such neurons. A small layer of them sits on top of the brain's own weights and learns "
                           "only what those weights miss. The learner took ten questions from the memory bank, where both the inputs and the true answers are stored, and ran each through the same loop: try, predict, test, write."),
                hyb_note=("Limits: one small layer of 16 neurons, no search over sizes. In the version of the neuron used in the paper's image networks the inner gates stay shut for the short time a network runs; "
                          "we also used the version whose gates move. The full neuron was not tried. The paper's own claim, that the complex neuron beats the simple one, could not be tested as a prediction here: it needed three "
                          "lessons on held-out data and two got there. A first design, neurons in place of the brain's weights, was worse on time courses and was dropped on practice data. "
                          "The look inside the neurons is a description on practice chromosomes, not a tested claim."), sim=sim, steps=steps, esteps=esteps, rule5=rule5, fitnote=fitnote,
                learn_intro=(f"The brain holds the folding rules as one network of weights. It can now change those weights by itself, through evidence only. "
                             f"{len(cyc)} learning cycles so far; the lessons were the things that had failed."),
                learn_note=(f"Limits: the search per lesson is small and hand-listed. The held-out chromosomes are reused (K562 maps {uses['K562 maps']} times, HCT116 maps {uses['HCT116 maps']}); the loop counts this "
                            "and corrects for the number of claims in a cycle. The wash-out maps were fresh."),
                epi_intro=(f"Chemical marks sit on the DNA and on the proteins it wraps around. We asked four things: do they set the zones, do they mask genes, do they block the stop-sign protein, "
                           f"and do they set when DNA is copied? {n23} of 13 predictions held."),
                epi_note=("'Goes with' is not 'causes': a bound protein also keeps its own site free of methylation. Methylation was measured at one time, so removal of methylation over time is not tested here."),
                real_intro=("Four cell types the simulator was not tuned on. It gets only that cell's stop-sign map and activity mark. For HCT116 you can destroy a part: the lab removed the cell's stop-sign protein (CTCF) "
                            "or its motor (cohesin), and the same part is switched off in the simulator."),
                real_note=("Two regions per cell type from unseen chromosomes: the best match and a typical one. Each map uses its own colour range (the simulator's contrasts are fainter), "
                           "and measured maps are lightly smoothed for display."),
                up_intro="After version 1 we listed five ways to make the simulator better. Here is what each one gave, on chromosomes kept aside.",
                micro_intro=("A different kind of measurement: the 3D position of 30 kb pieces of DNA, imaged in thousands of single chromosomes. Each square compares the typical distance between two pieces "
                             "with what is usual for their spacing. The 3D model was never fitted to these images."),
                micro_note=(void(D2, f"K562: the model's distances match the measured ones at {D2['r']:.2f}; models with sites at random places do as well {pct(D2['p_mc'])} of the time") + ". " +
                            void(D3, (f"HCT116: the model matches cells with their motor ({D3['r_untreated']:.2f}) better than cells that lost it ({D3['r_auxin']:.2f})" if yes(D3) else
                                      f"HCT116: no match ({D3['r_untreated']:.2f} with the motor, {D3['r_auxin']:.2f} without), so this test was not passed")) + ". " +
                            void(E2, f"Borders in single K562 chromosomes match the model's at {E2['r']:.2f}") + ". The line chart shows how often a border falls at each position; "
                            "the two ends count as borders more often in both, because they have fewer neighbours."),
                open=[f"Loops without stop signs are still not found: the simulator picks them out {pct(bare['v2'])} of the time, and chance is 50%. " +
                      f"{r1['anchors']['at_none'] * 100:.0f}% of loops have no clear stop sign at either end.",
                      f"Version 2 reaches {pct(ce['v2_share'])} of the best possible map score. The rest is finer detail the rules do not cover yet.",
                      ("The simulator does not yet predict a broken cell. After CTCF or cohesin is destroyed, the real map still looks more like the whole simulator than like the simulator without that part, "
                       "also with methylation in the zones (version 3). Some stop signs or motors may survive the treatment, or the borders have a second cause."
                       if not (B1["after"]["passed"] and B2["after"]["passed"]) else "Removal of stop signs and motors is predicted in both directions, but the margins are small."),
                      f"The 3D model lets DNA pass through itself. It gets the shape of the contact-with-distance change but only {pct(B4['amplitude_predicted_over_measured'])} of its size.",
                      *(["In HCT116 the 3D model does not match the microscope distances. A version without zone springs did on practice runs (0.69 with the motor, 0.39 without), so the zone springs look wrong for that region."] if not yes(D3) else []),
                      "The microscope data cover one 2 Mb region per cell line, so those tests are narrow.",
                      "Gene masks now work with two signals the brain picked itself. Methylation of the gene's start was on offer and was not picked.",
                      "The added neurons helped only where the link between marks and the answer is curved (copy timing, large zones). For genes, stop signs and anything over time they added nothing worth keeping, "
                      "and their inner state made no difference. A neuron with a real, voltage-driven inner state has not been tried.",
                      "What holds for the broken cell: the motor part's effect follows the amount of motor, down and back up. What does not: drawing the broken cell better than the whole network does.",
                      "Methylation is measured at one moment. Whether marks change first and folding follows needs a time course of methylation, which we do not have.",
                      "Only the removal experiments prove cause. The other tests show what goes together and in which order.",
                      "Mostly cancer cell lines, and one stimulus for the timing."])
    os.makedirs(out, exist_ok=True)
    html = open(os.path.join(HERE, "pages", "foldpage.html"), encoding="utf-8").read().replace("__DATA__", json.dumps(data, ensure_ascii=False))
    open(os.path.join(out, "index.html"), "w", encoding="utf-8").write(html)
    json.dump(dict(n=120, ranges=RANGES, windows=WINDOWS, trange=TRANGE, cells=cells, traces=traces), open(os.path.join(out, "maps.json"), "w"))
    print("wrote", out, os.path.getsize(os.path.join(out, "index.html")), os.path.getsize(os.path.join(out, "maps.json")))


if __name__ == "__main__":
    build(*sys.argv[1:3])

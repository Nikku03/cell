"""The side measurements of the K562 genome-wide Perturb-seq release (Replogle 2022 pseudo-bulk file, per switch-off): description only.
Run: python3 -I rem/atlas/perturbseq_sidedata.py  -> outputs/cellfluid/perturbseq_side_measurements.json"""
import os, sys, json, h5py, numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import cellbrain_bank as cbb
from scipy.stats import spearmanr
f = h5py.File(cbb.layer("GWPS_K562_H5AD")[1], "r"); o = f["obs"]; g = lambda k: o[k][:]
gt = [x.decode() for x in g("gene_transcript")]; ens = np.array([x.split("_")[-1] for x in gt]); sym = np.array([x.split("_")[1] for x in gt]); ctrl = g("core_control"); t = ~ctrl
nc, pct, umi, mito, cnv, ep = g("num_cells_unfiltered").astype(float), g("pct_expr"), g("z_gemgroup_UMI"), g("mitopercent"), g("cnv_score_z"), g("energy_test_p_value")
z = np.load(cbb.layer("DEP_DEPMAP")[1]); rr = {x: i for i, x in enumerate(z["rows"].astype(str))}; col = z["X"][:, list(z["cols"]).index("ACH-000551")].astype(float)
chron = np.array([col[rr[e]] if e in rr else np.nan for e in ens]); m = t & np.isfinite(chron); okp = t & np.isfinite(pct)
def top(v, k=8, rev=True):
    w = np.where(t & np.isfinite(v), v, -np.inf if rev else np.inf); i = np.argsort(w); i = i[::-1][:k] if rev else i[:k]; return [[str(sym[j]), round(float(v[j]), 2)] for j in i]
mz = (mito - np.median(mito[ctrl])) / np.std(mito[ctrl])
out = dict(switch_offs=int(t.sum()), control_guides=int(ctrl.sum()), cells_per_switch_off=dict(median=float(np.median(nc[t])), q10=float(np.quantile(nc[t], .1)), q90=float(np.quantile(nc[t], .9))),
           knockdown=dict(median_target_rna_left=float(np.median(1 + pct[okp])), share_at_least_70pct_down=float(np.mean(pct[okp] <= -0.7))),
           share_with_a_transcriptome_change_energy_p_005=float(np.mean(ep[t] < 0.05)),
           cells_captured_vs_depmap_need=dict(spearman=float(spearmanr(nc[m], chron[m])[0]), median_cells_essential=float(np.median(nc[m & (chron < -0.5)])), median_cells_not=float(np.median(nc[m & (chron > -0.2)]))),
           rna_per_cell=dict(most=top(umi), least=top(umi, rev=False)), mitochondrial_rna_share_z=dict(highest=top(mz), lowest=top(mz, rev=False)),
           chromosome_gain_loss_cnv_score=dict(highest=top(cnv, 12), count_z_over_3=int(np.sum(t & (cnv > 3))), neighbour_artefacts="BGLAP starts 29 kb from the kinetochore gene PMF1; DERL2 starts 526 bp from the kinetochore gene MIS12"))
json.dump(out, open(os.path.join(HERE, "..", "..", "outputs", "cellfluid", "perturbseq_side_measurements.json"), "w"), indent=1); print(json.dumps(out, indent=1)[:400])

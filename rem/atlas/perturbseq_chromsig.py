"""What does the K562 genome-wide Perturb-seq table say about chromosomes? (description, no claim)
(a) neighbours: change of measured genes by distance from the switched-off gene's start; (b) whole-chromosome shifts."""
import sys, os, json, importlib.util, numpy as np
HERE = "/home/user/cell/rem/atlas"; sys.argv = ["x"]; sys.path.insert(0, HERE)
import cellbrain_bank as cbb
z = np.load(cbb.layer("XCELL_K562GW")[1]); lfc = z["lfc"].astype(np.float32); nlp = z["nlp"].astype(np.float32); rows = z["rows"].astype(str); ce = z["cols_ens"].astype(str); cs = z["cols"].astype(str)
T = json.load(open(cbb.layer("TSS_GENCODE46")[1])); pos = {g[0]: (str(g[3]).replace("chr", ""), int(g[4])) for g in T}
rch = np.array([pos.get(g, ("?", 0))[0] for g in rows]); rtss = np.array([pos.get(g, ("?", 0))[1] for g in rows], np.int64)
bins = [(0, 50_000, "0-50 kb"), (50_000, 200_000, "50-200 kb"), (200_000, 1_000_000, "0.2-1 Mb"), (1_000_000, 5_000_000, "1-5 Mb")]
acc = {b[2]: [] for b in bins}; far = []; down = {b[2]: [] for b in bins}; fard = []
for k in range(len(ce)):
    if ce[k] not in pos: continue
    c, t = pos[ce[k]]; same = (rch == c) & (rows != ce[k]); v = lfc[:, k]; ok = np.isfinite(v)
    d = np.abs(rtss - t)
    for lo, hi, name in bins:
        m = same & ok & (d >= lo) & (d < hi)
        if m.any(): acc[name].append(float(np.median(v[m]))); down[name].append(float(np.mean((nlp[m, k] > 3) & (v[m] < 0))))
    m = (rch != c) & ok; far.append(float(np.median(v[m])) if m.any() else np.nan); fard.append(float(np.mean((nlp[m, k] > 3) & (v[m] < 0))))
out = dict(neighbours={name: dict(knockdowns=len(acc[name]), median_change=float(np.median(acc[name])), share_clearly_down=float(np.mean(down[name]))) for _, _, name in bins},
           other_chromosomes=dict(median_change=float(np.nanmedian(far)), share_clearly_down=float(np.nanmean(fard))))
# whole-chromosome shifts: mean change of all measured genes on a chromosome vs the rest, per knockdown, in units of the spread over knockdowns
chs = [str(i) for i in range(1, 23)] + ["X"]; M = np.zeros((len(ce), len(chs)))
L = np.nan_to_num(lfc)
for j, c in enumerate(chs):
    m = rch == c; M[:, j] = L[m].mean(0) - L[~m].mean(0)
Zs = (M - np.median(M, 0)) / (1.4826 * np.median(np.abs(M - np.median(M, 0)), 0) + 1e-12)
hits = np.argwhere(np.abs(Zs) > 8); out["whole_chromosome_shifts"] = dict(knockdowns_with_a_shift=int(len(np.unique(hits[:, 0]))), threshold="robust z > 8",
    top=[dict(knockdown=str(cs[i]), chromosome=chs[j], mean_shift=round(float(M[i, j]), 3), z=round(float(Zs[i, j]), 1)) for i, j in sorted(hits.tolist(), key=lambda x: -abs(Zs[x[0], x[1]]))[:12]])
print(json.dumps(out, indent=1)); json.dump(out, open("/home/user/cell/outputs/cellfluid/perturbseq_chromosome_signals.json", "w"), indent=1)

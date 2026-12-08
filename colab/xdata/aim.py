"""AIM -- the AI works toward a stated aim: it lists what it does not know, searches for it, obtains what exists, connects the dots for
the rest, says what still has to be measured, and measures its own progress. One run = one cycle; every cycle is written to a logbook.

Asked by the user: "give it aim, like listing all unknowns and searching and then working on obtaining those from the literature plus
any additional data and also connecting the dots and other things."

THE AIM   predict what any gene switch-off does in any cell type as well as a repeat of the experiment would (share of a repeat = 1).
ONE CYCLE
  1 WHERE AM I?       the current AI (phase 4, loaded unchanged, seeing nothing new) on practice data: how far from the aim, per cell type
  2 LIST UNKNOWNS     every gene x every cell type is one question. Each is: measured with a clear signal / measured but too weak to tell /
                      tried but the switch-off failed or the gene is not active there / kept for the final test (never opened) / never
                      measured. For each unknown the AI estimates how well it could predict it (a model of its own quality, fitted on
                      practice rows where the truth is known, from: how many other cell types measured the gene, how clear and how alike
                      the responses there are, how strong, whether the gene sits in a complex or pathway, and the gene's level /
                      essentiality in the cell); how well that estimate tracks the truth is reported (rank correlation, held-out genes)
  3 SEARCH            for every unknown: is the gene published in the same cell type, in another cell, or in a screen of our own kind?
  4 OBTAIN            the literature experiments (PerturbAtlas + ARCHS4, fetched and checked as in weblearn.py; kept on Drive) + ADDITIONAL
                      DATA of the same kind as our screens, in cell kinds we do not hold (scPerturb v1.4, Zenodo 13350497, CC BY 4.0):
                      THP-1 monocytes (Papalexi 2021), iPSC-derived neurons (Tian 2019, 2021), primary T cells resting and stimulated
                      (Shifrut 2018), melanoma cells in three conditions (Frangieh 2021). Per switch-off and condition: mean log1p(counts
                      per 10,000) over its cells minus the same over that condition's control cells; ceiling from two random halves of the
                      cells; kept if both halves have >= 10 cells and ceiling >= 0.3 (CRISPRi sets: the gene must also be down >= 10%).
                      Not used: sets in the sealed cell types (iPSC, HEK293), in cell types we already hold, mouse, over-expression,
                      enhancer screens, drugs, several genes per cell. Each obtained screen is its own training dataset.
  5 CONNECT THE DOTS  (a) TRUST: before learning, each obtained dataset is checked against what our own screens already show (training
                      rows only): correlation of a switch-off's response with the same switch-off's average in our screens elsewhere,
                      relative to our screens among themselves. An obtained row counts as evidence about other cell types by
                      trust = (that ratio)^2, at most 1, nothing below 0.02 -- it is still learnt from.
                      (b) LEARN: the AI (AI1 design) is retrained with everything obtained.
                      (c) every unknown gets its expected quality again: connected (>= 0.6 of a repeat), partly (0.3-0.6), still unknown.
  6 WHAT TO MEASURE   for a cell type with nothing measured the AI names the 50 switch-offs it wants measured first: genes with a clear
                      effect in at least two other cell types, grouped into 50 kinds of response (k-means), the most typical gene of each.
                      Given those 50 it predicts the others. Per open cell type also its 20 most wanted unknowns.
  7 PROGRESS          practice gates, written first (ledger AIM-1; share = r / ceiling on rows with ceiling >= 0.45; PASS = median
                      paired gain >= +0.05, one-sided sign test p < 0.05, controls p < 0.05):
      A-PERT  practice switch-offs of HCT116 + H1: new AI vs the best of {phase 4 AI, hand-built learner, usual}; control: wrong switch-off
      A-CELL  never-seen HCT116 + Jurkat, nothing measured: new AI vs the best of {phase 4 AI, carry-over, generic, nearest}; control:
              wrong atlas, in each of the two cell types
      A-SHOT  never-seen HCT116 + Jurkat with the AI's 50 chosen switch-offs measured (taken from the held-out screen): new AI given the
              50 vs the best of {new AI with nothing measured, phase 4 AI with nothing measured, carry-over (with and without the obtained
              data), the average of the 50, that average + the same switch-off elsewhere, hand-built learner given the 50}; scored on
              the cell type's other switch-offs. Information only: the AI's 50 vs a random 50; the phase 4 AI given the same 50.
  Practice data only; the sealed final-test data stay closed.
Run (Colab, L4):  python3 aim.py run --data .../cellbrain_data --models .../cellbrain_ai --out .../cellbrain_ai --bundle ... --mc ...
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import re
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import weblearn as WL  # noqa: E402

AIM = "predict what any gene switch-off does in any cell type as well as a repeat of the experiment would"
ZEN = "https://zenodo.org/api/records/13350497/files/{}.h5ad/content"
SC_SETS = [dict(file="PapalexiSatija2021_eccite_RNA", cell="THP-1 monocytes", need_kd=False, cond=None, md5="d9e8bfe20b0e7b0919be042e8fcf6d03"),
           dict(file="TianKampmann2021_CRISPRi", cell="iPSC-derived neurons", need_kd=True, cond=None, md5="70d260cf5587fc09d759b9f3e32785c6"),
           dict(file="TianKampmann2019_day7neuron", cell="iPSC-derived neurons (day 7)", need_kd=True, cond=None, md5="74074e99e8e7c5a6297b6a684b72d754"),
           dict(file="ShifrutMarson2018", cell="primary T cells", need_kd=False, cond="perturbation_2", md5="813253590e31611560045333b7ffb637"),
           dict(file="FrangiehIzar2021_RNA", cell="melanoma cells", need_kd=False, cond="perturbation_2", md5="dc438f53c476a3dd562898654d48ed15")]
SEALED = ["HEK293T", "iPSC"]
NSHOT = 50
KO_KD = 0.9      # knockout screens cut the gene instead of silencing it: its RNA stays, so the "how far down" input is set to a strong loss
log = WL.log


# ---------------------------------------------------------------- OBTAIN: additional data of the same kind as our screens
def _cat(g, k):
    import h5py
    o = g[k]
    if isinstance(o, h5py.Group):
        c = np.array([x.decode() if isinstance(x, bytes) else str(x) for x in o["categories"][()]], dtype=object); codes = o["codes"][()]
        return np.where(codes >= 0, c[np.maximum(codes, 0)], "nan")
    v = o[()]
    return np.array([x.decode() if isinstance(x, bytes) else str(x) for x in v], dtype=object) if v.dtype.kind in "OSU" else v


def sc_one(path, spec, meas, sym, ali, G):
    """one single-cell screen -> switch-off effects vs its own control cells, with ceilings from random halves of the cells"""
    import h5py
    mi = {e: i for i, e in enumerate(meas)}; ens_of = lambda s: sym.get(s) or sym.get(str(s).upper()) or ali.get(s) or ali.get(str(s).upper()) or ""
    h = h5py.File(path, "r"); obs = h["obs"]; pert = _cat(obs, "perturbation").astype(str); n = len(pert)
    cond = _cat(obs, spec["cond"]).astype(str) if spec.get("cond") and spec["cond"] in obs else np.array([""] * n)
    ncounts = np.asarray(obs["ncounts"][()], np.float64); good = ncounts >= 500
    if "ngenes" in obs:
        good &= np.asarray(obs["ngenes"][()], np.float64) >= 200
    if "nperts" in obs:
        npv = _cat(obs, "nperts"); good &= np.array([str(x).split(".")[0] in ("0", "1") for x in npv])

    def gene_of(u):
        for cand in (u, re.sub(r"g\d+$", "", u), re.sub(r"[_-]\d+$", "", u)):
            e = ens_of(cand)
            if e:
                return e
        return ""
    lab = {u: ("control" if u == "control" else gene_of(u)) for u in set(pert)}; conds = sorted(set(cond)); groups = {}; gid = np.full(n, -1)
    for i in range(n):
        g = lab[pert[i]]
        if g and good[i]:
            gid[i] = groups.setdefault((g, cond[i]), len(groups))
    half = np.random.default_rng(20261207).integers(0, 2, n); key = np.where(gid >= 0, gid * 2 + half, -1); ng2 = 2 * len(groups)
    var = h["var"]; vk = next((k for k in ("ensembl_id", "ensemble_id") if k in var), None)
    ids = _cat(var, vk).astype(str) if vk else np.array([ens_of(x) for x in _cat(var, "gene_symbol" if "gene_symbol" in var else var.attrs.get("_index", "_index")).astype(str)])
    mcol = np.array([mi.get(str(e).split(".")[0], -1) for e in ids]); present = np.zeros(G, bool); present[mcol[mcol >= 0]] = True
    X = h["X"]; enc = X.attrs.get("encoding-type", X.attrs.get("h5sparse_format", b"")); enc = enc.decode() if isinstance(enc, bytes) else str(enc); indptr = X["indptr"][()]
    sums = np.zeros(ng2 * G, np.float64); step = 400 if enc.startswith("csc") else 20000; N = len(indptr) - 1
    for i0 in range(0, N, step):
        i1 = min(N, i0 + step); a, b = int(indptr[i0]), int(indptr[i1])
        if b <= a:
            continue
        d = np.asarray(X["data"][a:b], np.float64); ix = np.asarray(X["indices"][a:b]); major = np.repeat(np.arange(i0, i1), np.diff(indptr[i0:i1 + 1]))
        cell, col = (ix, major) if enc.startswith("csc") else (major, ix)
        m = (key[cell] >= 0) & (mcol[col] >= 0)
        if m.any():
            sums += np.bincount(key[cell[m]] * G + mcol[col[m]], weights=np.log1p(d[m] / ncounts[cell[m]] * 1e4), minlength=ng2 * G)
    h.close(); sums = sums.reshape(ng2, G); cnt = np.bincount(key[key >= 0], minlength=ng2).astype(np.float64)
    mean = lambda g, hs: (sums[[g * 2 + x for x in hs]].sum(0) / max(cnt[[g * 2 + x for x in hs]].sum(), 1.0))

    def rr(a, b):
        m = present & np.isfinite(a) & np.isfinite(b); return float(np.corrcoef(a[m], b[m])[0, 1]) if m.sum() > 50 and a[m].std() > 0 and b[m].std() > 0 else np.nan
    rows, ctx = [], {}; drop = dict(too_few_cells=0, target_not_down=0, unreliable=0)
    for (g, c), k in groups.items():
        if g == "control" or ("control", c) not in groups:
            continue
        kc = groups[("control", c)]
        if min(cnt[k * 2], cnt[k * 2 + 1]) < 10 or min(cnt[kc * 2], cnt[kc * 2 + 1]) < 10:
            drop["too_few_cells"] += 1; continue
        e = mean(k, (0, 1)) - mean(kc, (0, 1)); a = mean(k, (0,)) - mean(kc, (0,)); b = mean(k, (1,)) - mean(kc, (1,)); t = mi.get(g, -1); kd = np.nan
        if t >= 0 and present[t]:
            c0 = mean(kc, (0, 1))[t]; kd = 1 - np.expm1(max(c0 + e[t], 0)) / np.expm1(c0) if c0 > 0.02 else np.nan; a[t] = b[t] = np.nan
        if spec["need_kd"] and not (np.isfinite(kd) and kd >= WL.MIN_KD):
            drop["target_not_down"] += 1; continue
        rh = rr(a, b); ceil = float(np.sqrt(max(2 * rh / (1 + rh), 0))) if np.isfinite(rh) and rh > -1 else 0.0
        if ceil < WL.MIN_CEIL_LIT:
            drop["unreliable"] += 1; continue
        if c not in ctx:
            v = mean(kc, (0, 1)).astype(np.float32); v[~present] = np.nan; ctx[c] = (len(ctx), v)
        e = e.astype(np.float32); e[~present] = np.nan
        if t >= 0:
            e[t] = np.nan
        rows.append(dict(gene=g, cond=c, E=e.astype(np.float16), ceil=ceil, kd=float(np.clip(kd, 0, 1)) if spec["need_kd"] else KO_KD, ctx=ctx[c][0], cells=int(cnt[k * 2] + cnt[k * 2 + 1])))
    return rows, [v for _, v in sorted(ctx.values(), key=lambda x: x[0])], dict(cells=int(n), cells_used=int((key >= 0).sum()), switch_offs_seen=len({g for g, _ in groups if g != "control"}),
                                                                               conditions=[c for c in conds if ("control", c) in groups],
                                                                               tested=sum(1 for g, c in groups if g != "control" and ("control", c) in groups), kept=len(rows), dropped=drop)


def download(url, path, md5, piece=32 << 20, threads=4):
    """by range requests, a few large pieces at a time; the file must match the checksum its publisher lists"""
    import hashlib
    from concurrent.futures import ThreadPoolExecutor
    n = WL.remote.size_of(url); tmp = path + ".part"; jobs = [(a, min(n, a + piece) - 1) for a in range(0, n, piece)]
    with open(tmp, "wb") as o:
        o.truncate(n)
    fd = os.open(tmp, os.O_WRONLY)
    try:
        with ThreadPoolExecutor(threads) as ex:
            list(ex.map(lambda j: os.pwrite(fd, WL.remote.get_range(url, j[0], j[1]), j[0]), jobs))
    finally:
        os.close(fd)
    h = hashlib.md5()
    with open(tmp, "rb") as o:
        for blk in iter(lambda: o.read(8 << 20), b""):
            h.update(blk)
    if h.hexdigest() != md5:
        os.remove(tmp); raise IOError(f"checksum of {os.path.basename(path)} does not match the published one")
    os.replace(tmp, path)


def split_sc(sc):
    """one training dataset per obtained screen (its own average response and its own dataset vector), named SC-<study>"""
    out = {}
    for s_ in sorted(set(sc["study"].astype(str))) if len(sc["E"]) else []:
        k = np.nonzero(sc["study"].astype(str) == s_)[0]; cs = sorted(set(sc["ctx"][k].tolist())); cm = {c: j for j, c in enumerate(cs)}
        out["SC-" + s_.split("_")[0]] = dict(E=sc["E"][k], ceil=sc["ceil"][k], kd=sc["kd"][k], ctx=np.array([cm[int(c)] for c in sc["ctx"][k]]), gene=sc["gene"][k], cell=sc["cell"][k], fam=sc["fam"][k], C=sc["C"][cs])
    return out


def trust_of(D, X, rng):
    """CONNECT THE DOTS, part 1: how far does each obtained dataset agree with what our own screens already show? For training rows only:
    the correlation of a switch-off's response (minus its dataset's usual response) with the same switch-off's average in our screens
    elsewhere. An obtained row then counts as evidence about other cell types by trust = (its dataset's agreement / our screens' agreement)^2,
    at most 1; below 0.02 it does not count at all (it is still learnt from)."""
    import torch as t
    import ai1x as A
    r = D.r; extra = np.isin(r["ds"], D.extra_ds); X.trust = t.tensor((~extra).astype(np.float32), device=X.dev); X.set_pool(r["split"] == 0); agree = {}
    for d, name in enumerate(D.dsn):
        rows = np.nonzero((r["ds"] == d) & (r["split"] == 0) & ((r["ceil"] >= A.MIN_CEIL) | extra))[0]
        if name == A.TAHOE or len(rows) < 5:
            continue
        rows = np.sort(rng.choice(rows, 400, replace=False)) if len(rows) > 400 else rows; v = []
        with t.no_grad():
            for i in range(0, len(rows), 64):
                b = t.tensor(rows[i:i + 64], device=X.dev); s_, f = X.sources(b); a = A.rowr(s_[:, 2].cpu().numpy(), (X.Y[b].float() - s_[:, 0]).cpu().numpy()); a[f[:, 2].cpu().numpy() < 0.5] = np.nan; v.append(a)
        agree[name] = A.med(np.concatenate(v))
    ours = [v for k, v in agree.items() if D.dsn.index(k) not in D.extra_ds and v is not None]; ref = float(np.median(ours)) if ours else 0.0; trust = {}; tw = np.ones(D.N, np.float32)
    for x in D.extras:
        w = float(np.clip(agree[x] / ref, 0, 1) ** 2) if agree.get(x) is not None and ref > 0 else 0.0; trust[x] = 0.0 if w < 0.02 else round(w, 4); tw[r["ds"] == D.dsn.index(x)] = trust[x]
    X.trust = t.tensor(tw, device=X.dev); return dict(agreement_with_our_screens=agree, our_screens_among_themselves=round(ref, 4), trust=trust)


def obtain_sc(bundle, cache, work, only=None):
    """each screen is fetched, read and kept on its own (sc_<name>.npz), so a source that fails is tried again in the next run"""
    os.makedirs(cache, exist_ok=True); os.makedirs(work, exist_ok=True); B = np.load(bundle); meas = B["measured"].astype(str); G = len(meas)
    sym = dict(zip(B["hgnc_sym_k"].astype(str), B["hgnc_sym_v"].astype(str))); ali = dict(zip(B["hgnc_ali_k"].astype(str), B["hgnc_ali_v"].astype(str))); parts, L = [], {}
    for spec in SC_SETS:
        if only and spec["file"] not in only:
            continue
        f = os.path.join(cache, f"sc_{spec['file']}.npz"); p = os.path.join(work, spec["file"] + ".h5ad")
        try:
            if not os.path.exists(f):
                if not os.path.exists(p):
                    log("eyes: obtaining", spec["file"]); t0 = time.time(); download(ZEN.format(spec["file"]), p, spec["md5"]); log(f"eyes: {spec['file']} {os.path.getsize(p) / 1e6:.0f} MB in {time.time() - t0:.0f}s")
                rows, ctxs, info = sc_one(p, spec, meas, sym, ali, G); n = len(rows)
                np.savez_compressed(f, E=np.stack([r["E"] for r in rows]) if n else np.zeros((0, G), np.float16), ceil=np.array([r["ceil"] for r in rows], np.float32), kd=np.array([r["kd"] for r in rows], np.float32),
                                    ctx=np.array([r["ctx"] for r in rows], int), gene=np.array([r["gene"] for r in rows], str), cell=np.array([spec["cell"] + (f" ({r['cond']})" if r["cond"] else "") for r in rows], str),
                                    C=np.stack(ctxs).astype(np.float16) if ctxs else np.zeros((0, G), np.float16), info=np.array(json.dumps(dict(cell=spec["cell"], **info)))); os.remove(p)
            z = np.load(f); parts.append((spec["file"], {k: z[k] for k in z.files})); L[spec["file"]] = json.loads(str(z["info"])); log("eyes:", spec["file"], json.dumps(L[spec["file"]]))
        except Exception as e:  # one source failing must not stop the cycle
            L[spec["file"]] = dict(error=str(e)[:200]); log("eyes: could not obtain", spec["file"], str(e)[:200])
    off = np.cumsum([0] + [len(z["C"]) for _, z in parts]); cat = lambda k, dt=None: np.concatenate([z[k] for _, z in parts]) if parts else np.zeros(0, dt or float); n = sum(len(z["E"]) for _, z in parts)
    return dict(E=cat("E") if parts else np.zeros((0, G), np.float16), ceil=cat("ceil"), kd=cat("kd"), ctx=np.concatenate([z["ctx"] + o for (_, z), o in zip(parts, off)]).astype(int) if parts else np.zeros(0, int),
                gene=cat("gene", str), cell=cat("cell", str), fam=np.array([""] * n), study=np.concatenate([np.array([name] * len(z["E"])) for name, z in parts]) if parts else np.zeros(0, str),
                C=cat("C") if parts else np.zeros((0, G), np.float16),
                log=np.array(json.dumps(dict(sets=L, kept=int(n), genes=len(set(cat("gene", str).tolist())), cell_states=int(off[-1]), median_ceiling=round(float(np.median(cat("ceil"))), 3) if n else None))))


# ---------------------------------------------------------------- LIST UNKNOWNS: the grid and the AI's confidence
STATUS = {2: "measured, clear signal", 1: "measured, too weak to tell", -1: "tried, switch-off failed or gene not active in the cell", -2: "kept for the final test", 0: "never measured"}
EVEN = {str(k) for k in range(2, 23, 2)}


class Grid:
    """every gene x every open cell type: what do we hold? (open files only; the sealed files are never opened)"""

    def __init__(self, D, data, bundle):
        import ai1x as A
        r = D.r; self.D = D; ours = (r["kind"] == 0) & ~np.isin(r["ds"], D.extra_ds); self.ours = ours; tried = {}
        for ds, cell in A.SCREENS:
            f = os.path.join(data, "screens", f"{ds}.npz")
            if os.path.exists(f):
                tried.setdefault(cell, set()).update(x for x in A.opn(f)["target"].astype(str) if x)
        self.cells = sorted(set(r["cellname"][ours])); self.genes = sorted({g for v in tried.values() for g in v} | {r["tg"][i][0] for i in np.nonzero(ours)[0]})
        self.gi = {g: k for k, g in enumerate(self.genes)}; self.ci = {c: k for k, c in enumerate(self.cells)}; B = np.load(bundle); chrom = dict(zip(B["chrom_gene"].astype(str), B["chrom"].astype(str)))
        ng, nc = len(self.genes), len(self.cells); self.status = np.zeros((ng, nc), np.int8); self.pool = np.zeros((ng, nc), np.int8); self.prow = -np.ones((ng, nc), int); self.ceil = np.zeros((ng, nc), np.float32)
        for c, cell in enumerate(self.cells):                               # unknown, and why
            for g, gene in enumerate(self.genes):
                self.status[g, c] = -1 if gene in tried.get(cell, ()) else -2 if cell in ("HCT116", "H1") and chrom.get(gene, "") in EVEN else 0
        for i in np.nonzero(ours)[0]:
            g, c = self.gi[r["tg"][i][0]], self.ci[r["cellname"][i]]; s = 2 if r["ceil"][i] >= 0.45 else 1
            self.status[g, c] = max(self.status[g, c], s)
            if r["split"][i] == 0 and s > self.pool[g, c]:
                self.pool[g, c] = s; self.prow[g, c] = i; self.ceil[g, c] = r["ceil"][i]
        # per gene: agreement between cell types and strength, from the rows the AI may learn from
        self.G = np.full((ng, nc, nc), np.nan, np.float32); self.sd = np.zeros((ng, nc), np.float32)
        for g in range(ng):
            cs = np.nonzero(self.pool[g] == 2)[0]
            if len(cs):
                Y = np.nan_to_num(D.Y[self.prow[g, cs]].astype(np.float32)); self.sd[g, cs] = Y.std(1); Y = Y - Y.mean(1, keepdims=True); Y /= np.linalg.norm(Y, axis=1, keepdims=True) + 1e-9
                self.G[np.ix_([g], cs, cs)] = (Y @ Y.T)[None]
        self.usual = np.zeros((nc, D.G), np.float32)
        for c in range(nc):
            rows_ = self.prow[self.pool[:, c] == 2, c]
            if len(rows_):
                y = D.Y[rows_].astype(np.float32); ok = np.isfinite(y); self.usual[c] = np.where(ok, y, 0).sum(0) / np.maximum(ok.sum(0), 1)
        ex = np.isin(r["ds"], D.extra_ds); self.lit_same, self.lit_any, self.sc_any = set(), set(), set()
        for i in np.nonzero(ex)[0]:
            g = r["tg"][i][0]
            if D.dsn[r["ds"][i]] == "LIT":
                self.lit_any.add(g); self.lit_same.add((g, r["fam"][i]))
            else:
                self.sc_any.add(g)

    def feats(self, g, c, seen=True):
        """what the AI can know about (gene g, cell c) without measuring it; c = -1: a cell type with nothing measured and no atlas"""
        D = self.D; oth = [k for k in np.nonzero(self.pool[g] == 2)[0] if k != c]; n = len(oth)
        pair = [self.G[g, a, b] for i, a in enumerate(oth) for b in oth[i + 1:]]; mi = D.mi.get(self.genes[g], -1)
        f = [n, float(np.mean(self.ceil[g, oth])) if n else 0.0, float(np.mean(pair)) if pair else np.nan, float(np.mean(self.sd[g, oth])) if n else 0.0, float(len(D.sets.get(self.genes[g], []))), 1.0 if seen else 0.0]
        k = D.cfn.index("cell:" + self.cells[c]) if c >= 0 and ("cell:" + self.cells[c]) in D.cfn else -1
        for j in (0, 1, 2):
            f.append(float(D.cells[k, mi, j]) if k >= 0 and mi >= 0 and D.cells[k, mi, 3 + j] > 0 else np.nan)
        return f


def confidence(grid, examples):
    """examples: (row index, actual share, seen) -> a model of the AI's own quality; returns (predict(F) function, how well it knows itself)"""
    from scipy.stats import spearmanr
    from sklearn.ensemble import HistGradientBoostingRegressor
    D = grid.D; r = D.r; F, y, gk = [], [], []
    for i, s, seen in examples:
        if np.isfinite(s):
            g, c = grid.gi[r["tg"][i][0]], grid.ci[r["cellname"][i]]; F.append(grid.feats(g, c, seen)); y.append(float(np.clip(s, -0.5, 1.5))); gk.append(g)
    F, y, gk = np.array(F, np.float32), np.array(y), np.array(gk)
    if len(y) < 60:
        return None, None
    def fitp(Ft, yt):                                                  # columns with no value at all (e.g. no atlas) are set aside
        live = np.isfinite(Ft).any(0); m = HistGradientBoostingRegressor(max_iter=150, learning_rate=0.06, max_leaf_nodes=15, min_samples_leaf=20, l2_regularization=1.0, random_state=0).fit(Ft[:, live], yt)
        return lambda X_: m.predict(np.asarray(X_, np.float32)[:, live])
    import ai1x as A
    fold = np.array([A.H("aim-fold:" + grid.genes[g]) % 5 for g in gk]); oof = np.full(len(y), np.nan)
    for k in range(5):
        if (fold == k).any() and (fold != k).sum() > 50:
            oof[fold == k] = fitp(F[fold != k], y[fold != k])(F[fold == k])
    ok = np.isfinite(oof); rho = float(spearmanr(oof[ok], y[ok])[0]) if ok.sum() > 30 else None
    return fitp(F, y), (round(rho, 3) if rho is not None and np.isfinite(rho) else None)


def classes(v):
    v = np.asarray(v, float); return dict(connected=int((v >= 0.6).sum()), partly=int(((v >= 0.3) & (v < 0.6)).sum()), still_unknown=int((v < 0.3).sum()))


def choose(grid, c, cand, n):
    """which switch-offs to measure first in a cell type with nothing measured (c: its index in the grid, -1 for a brand-new one)? Judged only
    from the OTHER cell types: genes whose switch-off has a clear effect in at least two of them, grouped into n kinds of response
    (k-means on their average response elsewhere, each cell type's usual response removed); from each kind, the most typical gene."""
    from sklearn.cluster import KMeans
    D = grid.D; V, keep = [], []
    for g in cand:
        oth = [k for k in np.nonzero(grid.pool[g] == 2)[0] if k != c]
        if len(oth) >= 2:
            V.append(np.nan_to_num(D.Y[grid.prow[g, oth]].astype(np.float32) - grid.usual[oth]).mean(0)); keep.append(g)
    keep = np.array(keep, int)
    if len(keep) <= n:
        return keep, keep
    V = np.stack(V); V -= V.mean(0); U, S_, _ = np.linalg.svd(V, full_matrices=False); Z = U[:, :32] * S_[:32]; km = KMeans(n_clusters=n, n_init=3, random_state=0).fit(Z); pick = []
    for j in range(n):
        mem = np.nonzero(km.labels_ == j)[0]
        if len(mem):
            pick.append(int(mem[np.argmin(((Z[mem] - km.cluster_centers_[j]) ** 2).sum(1))]))
    return keep[sorted(pick)], keep


# ---------------------------------------------------------------- the cycle
def load_ref(D, X, name, exclude, models_dir, steps, ev):
    """a phase 4 model, unchanged, inside the larger model (its dataset vectors and tokens keep their places); sees nothing the eyes obtained"""
    import torch
    import ai1x as A
    m = A.Model(D, X, name, exclude); m.use = m.use & ~np.isin(D.r["ds"], D.extra_ds); m.vmax = D.iv_base; f = os.path.join(models_dir, f"ai1x_{name}.pt")
    try:
        sd = torch.load(f, map_location=X.dev, weights_only=False)["state"]; new = m.net.state_dict(); nds_old = sd["demb.weight"].shape[0] - 1
        for k, v in sd.items():
            if k == "demb.weight":
                new[k][:nds_old] = v[:nds_old]; new[k][-1] = v[-1]
            elif k == "tok.weight":
                assert v.shape[0] == max(D.iv_base, 1), f"token table {v.shape[0]} vs {D.iv_base}"; new[k][:v.shape[0]] = v
            else:
                assert new[k].shape == v.shape, k; new[k] = v
        m.net.load_state_dict(new); m.hist, m.best = [], float("nan"); log(f"{name}: phase 4 model loaded"); return m
    except Exception as e:
        log(f"{name}: phase 4 model not usable ({str(e)[:100]}); training one without the obtained data"); X.lmax = D.lv_base; m.fit(steps, ev); return m


def fewshot(D, X, grid, m, cell, rng, wavg, n):
    """nothing measured in `cell` except n switch-offs: the AI's choice vs a random n; scored on the cell type's other switch-offs"""
    import ai1x as A
    import selfdx as S
    r = D.r; rows = np.nonzero((r["cellname"] == cell) & (r["kind"] == 0) & (r["split"] == 0) & ~np.isin(r["ds"], D.extra_ds))[0]; gof = np.array([grid.gi[r["tg"][i][0]] for i in rows])
    cg, cand = choose(grid, grid.ci[cell], sorted(set(gof.tolist())), n)
    if len(cand) < 3 * n:
        return None
    rg = rng.choice(np.setdiff1d(cand, cg), n, replace=False); chosen, rand = rows[np.isin(gof, cg)], rows[np.isin(gof, rg)]
    ev = rows[(r["ceil"][rows] >= A.MIN_CEIL) & ~np.isin(gof, np.concatenate([cg, rg]))]
    if len(ev) > 800:
        ev = np.sort(rng.choice(ev, 800, replace=False))
    if len(ev) < 5:
        return None
    S.pool(m); car = A.carry_np(m, ev); S0, _ = S.src(m, ev, zs=True); out = dict(nothing_measured=S.share(D, S.pred(m, ev, zs=True), ev), carry=S.share(D, np.where(np.isfinite(car), car, S0[:, 0]), ev)); del S0
    for tag, shots in (("chosen", chosen), ("random", rand)):
        mask = np.zeros(D.N, bool); mask[shots] = True; S.pool(m, mask); Sx, _ = S.src(m, ev); out[f"ai_{tag}"] = S.share(D, S.pred(m, ev, generic=True), ev)
        if tag == "chosen":
            out["average_of_shots"] = S.share(D, Sx[:, 0], ev); out["average_plus_elsewhere"] = S.share(D, Sx[:, 0] + Sx[:, 2], ev); out["learner_given_shots"] = S.share(D, Sx[:, 0] + np.einsum("s,bsg->bg", wavg, Sx[:, 1:]), ev)
        del Sx
    return ev, out, [grid.genes[g] for g in cg]


def run(a):
    import torch
    import ai1x as A
    import selfdx as S
    t0 = time.time(); trial = a.step == "trial"; os.makedirs(a.out, exist_ok=True); rng = np.random.default_rng(A.SEED + 21); nshot = 5 if trial else NSHOT
    lit = WL.collect(a.bundle, os.path.join(a.out, "lit_cache"), a.limit, a.procs); sc = obtain_sc(a.bundle, os.path.join(a.out, "lit_cache"), a.work, a.only)      # 4 OBTAIN (before the GPU is touched)
    dev = "cuda" if torch.cuda.is_available() else "cpu"; steps, ev_ = (40, 20) if trial else (A.MAX_STEPS, A.EVAL_EVERY)
    D = A.Data(a.data, a.bundle, a.mc, a.work, max_rows=60 if trial else None, depmap=not a.no_depmap, lit={"LIT": lit, **split_sc(sc)}); X = A.Engine(D, dev); r = D.r
    B = np.load(a.bundle); symof = dict(zip(B["measured"].astype(str), B["measured_sym"].astype(str))); symof.update({v: k for k, v in D.sym.items() if v not in symof}); name = lambda g: symof.get(g, g)
    R = dict(code=a.code, device=dev, trial=trial, aim=AIM, obtained=dict(literature=json.loads(str(lit["log"])), same_kind=json.loads(str(sc["log"]))))
    extra = np.isin(r["ds"], D.extra_ds); pk = (r["kind"] == 0) & (r["ceil"] >= A.MIN_CEIL) & ~extra; pr = np.nonzero(pk & (r["split"] == 2))[0]; gpm = np.isin(r["cellname"][pr], ["HCT116", "H1"]); gp = pr[gpm]
    cellrows = {}
    for cell in A.NEW:
        rows = np.nonzero((r["cellname"] == cell) & pk & (r["split"] == 0))[0]; cellrows[cell] = np.sort(rng.choice(rows, 1500, replace=False)) if len(rows) > 1500 else rows
    grid = Grid(D, a.data, a.bundle); kd_screens = [d for d, n in enumerate(D.dsn) if n != A.TAHOE and d not in D.extra_ds]; by_cell = lambda v: {c: A.med(v[r["cellname"][pr] == c]) for c in sorted(set(r["cellname"][pr]))}

    def wavg_of(m):
        S.pool(m); W = A.fit_linear(m, rng, only=kd_screens); return np.mean(list(W.values()), 0) if W else np.zeros(A.NS - 1)

    def arm(tag, make):
        """practice scores of one AI (reference = phase 4, or the new one): all practice rows; never-seen cell types with nothing measured, and given the chosen switch-offs"""
        out = dict(shot={}); M = make("MAIN", None); S.pool(M); out["practice"] = S.share(D, S.pred(M, pr), pr)
        if tag == "new":
            Wl = A.fit_linear(M, rng, only=sorted(set(r["ds"][gp].tolist()))); Sx, _ = S.src(M, gp)
            out["learner"] = S.share(D, np.stack([Sx[k, 0] + Wl.get(int(r["ds"][i]), np.zeros(A.NS - 1)) @ Sx[k, 1:] for k, i in enumerate(gp)]) if len(gp) else np.zeros((0, D.G), np.float32), gp)
            out["usual"] = S.share(D, Sx[:, 0], gp); del Sx; wrong = np.full(len(gp), np.nan)
            for k, sub in S.by_ds(D, gp):
                wrong[k] = S.share(D, M.predict(sub, pert_from=np.roll(sub, 1)), sub)
            out["wrong"] = wrong
        S.free(M)
        for cell in A.NEW:
            rows = cellrows[cell]
            if len(rows) < 5:
                continue
            m = make(f"NEW-{cell}", cell); S.pool(m); Sx, _ = S.src(m, rows, zs=True); car = A.carry_np(m, rows); o = dict(ai=S.share(D, S.pred(m, rows, zs=True), rows))
            if tag == "ref":
                o.update(carry=S.share(D, np.where(np.isfinite(car), car, Sx[:, 0]), rows), generic=S.share(D, Sx[:, 0], rows), nearest=S.share(D, A.nearest_np(D, X, rows, cell, car), rows))
            else:
                o["wrong"] = S.share(D, S.pred(m, rows, zs=True, cell_from=D.cfn.index("cell:" + A.NEW[cell])), rows)
            del Sx; out[cell] = o; fs = fewshot(D, X, grid, m, cell, np.random.default_rng(A.SEED + 31 + len(cell)), wavg_of(m), nshot)
            if fs:
                out["shot"][cell] = fs
            S.free(m)
        return out
    # 1 WHERE AM I?  (the phase 4 AI, unchanged, seeing nothing the eyes obtained)
    X.lmax = D.lv_base; ref = arm("ref", lambda n, e: load_ref(D, X, n, e, a.models, steps, ev_)); X.lmax = None
    R["where_am_i"] = dict(practice_by_cell=by_cell(ref["practice"]), practice_all=A.med(ref["practice"]), never_seen={c: A.med(ref[c]["ai"]) for c in A.NEW if c in ref}); log("where am I", json.dumps(R["where_am_i"]))
    # 2 LIST UNKNOWNS + 3 SEARCH
    conf, rho = confidence(grid, [(i, s, True) for i, s in zip(pr, ref["practice"])] + [(i, s, False) for c in A.NEW if c in ref for i, s in zip(cellrows[c], ref[c]["ai"])])
    st = grid.status; ng, nc = st.shape; unk = [(g, c) for g in range(ng) for c in range(nc) if st[g, c] <= 0]; ust = np.array([st[g, c] for g, c in unk]); ucell = np.array([c for _, c in unk])
    R["unknowns"] = dict(genes=ng, cell_types_open=grid.cells, cell_types_sealed=SEALED, questions=int(ng * (nc + len(SEALED))), measured_clear_signal=int((st == 2).sum()), measured_too_weak=int((st == 1).sum()),
                         tried_but_failed=int((st == -1).sum()), kept_for_final_test=int((st == -2).sum()) + int(ng * len(SEALED)), never_measured=int((st == 0).sum()),
                         never_measured_by_cell={grid.cells[c]: int((st[:, c] == 0).sum()) for c in range(nc)}, knows_itself=rho)
    Fu = np.array([grid.feats(g, c, True) for g, c in unk], np.float32) if unk else np.zeros((0, 9), np.float32); Fs = np.array([grid.feats(g, -1, False) for g in range(ng)], np.float32)
    lit_same = np.array([(grid.genes[g], grid.cells[c]) in grid.lit_same for g, c in unk], bool); lit_any = np.array([grid.genes[g] in grid.lit_any for g, c in unk], bool); sc_any = np.array([grid.genes[g] in grid.sc_any for g, c in unk], bool)
    R["search"] = dict(unknowns=len(unk), in_literature_same_gene_same_cell=int(lit_same.sum()), in_literature_same_gene_other_cell=int((lit_any & ~lit_same).sum()), in_same_kind_data_same_gene=int(sc_any.sum()),
                       found_nothing=int((~lit_any & ~sc_any).sum())); log("unknowns", json.dumps(R["unknowns"])); log("search", json.dumps(R["search"]))
    before = conf(Fu) if conf and len(Fu) else None; before_s = conf(Fs) if conf else None
    if before is not None:
        R["unknowns"]["expected_now"] = dict(open_cell_types=classes(before), sealed_cell_types=classes(np.repeat(before_s, len(SEALED))))
    # CONNECT THE DOTS, part 1: how far to trust each obtained dataset (training rows only); then 5 LEARN
    R["trust"] = trust_of(D, X, rng); log("trust", json.dumps(R["trust"])); R["fit"] = {}

    def make_new(n, e):
        m = A.Model(D, X, "AIM-" + n, e).fit(steps, ev_); torch.save(dict(state=m.net.state_dict(), hist=m.hist, best=m.best, code=a.code), os.path.join(a.out, f"aim_{n}.pt"))
        R["fit"][n] = dict(best_val=round(m.best, 4), steps=m.hist[-1]["step"] if m.hist else 0); return m
    new = arm("new", make_new)
    # 6 CONNECT THE DOTS, part 2: every unknown again, with the new AI's own quality
    conf2, rho2 = confidence(grid, [(i, s, True) for i, s in zip(pr, new["practice"])] + [(i, s, False) for c in A.NEW if c in new for i, s in zip(cellrows[c], new[c]["ai"])])
    after = conf2(Fu) if conf2 and len(Fu) else None; after_s = conf2(Fs) if conf2 else None
    if after is not None:
        R["connect_the_dots"] = dict(open_cell_types=classes(after), sealed_cell_types=classes(np.repeat(after_s, len(SEALED))), knows_itself=rho2, by_cell={grid.cells[c]: classes(after[ucell == c]) for c in range(nc)},
                                     by_kind={STATUS[k]: classes(after[ust == k]) for k in (0, -1, -2) if (ust == k).any()})
    # 7 WHAT TO MEASURE: the switch-offs the AI wants measured first (judged from the other cell types), and its most wanted unknowns
    ask = {f"a cell type like {cell}": [name(g) for g in new["shot"][cell][2]] for cell in A.NEW if cell in new["shot"]}; cg, _ = choose(grid, -1, range(ng), nshot); ask["a brand-new cell type"] = [name(grid.genes[g]) for g in cg]
    R["ask_to_measure"] = ask; R["most_wanted"] = {}
    if after is not None:
        for c in range(nc):                                                # never measured here, clear and strong elsewhere, and the AI expects to do badly
            k = np.nonzero((ucell == c) & (ust == 0) & (after < 0.3) & (Fu[:, 0] >= 1))[0]; k = k[np.argsort(-Fu[k, 3])][:20]
            if len(k):
                R["most_wanted"][grid.cells[c]] = [name(grid.genes[unk[i][0]]) for i in k]
    with open(os.path.join(a.out, "aim_unknowns.csv"), "w", newline="") as fcsv:
        w = csv.writer(fcsv); w.writerow(["gene", "cell_type", "why_unknown", "expected_before", "expected_after", "class_after", "in_literature_same_cell", "in_literature_any_cell", "in_same_kind_data"])
        cl = lambda v: "connected" if v >= 0.6 else "partly" if v >= 0.3 else "still unknown"; f3 = lambda v, k: round(float(v[k]), 3) if v is not None else ""
        for k, (g, c) in enumerate(unk):
            w.writerow([name(grid.genes[g]), grid.cells[c], STATUS[int(ust[k])], f3(before, k), f3(after, k), cl(after[k]) if after is not None else "", int(lit_same[k]), int(lit_any[k]), int(sc_any[k])])
        for g in range(ng):
            for sc_ in SEALED:
                w.writerow([name(grid.genes[g]), sc_, "sealed cell type, kept for the final test", f3(before_s, g), f3(after_s, g), cl(after_s[g]) if after_s is not None else "", 0, int(grid.genes[g] in grid.lit_any), int(grid.genes[g] in grid.sc_any)])
    # 8 PROGRESS: the gates
    R["screens"], R["gates"] = {}, {}
    sh = dict(ai=new["practice"][gpm], phase4=ref["practice"][gpm], learner=new["learner"], usual=new["usual"], wrong=new["wrong"])
    R["screens"]["practice switch-offs (HCT116, H1)"] = dict(n=int(len(gp)), share={k: A.med(v) for k, v in sh.items()}); R["gates"]["A-PERT"] = A.gate([(gp, sh)], ["phase4", "learner", "usual"], ["wrong"])
    b4, af = by_cell(ref["practice"]), by_cell(new["practice"]); R["progress_by_cell"] = {c: dict(before=b4[c], after=af[c]) for c in b4}; parts, sparts, scells = [], [], []
    for cell in A.NEW:
        if cell not in new or cell not in ref:
            continue
        sh = dict(ai=new[cell]["ai"], phase4=ref[cell]["ai"], carry=ref[cell]["carry"], generic=ref[cell]["generic"], nearest=ref[cell]["nearest"], wrong=new[cell]["wrong"]); parts.append((cellrows[cell], sh))
        R["screens"][f"never-seen {cell}, nothing measured"] = dict(n=int(len(cellrows[cell])), share={k: A.med(v) for k, v in sh.items()})
        if cell in new["shot"] and cell in ref["shot"]:
            ev, o, _ = new["shot"][cell]; evr, orf, _ = ref["shot"][cell]; assert len(ev) == len(evr) and (ev == evr).all()
            s2 = dict(ai=o["ai_chosen"], nothing_measured=o["nothing_measured"], phase4_nothing_measured=orf["nothing_measured"], carry=o["carry"], carry_our_screens_only=orf["carry"], average_of_shots=o["average_of_shots"],
                      average_plus_elsewhere=o["average_plus_elsewhere"], learner_given_shots=o["learner_given_shots"], ai_given_random=o["ai_random"], phase4_given_shots=orf["ai_chosen"])
            sparts.append((ev, s2)); scells.append(cell); R["screens"][f"never-seen {cell}, the AI's {nshot} switch-offs measured"] = dict(n=int(len(ev)), share={k: A.med(v) for k, v in s2.items()})
    g = A.gate(parts, ["phase4", "carry", "generic", "nearest"], ["wrong"])
    if "controls" in g:                                                    # the wrong-atlas control has to hold in each never-seen cell type
        g["controls_by_cell"] = {c: A.gate([p], ["phase4"], ["wrong"]).get("controls", {}).get("wrong") for c, p in zip([c for c in A.NEW if c in new and c in ref], parts)}
        g["verdict"] = "PASS" if g["verdict"] == "PASS" and len(parts) == len(A.NEW) and all(v and v["pass"] for v in g["controls_by_cell"].values()) else "FAIL"
    R["gates"]["A-CELL"] = g; base_shot = ["nothing_measured", "phase4_nothing_measured", "carry", "carry_our_screens_only", "average_of_shots", "average_plus_elsewhere", "learner_given_shots"]
    R["gates"]["A-SHOT"] = A.gate(sparts, base_shot, []); R["gates"]["info-choice-vs-random"] = A.gate(sparts, ["ai_given_random"], []); R["gates"]["info-new-vs-phase4-given-shots"] = A.gate(sparts, ["phase4_given_shots"], [])
    for cell, p in zip(scells, sparts):
        R["gates"][f"info-A-SHOT-{cell}"] = A.gate([p], base_shot, [])
    R["seconds"] = round(time.time() - t0); R["report"] = report(R)
    f = os.path.join(a.out, "aim.json" if not trial else "aim_trial.json"); json.dump(R, open(f, "w"), indent=1, default=float)
    lf = os.path.join(a.out, "aim_logbook.json"); book = json.load(open(lf)) if os.path.exists(lf) else []
    book.append(dict(cycle=len(book) + 1, at=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), code=a.code, trial=trial, where_am_i=R["where_am_i"], unknowns=R["unknowns"], search=R["search"],
                     obtained={k: v.get("kept") for k, v in R["obtained"].items()}, trust=R["trust"]["trust"], connect_the_dots=R.get("connect_the_dots"),
                     gates={k: g_.get("verdict") for k, g_ in R["gates"].items() if k.startswith("A-")}, progress_by_cell=R["progress_by_cell"], ask_to_measure=R["ask_to_measure"]))
    json.dump(book, open(lf, "w"), indent=1, default=float)
    print("\n" + "\n".join(R["report"])); print("\nsaved:", f, "| logbook:", lf, "| unknowns list:", os.path.join(a.out, "aim_unknowns.csv")); return R


def report(R):
    u, s, w = R["unknowns"], R["search"], R["where_am_i"]; lit, sc, tr = R["obtained"]["literature"], R["obtained"]["same_kind"], R.get("trust", {}); js = lambda d: ", ".join(f"{k} {v}" for k, v in (d or {}).items())
    L = [f"AIM: {R['aim']}  (1.0 = as good as a repeat; practice data only)",
         f"1 WHERE AM I: {w['practice_all']} of a repeat on practice switch-offs ({js(w['practice_by_cell'])}); never-seen cell types with nothing measured: {js(w['never_seen'])}",
         f"2 UNKNOWNS: {u['genes']} genes x {len(u['cell_types_open']) + len(u['cell_types_sealed'])} cell types = {u['questions']} questions. Measured with a clear signal {u['measured_clear_signal']}; measured but too weak to tell "
         f"{u['measured_too_weak']}; tried but the switch-off failed or the gene is not active there {u['tried_but_failed']}; kept for the final test {u['kept_for_final_test']}; NEVER MEASURED {u['never_measured']} ({js(u['never_measured_by_cell'])})",
         f"  does the AI know what it does not know? its own estimate of its quality tracks the truth at {u['knows_itself']} (rank correlation on genes held out of the estimate; 1 = perfectly)"]
    if "expected_now" in u:
        L.append(f"  the unknowns in the open cell types, if predicted now: {js(u['expected_now']['open_cell_types'])}")
    L += [f"3 SEARCH for the {s['unknowns']} unknowns of the open cell types: published for the same gene in the same cell type {s['in_literature_same_gene_same_cell']}; same gene in another cell {s['in_literature_same_gene_other_cell']}; "
          f"same gene in a screen of our kind {s['in_same_kind_data_same_gene']}; nothing found anywhere {s['found_nothing']}",
          f"4 OBTAINED: literature {lit.get('kept')} checked experiments in {lit.get('cells')} cells; screens of our own kind {sc.get('kept')} switch-offs for {sc.get('genes')} genes in {sc.get('cell_states')} new cell states "
          + "(" + "; ".join(f"{k.split('_')[0]}: {v.get('kept', 'NOT OBTAINED: ' + str(v.get('error')))} of {v.get('tested', '?')}" for k, v in sc.get("sets", {}).items()) + f"), median ceiling {sc.get('median_ceiling')}"]
    if tr:
        L.append(f"  CONNECT THE DOTS 1 -- does what was obtained agree with what we already hold? our screens among themselves {tr['our_screens_among_themselves']}; obtained: {js({k: ('too little to check' if tr['agreement_with_our_screens'].get(k) is None else tr['agreement_with_our_screens'][k]) for k in tr['trust']})}; "
                 f"so one obtained row counts as evidence elsewhere like this many screen rows: {js(tr['trust'])}")
    L.append("5 LEARNT: practice score by cell type, before -> after: " + ", ".join(f"{c} {v['before']} -> {v['after']}" for c, v in R.get("progress_by_cell", {}).items()))
    c = R.get("connect_the_dots")
    if c:
        L.append(f"6 CONNECT THE DOTS 2 -- the {s['unknowns']} unknowns with the new AI: connected (>= 0.6 of a repeat expected) {c['open_cell_types']['connected']}, partly {c['open_cell_types']['partly']}, "
                 f"still unknown {c['open_cell_types']['still_unknown']} (before: {js(u.get('expected_now', {}).get('open_cell_types'))}); by kind: " + "; ".join(f"{k}: {js(v)}" for k, v in c["by_kind"].items())
                 + f"; in the two sealed cell types: {js(c['sealed_cell_types'])}")
    for cell, genes in R.get("ask_to_measure", {}).items():
        L.append(f"7 WHAT TO MEASURE FIRST in {cell} ({len(genes)}): " + ", ".join(genes))
    for cell, genes in R.get("most_wanted", {}).items():
        L.append(f"  most wanted in {cell} (never measured there, strong elsewhere, the AI expects to do badly): " + ", ".join(genes))
    for name, x in R.get("screens", {}).items():
        L.append(f"  {name} ({x['n']}): " + js(x["share"]))
    for k, g in R.get("gates", {}).items():
        if k in ("A-PERT", "A-CELL", "A-SHOT"):
            L.append(f"8 {k}: {g.get('verdict')} -- AI {g.get('share', {}).get('ai')}, best other ({g.get('best_baseline')}) {g.get('share', {}).get(g.get('best_baseline'))}, paired gain {g.get('median_gain')} (p {g.get('sign_p')})"
                     + (f"; controls {json.dumps({c_: (v['median_gain'], v['sign_p']) for c_, v in g.get('controls', {}).items()})}" if g.get("controls") else ""))
        if k.startswith("info-") and g.get("n"):
            L.append(f"  {k}: paired gain {g.get('median_gain')} (p {g.get('sign_p')})")
    return L


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("step", choices=["run", "trial", "obtain"]); ap.add_argument("--data"); ap.add_argument("--models"); ap.add_argument("--out", required=True)
    ap.add_argument("--bundle", required=True); ap.add_argument("--mc"); ap.add_argument("--work", default="/content/ai1x_work"); ap.add_argument("--code", default="")
    ap.add_argument("--no-depmap", action="store_true"); ap.add_argument("--limit", type=int); ap.add_argument("--procs", type=int, default=16); ap.add_argument("--only", nargs="*"); a = ap.parse_args()
    if a.step == "obtain":
        z = obtain_sc(a.bundle, os.path.join(a.out, "lit_cache"), a.work, a.only); print(json.dumps(json.loads(str(z["log"])), indent=1)); return
    run(a)


if __name__ == "__main__":
    main()

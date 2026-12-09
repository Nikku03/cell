"""WEBLEARN -- the eyes as the user means them: identify what we already have, and learn what we don't.

Asked by the user: "the eyes are for identifying what we already have and learning what we don't" ... "go ahead, build it and give me
colab url". (Before, the eyes only handed short published gene lists to the AI as hints; that told it nothing new: EYES-RESULT-1.)

WHAT THE EYES DO NOW (no language model; everything fetched live and cached on the user's Drive)
  FIND      PerturbAtlas (perturbatlas.kratoss.site, its public API): 8,453 curated human switch-off experiments from bulk RNA-seq
            studies -- the switched-off gene, knockdown / knockout, the cell line or tissue (about 1,900 names), and which samples
            are the switched-off ones and which the controls
  FETCH     the FULL measurement of every sample (all genes, raw counts) from ARCHS4 (Ma'ayan lab, human_matrix_v11.h5, 441,356
            uniformly processed GEO samples), read chunk by chunk over the web; samples are matched by their SRA experiment ids
  CHECK     each experiment itself: the switched-off gene must be measured and go down by at least 10%; at least 2 switched-off and
            2 control samples. Experiments that share one set of control samples share those controls' quirks (different genes, same
            controls: r 0.41 against 0.04 for unrelated experiments, seen on a trial): where 3 or more different genes share a control
            set, what the others have in common is taken out. Reliability from the experiment's own repeats after that (odd vs even
            samples -> ceiling); kept if ceiling >= 0.3
  READ      as the AI's own language: effect = mean log1p(counts per 10,000) of the switched-off samples minus the controls, over the
            AI's 8,248 genes; and the cell's normal state = the control samples' levels (the experiment's own atlas)
  Never used: single-cell samples, studies of the graded screens (blocked accessions), over-expression / mutation experiments.
IDENTIFY  for every literature experiment: do we already have this gene in this cell type in our own screens? Where we do, the two
          are compared (does the literature agree with our screens? better with the same cell type than with another?).
LEARN     the experiments become a new training dataset ("LIT") for the same AI (AI1 design): thousands of switch-offs in hundreds
          of cell types and tissues, each with its own normal state -- where the AI has seen six cell types so far.
TEST (practice data only; sealed data closed; gates written first, ledger LIT-1; share = r / ceiling on rows with ceiling >= 0.45;
      PASS = median paired gain >= +0.05, one-sided sign test p < 0.05, controls p < 0.05)
  L-CELL  never-seen HCT116 + Jurkat (their screens left out; the literature about cells of that kind kept): AI + literature vs the
          best of {AI without literature (phase 4), carry-over, generic, nearest cell type}; controls: the right cell's atlas beats a
          wrong one's (as in phase 4)
  L-PERT  practice switch-offs of HCT116 + H1: AI + literature vs the best of {AI without literature, hand-built learner with the
          literature in its pool, usual}; control: the right switch-off beats another
  Information: the same never-seen models without the literature of their own cell kind; how well the AI predicts held-out
  literature experiments.
Run (Colab, L4):  python3 weblearn.py run --data .../cellbrain_data --models .../cellbrain_ai --out .../cellbrain_ai --bundle ... --mc ...
"""
from __future__ import annotations

import argparse
import json
import os
import re
import sys
import time
import urllib.request
import zlib
from concurrent.futures import ProcessPoolExecutor

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import remote  # noqa: E402

ATLAS = "https://perturbatlas.kratoss.site/api/download?scientific_name=Homo%20sapiens&length=200&offset="
ARCHS = "https://s3.amazonaws.com/mssm-seq-matrix/human_matrix_v11.h5"
BLOCK_GSE = {"GSE264667", "GSE133344", "GSE146194", "GSE139944", "GSE90063", "GSE90546", "GSE92872", "GSE120861"}
FAMS = [("K562", r"\bK-?562\b"), ("HepG2", r"\bHep ?G2\b"), ("Jurkat", r"\bJurkat\b"), ("HCT116", r"\bHCT[- ]?116\b"), ("RPE1", r"\bRPE-?1\b|hTERT[- ]?RPE"),
        ("HEK293T", r"\bHEK[- ]?293\w*|\b293(T|FT|A)?\b"), ("iPSC", r"\bh?iPSCs?\b|induced pluripotent"), ("H1", r"embryonic stem cell H1\b|\bH1[- ]?hESC|\bH1 (cell|ESC)")]
MIN_CEIL_LIT, MIN_KD = 0.3, 0.10


def log(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


def family(name):
    hits = [f for f, pat in FAMS if re.search(pat, name or "", re.I)]
    if len(hits) == 1 and not re.search(r"derived|differentiat|neuron|cardiomyocyte|organoid|progenitor", name, re.I):
        return hits[0]
    return ""


# ---------------------------------------------------------------- FIND: the atlas's list of experiments
def atlas(cache):
    f = os.path.join(cache, "atlas_meta.json")
    if os.path.exists(f):
        return json.load(open(f))
    rows, page = [], 1
    while True:
        for k in range(8):
            try:
                with urllib.request.urlopen(urllib.request.Request(ATLAS + str(page), headers={"User-Agent": "cellbrain-eyes/1.0"}), timeout=90) as r:
                    d = json.loads(r.read()); break
            except Exception as e:  # the site is often briefly unavailable
                if k == 7:
                    raise RuntimeError(f"PerturbAtlas is not answering ({str(e)[:80]}); run this cell again in a few minutes")
                time.sleep(5 * (k + 1))
        rows += d["data"]
        if page % 10 == 0:
            log(f"eyes: atlas page {page}, {len(rows)} of {d['total']} experiments")
        if len(rows) >= d["total"] or not d["data"]:
            break
        page += 1
    json.dump(rows, open(f, "w")); return rows


# ---------------------------------------------------------------- FETCH: full measurements from the archive
def _open(block=1 << 16, keep=512):
    import h5py
    n = remote.size_of(ARCHS); f = remote.RangeFile(ARCHS, 0, n, block=block, keep=keep); return h5py.File(f, "r"), f


def archive_index(cache):
    """sample ids of the archive: SRA experiment id -> column; series; single-cell flag; gene ids"""
    f = os.path.join(cache, "archive_index.npz")
    if os.path.exists(f):
        z = np.load(f); return dict(zip(z["srx"].astype(str), z["col"])), z["series"].astype(str), z["sc"], z["ens"].astype(str)
    log("eyes: reading the archive's sample list (441,356 samples)"); h, rf = _open(block=4 << 20, keep=96); S = h["meta/samples"]
    rel = S["relation"][()]; series = np.array([x.decode() if isinstance(x, bytes) else str(x) for x in S["series_id"][()]]); sc = S["singlecellprobability"][()]
    ens = np.array([x.decode() if isinstance(x, bytes) else str(x) for x in h["meta/genes/ensembl_gene_id"][()]])
    srx, col = [], []
    for i, x in enumerate(rel):
        m = re.search(rb"term=([SED]RX\d+)", x if isinstance(x, bytes) else str(x).encode())
        if m:
            srx.append(m.group(1).decode()); col.append(i)
    np.savez_compressed(f, srx=np.array(srx), col=np.array(col), series=series, sc=sc, ens=ens); h.close()
    return dict(zip(srx, col)), series, sc, ens


def _fetch_cols(job):
    """one worker: columns (samples) -> raw counts for the wanted gene rows + each sample's total"""
    cols, rows = job; h, rf = _open(); d = h["data/expression"]; out = np.zeros((len(rows), len(cols)), np.int32); tot = np.zeros(len(cols), np.int64); cols = np.asarray(cols); order = np.argsort(cols)
    i = 0
    while i < len(order):                                            # read runs of neighbouring samples together
        j = i
        while j + 1 < len(order) and cols[order[j + 1]] - cols[order[j]] <= 8:
            j += 1
        lo, hi = int(cols[order[i]]), int(cols[order[j]]) + 1
        for k in range(5):
            try:
                X = d[:, lo:hi]; break
            except Exception:
                if k == 4:
                    raise
                time.sleep(3 * (k + 1)); h, rf = _open(); d = h["data/expression"]
        for q in order[i:j + 1]:
            v = X[:, cols[q] - lo]; out[:, q] = v[rows]; tot[q] = v.sum()
        i = j + 1
    h.close(); return out, tot


def collect(bundle, cache, limit=None, procs=8):
    """-> lit dict (also saved as lit.npz): what the eyes found, fetched, checked and read"""
    os.makedirs(cache, exist_ok=True); f = os.path.join(cache, "lit.npz" if limit is None else "lit_trial.npz")
    if os.path.exists(f):
        z = np.load(f); return {k: z[k] for k in z.files}
    B = np.load(bundle); meas = B["measured"].astype(str); mi = {e: i for i, e in enumerate(meas)}; G = len(meas)
    sym = dict(zip(B["hgnc_sym_k"].astype(str), B["hgnc_sym_v"].astype(str))); ali = dict(zip(B["hgnc_ali_k"].astype(str), B["hgnc_ali_v"].astype(str)))
    ens_of = lambda s: sym.get(s) or sym.get(s.upper()) or ali.get(s) or ali.get(s.upper()) or ""
    meta = atlas(cache); srx, series, sc, aens = archive_index(cache); L = dict(atlas_experiments=len(meta))
    arow = {e: i for i, e in enumerate(aens)}; rows = np.array([arow.get(e, -1) for e in meas]); have = rows >= 0
    ex = []
    for r in meta:
        t = re.sub(r"\(#?\w+\)", "", r.get("target") or "").strip()
        if r.get("condition") not in ("KD", "KO") or "|" in t or not t.endswith("-"):
            continue
        e = ens_of(t[:-1].strip()); c = [s for s in (r.get("controls") or "").split(",") if s]; p = [s for s in (r.get("perturbs") or "").split(",") if s]
        if not e or len(c) < 2 or len(p) < 2 or not all(s in srx for s in c + p):
            continue
        ci, pi = [int(srx[s]) for s in c], [int(srx[s]) for s in p]
        if any(g in BLOCK_GSE for i in ci + pi for g in re.split(r"Xx-xX|[,; ]+", series[i])) or max(sc[i] for i in ci + pi) > 0.5:
            continue
        ex.append(dict(id=r["perturb_id"], cond=r["condition"], gene=e, sym=t[:-1].strip(), cell=(r.get("tissue_name") or "").strip(), study=r["study_accession"], ci=ci, pi=pi))
    L["single_gene_KD_KO_with_all_samples_in_archive"] = len(ex)
    if limit:
        ex = ex[:limit]
    need = sorted({i for x in ex for i in x["ci"] + x["pi"]}); fs = os.path.join(cache, "samples.npz" if limit is None else "samples_trial.npz")
    if os.path.exists(fs) and list(np.load(fs)["need"]) == need:
        X = np.load(fs)["X"].astype(np.float32); col_of = {s_: k for k, s_ in enumerate(need)}
    else:
        log(f"eyes: fetching {len(need)} samples for {len(ex)} experiments from the archive")
        parts = [need[k:k + 96] for k in range(0, len(need), 96)]; t0 = time.time(); res = []      # neighbouring samples stay together: each stored chunk is read once
        with ProcessPoolExecutor(min(procs, max(len(parts), 1))) as pool:
            for k, x in enumerate(pool.map(_fetch_cols, [(p, np.where(have, rows, 0)) for p in parts])):
                res.append(x)
                if (k + 1) % 10 == 0 or k + 1 == len(parts):
                    el = time.time() - t0; log(f"eyes: {min((k + 1) * 96, len(need))}/{len(need)} samples, {el / 60:.1f} min, about {el / (k + 1) * (len(parts) - k - 1) / 60:.0f} min left")
        col_of = {}; X = np.zeros((G, len(need)), np.float32); k = 0
        for p, (out, tot) in zip(parts, res):
            for q, s_ in enumerate(p):
                col_of[s_] = k; X[:, k] = np.log1p(out[:, q] / max(float(tot[q]), 1.0) * 1e4); k += 1
        X[~have] = np.nan; np.savez_compressed(fs, need=np.array(need), X=X.astype(np.float16)); log(f"eyes: fetched in {time.time() - t0:.0f}s")

    def eff(pi, ci):
        with np.errstate(invalid="ignore"):
            return X[:, [col_of[i] for i in pi]].mean(1) - X[:, [col_of[i] for i in ci]].mean(1)

    def rr(a, b):
        m = np.isfinite(a) & np.isfinite(b); return float(np.corrcoef(a[m], b[m])[0, 1]) if m.sum() > 50 and a[m].std() > 0 and b[m].std() > 0 else np.nan
    cand, groups = [], {}; drop = dict(target_not_measured=0, target_not_down=0, unreliable=0)
    for x in ex:                                                       # CHECK 1: the switched-off gene must be measured and go down
        g = mi.get(x["gene"], -1)
        if g < 0 or not have[g]:
            drop["target_not_measured"] += 1; continue
        c = float(X[g, [col_of[i] for i in x["ci"]]].mean()); p = float(X[g, [col_of[i] for i in x["pi"]]].mean()); kd = 1 - np.expm1(p) / np.expm1(c) if c > 0.05 else -1
        if kd < MIN_KD:
            drop["target_not_down"] += 1; continue
        key = (x["study"], x["cell"], tuple(sorted(x["ci"]))); groups.setdefault(key, []).append(len(cand))
        cand.append(dict(x=x, g=g, c=c, kd=float(kd), key=key, e=eff(x["pi"], x["ci"]), a=eff(x["pi"][0::2], x["ci"][0::2]), b=eff(x["pi"][1::2], x["ci"][1::2])))
    ncen = 0
    for key, ids in groups.items():                                    # experiments sharing one set of control samples share those controls' quirks:
        genes = {cand[i]["x"]["gene"] for i in ids}                    # with 3 or more different genes, take out what the others have in common
        if len(genes) < 3:
            continue
        for k in ("e", "a", "b"):
            M = np.stack([cand[i][k] for i in ids]); tot = M.sum(0)
            for j, i in enumerate(ids):
                oth = [q for q, ii in enumerate(ids) if cand[ii]["x"]["gene"] != cand[i]["x"]["gene"]]
                cand[i][k + "c"] = M[j] - M[oth].mean(0)
        for i in ids:
            cand[i]["centred"] = True; ncen += 1
    keep, ctx_key, ctx_vec = [], {}, []
    for q in cand:                                                     # CHECK 2: reliable in its own repeats (odd vs even samples)
        e, a, b = (q.get("ec", q["e"]), q.get("ac", q["a"]), q.get("bc", q["b"])); a = a.copy(); b = b.copy(); a[q["g"]] = b[q["g"]] = np.nan; rh = rr(a, b)
        ceil = float(np.sqrt(max(2 * rh / (1 + rh), 0))) if np.isfinite(rh) and rh > -1 else 0.0
        if ceil < MIN_CEIL_LIT:
            drop["unreliable"] += 1; continue
        if q["key"] not in ctx_key:
            ctx_key[q["key"]] = len(ctx_vec); ctx_vec.append(X[:, [col_of[i] for i in q["x"]["ci"]]].mean(1))
        e = e.copy(); e[q["g"]] = np.nan; keep.append((q["x"], e.astype(np.float16), ceil, rh, q["c"], q["kd"], ctx_key[q["key"]], bool(q.get("centred", False))))
    L["shared_control_part_removed"] = int(sum(k[7] for k in keep)); L["passed_knockdown_check"] = len(cand)
    L.update(dropped=drop, kept=len(keep), contexts=len(ctx_vec), cells=len({k[0]["cell"] for k in keep}), genes=len({k[0]["gene"] for k in keep}), studies=len({k[0]["study"] for k in keep}))
    fam = [family(k[0]["cell"]) for k in keep]; fc = {}
    for x in fam:
        fc[x or "other cells"] = fc.get(x or "other cells", 0) + 1
    L["by_cell_family"] = dict(sorted(fc.items(), key=lambda v: -v[1])); L["median_ceiling"] = round(float(np.median([k[2] for k in keep])), 3) if keep else None
    out = dict(E=np.stack([k[1] for k in keep]) if keep else np.zeros((0, G), np.float16), ceil=np.array([k[2] for k in keep], np.float32), rh=np.array([k[3] for k in keep], np.float32),
               tgt_ctrl=np.array([k[4] for k in keep], np.float32), kd=np.array([k[5] for k in keep], np.float32), ctx=np.array([k[6] for k in keep]),
               gene=np.array([k[0]["gene"] for k in keep]), sym=np.array([k[0]["sym"] for k in keep]), cell=np.array([k[0]["cell"] for k in keep]), fam=np.array(fam),
               study=np.array([k[0]["study"] for k in keep]), pid=np.array([k[0]["id"] for k in keep]), cond=np.array([k[0]["cond"] for k in keep]), centred=np.array([k[7] for k in keep]),
               C=np.stack(ctx_vec).astype(np.float16) if ctx_vec else np.zeros((0, G), np.float16), log=np.array(json.dumps(L)))
    np.savez_compressed(f, **out); log("eyes: collected", json.dumps(L)); return out


# ---------------------------------------------------------------- IDENTIFY, LEARN, TEST
def identify(D):
    """what do we already have? for every literature experiment: is the same gene measured in the same cell type in our open screens --
    and where it is, does the literature agree with our screens (better with the same cell type than with another)?"""
    r = D.r; lit = np.nonzero(r["ds"] == D.dsn.index("LIT"))[0]; ours = {}
    for i in np.nonzero((r["kind"] == 0) & (r["ds"] != D.dsn.index("LIT")))[0]:
        ours.setdefault(r["pert"][i], {}).setdefault(r["cellname"][i], i)
    open_cells = sorted({c for v in ours.values() for c in v}); same, other, n_have, n_newgene, n_othercell, n_gene_nowhere = [], [], 0, 0, 0, 0

    def rr(a, b):
        m = np.isfinite(a) & np.isfinite(b); return float(np.corrcoef(a[m], b[m])[0, 1]) if m.sum() > 50 and a[m].std() > 0 and b[m].std() > 0 else np.nan
    for i in lit:
        fam = r["fam"][i]; have = ours.get(r["pert"][i], {})
        if not have:
            n_gene_nowhere += 1
        if fam in open_cells:
            if fam in have:
                n_have += 1; y = D.Y[i].astype(np.float32); same.append(rr(y, D.Y[have[fam]].astype(np.float32)))
                oc = [c for c in have if c != fam]; other.append(float(np.nanmean([rr(y, D.Y[have[c]].astype(np.float32)) for c in oc])) if oc else np.nan)
            else:
                n_newgene += 1
        else:
            n_othercell += 1
    same, other = np.array(same), np.array(other); both = np.isfinite(same) & np.isfinite(other)
    import ai1x as A
    return dict(literature_experiments=int(len(lit)), in_our_cell_types=int(n_have + n_newgene), already_have_gene_and_cell=int(n_have), new_gene_for_a_cell_we_have=int(n_newgene),
                in_cells_we_do_not_have=int(n_othercell), distinct_other_cells=int(len({r["cellname"][i] for i in lit if r["fam"][i] not in open_cells})),
                gene_in_none_of_our_screens=int(n_gene_nowhere),
                agreement=dict(n=int(both.sum()), literature_vs_our_screen_same_cell=A.med(same[both]), literature_vs_our_screens_other_cells=A.med(other[both]),
                               same_minus_other=A.med((same - other)[both]), sign_p=A.sign_p((same - other)[both])))


def load_ref(D, X, name, exclude, models_dir, steps, ev):
    """a phase 4 model (trained without literature), placed into the larger model: its dataset vectors and tokens keep their places"""
    import torch
    import ai1x as A
    m = A.Model(D, X, name, exclude); m.use = m.use & (D.r["ds"] != D.dsn.index("LIT")); m.vmax = D.iv_base; f = os.path.join(models_dir, f"ai1x_{name}.pt")
    try:
        sd = torch.load(f, map_location=X.dev, weights_only=False)["state"]; new = m.net.state_dict(); nds_old = sd["demb.weight"].shape[0] - 1
        for k, v in sd.items():
            if k == "demb.weight":
                new[k][:nds_old] = v[:nds_old]; new[k][-1] = v[-1]
            elif k == "tok.weight":
                assert v.shape[0] == max(D.iv_base, 1), f"token table {v.shape[0]} vs {D.iv_base}"; new[k][:v.shape[0]] = v
            else:
                assert new[k].shape == v.shape, k; new[k] = v
        m.net.load_state_dict(new); m.hist, m.best = [], float("nan"); log(f"{name}: phase 4 model loaded (no literature)"); return m
    except Exception as e:
        log(f"{name}: phase 4 model not usable ({str(e)[:100]}); training a model without literature"); X.lmax = D.lv_base; m.fit(steps, ev); return m


def run(a):
    import torch
    import ai1x as A
    import selfdx as S
    t0 = time.time(); trial = a.step == "trial"; os.makedirs(a.out, exist_ok=True); rng = np.random.default_rng(A.SEED + 11)
    lit = collect(a.bundle, os.path.join(a.out, "lit_cache"), a.limit, a.procs)       # before the GPU is touched (the fetch uses worker processes)
    dev = "cuda" if torch.cuda.is_available() else "cpu"; steps, ev = (40, 20) if trial else (A.MAX_STEPS, A.EVAL_EVERY)
    R = dict(code=a.code, device=dev, trial=trial, eyes=json.loads(str(lit["log"])))
    D = A.Data(a.data, a.bundle, a.mc, a.work, max_rows=60 if trial else None, depmap=not a.no_depmap, lit=lit); X = A.Engine(D, dev); r = D.r
    LIT = D.dsn.index("LIT"); islit = r["ds"] == LIT; R["identify"] = identify(D); log("identify", json.dumps(R["identify"]))
    R["literature_cells_with_depmap_atlas"] = int(sum(1 for k, c in enumerate(D.cfn) if c.startswith("lit:") and D.cell_known[c][1] > 0)); R["literature_contexts"] = int(sum(c.startswith("lit:") for c in D.cfn))
    pk = (r["kind"] == 0) & (r["ceil"] >= A.MIN_CEIL) & ~islit; gp = np.nonzero(pk & (r["split"] == 2) & np.isin(r["cellname"], ["HCT116", "H1"]))[0]; cellrows = {}
    for cell in A.NEW:
        rows = np.nonzero((r["cellname"] == cell) & pk & (r["split"] == 0))[0]; cellrows[cell] = np.sort(rng.choice(rows, 1500, replace=False)) if len(rows) > 1500 else rows
    # without literature: the phase 4 models, exactly as they were
    base = {}; X.lmax = D.lv_base
    M0 = load_ref(D, X, "MAIN", None, a.models, steps, ev); S.pool(M0)
    if len(gp):
        Sx, _ = S.src(M0, gp); base["pert"] = dict(ai=S.share(D, S.pred(M0, gp), gp), usual=S.share(D, Sx[:, 0], gp)); del Sx
    S.free(M0)
    for cell in A.NEW:
        rows = cellrows[cell]
        if len(rows) < 5:
            continue
        m = load_ref(D, X, f"NEW-{cell}", cell, a.models, steps, ev); S.pool(m); Sx, _ = S.src(m, rows, zs=True); car = A.carry_np(m, rows)
        base[cell] = dict(ai=S.share(D, S.pred(m, rows, zs=True), rows), carry=S.share(D, np.where(np.isfinite(car), car, Sx[:, 0]), rows), generic=S.share(D, Sx[:, 0], rows),
                          nearest=S.share(D, A.nearest_np(D, X, rows, cell, car), rows)); S.free(m); del Sx
    R["reference_without_literature"] = {k: {x: A.med(y) for x, y in v.items()} for k, v in base.items()}; log("reference", json.dumps(R["reference_without_literature"]))
    X.lmax = None; R["screens"], R["gates"], R["fit"] = {}, {}, {}

    def save(m, tag):
        torch.save(dict(state=m.net.state_dict(), hist=m.hist, best=m.best, code=a.code), os.path.join(a.out, f"weblearn_{tag}.pt")); R["fit"][tag] = dict(best_val=round(m.best, 4), steps=m.hist[-1]["step"] if m.hist else 0)
    # with the literature learnt
    M = A.Model(D, X, "LIT-MAIN", None).fit(steps, ev); save(M, "MAIN")
    if len(gp):
        S.pool(M); Wl = A.fit_linear(M, rng); Sx, _ = S.src(M, gp); lin = np.stack([Sx[k, 0] + Wl.get(int(r["ds"][i]), np.zeros(A.NS - 1)) @ Sx[k, 1:] for k, i in enumerate(gp)]); del Sx
        wrong = np.full(len(gp), np.nan)
        for k, sub in S.by_ds(D, gp):
            wrong[k] = S.share(D, M.predict(sub, pert_from=np.roll(sub, 1)), sub)
        sh = dict(ai=S.share(D, S.pred(M, gp), gp), no_literature=base["pert"]["ai"], learner_with_literature=S.share(D, lin, gp), usual=base["pert"]["usual"], wrong=wrong)
        R["screens"]["practice switch-offs (HCT116, H1)"] = dict(n=int(len(gp)), share={k: A.med(v) for k, v in sh.items()})
        R["gates"]["L-PERT"] = A.gate([(gp, sh)], ["no_literature", "learner_with_literature", "usual"], ["wrong"])
    lv = np.nonzero(islit & (r["split"] == 1))[0]
    if len(lv) >= 5:                                                       # can the AI predict literature experiments it has not studied? (plain r)
        S.pool(M); Sx, _ = S.src(M, lv); Yl = D.Y[lv].astype(np.float32)
        R["held_out_literature"] = dict(n=int(len(lv)), ai=A.med(A.rowr(S.pred(M, lv), Yl)), usual=A.med(A.rowr(Sx[:, 0], Yl)), same_switch_off_elsewhere=A.med(A.rowr(Sx[:, 0] + Sx[:, 2], Yl))); del Sx
    S.free(M); parts = []
    for cell in A.NEW:
        rows = cellrows[cell]
        if cell not in base:
            continue
        m = A.Model(D, X, f"LIT-NEW-{cell}", cell).fit(steps, ev); save(m, f"NEW-{cell}"); S.pool(m); Sx, _ = S.src(m, rows, zs=True); car = A.carry_np(m, rows); wc = D.cfn.index("cell:" + A.NEW[cell])
        sh = dict(ai=S.share(D, S.pred(m, rows, zs=True), rows), no_literature=base[cell]["ai"], carry=base[cell]["carry"], carry_with_literature=S.share(D, np.where(np.isfinite(car), car, Sx[:, 0]), rows),
                  generic=base[cell]["generic"], nearest=base[cell]["nearest"], wrong=S.share(D, S.pred(m, rows, zs=True, cell_from=wc), rows)); S.free(m); del Sx
        m2 = A.Model(D, X, f"LIT-NEW-{cell}-nofam", cell); m2.use = m2.use & (r["fam"] != cell); m2.fit(steps, ev); S.pool(m2); sh["without_own_cell_literature"] = S.share(D, S.pred(m2, rows, zs=True), rows); S.free(m2)
        R["screens"][f"never-seen {cell}"] = dict(n=int(len(rows)), share={k: A.med(v) for k, v in sh.items()}, own_cell_literature=int((islit & (r["fam"] == cell)).sum()))
        R["gates"][f"info-L-CELL-{cell}"] = A.gate([(rows, sh)], ["no_literature", "carry", "carry_with_literature", "generic", "nearest"], ["wrong"]); parts.append((rows, sh)); log(cell, json.dumps(R["screens"][f"never-seen {cell}"]))
    R["gates"]["L-CELL"] = A.gate(parts, ["no_literature", "carry", "carry_with_literature", "generic", "nearest"], ["wrong"])
    R["gates"]["info-own-cell-literature"] = A.gate(parts, ["without_own_cell_literature"], [])
    R["seconds"] = round(time.time() - t0); R["report"] = report(R)
    f = os.path.join(a.out, "weblearn.json" if not trial else "weblearn_trial.json"); json.dump(R, open(f, "w"), indent=1, default=float)
    print("\n" + "\n".join(R["report"])); print("\nsaved:", f); return R


def report(R):
    e, i = R["eyes"], R["identify"]; ag = i["agreement"]
    L = ["THE EYES: IDENTIFY WHAT WE HAVE, LEARN WHAT WE DON'T (practice data; share of a repeat; the gates ask for +0.05)",
         f"FOUND: {e['atlas_experiments']} published human switch-off experiments; {e['single_gene_KD_KO_with_all_samples_in_archive']} single-gene knockdowns / knockouts with full data in the archive",
         f"CHECKED: kept {e['kept']} (dropped: gene not among our read-outs {e['dropped']['target_not_measured']}, switched-off gene did not go down {e['dropped']['target_not_down']}, "
         f"unreliable {e['dropped']['unreliable']}); {e['genes']} genes, {e['cells']} cell lines / tissues, {e['studies']} studies; shared control part removed in {e.get('shared_control_part_removed')}",
         "  by cell: " + ", ".join(f"{k} {v}" for k, v in list(e["by_cell_family"].items())[:10]),
         f"IDENTIFIED: {i['already_have_gene_and_cell']} we already have (same gene, same cell type); {i['new_gene_for_a_cell_we_have']} are a new gene for a cell type we have; "
         f"{i['in_cells_we_do_not_have']} are in {i['distinct_other_cells']} cells we do not have; {i['gene_in_none_of_our_screens']} are genes in none of our screens",
         f"  does the literature agree with our screens ({ag['n']} overlaps)? same cell type r {ag['literature_vs_our_screen_same_cell']}, other cell types r {ag['literature_vs_our_screens_other_cells']} "
         f"(difference {ag['same_minus_other']}, p {ag['sign_p']})"]
    h = R.get("held_out_literature")
    if h:
        L.append(f"Held-out literature experiments ({h['n']}; plain r): AI {h['ai']}, usual {h['usual']}, same switch-off elsewhere {h['same_switch_off_elsewhere']}")
    for name, s in R.get("screens", {}).items():
        L.append(f"{name} ({s['n']}): " + ", ".join(f"{k} {v}" for k, v in s["share"].items()))
    for k, g in R.get("gates", {}).items():
        if k in ("L-PERT", "L-CELL"):
            L.append(f"{k}: {g.get('verdict')} -- AI + literature {g.get('share', {}).get('ai')}, best other ({g.get('best_baseline')}) {g.get('share', {}).get(g.get('best_baseline'))}, "
                     f"paired gain {g.get('median_gain')} (p {g.get('sign_p')}); controls " + json.dumps({c: (v['median_gain'], v['sign_p']) for c, v in g.get('controls', {}).items()}))
        if k == "info-own-cell-literature" and g.get("n"):
            L.append(f"what the literature about the cell's own kind adds: paired gain {g.get('median_gain')} (p {g.get('sign_p')})")
    return L


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("step", choices=["collect", "run", "trial"]); ap.add_argument("--data"); ap.add_argument("--models"); ap.add_argument("--out", required=True)
    ap.add_argument("--bundle", required=True); ap.add_argument("--mc"); ap.add_argument("--work", default="/content/ai1x_work"); ap.add_argument("--code", default="")
    ap.add_argument("--no-depmap", action="store_true"); ap.add_argument("--limit", type=int); ap.add_argument("--procs", type=int, default=16); a = ap.parse_args()
    if a.step == "collect":
        z = collect(a.bundle, os.path.join(a.out, "lit_cache"), a.limit, a.procs); print(json.dumps(json.loads(str(z["log"])), indent=1)); return
    run(a)


if __name__ == "__main__":
    main()

"""CELLBRAIN DATA -- plan phase 2: the perturbation data at full size, pulled in Colab and kept on the user's Google Drive.

Asked by the user: "make a plan of action" ... "follow the plan and build it" (rem/atlas/PLAN_SIGNAL.md).

SOURCES (both downloaded here, never stored in git; only the data card -- counts and ceilings -- comes back):
  screens  12 single-cell CRISPRi screens in 8 cell types, processed with one pipeline (crispyx 0.1.4): figshare 34002315,
           CC BY-NC-SA 4.0 (non-commercial; derived matrices stay on the user's Drive). Per screen: the effect of every switch-off on
           every gene (perturbed minus matched control, log1p scale) with its standard error, and five random 50:50 splits of the
           cells (split halves). Only the needed datasets are read from inside the zip archives by HTTP range requests.
  tahoe    Tahoe-100M pseudobulk differential expression (Hugging Face tahoebio/Tahoe-100M, revision 349e2a55, CC0): about 65,000
           cell line x drug x dose x plate units, log2 fold change and its standard error per gene; drug and cell-line metadata.

WHAT IS KEPT: the brain's 8,248 measured genes (columns, NaN where a dataset did not measure the gene), float16.
  screens/<ds>.npz           OPEN switch-offs: pert, target (Ensembl), chrom, E (effect), SE, rh (split-half r per seed, target gene
                             left out), ceiling = sqrt(2 rh / (1 + rh)) (Spearman-Brown: how well a full repeat would agree),
                             tgt_ctrl / tgt_effect / kd_frac (the target's control level and how far it was knocked down)
  screens/<ds>__sealed.npz   SEALED switch-offs, same fields (opened only after the claims of the final test are declared)
  screens/<ds>__ctrl.npz     the screen's unperturbed (control) profile: an input, never an outcome
  tahoe/part_NNN.npz         OPEN drug units: line, DepMap id, drug, dose, plate, cells, lfc, se, rse (standard-error reliability)
  tahoe/part_NNN__sealed.npz SEALED drug units
  tahoe/meta.npz             drug table (targets, mechanism, SMILES) and cell-line table (organ, driver mutations)
  data_card.json             counts, ceilings and units with signal per dataset (OPEN only; sealed parts: counts only)

SEALING RULES (written down before any of these data were read; ledger SEAL-1):
  cells    two whole cell types never used before are sealed: iPSC (Feng-gwsf, Feng-gwsnf, Feng-ts, Nourreddine-GW-ipsc) and, of the
           two Huang X-Atlas cell types, the one with the smaller sha256('cellbrain-seal1:' + name) (HEK293T); HCT116 is open. H1 is
           not new (VCC was used), K562 / RPE1 / Jurkat / HepG2 are not new.
  perts    in the open screens of cell types not used before (Huang-HCT116, Pan-GW-hESC, VCC): switch-offs whose target gene lies on an
           even autosome; VCC targets exported before (BR10 / CL10) stay open. The four old cell types are open throughout (their even
           chromosomes were the old test set, looked at five times: now practice data).
  drugs    Tahoe units whose drug is in the old EXAM half (sha256('drug:' + drug key) even, the CellGemma rule) AND whose cell line has
           sha256('cellbrain-seal1:line:' + Cellosaurus id) even, except the (drug, line) pairs of the 150 units exported before.
  The control profile of a sealed cell type may be used as an input (it is the cell's state before any switch-off).

Run (Colab):  python3 pull.py screens --bundle xdata_bundle.npz --out /content/drive/MyDrive/cellbrain_data
              python3 pull.py tahoe   --bundle xdata_bundle.npz --out /content/drive/MyDrive/cellbrain_data
              python3 pull.py card    --bundle xdata_bundle.npz --out /content/drive/MyDrive/cellbrain_data
Every step is resumable: finished screens / parts are skipped when run again.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import sys
import time
import urllib.request
import zlib
from concurrent.futures import ThreadPoolExecutor

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import remote  # noqa: E402

FIGSHARE = "https://api.figshare.com/v2/articles/34002315"
TAHOE = "https://huggingface.co/datasets/tahoebio/Tahoe-100M/resolve/349e2a55f5538a3e73b32a06c6bdd8e9e87011e8/"
TAHOE_N = 1026
#            file prefix              cell type  lab            kind          split archives per seed
SCREENS = [("Replogle-GW-k562", "K562", "Replogle", "genome-wide", False),
           ("Replogle-E-k562", "K562", "Replogle", "essential", False),
           ("Replogle-E-rpe1", "RPE1", "Replogle", "essential", False),
           ("Nadig-JURKAT", "Jurkat", "Nadig", "essential", False),
           ("Nadig-HEPG2", "HepG2", "Nadig", "essential", False),
           ("Huang-HCT116", "HCT116", "Huang", "genome-wide", True),
           ("Huang-HEK293T", "HEK293T", "Huang", "genome-wide", True),
           ("Feng-gwsf", "iPSC", "Feng", "genome-wide", False),
           ("Feng-gwsnf", "iPSC", "Feng", "genome-wide", False),
           ("Feng-ts", "iPSC", "Feng", "selected", False),
           ("Pan-GW-hESC", "H1", "Pan", "selected", False),
           ("VCC", "H1", "Roohani", "selected", False),
           ("Nourreddine-GW-ipsc", "iPSC", "Nourreddine", "genome-wide", True)]
OLD_CELLS = {"K562", "RPE1", "Jurkat", "HepG2"}
MIN_CEIL = 0.45  # signal threshold, fixed in phase 1 (yardstick.py)


def H(s):
    return int(hashlib.sha256(s.encode()).hexdigest(), 16)


def hbit(s):
    return H(s) % 2


def drug_key(name):
    return re.sub(r"[^a-z0-9]", "", str(name).lower())


SEALED_CELLS = {"iPSC", min(("HCT116", "HEK293T"), key=lambda c: hashlib.sha256(f"cellbrain-seal1:{c}".encode()).hexdigest())}


def log(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


# ---------------------------------------------------------------- genes
class Genes:
    def __init__(self, B):
        self.sym = dict(zip(B["hgnc_sym_k"].astype(str), B["hgnc_sym_v"].astype(str)))
        self.ali = dict(zip(B["hgnc_ali_k"].astype(str), B["hgnc_ali_v"].astype(str)))
        self.meas = B["measured"].astype(str); self.mi = {e: i for i, e in enumerate(self.meas)}
        self.chrom = dict(zip(B["chrom_gene"].astype(str), B["chrom"].astype(str)))
        self.vcc_exported = set(B["vcc_exported"].astype(str)); self.tahoe_exported = set(B["tahoe_exported"].astype(str))

    def ens(self, s, extra=None):
        s = str(s).strip()
        if s.startswith("ENSG"):
            return s.split(".")[0]
        for k in (s, s.upper()):
            e = (extra or {}).get(k) or self.sym.get(k) or self.ali.get(k)
            if e:
                return e
        return ""

    def target(self, label):
        e = self.ens(label)
        if not e and "_" in str(label):
            e = self.ens(str(label).split("_")[0])
        return e

    def cols(self, names, extra=None):
        """names of a table's genes -> (src positions, dst positions in the 8,248) one-to-one; an approved symbol wins over an alias."""
        taken, used, src, dst = set(), set(), [], []
        for strict in (True, False):
            for j, n in enumerate(names):
                n = str(n).strip()
                e = (n.split(".")[0] if n.startswith("ENSG") else (extra or {}).get(n) or self.sym.get(n)) if strict else self.ali.get(n)
                if e and e in self.mi and self.mi[e] not in taken and j not in used:
                    taken.add(self.mi[e]); used.add(j); src.append(j); dst.append(self.mi[e])
        o = np.argsort(src); return np.array(src)[o], np.array(dst)[o]


def autosome_even(ch):
    return ch.isdigit() and int(ch) % 2 == 0


# ---------------------------------------------------------------- remote h5ad inside a zip
def h5_strings(g, name=None):
    import h5py
    name = name or g.attrs.get("_index", "_index")
    name = name.decode() if isinstance(name, bytes) else str(name)
    o = g[name]
    if isinstance(o, h5py.Group):
        cats = np.array([c.decode() if isinstance(c, bytes) else str(c) for c in o["categories"][()]], dtype=object); codes = o["codes"][()]
        return np.where(codes >= 0, cats[np.maximum(codes, 0)], "")
    v = o.asstr()[()] if h5py.check_string_dtype(o.dtype) else o[()]
    return np.array([x.decode() if isinstance(x, bytes) else str(x) for x in v], dtype=object)


class RemoteH5:
    def __init__(self, url, off, size):
        import h5py
        self.url, self.off = url, off; self.rf = remote.RangeFile(url, off, size, block=1 << 20, keep=256); self.h = h5py.File(self.rf, "r")

    def close(self):
        self.h.close()

    def rows(self, path, src, tcol=None, threads=16, limit=None, label=""):
        """dense row-chunked matrix -> float32 [rows x len(src)] (columns src), and the value at column tcol[p] of each row p.
        Chunks are fetched by exact byte ranges in parallel and decoded here (deflate + byte shuffle, the only filters used)."""
        d = self.h[path]; P, G = d.shape; cr, cc = d.chunks; dt = d.dtype; pl = d.id.get_create_plist()
        filt = [pl.get_filter(i)[0] for i in range(pl.get_nfilters())]; assert set(filt) <= {1, 2}, f"unexpected HDF5 filters {filt}"
        info = []
        if hasattr(d.id, "chunk_iter"):
            d.id.chunk_iter(lambda s: info.append((tuple(s.chunk_offset), s.byte_offset, s.size, s.filter_mask)))
        else:
            for i in range(d.id.get_num_chunks()):
                s = d.id.get_chunk_info(i); info.append((tuple(s.chunk_offset), s.byte_offset, s.size, s.filter_mask))
        n = P if limit is None else min(P, limit); info = [x for x in info if x[0][0] < n]
        out = np.full((n, len(src)), np.nan, np.float32); tv = np.full(n, np.nan, np.float32); src = np.asarray(src)
        tcol = np.full(n, -1) if tcol is None else np.asarray(tcol)[:n]; t0 = time.time(); done = [0, 0]

        def job(x):
            (r0, c0), bo, sz, fm = x
            b = remote.get_range(self.url, self.off + bo, self.off + bo + sz - 1); got = len(b)
            for k in reversed(range(len(filt))):
                if fm & (1 << k):
                    continue
                b = zlib.decompress(b) if filt[k] == 1 else np.frombuffer(b, np.uint8).reshape(dt.itemsize, -1).T.tobytes()
            a = np.frombuffer(b, dt).reshape(cr, cc); nr = min(cr, n - r0)
            sel = (src >= c0) & (src < c0 + cc)
            if sel.any():
                out[r0:r0 + nr, sel] = a[:nr, src[sel] - c0]
            tc = tcol[r0:r0 + nr]; ok = (tc >= c0) & (tc < c0 + cc)
            if ok.any():
                rr = np.nonzero(ok)[0]; tv[r0 + rr] = a[rr, tc[ok] - c0]
            done[0] += 1; done[1] += got
            if done[0] % max(1, len(info) // 10) == 0:
                log(f"  {label} {path}: {done[0]}/{len(info)} chunks, {done[1] / 1e9:.2f} GB, {done[1] / 1e6 / max(time.time() - t0, 1e-6):.0f} MB/s")

        with ThreadPoolExecutor(threads) as ex:
            list(ex.map(job, info))
        return out, tv


def figshare_files():
    with urllib.request.urlopen(FIGSHARE, timeout=60) as r:
        d = json.load(r)
    return {f["name"]: f for f in d["files"]}


def open_member(url, suffix):
    m = remote.members(url); hit = [(k, v) for k, v in m.items() if k.endswith(suffix)]
    assert len(hit) == 1, f"{suffix}: {list(m)}"; k, (off, sz) = hit[0]; return RemoteH5(url, off, sz), k


def row_r(a, b, block=2000):
    out = np.full(len(a), np.nan, np.float32)
    for i in range(0, len(a), block):
        x, y = a[i:i + block], b[i:i + block]; m = np.isfinite(x) & np.isfinite(y); n = m.sum(1)
        x = np.where(m, x, 0.0); y = np.where(m, y, 0.0); mx = x.sum(1) / np.maximum(n, 1); my = y.sum(1) / np.maximum(n, 1)
        x = np.where(m, x - mx[:, None], 0.0); y = np.where(m, y - my[:, None], 0.0)
        den = np.sqrt((x * x).sum(1) * (y * y).sum(1)); out[i:i + block] = np.where((n >= 20) & (den > 0), (x * y).sum(1) / np.where(den > 0, den, 1), np.nan)
    return out


# ---------------------------------------------------------------- screens
def screen_part(ds, cell, ch, tgt, G):
    if cell in SEALED_CELLS:
        return "SEALED_CELL"
    if cell in OLD_CELLS or (ds == "VCC" and tgt in G.vcc_exported):
        return "OPEN"
    return "SEALED_PERT" if autosome_even(ch) else "OPEN"


def do_screen(ds, cell, lab, kind, per_seed, G, out, files, limit=None, seeds=None):
    od = os.path.join(out, "screens"); os.makedirs(od, exist_ok=True); done = os.path.join(od, f"{ds}.done.json")
    if os.path.exists(done) and limit is None:
        log(ds, "already done"); return json.load(open(done))
    t0 = time.time(); log(ds, cell, "-- effects")
    Hf, name = open_member(files[f"effect_{ds}.zip"]["download_url"], "_moments.h5ad")
    pert = h5_strings(Hf.h["obs"]); var = h5_strings(Hf.h["var"]); ctrl_all = Hf.h["uns/control_profile"][()].astype(np.float32)
    src, dst = G.cols(var); vpos = {}
    for j, n in enumerate(var):
        e = G.ens(n)
        if e and e not in vpos:
            vpos[e] = j
    tgt = np.array([G.target(p) for p in pert], dtype=object); tcol = np.array([vpos.get(e, -1) for e in tgt])
    X, tx = Hf.rows("X", src, tcol, limit=limit, label=ds); S, _ = Hf.rows("layers/effect_se", src, limit=limit, label=ds); Hf.close()
    n = len(X); pert, tgt, tcol = pert[:n], tgt[:n], tcol[:n]; NG = len(G.meas)
    E = np.full((n, NG), np.nan, np.float16); E[:, dst] = X.astype(np.float16); SE = np.full((n, NG), np.nan, np.float16); SE[:, dst] = S.astype(np.float16)
    del S
    present = np.zeros(NG, bool); present[dst] = True
    tc = np.where(tcol >= 0, ctrl_all[np.maximum(tcol, 0)], np.nan).astype(np.float32)
    with np.errstate(invalid="ignore", divide="ignore"):
        kd = np.where(tc > 0, 1 - np.expm1(np.maximum(tc + tx, 0)) / np.expm1(tc), np.nan).astype(np.float32)
    tdst = np.array([G.mi.get(e, -1) for e in tgt]); pos_in_src = {d: k for k, d in enumerate(dst)}; tsrc = np.array([pos_in_src.get(d, -1) for d in tdst])
    seeds = seeds if seeds is not None else ((0,) if per_seed else (0, 1))
    rh = np.full((n, len(seeds)), np.nan, np.float32)
    for si, s in enumerate(seeds):
        url = files[f"split_{ds}_seed{s}.zip" if per_seed else f"split_{ds}.zip"]["download_url"]; halves = []
        for h in (0, 1):
            log(ds, f"-- split seed {s} half {h}")
            Hh, _ = open_member(url, f"_seed{s}_half{h}_moments.h5ad"); ph = h5_strings(Hh.h["obs"])
            Y, _ = Hh.rows("X", src, limit=limit, label=f"{ds} s{s}h{h}"); Hh.close()
            ix = {p: k for k, p in enumerate(ph[:len(Y)])}; take = np.array([ix.get(p, -1) for p in pert])
            Z = np.full((n, len(src)), np.nan, np.float32); ok = take >= 0; Z[ok] = Y[take[ok]]; del Y
            rr = np.nonzero(tsrc >= 0)[0]; Z[rr, tsrc[rr]] = np.nan; halves.append(Z)
        rh[:, si] = row_r(halves[0], halves[1]); del halves
    with np.errstate(invalid="ignore"):
        z = np.nanmean(np.arctanh(np.clip(rh, -0.999, 0.999)), 1); r1 = np.tanh(z); Rf = 2 * r1 / (1 + r1)
    ceil = np.sqrt(np.clip(Rf, 0, 1)).astype(np.float32); ceil[~np.isfinite(r1)] = np.nan
    ch = np.array([G.chrom.get(e, "") for e in tgt], dtype=object); part = np.array([screen_part(ds, cell, c, e, G) for c, e in zip(ch, tgt)], dtype=object)
    valid = (tc >= 0.08) & (kd >= 0.10)
    sfx = "" if limit is None else "__trial"
    for p_open, tag in ((True, ""), (False, "__sealed")):
        m = (part == "OPEN") if p_open else (part != "OPEN")
        if m.any():
            np.savez_compressed(os.path.join(od, f"{ds}{tag}{sfx}.npz"), pert=pert[m].astype(str), target=tgt[m].astype(str), chrom=ch[m].astype(str), part=part[m].astype(str),
                                E=E[m], SE=SE[m], rh=rh[m], ceiling=ceil[m], tgt_ctrl=tc[m], tgt_effect=tx[m], kd_frac=kd[m], present=present, seeds=np.array(seeds))
    ctrl = np.full(NG, np.nan, np.float32); ctrl[dst] = ctrl_all[src]
    np.savez_compressed(os.path.join(od, f"{ds}__ctrl{sfx}.npz"), ctrl=ctrl, ctrl_all=ctrl_all, ctrl_all_genes=var.astype(str), present=present)
    op = part == "OPEN"; c_op = ceil[op & valid]
    info = dict(ds=ds, cell=cell, lab=lab, kind=kind, sealed_cell=cell in SEALED_CELLS, genes_read=int(len(src)), perturbations=int(n),
                target_mapped=int((tgt != "").sum()), seeds=list(seeds), seconds=round(time.time() - t0),
                open=dict(n=int(op.sum()), valid_knockdown=int((op & valid).sum()), median_ceiling=_f(np.nanmedian(c_op)) if c_op.size else None,
                          with_signal=int((c_op >= MIN_CEIL).sum()), share_with_signal=_f((c_op >= MIN_CEIL).mean()) if c_op.size else None,
                          median_split_half_r=_f(np.nanmedian(rh[op & valid])) if (op & valid).any() else None),
                sealed=dict(n=int((~op).sum()), valid_knockdown=int((~op & valid).sum()), kinds=sorted(set(part[~op].tolist()))))
    if limit is None:
        json.dump(info, open(done, "w"), indent=1)
    log(ds, "done", json.dumps(info)); return info


def _f(x):
    return None if x is None or not np.isfinite(x) else round(float(x), 4)


def screens(B, out, only=None, limit=None):
    G = Genes(B); files = figshare_files(); res = {}
    for ds, cell, lab, kind, per_seed in SCREENS:
        if only and ds not in only:
            continue
        res[ds] = do_screen(ds, cell, lab, kind, per_seed, G, out, files, limit=limit)
    return res


# ---------------------------------------------------------------- tahoe
def fetch(url, path, tries=6):
    for k in range(tries):
        try:
            with urllib.request.urlopen(url, timeout=300) as r, open(path + ".part", "wb") as f:
                n = int(r.headers.get("Content-Length", 0)); got = 0
                while True:
                    b = r.read(8 << 20)
                    if not b:
                        break
                    f.write(b); got += len(b)
            if n and got != n:
                raise IOError(f"{got} of {n} bytes")
            os.replace(path + ".part", path); return path
        except Exception:
            if k == tries - 1:
                raise
            time.sleep(3 * 2 ** k)


def tahoe_meta(G, out, work):
    import pandas as pd
    od = os.path.join(out, "tahoe"); os.makedirs(od, exist_ok=True); f = os.path.join(od, "meta.npz")
    gm = pd.read_parquet(fetch(TAHOE + "metadata/gene_metadata.parquet", os.path.join(work, "gene.parquet")))
    extra = dict(zip(gm.gene_symbol.astype(str), gm.ensembl_id.astype(str).str.split(".").str[0]))
    if not os.path.exists(f):
        dm = pd.read_parquet(fetch(TAHOE + "metadata/drug_metadata.parquet", os.path.join(work, "drug.parquet")))
        cm = pd.read_parquet(fetch(TAHOE + "metadata/cell_line_metadata.parquet", os.path.join(work, "cell.parquet")))
        def tg(x):
            if isinstance(x, str):
                return json.dumps([t.strip() for t in x.split(",") if t.strip()])
            if x is None or isinstance(x, float):
                return "[]"
            return json.dumps([str(t) for t in x])
        S = lambda col: np.array([str(x) for x in col], dtype=str)
        np.savez_compressed(f, drug=S(dm.drug), drug_key=S(drug_key(d) for d in dm.drug), targets=S(tg(x) for x in dm.targets), moa_broad=S(dm["moa-broad"]),
                            moa_fine=S(dm["moa-fine"]), smiles=S(dm.canonical_smiles), pubchem=S(dm.pubchem_cid), approved=S(dm["human-approved"]),
                            **{"line_" + c: S(cm[c]) for c in cm.columns})
    return extra


def tahoe_file(path, col_of, NG):
    import pyarrow.compute as pc
    import pyarrow.parquet as pq
    cols = ["gene_name", "log2FoldChange", "lfcSE", "plate", "n_cells_trt", "n_cells_ctrl", "Cell_ID_Cellosaur", "Cell_ID_DepMap", "drug", "concentration", "concentration_unit"]
    t = pq.read_table(path, columns=cols)

    def codes(c):
        d = pc.dictionary_encode(t.column(c)).combine_chunks(); return d.indices.to_numpy(zero_copy_only=False), np.array(d.dictionary.to_pylist(), dtype=object)
    gi, gd = codes("gene_name"); li, ld = codes("Cell_ID_Cellosaur"); di, dd = codes("drug"); pi, pd_ = codes("plate"); ui, ud = codes("concentration_unit")
    conc = t.column("concentration").to_numpy().astype(np.float64); dep_i, dep_d = codes("Cell_ID_DepMap")
    cu, ci = np.unique(conc, return_inverse=True)
    key = ((li.astype(np.int64) * len(dd) + di) * len(cu) + ci) * len(pd_) + pi
    uk, first, inv = np.unique(key, return_index=True, return_inverse=True); U = len(uk)
    cmap = np.array([col_of.get(str(g), -1) for g in gd]); col = cmap[gi]; m = col >= 0
    lfc = t.column("log2FoldChange").to_numpy(zero_copy_only=False).astype(np.float32); se = t.column("lfcSE").to_numpy(zero_copy_only=False).astype(np.float32)
    L = np.full((U, NG), np.nan, np.float32); S = np.full((U, NG), np.nan, np.float32); L[inv[m], col[m]] = lfc[m]; S[inv[m], col[m]] = se[m]
    ok = np.isfinite(L) & np.isfinite(S); n = ok.sum(1)
    with np.errstate(invalid="ignore", divide="ignore"):
        Lz = np.where(ok, L, 0.0); mu = Lz.sum(1) / np.maximum(n, 1); var = (np.where(ok, (L - mu[:, None]) ** 2, 0.0)).sum(1) / np.maximum(n - 1, 1)
        rse = np.where(n >= 50, 1 - (np.where(ok, S ** 2, 0.0).sum(1) / np.maximum(n, 1)) / var, np.nan)
    ntrt = t.column("n_cells_trt").to_numpy()[first]; nctl = t.column("n_cells_ctrl").to_numpy()[first]
    return dict(line=ld[li[first]].astype(str), depmap=dep_d[dep_i[first]].astype(str), drug=dd[di[first]].astype(str), conc=conc[first], unit=ud[ui[first]].astype(str),
                plate=pd_[pi[first]].astype(str), n_trt=ntrt.astype(np.int32), n_ctrl=nctl.astype(np.int32), rse=rse.astype(np.float32), n_genes=n.astype(np.int32),
                lfc=L.astype(np.float16), se=S.astype(np.float16))


def tahoe_part(u, G):
    sealed = np.array([hbit("drug:" + drug_key(d)) == 0 and hbit("cellbrain-seal1:line:" + l) == 0 and f"{drug_key(d)}|{l}" not in G.tahoe_exported
                       for d, l in zip(u["drug"], u["line"])])
    return sealed


def tahoe(B, out, start=0, stop=TAHOE_N, group=40, work="/content/tahoe_tmp", ahead=6):
    G = Genes(B); os.makedirs(work, exist_ok=True); od = os.path.join(out, "tahoe"); os.makedirs(od, exist_ok=True)
    extra = tahoe_meta(G, out, work); NG = len(G.meas)
    col_of = {}
    for s, e in extra.items():
        if e in G.mi and s not in col_of:
            col_of[s] = G.mi[e]
    for s in list(G.sym) + list(G.ali):
        e = G.sym.get(s) or G.ali.get(s)
        if e in G.mi and s not in col_of and s not in extra:
            col_of[s] = G.mi[e]
    groups = [(a, min(a + group, stop)) for a in range(start - start % group, stop, group)]; t0 = time.time()
    for gi_, (a, b) in enumerate(groups):
        tag = f"part_{a // group:03d}"
        if os.path.exists(os.path.join(od, tag + ".json")):
            log(tag, "already done"); continue
        names = [f"metadata/pseudobulk_differential_expression/train-{k:05d}-of-{TAHOE_N:05d}.parquet" for k in range(max(a, start), b)]
        acc = []
        with ThreadPoolExecutor(ahead) as ex:
            futs = [ex.submit(fetch, TAHOE + nm, os.path.join(work, os.path.basename(nm))) for nm in names]
            for nm, fu in zip(names, futs):
                p = fu.result(); acc.append(tahoe_file(p, col_of, NG)); os.remove(p)
        u = {k: np.concatenate([x[k] for x in acc]) for k in acc[0]}; del acc
        sealed = tahoe_part(u, G)
        for m, sfx in ((~sealed, ""), (sealed, "__sealed")):
            if m.any():
                np.savez_compressed(os.path.join(od, tag + sfx + ".npz"), **{k: v[m] for k, v in u.items()})
        info = dict(files=[a, b], units=int(len(sealed)), open=int((~sealed).sum()), sealed=int(sealed.sum()))
        json.dump(info, open(os.path.join(od, tag + ".json"), "w"))
        el = time.time() - t0; left = el / (gi_ + 1) * (len(groups) - gi_ - 1)
        log(f"tahoe {tag}: files {a}-{b - 1}, {info['units']} units ({info['sealed']} sealed); {el / 60:.0f} min so far, about {left / 60:.0f} min left")


# ---------------------------------------------------------------- card
def iso_fit(x, y):
    from sklearn.isotonic import IsotonicRegression
    m = np.isfinite(x) & np.isfinite(y); f = IsotonicRegression(increasing=True, out_of_bounds="clip", y_min=0.0, y_max=1.0).fit(x[m], y[m]); return f


def card(B, out):
    from scipy.stats import spearmanr
    G = Genes(B); C = dict(made=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), min_ceiling=MIN_CEIL, sealed_cell_types=sorted(SEALED_CELLS), screens={}, tahoe={})
    od = os.path.join(out, "screens")
    for ds, cell, *_ in SCREENS:
        f = os.path.join(od, f"{ds}.done.json"); C["screens"][ds] = json.load(open(f)) if os.path.exists(f) else "not done"
    cells = {}
    for ds, v in C["screens"].items():
        if isinstance(v, dict):
            c = cells.setdefault(v["cell"], dict(screens=0, open=0, open_with_signal=0, sealed=0)); c["screens"] += 1
            c["open"] += v["open"]["valid_knockdown"]; c["open_with_signal"] += v["open"]["with_signal"]; c["sealed"] += v["sealed"]["valid_knockdown"]
    C["by_cell_type"] = cells
    td = os.path.join(out, "tahoe"); parts = sorted(f for f in os.listdir(td) if re.match(r"part_\d+\.npz$", f)) if os.path.isdir(td) else []
    if parts:
        keys = ("line", "drug", "conc", "plate", "n_trt", "rse"); M = {k: [] for k in keys}; where = []
        for f in parts:
            z = np.load(os.path.join(td, f))
            for k in keys:
                M[k].append(z[k])
            where += [(f, i) for i in range(len(z["line"]))]
        M = {k: np.concatenate(v) for k, v in M.items()}
        grp = {}
        for i, (l, d, c, p) in enumerate(zip(M["line"], M["drug"], M["conc"], M["plate"])):
            grp.setdefault((l, d, float(c)), []).append(i)
        pairs = [v[:2] for v in grp.values() if len(v) >= 2 and M["plate"][v[0]] != M["plate"][v[1]]]
        need = sorted({i for p in pairs for i in p}); vec = {}
        byfile = {}
        for i in need:
            byfile.setdefault(where[i][0], []).append(i)
        for f, ids in byfile.items():
            z = np.load(os.path.join(td, f))["lfc"]
            for i in ids:
                vec[i] = z[where[i][1]].astype(np.float32)
        rr, xs = [], []
        for a, b in pairs:
            x, y = vec[a], vec[b]; m = np.isfinite(x) & np.isfinite(y)
            if m.sum() >= 50:
                rr += [np.corrcoef(x[m], y[m])[0, 1]] * 2; xs += [M["rse"][a], M["rse"][b]]
        rr, xs = np.array(rr), np.array(xs)
        if len(rr) >= 50:
            f = iso_fit(xs, rr); Rc = f.predict(np.nan_to_num(M["rse"], nan=-1.0)); calib = dict(pairs=len(rr) // 2, spearman_rse_vs_repeat=_f(spearmanr(xs, rr, nan_policy="omit")[0]),
                                                                                                 median_repeat_r=_f(np.median(rr)), knots_x=[float(v) for v in f.X_thresholds_], knots_y=[float(v) for v in f.y_thresholds_])
        else:
            Rc = np.clip(M["rse"], 0, 1); calib = dict(pairs=len(rr) // 2, note="too few repeats: standard-error reliability used uncalibrated")
        Rc[~np.isfinite(M["rse"])] = np.nan; ceil = np.sqrt(np.clip(Rc, 0, 1)); good = M["n_trt"] >= 20
        np.savez_compressed(os.path.join(td, "ceilings.npz"), part_file=np.array([w[0] for w in where]), row=np.array([w[1] for w in where]), ceiling=ceil.astype(np.float32))
        sealed_n = sum(json.load(open(os.path.join(td, f)))["sealed"] for f in os.listdir(td) if f.endswith(".json"))
        C["tahoe"] = dict(parts=len(parts), open_units=int(len(ceil)), units_with_20_cells=int(good.sum()), lines=int(len(set(M["line"]))), drugs=int(len(set(M["drug"]))),
                          doses=sorted({float(c) for c in M["conc"]}), plates=sorted(set(M["plate"].tolist())), repeat_calibration=calib,
                          median_ceiling=_f(np.nanmedian(ceil[good])), with_signal=int((ceil[good] >= MIN_CEIL).sum()), share_with_signal=_f(np.nanmean(ceil[good] >= MIN_CEIL)),
                          sealed_units=int(sealed_n))
    json.dump(C, open(os.path.join(out, "data_card.json"), "w"), indent=1)
    print("\nDATA CARD (open parts; sealed parts: counts only)")
    print(f"{'screen':22s} {'cell':8s} {'switch-offs':>11s} {'valid':>6s} {'ceiling':>8s} {'signal':>7s} {'sealed':>7s}")
    for ds, v in C["screens"].items():
        if isinstance(v, dict):
            o = v["open"]; print(f"{ds:22s} {v['cell']:8s} {v['perturbations']:11d} {o['valid_knockdown']:6d} {str(o['median_ceiling']):>8s} {o['with_signal']:7d} {v['sealed']['valid_knockdown']:7d}")
        else:
            print(f"{ds:22s} {v}")
    if C["tahoe"]:
        t = C["tahoe"]; print(f"\nTahoe: {t['open_units']} open units ({t['units_with_20_cells']} with >= 20 cells), {t['lines']} lines, {t['drugs']} drugs; median ceiling "
                              f"{t['median_ceiling']}, {t['with_signal']} with signal; {t['sealed_units']} sealed; repeats {t['repeat_calibration'].get('pairs')}")
    return C


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("step", choices=["screens", "tahoe", "card"]); ap.add_argument("--bundle", required=True); ap.add_argument("--out", required=True)
    ap.add_argument("--only", nargs="*"); ap.add_argument("--limit", type=int); ap.add_argument("--start", type=int, default=0); ap.add_argument("--stop", type=int, default=TAHOE_N)
    ap.add_argument("--work", default="/content/tahoe_tmp")
    a = ap.parse_args(); B = np.load(a.bundle); os.makedirs(a.out, exist_ok=True)
    log("sealed cell types:", sorted(SEALED_CELLS))
    if a.step == "screens":
        screens(B, a.out, a.only, a.limit)
    elif a.step == "tahoe":
        tahoe(B, a.out, a.start, a.stop, work=a.work)
    else:
        card(B, a.out)


if __name__ == "__main__":
    main()

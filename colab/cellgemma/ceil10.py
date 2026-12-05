"""CG10 -- can CellGemma (Google DeepMind, 2026) predict a perturbation as well as a repeat of the experiment does? All 10 of its datasets.

Asked by the user: "what is r value of 2 independent physical runs, and compare it with r value by cellgemma, and see if it can deliver it?" ...
"add all 10 and then we can run the proper test" ... "get only the fine final data. so, no raw data" (= the published, quality-filtered
cell-count / expression tables; never sequencing reads or unfiltered files).

ENTRIES (bundle10.json fixes each one's files, its two runs, its DEV / EXAM rule, prompt kind, decoder and library depth before any run):
  NADIG_K562, NADIG_HEPG2, NADIG_JURKAT, NADIG_RPE1  CRISPRi screens; runs = 10x GEM groups even / odd; K562 also two separate screens
  NORMAN      K562 CRISPRa singles and pairs; runs = GEM groups even / odd
  VCC         H1 CRISPRi, the challenge's held-out test file; runs = Flex batches even / odd
  SCIPLEX     drugs x 4 doses in A549, K562, MCF7 (24 h); runs = the paper's two replicates (separate wells and plates)
  L1000       drugs in 6 cell lines (24 h); runs = replicate detection plates X1 / X2, each against its own plate's DMSO wells
  TAHOE       drugs at 5 uM in ~50 cancer lines; runs = the same treatment in wells of two different plates (plate 6, plate 14)
  EMERALDBAY  drugs and drug combinations in ~50 lines; one well per treatment -> runs = the well's cells by sub-library odd / even (weaker)
  DONG        PBMC cell types + IFN-beta / IFN-gamma / both; one sample -> runs = random halves of the cells (weakest)
  PARSE, TISCH   see the bundle (PARSE needs a file the user downloads after Parse's sign-up form; skipped without it)
UNIT = one perturbation in one context (cell line / cell type). For each unit the change from control is measured in RUN A and RUN B; CellGemma
is asked once (a few twice, to see its own run-to-run agreement):
  count data: change = log1p(pseudobulk normalised to the dataset's library depth of the CellGemma report, Table M.4) - the same for the
  context's control cells of that run. Pre-normalised data (L1000, TISCH): mean of the run's profiles minus its controls.
  r = Pearson over the measured genes CellGemma's decoder knows (targeted genes left out) = the report's 'Pearson delta'.
  r_rep = r(run A, run B)     r_cg = mean of r(CellGemma, run A), r(CellGemma, run B)     r_ms = the same for the usual response
  (the decoder's mean shift). Residual versions (usual response subtracted) are reported.
SELECTION ('at every variance'): eligible units (enough cells in both runs, a description CellGemma can read) split DEV / EXAM by the entry's
rule (genes: target chromosomes even = EXAM, odd = DEV; drugs: a hash of the drug name; cell types: a hash of the type); EXAM units sorted by
response strength into 5 bins, 8 per bin (40), DEV 2 per bin (pipeline check only); each EXAM unit also gets a WRONG perturbation (another
EXAM unit's, same context where possible); 2 per bin are asked twice.
CLAIMS per entry (EXAM; one-sided sign tests over units; BH over all claims of the run):
  CG10-<ENTRY>-REP  CellGemma delivers what a repeat delivers: sign test on (r_cg - r_rep + 0.01) > 0, p < 0.05.
  CG10-<ENTRY>-MS   CellGemma beats the usual response: sign test on r_cg - r_ms > 0, p < 0.05, AND median gain >= +0.01.
  CG10-NADIG_K562-SEP  as REP, the repeat being a separate experiment (genome-wide screen vs essential-gene screen).
  Controls (a claim counts only if both hold, else VOID): a unit's run A agrees less with ANOTHER unit's run B than with its own (sign test
  p < 0.05); CellGemma with the right perturbation beats CellGemma with a wrong one (sign test p < 0.05).
CAVEATS (stated with every result): CellGemma was trained on these datasets and its held-out lists are not published (VCC: only the held-out
test targets are used). Falling short of a repeat is a firm no; matching it may be memory. Runs from one transduction / well share clones
(Huang 2026), which favours the repeat a little; EmeraldBay and Dong repeats are halves of one sample (favour the repeat more).

QUICK VERSION (asked by the user: "is there easier and faster way" ... "do it"): bundleq.json -- 6 small datasets (K562 two separate
screens from their summary tables, Norman, sci-Plex, Parse, TISCH2, Dong), 20 EXAM units each, no DEV, no second asking; claims CG10Q-*.

DATA-ONLY EXPORT (user: "don't run the cellgemma, we just need data of other 10 cell types that i can give to you and we can run it with
brain and memory bank"; chose all 10 CellGemma datasets): bundlex.json -- the same 13 loaders, no CellGemma; per dataset up to export_cap
units drawn at random with both runs' measured change over the cellbrain's 8,248 response genes (float16), then `pack` cuts them into 8 MB
parts for the Drive connector. Colab CPU runtime is enough.

Run (Colab GPU >= 24 GB):  python ceil10.py STEP --bundle bundle10.json --work /content/cg_work --out OUTDIR [--entries A,B,...]
  STEP = data | predict | score | all
"""
import argparse
import ast
import hashlib
import json
import math
import os
import re
import struct
import subprocess
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))


BUNDLE = os.path.join(HERE, "bundle10.json")                                   # set by main(); the quick version uses bundleq.json


def code_sha():
    h = hashlib.sha256(open(os.path.join(HERE, "ceil10.py"), "rb").read()); h.update(open(BUNDLE, "rb").read()); return h.hexdigest()[:16]


def log(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


def hbit(s):
    return int(hashlib.sha256(s.encode()).hexdigest(), 16) % 2


def drug_key(name):
    return re.sub(r"[^a-z0-9]", "", str(name).lower())


# ---------------------------------------------------------------- progress (bars with estimated time left; user: "add which shoes download status with estimated time and bar")
DL = dict(bytes=0, t0=time.time())                                            # bytes downloaded in this session (for the overall time estimate)


def hms(sec):
    sec = int(max(0, sec))
    return f"{sec // 3600} h {sec % 3600 // 60:02d} min" if sec >= 3600 else (f"{sec // 60} min {sec % 60:02d} s" if sec >= 60 else f"{sec} s")


def bar(label, done, total, t0, unit="GB", scale=1e9, width=28):
    """one progress line: label [#####.....] 45%  4.50 / 10.00 GB  52 MB/s  about 1 min 45 s left (rewritten in place)."""
    el = max(time.time() - t0, 1e-6)
    if total:
        f = min(1.0, done / total); fill = int(round(f * width)); rate = done / el
        eta = (total - done) / rate if rate > 0 else 0; sp = f"  {rate / 1e6:.0f} MB/s" if unit == "GB" else ""
        nd = 0 if scale == 1 else 2
        line = f"{label} [{'#' * fill}{'.' * (width - fill)}] {100 * f:3.0f}%  {done / scale:.{nd}f} / {total / scale:.{nd}f} {unit}{sp}  about {hms(eta)} left   "
    else:
        line = f"{label}  {done / scale:.2f} {unit}  {done / el / 1e6:.0f} MB/s  {hms(el)} so far   "
    print("\r" + line, end="", flush=True)


def remote_size(url):
    try:
        r = subprocess.run(["curl", "-sSIL", "--max-time", "60", url], capture_output=True, text=True)
        n = [int(l.split(":", 1)[1]) for l in r.stdout.splitlines() if l.lower().startswith("content-length:") and l.split(":", 1)[1].strip().isdigit()]
        return n[-1] if n and n[-1] > 1000 else None
    except Exception:
        return None


# ---------------------------------------------------------------- files
def download(url, path, nbytes=None, quiet=False):
    if os.path.exists(path) and (nbytes is None or os.path.getsize(path) == nbytes):
        return path
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True); part = path + ".part"; total = nbytes if (nbytes or quiet) else remote_size(url)
    start = os.path.getsize(part) if os.path.exists(part) else 0; t0 = time.time()
    if not quiet:
        log("downloading", os.path.basename(path), f"({total / 1e9:.2f} GB)" if total else "")
    for attempt in range(5):
        pr_ = subprocess.Popen(["curl", "-sSfL", "--retry", "5", "-C", "-", "-o", part, url])
        while pr_.poll() is None:
            time.sleep(3)
            if not quiet and os.path.exists(part):
                bar("  " + os.path.basename(path)[:32], os.path.getsize(part), total, t0) if total else bar("  " + os.path.basename(path)[:32], os.path.getsize(part) - start, None, t0)
        if pr_.returncode == 0:
            break
        if pr_.returncode == 33 and os.path.exists(part):                     # the server cannot resume: start again
            os.remove(part); start = 0
        time.sleep(10 * (attempt + 1))
    else:
        raise SystemExit(f"download failed: {url}")
    got = os.path.getsize(part); DL["bytes"] += max(0, got - start)
    if not quiet:
        print(); log(f"  done: {got / 1e9:.2f} GB in {hms(time.time() - t0)}")
    if nbytes is not None and got != nbytes:
        os.remove(part); raise SystemExit(f"{path}: size differs from the expected {nbytes}")
    os.replace(part, path); return path


def fetch_many(items, ahead=3):
    """downloads (url, path) items a few ahead of use, yields each path in order (the caller deletes it)."""
    from concurrent.futures import ThreadPoolExecutor
    items = list(items)
    with ThreadPoolExecutor(ahead) as ex:
        futs = [ex.submit(download, u, p, None, True) for u, p in items[:ahead]]; k = ahead
        while futs:
            path = futs.pop(0).result()
            if k < len(items):
                futs.append(ex.submit(download, items[k][0], items[k][1], None, True)); k += 1
            yield path


def model_file(B, name, work):
    return download(f"https://huggingface.co/{B['settings']['model']}/resolve/{B['settings']['revision']}/{name}", os.path.join(work, "cellgemma", name), None, True)


# ---------------------------------------------------------------- .h5ad with h5py (old and new AnnData encodings)
def _s(x):
    return x.decode() if isinstance(x, bytes) else str(x)


def h5_col(g, name):
    import h5py
    x = g[name]
    if isinstance(x, h5py.Group):
        cats = np.array([_s(c) for c in x["categories"][:]], dtype=object); codes = x["codes"][:]; return np.where(codes >= 0, cats[np.maximum(codes, 0)], None)
    v = x[:]
    if "__categories" in g and name in g["__categories"]:
        cats = np.array([_s(c) for c in g["__categories"][name][:]], dtype=object); return np.where(v >= 0, cats[np.maximum(v, 0)], None)
    return np.array([_s(c) for c in v], dtype=object) if v.dtype.kind in "SOU" else v


def as_bool(v):
    v = np.asarray(v); return np.array([str(x).strip().lower() in ("true", "1", "1.0") for x in v]) if v.dtype.kind in "OUS" else v.astype(bool)


def h5_index(g):
    return h5_col(g, _s(g.attrs.get("_index", "_index")))


def h5_names(g):
    return [k for k in g.keys() if k != "__categories"]


def gname(g, dset, alias):
    """a table's gene name -> the decoder's spelling (alias map used only when it lands on a decoder gene)."""
    u = str(g).upper(); a = alias.get(u, u); return a if a in dset else u


def gcol(g, col, alias):
    u = str(g).upper(); a = alias.get(u, u); return col.get(a, col.get(u, -1))


def colmap(names, dset, alias):
    """columns of a table whose gene names (after the alias map) are decoder genes; first occurrence of each."""
    seen, gidx, sg = set(), [], []
    for i, g in enumerate(names):
        u = gname(g, dset, alias)
        if u in dset and u not in seen:
            seen.add(u); gidx.append(i); sg.append(u)
    return np.array(gidx, dtype=np.int64), sg


class Rows:
    """row chunks (only the chosen columns) of a matrix stored dense, CSR or CSC (CSC: columns picked, then turned into rows)."""

    def __init__(self, X, gidx):
        import h5py
        import scipy.sparse as sp
        self.gidx = gidx; self.csr = None; self.dense = None
        if isinstance(X, h5py.Dataset):
            self.dense = X; self.n = X.shape[0]; return
        enc = _s(X.attrs.get("encoding-type", X.attrs.get("h5sparse_format", "csr_matrix"))); shape = X.attrs.get("shape", X.attrs.get("h5sparse_shape")); self.n, self.m = int(shape[0]), int(shape[1])
        if "csc" in enc:
            log("  column-stored matrix: reading the needed columns and turning them into rows")
            ptr = X["indptr"][:]; parts, nptr = [], [0]
            for c in gidx:
                a, b = int(ptr[c]), int(ptr[c + 1]); parts.append((X["indices"][a:b], X["data"][a:b].astype(np.float32))); nptr.append(nptr[-1] + b - a)
            ind = np.concatenate([p[0] for p in parts]) if parts else np.zeros(0, np.int64); dat = np.concatenate([p[1] for p in parts]) if parts else np.zeros(0, np.float32)
            self.csr = sp.csc_matrix((dat, ind, np.array(nptr)), shape=(self.n, len(gidx))).tocsr(); return
        self.data, self.ind, self.ptr = X["data"], X["indices"], X["indptr"][:]

    def chunk(self, i, j):
        import scipy.sparse as sp
        if self.dense is not None:
            return np.asarray(self.dense[i:j], dtype=np.float32)[:, self.gidx]
        if self.csr is not None:
            return self.csr[i:j]
        a, b = int(self.ptr[i]), int(self.ptr[j]); return sp.csr_matrix((self.data[a:b].astype(np.float32), self.ind[a:b], self.ptr[i:j + 1] - a), shape=(j - i, self.m))[:, self.gidx]

    def chunks(self, size=20000):
        for i in range(0, self.n, size):
            yield i, min(self.n, i + size), self.chunk(i, min(self.n, i + size))


def list_csr(genes, vals, tok2col, m):
    """a parquet list<int> gene column and list<float> value column -> CSR rows over the scored genes (tokens not scored dropped)."""
    import pyarrow.compute as pc
    import scipy.sparse as sp
    lens = pc.fill_null(pc.list_value_length(genes), 0).to_numpy(zero_copy_only=False).astype(np.int64); gv = pc.list_flatten(genes).to_numpy(zero_copy_only=False).astype(np.int64)
    vv = pc.list_flatten(vals).to_numpy(zero_copy_only=False).astype(np.float32); rows = np.repeat(np.arange(len(lens)), lens)
    col = np.where((gv >= 0) & (gv < len(tok2col)), tok2col[np.clip(gv, 0, len(tok2col) - 1)], -1); ok = col >= 0
    return sp.csr_matrix((vv[ok], (rows[ok], col[ok])), shape=(len(lens), m))


# ---------------------------------------------------------------- adapters: each streams (ctx, pert, half, X) chunks; pert "" = control
class CellAdapter:
    """open(dset) sets self.sg (scored genes = decoder genes measured) and self.runs (what the two runs are); stream() yields chunks of
    (ctx, pert, half (0 = run A, 1 = run B, -1 = unused), X rows over self.sg); spec(pert): what CellGemma is told; targets(pert): genes left
    out of scoring; split(pert, ctx): 'DEV' / 'EXAM' / None. prenorm: values are already log-scale (mean, not depth-normalised sums);
    deltas: values are already changes from the run's own controls (control rows then only give the 'Source' levels)."""
    prenorm = False
    deltas = False

    def __init__(self, E, B, work):
        self.E, self.B, self.work = E, B, work

    def fetch(self, k=0):
        f = self.E["files"][k]; return download(f["url"], os.path.join(self.work, f["file"]), f.get("bytes"))

    def targets(self, pert):
        return []

    def close(self):
        pass


def chrom_split(B, genes):
    ch = [B["chrom_by_symbol"].get(g) for g in genes]
    if any(c is None for c in ch):
        return None
    if all(c in B["exam_chroms"] for c in ch):
        return "EXAM"
    if all(c in B["dev_chroms"] for c in ch):
        return "DEV"
    return None


class H5adScreen(CellAdapter):
    """Nadig & Replogle CRISPRi screens (one cell line): runs = 10x GEM groups, even / odd (sorted)."""

    def labels(self, o):
        cols = set(h5_names(o)); al = self.B["alias"]
        if "gene" in cols:
            sym = h5_col(o, "gene")
        else:
            gt = h5_col(o, "gene_transcript" if "gene_transcript" in cols else _s(o.attrs.get("_index"))); sym = np.array([str(x).split("_")[1] if str(x).count("_") >= 2 else str(x) for x in gt], dtype=object)
        sym = np.array([al.get(str(s).upper(), str(s).upper()) for s in sym], dtype=object); gcol = next((c for c in ("gem_group", "gemgroup", "gem", "lane", "batch") if c in cols), None)
        if gcol is None:
            raise SystemExit(f"{self.E['id']}: no GEM-group column in obs; columns: {sorted(cols)}")
        gem = np.array([str(x) for x in h5_col(o, gcol)], dtype=object); lanes = sorted(set(gem), key=lambda s: (len(s), s)); ctrl = sym == "NON-TARGETING"
        self.runs = f"{len(lanes)} GEM groups, even vs odd"; return np.array([self.E["context"]] * len(sym), dtype=object), np.where(ctrl, "", sym), np.array([lanes.index(g) % 2 for g in gem])

    def open(self, dset):
        import h5py
        self.path = self.fetch(); self.f = h5py.File(self.path, "r"); self.ctx, self.pert, self.half = self.labels(self.f["obs"])
        v = self.f["var"]; gn = h5_col(v, "gene_name") if "gene_name" in h5_names(v) else h5_index(v); gidx, self.sg = colmap(gn, dset, self.B["alias"]); self.R = Rows(self.f["X"], gidx); self.total_rows = self.R.n

    def stream(self):
        for i, j, X in self.R.chunks():
            yield self.ctx[i:j], self.pert[i:j], self.half[i:j], X

    def spec(self, pert):
        return dict(kind="knockdown", genes=[pert])

    def targets(self, pert):
        return [pert]

    def split(self, pert, ctx):
        return chrom_split(self.B, [pert])

    def close(self):
        self.f.close(); os.remove(self.path)


class Norman(H5adScreen):
    """Norman 2019 K562 CRISPRa (scPerturb filtered h5ad, column-stored): single cells with good guide coverage; runs = GEM groups 1-8 even / odd."""

    def labels(self, o):
        p = h5_col(o, "perturbation"); gem = np.asarray(h5_col(o, "gemgroup")).astype(int); one = (np.asarray(h5_col(o, "number_of_cells")).astype(float) == 1) & as_bool(h5_col(o, "good_coverage"))
        ctrl = p == "control"; al = self.B["alias"]
        key = np.array(["" if c else "+".join(sorted(al.get(g.upper(), g.upper()) for g in str(x).split("_"))) for x, c in zip(p, ctrl)], dtype=object)
        self.runs = "8 GEM groups, even vs odd; single cells with good guide coverage"; return np.array(["K562"] * len(p), dtype=object), key, np.where(one, gem % 2, -1)

    def spec(self, pert):
        return dict(kind="activation", genes=pert.split("+"))

    def targets(self, pert):
        return pert.split("+")

    def split(self, pert, ctx):
        return chrom_split(self.B, pert.split("+"))


class VCC(H5adScreen):
    """Virtual Cell Challenge 2025 H1 CRISPRi, the held-out TEST file only; runs = 48 Flex batches, even / odd (sorted)."""

    def labels(self, o):
        al = self.B["alias"]; t = np.array([str(x).upper() for x in h5_col(o, "target_gene")], dtype=object); b = np.array([str(x) for x in h5_col(o, "batch")], dtype=object); lanes = sorted(set(b))
        ctrl = t == "NON-TARGETING"; t = np.array([al.get(x, x) for x in t], dtype=object); self.runs = f"{len(lanes)} Flex batches, even vs odd"
        return np.array(["H1"] * len(t), dtype=object), np.where(ctrl, "", t), np.array([lanes.index(x) % 2 for x in b])


class SciPlex(H5adScreen):
    """sci-Plex 3 (Srivatsan 2020; scPerturb h5ad, raw counts, human + mouse genes): A549, K562, MCF7 at 24 h, 188 drugs x 4 doses (nM);
    runs = the paper's replicates rep1 / rep2 (separate wells on separate culture plates); controls = vehicle wells of the same replicate."""

    def labels(self, o):
        cl = h5_col(o, "cell_line"); rep = h5_col(o, "replicate"); tm = np.asarray(h5_col(o, "time"), dtype=float); p = h5_col(o, "perturbation"); dose = np.asarray(h5_col(o, "dose_value"), dtype=float)
        ok = np.array([c is not None and r in ("rep1", "rep2") for c, r in zip(cl, rep)]) & (tm == 24.0)
        ctrl = p == "control"; key = np.array(["" if c else f"{str(x).replace('?', '')}@{d:g}" for x, c, d in zip(p, ctrl, dose)], dtype=object)
        self.runs = "the two replicates (separate wells and culture plates), rep1 vs rep2"
        return np.array([str(c) for c in cl], dtype=object), key, np.where(ok, np.array([1 if r == "rep2" else 0 for r in rep]), -1)

    def open(self, dset):
        import h5py
        self.path = self.fetch(); self.f = h5py.File(self.path, "r"); self.ctx, self.pert, self.half = self.labels(self.f["obs"])
        v = self.f["var"]; ens = np.array([str(x) for x in h5_col(v, "ensembl_id")], dtype=object); sym = np.array([str(x) for x in h5_index(v)], dtype=object)
        sym = np.where([e.startswith("ENSG") for e in ens], sym, "")                     # mouse genes out
        gidx, self.sg = colmap(sym, dset, self.B["alias"]); self.R = Rows(self.f["X"], gidx); self.total_rows = self.R.n

    def spec(self, pert):
        name, dose = pert.rsplit("@", 1); return dict(kind="drug", drugs=[dict(name=name, smiles=self.E["smiles"].get(drug_key(name)), conc_uM=float(dose) / 1000.0)])

    def targets(self, pert):
        return []

    def split(self, pert, ctx):
        return "EXAM" if hbit("drug:" + drug_key(pert.rsplit("@", 1)[0])) == 0 else "DEV"


class Dong(H5adScreen):
    """Dong 2023 (CINEMA-OT) PBMC + IFN-beta / IFN-gamma / both: one sample, no lanes or donors -> runs = random halves of the cells (the
    weakest kind of repeat). Counts recovered from raw.X (log1p of counts normalised to 2,856) and obs total_counts."""

    def open(self, dset):
        import h5py
        import scipy.sparse as sp
        self.path = self.fetch(); self.f = h5py.File(self.path, "r"); o = self.f["obs"]
        cond = np.array([str(x) for x in h5_col(o, "perturbation")], dtype=object); ct = np.array([str(x) for x in h5_col(o, "cell_type0528")], dtype=object); tot = np.asarray(h5_col(o, "total_counts"), dtype=float)
        rng = np.random.default_rng(self.B["settings"]["seed"] + 7); ctrl = cond == "No stimulation"
        self.ctx, self.pert, self.half = ct, np.where(ctrl, "", cond), rng.integers(0, 2, len(cond)); self.runs = "random halves of one sample (no lanes or donors in the published file)"
        raw = self.f["raw"]; X = raw["X"]; n, m = int(X.attrs["shape"][0]), int(X.attrs["shape"][1]); gidx, self.sg = colmap(h5_index(raw["var"]), dset, self.B["alias"])
        M = sp.csr_matrix((X["data"][:].astype(np.float64), X["indices"][:], X["indptr"][:]), shape=(n, m)); M.data = np.expm1(M.data); rs = np.asarray(M.sum(1)).ravel()
        M = sp.diags(tot / np.maximum(rs, 1e-9)) @ M; M.data = np.round(M.data); self.M = M.tocsr()[:, gidx].astype(np.float32); self.total_rows = self.M.shape[0]

    def stream(self):
        for i in range(0, self.M.shape[0], 20000):
            j = min(self.M.shape[0], i + 20000); yield self.ctx[i:j], self.pert[i:j], self.half[i:j], self.M[i:j]

    def spec(self, pert):
        return dict(kind="cytokine", genes=self.E["cytokine_genes"].get(pert) or [{"IFNB": "IFNB1", "IFNG": "IFNG"}[x.upper()] for x in re.findall(r"IFN[bgBG]", pert)])

    def targets(self, pert):
        return []

    def split(self, pert, ctx):
        return "EXAM" if hbit("dong:" + ctx) == 0 else "DEV"                  # by cell type: only 3 stimulations


class ParquetCells(CellAdapter):
    """Tahoe-100M and EmeraldBay (Hugging Face parquet shards: per cell a gene-token list and a count list)."""

    def open(self, dset):
        P = self.E["parquet"]; self.tok = np.full(max(int(t) for t in P["tok2sym"]) + 1, -1, dtype=np.int64); self.sg = []; seen = {}
        for t, s in sorted(P["tok2sym"].items(), key=lambda x: int(x[0])):
            if s in dset:
                if s not in seen:
                    seen[s] = len(self.sg); self.sg.append(s)
                self.tok[int(t)] = seen[s]
        self.P = P; self.cache = {}

    def files(self):
        P = self.P; return [(P["base"] + P["pattern"].format(k=k), os.path.join(self.work, "shards", P["pattern"].format(k=k).replace("/", "_"))) for k in P["shards"]]

    def stream(self):
        import pyarrow.parquet as pq
        n = len(self.P["shards"]); t0 = time.time()
        for k, path in enumerate(fetch_many(self.files())):
            pf = pq.ParquetFile(path)
            for rg in range(pf.num_row_groups):
                t = pf.read_row_group(rg, columns=["genes", "expressions"] + self.cols); lab = self.label(t)
                if (lab[2] >= 0).any():
                    yield lab[0], lab[1], lab[2], list_csr(t.column("genes").combine_chunks(), t.column("expressions").combine_chunks(), self.tok, len(self.sg))
            del pf; os.remove(path); bar(f"  {self.E['id']} pieces {k + 1}/{n}", k + 1, n, t0, unit="pieces", scale=1)
        print()

    def spec(self, pert):
        return dict(kind="drug", drugs=[dict(name=n, smiles=self.P["smiles"].get(drug_key(n)), conc_uM=float(c)) for n, c in (x.rsplit("@", 1) for x in pert.split(" + "))])

    def split(self, pert, ctx):
        return "EXAM" if hbit("drug:" + "+".join(sorted(drug_key(x.rsplit("@", 1)[0]) for x in pert.split(" + ")))) == 0 else "DEV"


class Tahoe(ParquetCells):
    """Tahoe-100M: runs = the same drug at the same dose in wells of two different plates (plate 6 and plate 14, both 5 uM), each against the
    DMSO wells of its own plate; context = cell line."""
    cols = ["sample", "cell_line_id"]

    def open(self, dset):
        super().open(dset); self.runs = "the same treatment in wells of two different plates (" + " vs ".join(self.P["plates"]) + ")"

    def label(self, t):
        S = self.P["samples"]; smp = t.column("sample").to_pylist(); lab = [S.get(s) for s in smp]
        pert = np.array([x[0] if x else "" for x in lab], dtype=object); half = np.array([x[1] if x else -1 for x in lab])
        return np.array(t.column("cell_line_id").to_pylist(), dtype=object), pert, half


class EmeraldBay(ParquetCells):
    """EmeraldBay: one plate, one well per treatment (singles and combinations), so runs = the well's cells by sub-library odd / even (a
    library split of the same cells: weaker than separate wells); controls = DMSO_TF wells (DMSO_T0, time zero, left out)."""
    cols = ["drugname_drugconc", "cell_line", "BARCODE_SUB_LIB_ID"]

    def open(self, dset):
        super().open(dset); self.runs = "one well per treatment: its cells split by sub-library, odd vs even"

    def treat(self, s):
        if s not in self.cache:
            tup = sorted((str(n).strip(), float(c)) for n, c, *_ in ast.literal_eval(s)); names = [n for n, _ in tup]
            self.cache[s] = None if any(n in self.P["exclude"] for n in names) else ("" if names == [self.P["control"]] else " + ".join(f"{n}@{c:g}" for n, c in tup))
        return self.cache[s]

    def label(self, t):
        tr = [self.treat(s) for s in t.column("drugname_drugconc").to_pylist()]; lib = t.column("BARCODE_SUB_LIB_ID").to_pylist()
        half = np.array([-1 if x is None else int(str(b).rsplit("_", 1)[-1]) % 2 for x, b in zip(tr, lib)])
        return np.array(t.column("cell_line").to_pylist(), dtype=object), np.array([x or "" for x in tr], dtype=object), half


class L1000(CellAdapter):
    """LINCS L1000 phase II (GEO GSE70138, level 3: normalised log2 expression of 12,328 measured + inferred genes, one profile per well):
    runs = replicate detection plates X1 / X2 of the same treatment well; each profile minus the mean of the DMSO wells on its own plate."""
    prenorm = True
    deltas = True

    def open(self, dset):
        import h5py
        f = self.E["files"][0]; gz = os.path.join(self.work, f["file"]); self.path = gz[:-3]
        if not os.path.exists(self.path):
            download(f["url"], gz, f.get("bytes")); log("  unpacking 13.5 GB -> 17 GB (the .gctx must be uncompressed to be read; about 5-10 min, no bar)"); subprocess.run(f"gzip -dc '{gz}' > '{self.path}.part' && mv '{self.path}.part' '{self.path}'", shell=True, check=True); os.remove(gz)
        self.f = h5py.File(self.path, "r"); self.Xd = self.f["0/DATA/0/matrix"]; col = [_s(x).strip() for x in self.f["0/META/COL/id"][:]]; row = [_s(x).strip() for x in self.f["0/META/ROW/id"][:]]
        self.samples_first = self.Xd.shape[0] == len(col); self.pos = {c: i for i, c in enumerate(col)}; L = self.E["l1000"]
        gidx, self.sg = colmap([L["entrez2sym"].get(r, "") for r in row], dset, self.B["alias"]); self.gidx = gidx; self.L = L; self.runs = "replicate detection plates X1 vs X2, each against its own plate's DMSO wells"

    def read(self, ids):
        n0 = len(ids); ids = [i for i in ids if i in self.pos]; log(f"  L1000: {len(ids):,} of {n0:,} profiles found in the file"); order = sorted(range(len(ids)), key=lambda k: self.pos[ids[k]]); out = {}
        for a in range(0, len(order), 2000):
            ks = order[a:a + 2000]; p = [self.pos[ids[k]] for k in ks]
            M = np.asarray(self.Xd[p, :] if self.samples_first else self.Xd[:, p].T, dtype=np.float64)[:, self.gidx]
            for k, v in zip(ks, M):
                out[ids[k]] = v
        return out

    def stream(self):
        L = self.L; dm = self.read([i for ids in L["dmso"].values() for i in ids]); mean = {}
        for plate, ids in L["dmso"].items():
            v = [dm[i] for i in ids if i in dm]
            if v:
                mean[plate] = np.mean(v, 0); c, h = L["plate_run"][plate]
                yield np.array([c] * len(v), dtype=object), np.array([""] * len(v), dtype=object), np.array([h] * len(v)), np.array(v)
        tr = self.read([u[3] for u in L["units"]]); rows = [(u, tr[u[3]] - mean[u[4]]) for u in L["units"] if u[3] in tr and u[4] in mean]
        for a in range(0, len(rows), 5000):
            R = rows[a:a + 5000]; yield np.array([u[0] for u, _ in R], dtype=object), np.array([u[1] for u, _ in R], dtype=object), np.array([u[2] for u, _ in R]), np.array([v for _, v in R])

    def spec(self, pert):
        pid, dose = pert.rsplit("@", 1); return dict(kind="drug", drugs=[dict(name=self.L["names"][pid], smiles=self.L["smiles"].get(pid), conc_uM=float(dose))])

    def split(self, pert, ctx):
        return "EXAM" if hbit("drug:" + drug_key(self.L["names"][pert.rsplit("@", 1)[0]])) == 0 else "DEV"

    def close(self):
        self.f.close(); os.remove(self.path)


class Parse(CellAdapter):
    """Parse 10M PBMC (Oesinghaus et al.; Parse Biosciences, CC BY-NC 4.0): 12 donors x 90 cytokines + PBS. Read: the published per-donor
    pseudobulk tables (summed raw counts of the quality-filtered cells, one file per cell type and cytokine, one row per donor);
    runs = donors 1, 3, 5, ... vs donors 2, 4, 6, ... (separate people: a biological repeat), each against the PBS cells of the same donors;
    context = cell type (the finest types only)."""

    def open(self, dset):
        import zipfile
        self.path = self.fetch(); self.z = zipfile.ZipFile(self.path); P = self.E["parse"]; self.P = P; names = set(self.z.namelist())
        self.members = [(ct, cy, P["member"].format(ct=ct, cy=cy)) for ct in P["cell_types"] for cy in ["PBS"] + sorted(P["cytokine_genes"])]
        self.members = [m for m in self.members if m[2] in names]; self.dset = dset; self.sg = None; self.runs = "donors 1, 3, 5, ... vs donors 2, 4, 6, ... (separate people), each against its own PBS cells"
        import h5py
        tmp = self.extract(self.members[0][2])
        with h5py.File(tmp, "r") as f:
            _, self.sg = colmap(h5_index(f["var"]), dset, self.B["alias"])
        os.remove(tmp); self.col = {g: k for k, g in enumerate(self.sg)}; self.total_rows = 12 * len(self.members)

    def extract(self, member):
        import shutil
        tmp = os.path.join(self.work, "parse_member.h5ad")
        with self.z.open(member) as src, open(tmp, "wb") as dst:
            shutil.copyfileobj(src, dst, 1 << 22)
        return tmp

    def stream(self):
        import h5py
        import scipy.sparse as sp
        t0 = time.time()
        for k, (ct, cy, m) in enumerate(self.members):
            tmp = self.extract(m)
            with h5py.File(tmp, "r") as f:
                o = f["obs"]; donor = [str(x) for x in h5_col(o, "donor")]; n = np.asarray(h5_col(o, "psbulk_n_cells"), dtype=float); genes = h5_index(f["var"])
                cols = np.array([gcol(g, self.col, self.B["alias"]) for g in genes])
                R = Rows(f["X"], np.arange(len(genes))); X = R.chunk(0, R.n); X = X.toarray() if sp.issparse(X) else np.asarray(X)
                M = np.zeros((X.shape[0], len(self.sg))); ok = cols >= 0; np.add.at(M.T, cols[ok], X[:, ok].T)
            os.remove(tmp)
            half = np.array([(int(re.sub(r"\D", "", d) or 0) + 1) % 2 for d in donor])
            yield np.array([ct] * len(donor), dtype=object), np.array(["" if cy == "PBS" else cy] * len(donor), dtype=object), half, M, n
            if (k + 1) % 200 == 0:
                log(f"  PARSE: {k + 1}/{len(self.members)} tables read ({time.time() - t0:.0f}s)")

    def spec(self, pert):
        return dict(kind="cytokine", genes=self.P["cytokine_genes"][pert] or [])

    def split(self, pert, ctx):
        return "EXAM" if hbit("cytokine:" + drug_key(pert)) == 0 else "DEV"

    def close(self):
        self.z.close(); os.remove(self.path)


class TISCH(CellAdapter):
    """TISCH2 clinical cohorts (tumour / blood single cells before and after a treatment; values as published: ln(1 + counts per 10,000));
    runs = the patients of each study split in two (sorted, alternating), each group's after-treatment cells against its own
    before-treatment cells; context = study + cell type. Unit = one cell type in one study after the treatment."""
    prenorm = True

    def open(self, dset):
        import h5py
        T = self.E["tisch"]; self.T = T; genes = None; self.paths = []
        for d in T["datasets"]:
            h5 = download(d["h5"], os.path.join(self.work, d["id"] + "_expression.h5")); meta = download(d["meta"], os.path.join(self.work, d["id"] + "_meta.tsv")); self.paths += [h5, meta]
            with h5py.File(h5, "r") as f:
                g = {gname(_s(y), dset, self.B["alias"]) for y in f["matrix/features/name"][:]}
            genes = g if genes is None else genes & g
        self.sg = [x for x in sorted(dset) if x in genes]; self.col = {g: k for k, g in enumerate(self.sg)}; self.runs = "patients of each study split in two groups, after vs before treatment within each group"

    def stream(self):
        import csv
        import h5py
        import scipy.sparse as sp
        for d in self.T["datasets"]:
            h5 = os.path.join(self.work, d["id"] + "_expression.h5"); meta = os.path.join(self.work, d["id"] + "_meta.tsv"); lab = {}
            with open(meta, newline="") as fh:
                rows = list(csv.DictReader(fh, delimiter="\t"))
            pats = sorted({r["Patient"] for r in rows}); ph = {p: i % 2 for i, p in enumerate(pats)}
            for r in rows:
                t = r[d["time_col"]]
                if t in d["control"]:
                    lab[r["Cell"]] = (f"{d['prefix']}|{r[d['ctx_col']]}", "", ph[r["Patient"]])
                elif t in d["treated"]:
                    lab[r["Cell"]] = (f"{d['prefix']}|{r[d['ctx_col']]}", r[d["treatment_col"]], ph[r["Patient"]])
            with h5py.File(h5, "r") as f:
                m = f["matrix"]; shape = m["shape"][:]; bc = [_s(x) for x in m["barcodes"][:]]; names = [_s(x).upper() for x in m["features/name"][:]]
                cols = np.array([gcol(g, self.col, self.B["alias"]) for g in names]); ok = np.nonzero(cols >= 0)[0]
                ptr = m["indptr"][:]; n = len(bc)
                for i in range(0, n, 20000):
                    j = min(n, i + 20000); a, b = int(ptr[i]), int(ptr[j])
                    X = sp.csr_matrix((m["data"][a:b].astype(np.float32), m["indices"][a:b], ptr[i:j + 1] - a), shape=(j - i, int(shape[0])))[:, ok]
                    X = sp.csr_matrix((X.data, cols[ok][X.indices], X.indptr), shape=(j - i, len(self.sg)))
                    L = [lab.get(c) for c in bc[i:j]]
                    yield np.array([x[0] if x else "" for x in L], dtype=object), np.array([x[1] if x else "" for x in L], dtype=object), np.array([x[2] if x else -1 for x in L]), X

    def spec(self, pert):
        return dict(kind="clinical", treatment=pert)

    def split(self, pert, ctx):
        return "EXAM" if hbit("tisch:" + ctx) == 0 else "DEV"

    def close(self):
        for p in self.paths:
            if os.path.exists(p):
                os.remove(p)


class Pooled(CellAdapter):
    """K562 CRISPRi, two completely separate experiments (Replogle 2022: the essential-gene screen and the genome-wide screen; separate
    transductions, libraries and controls), read from their small published summary tables (per switch-off: mean counts per cell of the
    quality-filtered cells, and the number of cells): run A = essential screen, run B = genome-wide screen."""

    def open(self, dset):
        import h5py
        self.paths = [self.fetch(0), self.fetch(1)]; self.dset = dset; genes = None
        for p in self.paths:
            with h5py.File(p, "r") as f:
                v = f["var"]; g = {gname(x, dset, self.B["alias"]) for x in (h5_col(v, "gene_name") if "gene_name" in h5_names(v) else h5_index(v))}
            genes = g if genes is None else genes & g
        self.sg = [x for x in sorted(dset) if x in genes]; self.col = {g: k for k, g in enumerate(self.sg)}; self.runs = "two separate experiments: essential-gene screen vs genome-wide screen"

    def stream(self):
        import h5py
        al = self.B["alias"]
        for h, p in enumerate(self.paths):
            with h5py.File(p, "r") as f:
                o = f["obs"]; gt = h5_col(o, "gene_transcript" if "gene_transcript" in h5_names(o) else _s(o.attrs.get("_index")))
                sym = np.array([al.get(str(x).split("_")[1].upper(), str(x).split("_")[1].upper()) if str(x).count("_") >= 2 else str(x).upper() for x in gt], dtype=object)
                nc = np.asarray(h5_col(o, "num_cells_filtered"), dtype=float); v = f["var"]; names = h5_col(v, "gene_name") if "gene_name" in h5_names(v) else h5_index(v)
                cols = np.array([gcol(g, self.col, al) for g in names]); ok = cols >= 0; X = np.asarray(f["X"][:], dtype=np.float64)[:, ok] * nc[:, None]
                M = np.zeros((X.shape[0], len(self.sg))); np.add.at(M.T, cols[ok], X.T)
            ctrl = sym == "NON-TARGETING"
            yield np.array([self.E["context"]] * len(sym), dtype=object), np.where(ctrl, "", sym), np.full(len(sym), h), M, nc

    def spec(self, pert):
        return dict(kind="knockdown", genes=[pert])

    def targets(self, pert):
        return [pert]

    def split(self, pert, ctx):
        return chrom_split(self.B, [pert])

    def close(self):
        for p in self.paths:
            os.remove(p)


ADAPTERS = dict(pooled=Pooled, screen=H5adScreen, norman=Norman, vcc=VCC, sciplex=SciPlex, dong=Dong, tahoe=Tahoe, emeraldbay=EmeraldBay, l1000=L1000, parse=Parse, tisch=TISCH)


# ---------------------------------------------------------------- units: sum, normalise, select
class Agg:
    """sums of the rows (and the number of rows) per (ctx, pert, half)."""

    def __init__(self, m):
        self.m = m; self.ix = {}; self.S = np.zeros((512, m)); self.N = np.zeros(512, np.int64)

    def add(self, ctx, pert, half, X, n=None):
        import scipy.sparse as sp
        ok = np.nonzero(np.asarray(half) >= 0)[0]
        if len(ok) == 0:
            return
        keys = np.array([f"{c}\t{p}\t{h}" for c, p, h in zip(np.asarray(ctx, dtype=object)[ok], np.asarray(pert, dtype=object)[ok], np.asarray(half)[ok])]); u, inv = np.unique(keys, return_inverse=True)
        g = np.array([self.ix.setdefault(k, len(self.ix)) for k in u])
        while len(self.ix) > len(self.S):
            self.S = np.concatenate([self.S, np.zeros_like(self.S)]); self.N = np.concatenate([self.N, np.zeros_like(self.N)])
        Ind = sp.csr_matrix((np.ones(len(ok)), (inv, ok)), shape=(len(u), X.shape[0])); M = Ind @ X
        self.S[g] += M.toarray() if sp.issparse(M) else np.asarray(M); self.N[g] += np.round(np.bincount(inv, weights=None if n is None else np.asarray(n, float)[ok], minlength=len(u))).astype(np.int64)

    def result(self):
        out = {}
        for k, i in self.ix.items():
            c, p, h = k.split("\t"); out[(c, p, int(h))] = (self.S[i], int(self.N[i]))
        return out


def lognorm(c, depth):
    return np.log1p(c / max(float(c.sum()), 1e-9) * depth)


def build_units(E, B, work, out):
    st = B["settings"]; rng = np.random.default_rng(st["seed"] + sum(map(ord, E["id"])))
    export = bool(st.get("export_cap"))                                      # data-only export for the cellbrain (no CellGemma): the brain's genes, many units
    dset = {g.upper() for g in B["export_genes"]} if export else {g.upper() for g in json.load(open(model_file(B, f"decoders/{E['decoder']}/mean_delta_global.json", work)))}
    kg = set() if export else {k.upper() for k in json.load(open(model_file(B, "kg_sentences.json", work)))}
    A = ADAPTERS[E["adapter"]](E, B, work); A.open(dset); agg = Agg(len(A.sg)); t0 = time.time(); log(f"{E['id']}: {len(A.sg):,} decoder genes measured; runs: {A.runs}")
    tot = getattr(A, "total_rows", None); seen = 0; last = 0.0
    for chunk in A.stream():
        agg.add(*chunk); seen += len(chunk[0])
        if tot and time.time() - last > 3:
            bar(f"  reading {E['id']}", seen, tot, t0, unit="k rows", scale=1e3); last = time.time()
    if tot:
        bar(f"  reading {E['id']}", tot, tot, t0, unit="k rows", scale=1e3); print()
    A.close(); R = agg.result(); log(f"  summed ({time.time() - t0:.0f}s)")
    mean_mode = A.prenorm or A.deltas
    norm = (lambda v, n: v / max(n, 1)) if mean_mode else (lambda v, n: lognorm(v, E["depth"]))
    ctl = {}
    for (c, p, h), (v, n) in R.items():
        if p == "":
            ctl[(c, h)] = (v, n)
    cts = {c for c, h in ctl if (c, 1 - h) in ctl}; mc = E.get("min_cells_per_half", st["min_cells_per_half"]); mctl = E.get("min_control_per_half", 1)
    cts = {c for c in cts if min(ctl[(c, 0)][1], ctl[(c, 1)][1]) >= mctl}
    def readable(p):
        if export:
            return True
        s = A.spec(p); return bool(s.get("genes")) and all(g.upper() in kg for g in s["genes"]) if s["kind"] in ("knockdown", "activation", "cytokine") else True
    units = {(c, p) for (c, p, h) in R if p != ""}; elig = []
    for c, p in sorted(units):
        if c in cts and (c, p, 0) in R and (c, p, 1) in R and min(R[(c, p, 0)][1], R[(c, p, 1)][1]) >= mc and readable(p) and A.split(p, c):
            elig.append((c, p))
    def ctl_level(c, h=None):
        if h is None:
            return norm(ctl[(c, 0)][0] + ctl[(c, 1)][0], ctl[(c, 0)][1] + ctl[(c, 1)][1])
        return norm(*ctl[(c, h)])
    def delta(c, p, h=None):
        if h is None:
            v = norm(R[(c, p, 0)][0] + R[(c, p, 1)][0], R[(c, p, 0)][1] + R[(c, p, 1)][1]); return v if A.deltas else v - ctl_level(c)
        v = norm(*R[(c, p, h)]); return v if A.deltas else v - ctl_level(c, h)
    rows = []
    for c, p in elig:
        keep = np.array([g not in set(A.targets(p)) for g in A.sg]); full = delta(c, p)
        rows.append(dict(ctx=c, pert=p, split=A.split(p, c), spec=A.spec(p), cells=[R[(c, p, 0)][1], R[(c, p, 1)][1]], strength=float(np.linalg.norm(full[keep]))))
    log(f"  {len(units):,} units, {len(elig):,} eligible ({sum(r['split'] == 'EXAM' for r in rows):,} EXAM)")
    sel = export_pick(rows, E.get("export_cap", st.get("export_cap")), st, rng) if export else select(rows, st, rng)
    if not sel:
        log(f"  {E['id']}: no eligible units: nothing saved"); return
    ft = np.float16 if export else np.float32
    dA = np.stack([delta(r["ctx"], r["pert"], 0) for r in sel]).astype(ft); dB = np.stack([delta(r["ctx"], r["pert"], 1) for r in sel]).astype(ft)
    for r in sel:
        r["targets"] = A.targets(r["pert"])
    sc = sorted({r["ctx"] for r in sel}); src = np.stack([ctl_level(c) for c in sc]).astype(np.float32)
    save_units(E, out, sel, dA, dB, A.sg, sc, src, dict(runs=A.runs, units=len(units), eligible=len(elig), contexts=len(cts)))


def export_pick(rows, cap, st, rng):
    """data-only export: up to `cap` eligible units drawn at random (seeded; DEV and EXAM as they fall), each with its strength bin (quintile)."""
    if not rows:
        return []
    k = sorted(rng.choice(len(rows), min(int(cap), len(rows)), replace=False).tolist()); sel = [dict(rows[i]) for i in k]
    s = np.array([r["strength"] for r in sel]); edges = np.quantile(s, np.linspace(0, 1, st["bins"] + 1))
    for r in sel:
        r["bin"] = int(min(st["bins"], 1 + np.searchsorted(edges[1:-1], r["strength"], side="right")))
    return sel


def pack_step(B, out):
    """data-only export: all units files of the run in one .tar, cut into parts small enough for the Drive connector (8 MB), with a manifest."""
    import tarfile
    files = sorted(f for f in os.listdir(out) if f.startswith("units_") and f.endswith((".npz", ".json")))
    tp = os.path.join(out, "cellbrain_data10.tar")
    with tarfile.open(tp, "w") as t:
        for f in files:
            t.add(os.path.join(out, f), arcname=f)
    data = open(tp, "rb").read(); pd_ = os.path.join(out, "parts"); os.makedirs(pd_, exist_ok=True); size = 8_000_000; parts = []
    for old in os.listdir(pd_):
        os.remove(os.path.join(pd_, old))
    for k in range(0, len(data), size):
        name = f"cellbrain_data10.part{k // size:02d}"; open(os.path.join(pd_, name), "wb").write(data[k:k + size]); parts.append(dict(name=name, bytes=len(data[k:k + size]), sha256=hashlib.sha256(data[k:k + size]).hexdigest()))
    man = dict(what="cellbrain data export (ceil10.py export)", code=code_sha(), files=files, tar_bytes=len(data), tar_sha256=hashlib.sha256(data).hexdigest(), parts=parts)
    json.dump(man, open(os.path.join(pd_, "cellbrain_data10_manifest.json"), "w"), indent=1); os.remove(tp)
    log(f"packed {len(files)} files into {len(parts)} parts of at most 8 MB ({len(data) / 1e6:.1f} MB) in {pd_}")


def select(rows, st, rng):
    sel = []
    for split, per in (("EXAM", st["exam_per_bin"]), ("DEV", st["dev_per_bin"])):
        R = [r for r in rows if r["split"] == split]
        if not R:
            continue
        s = np.array([r["strength"] for r in R]); edges = np.quantile(s, np.linspace(0, 1, st["bins"] + 1))
        for b in range(st["bins"]):
            inb = [k for k, x in enumerate(s) if edges[b] <= x and (x < edges[b + 1] or (b == st["bins"] - 1 and x <= edges[b + 1]))]
            for k in (sorted(rng.choice(inb, min(per, len(inb)), replace=False).tolist()) if inb else []):
                sel.append(dict(R[k], bin=b + 1))
    ex = [r for r in sel if r["split"] == "EXAM"]
    for r in ex:                                                                  # wrong perturbation and mismatch partner: another EXAM unit, same context if possible
        same = [x for x in ex if x is not r and x["ctx"] == r["ctx"] and x["pert"] != r["pert"]]; pool = same or [x for x in ex if x is not r and x["pert"] != r["pert"]]
        w = pool[int(rng.integers(len(pool)))] if pool else r; m = pool[int(rng.integers(len(pool)))] if pool else r
        r.update(wrong=w["spec"], wrong_id=f"{w['ctx']}|{w['pert']}", mismatch=f"{m['ctx']}|{m['pert']}")
    for b in range(1, st["bins"] + 1):
        inb = [r for r in ex if r["bin"] == b]
        for k in (rng.choice(len(inb), min(st["twice_per_bin"], len(inb)), replace=False).tolist() if inb else []):
            inb[k]["twice"] = True
    return sel


def save_units(E, out, sel, dA, dB, genes, src_ctx, src, info, extra=None):
    for r in sel:
        r["id"] = f"{r['ctx']}|{r['pert']}"
    np.savez_compressed(os.path.join(out, f"units_{E['id']}.npz"), dA=dA, dB=dB, genes=np.array(genes), src=src, src_ctx=np.array(src_ctx), **(extra or {}))
    json.dump(dict(entry=E["id"], info=info, units=sel), open(os.path.join(out, f"units_{E['id']}.json"), "w"))
    log(f"  {E['id']}: {sum(r['split'] == 'EXAM' for r in sel)} EXAM + {sum(r['split'] == 'DEV' for r in sel)} DEV units saved ({len(genes):,} genes scored)")


# ---------------------------------------------------------------- the K562 separate-experiment run (pooled files of two screens)
def k562_separate(E, B, work, out):
    """adds, for the NADIG_K562 EXAM units, the change measured in the genome-wide screen (gw) and the essential screen (ess): pooled files."""
    import h5py
    U = json.load(open(os.path.join(out, f"units_{E['id']}.json"))); z = dict(np.load(os.path.join(out, f"units_{E['id']}.npz"))); sg = [str(g) for g in z["genes"]]; D = {}; al = B["alias"]
    for tag in ("ess", "gw"):
        f = E["separate"][tag]; path = download(f["url"], os.path.join(work, f["file"]), f.get("bytes")); h = h5py.File(path, "r"); o = h["obs"]
        gt = h5_col(o, "gene_transcript" if "gene_transcript" in h5_names(o) else _s(o.attrs.get("_index"))); sym = np.array([al.get(str(x).split("_")[1].upper(), str(x).split("_")[1].upper()) for x in gt], dtype=object)
        nc = np.asarray(h5_col(o, "num_cells_filtered"), dtype=float); X = np.asarray(h["X"][:], dtype=np.float64); genes = [al.get(str(g).upper(), str(g).upper()) for g in (h5_col(h["var"], "gene_name") if "gene_name" in h5_names(h["var"]) else h5_index(h["var"]))]
        gi = {}
        for k, g in enumerate(genes):
            gi.setdefault(g, k)
        cols = np.array([gi.get(g, -1) for g in sg]); ok = cols >= 0; tot = X * nc[:, None]
        def pb(mask):
            v = np.full(len(sg), np.nan); c = tot[mask][:, cols[ok]].sum(0)
            if c.sum() > 0:
                v[ok] = lognorm(c, E["depth"])
            return v
        ctl = pb(sym == "NON-TARGETING"); M = np.full((len(U["units"]), len(sg)), np.nan)
        for k, r in enumerate(U["units"]):
            m = sym == r["pert"]
            if (r["split"] == "EXAM" or B["settings"].get("export_cap")) and m.any():
                M[k] = pb(m) - ctl
        D[f"sep_{tag}"] = M.astype(np.float16 if B["settings"].get("export_cap") else np.float32); h.close(); os.remove(path)
    np.savez_compressed(os.path.join(out, f"units_{E['id']}.npz"), **z, **D); log("  K562 separate experiments added")


# ---------------------------------------------------------------- step 2: CellGemma predictions (GPU)
PREAMBLE = ("Examine how the single-cell sample, captured in 'Source:', responds transcriptionally to the perturbation under the stated experimental conditions. You are given the "
            "dataset-wide average prediction in 'Mean Global prediction:' and you need to predict the residual from that mean to the true final expression.")


def top_genes(vals, genes, k):
    o = np.argsort(-vals, kind="stable"); return " ".join([genes[i] for i in o if vals[i] > 0][:k])


def pert_text(spec, kg):
    if spec["kind"] in ("knockdown", "activation"):
        lab = "Gene knockdown" if spec["kind"] == "knockdown" else "Gene activation"; return "\n".join(f"{lab}: {kg[g.upper()].strip()}" for g in spec["genes"])
    if spec["kind"] == "cytokine":
        return "\n".join(kg[g.upper()].strip() for g in spec["genes"])
    if spec["kind"] == "drug":
        return "\n".join(f"Drug name: {d['name']}\n" + (f"Drug SMILES: {d['smiles']}\n" if d.get("smiles") else "") + f"Concentration: {d['conc_uM']:g} uM" for d in spec["drugs"])
    return str(spec["treatment"])


def prompt_parts(B, E, out, work):
    """decoder genes (upper case, as the model card asks), their index, control level and starting answer per context (unmeasured genes 0)."""
    md = json.load(open(model_file(B, f"decoders/{E['decoder']}/mean_delta_global.json", work))); mdv = np.array([float(v) for v in md.values()]); genes = [g.upper() for g in md]; gi = {g: i for i, g in enumerate(genes)}
    U = json.load(open(os.path.join(out, f"units_{E['id']}.json"))); z = np.load(os.path.join(out, f"units_{E['id']}.npz")); col = np.array([gi[str(g)] for g in z["genes"]]); meas = np.zeros(len(genes), bool); meas[col] = True
    ctl, base = {}, {}
    for c, v in zip(z["src_ctx"], z["src"]):
        x = np.zeros(len(genes)); x[col] = v; ctl[str(c)] = x; base[str(c)] = np.where(meas, np.maximum(0.0, x + mdv), 0.0)
    return U, genes, gi, ctl, base


def jobs_for(U):
    J = []
    for r in U["units"]:
        J.append((r["id"], "right", r["spec"], r["ctx"]))
        if r["split"] == "EXAM":
            J.append((r["id"], "wrong", r["wrong"], r["ctx"]))
            if r.get("twice"):
                J.append((r["id"], "right2", r["spec"], r["ctx"]))
    order = {("DEV", "right"): 0, ("EXAM", "right"): 1, ("EXAM", "wrong"): 2, ("EXAM", "right2"): 3}; sp_ = {r["id"]: r["split"] for r in U["units"]}
    return sorted(J, key=lambda j: (order[(sp_[j[0]], j[1])], j[0]))


def prompt_text(B, kg, genes, ctl, base, spec, c):
    k = B["settings"]["top_k"]
    return f"<bos><|turn>user\n{PREAMBLE}\n\n{pert_text(spec, kg)}\n\nSource: {top_genes(ctl[c], genes, k)}\n\nMean Global prediction: {top_genes(base[c], genes, k)}\nTarget: <turn|>\n<|turn>model\n"


def predict_step(B, entries, work, out):
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer
    st = B["settings"]; kg = {k.upper(): v for k, v in json.load(open(model_file(B, "kg_sentences.json", work))).items()}; pf = os.path.join(out, "predictions.jsonl"); done = set()
    if os.path.exists(pf):
        for line in open(pf):
            try:
                x = json.loads(line); done.add((x["entry"], x["unit"], x["kind"]))
            except Exception:
                pass
    tok = AutoTokenizer.from_pretrained(st["model"], revision=st["revision"]); tok.padding_side = "left"
    try:
        model = AutoModelForCausalLM.from_pretrained(st["model"], revision=st["revision"], device_map="auto", dtype=torch.bfloat16).eval()
    except TypeError:
        model = AutoModelForCausalLM.from_pretrained(st["model"], revision=st["revision"], device_map="auto", torch_dtype=torch.bfloat16).eval()
    eot = tok.convert_tokens_to_ids("<turn|>"); bs = st["batch_size"]
    for E in entries:
        if not os.path.exists(os.path.join(out, f"units_{E['id']}.json")):
            log(E["id"], "no units: skipped"); continue
        U, genes, gi, ctl, base = prompt_parts(B, E, out, work); todo = [j for j in jobs_for(U) if (E["id"], j[0], j[1]) not in done]; log(f"{E['id']}: {len(todo)} predictions to make"); k = 0
        while k < len(todo):
            batch = todo[k:k + bs]; texts = [prompt_text(B, kg, genes, ctl, base, spec, c) for _, _, spec, c in batch]
            try:
                enc = tok(texts, return_tensors="pt", padding=True, add_special_tokens=False).to(model.device); torch.manual_seed(st["seed"] + k); t0 = time.time()
                with torch.no_grad():
                    o = model.generate(**enc, max_new_tokens=st["max_new_tokens"], do_sample=True, temperature=st["temperature"], pad_token_id=tok.pad_token_id, eos_token_id=[tok.eos_token_id, eot])
            except torch.cuda.OutOfMemoryError:
                torch.cuda.empty_cache(); bs = max(1, bs // 2); log(f"  out of GPU memory: batch size now {bs}"); continue
            L = enc["input_ids"].shape[1]
            with open(pf, "a") as f:
                for (uid, kind, _, _), row in zip(batch, o):
                    f.write(json.dumps(dict(entry=E["id"], unit=uid, kind=kind, text=tok.decode(row[L:], skip_special_tokens=True).strip(), new_tokens=int((row[L:] != tok.pad_token_id).sum()), seconds=round(time.time() - t0, 1))) + "\n")
            k += len(batch); log(f"  {E['id']}: {k}/{len(todo)} ({time.time() - t0:.0f}s for {len(batch)})")


# ---------------------------------------------------------------- step 3: score (numpy only)
def read_safetensors(path):
    b = open(path, "rb").read(); n = struct.unpack("<Q", b[:8])[0]; hdr = json.loads(b[8:8 + n]); out = {}; base = 8 + n; dt = {"F32": np.float32, "F64": np.float64, "I64": np.int64}
    for k, v in hdr.items():
        if k != "__metadata__":
            a, c = v["data_offsets"]; out[k] = np.frombuffer(b[base + a:base + c], dtype=dt[v["dtype"]]).reshape(v["shape"])
    return out


def decoder_np(W, feats, ctrl):
    x = np.concatenate([feats, ctrl[:, None]], 1).astype(np.float64); x = (x - W["bn0.running_mean"]) / np.sqrt(W["bn0.running_var"] + 1e-5) * W["bn0.weight"] + W["bn0.bias"]
    for i in (1, 3, 5):
        x = np.maximum(0.0, x @ W[f"mlp.{i}.weight"].T + W[f"mlp.{i}.bias"])
    x = (x @ W["mlp.7.weight"].T + W["mlp.7.bias"])[:, 0]; eps = 1e-6; c = ctrl - np.where(x >= 0, eps, -eps); return np.where(x > 0, x, c * (np.exp(np.minimum(x / c, 88.0)) - 1.0)) + eps


def reconstruct(text, genes, gi, base, W):
    t = text.split(); up = [w[1:].upper() for w in t if w.startswith("+") and w[1:].upper() in gi]; down = [w[1:].upper() for w in t if w.startswith("-") and w[1:].upper() in gi]; res = np.zeros(len(genes))
    if up or down:
        F, cv, ix = [], [], []
        for is_up, Lg in ((1.0, up), (0.0, down)):
            for rank, g in enumerate(Lg):
                F.append([is_up, float(rank), float(len(up)), float(len(down))] + [0.0] * 7 + [1.0]); cv.append(base[gi[g]]); ix.append(gi[g])
        np.put(res, ix, decoder_np(W, np.array(F), np.array(cv)))
    return base + res, len(up) + len(down)


def pr(a, b):
    ok = np.isfinite(a) & np.isfinite(b)
    if ok.sum() < 10:
        return np.nan
    a, b = a[ok] - a[ok].mean(), b[ok] - b[ok].mean(); d = math.sqrt(float((a * a).sum() * (b * b).sum())); return float((a * b).sum() / d) if d > 0 else np.nan


def sign_p(diff):
    d = np.asarray([x for x in diff if np.isfinite(x) and x != 0]); n = len(d); k = int((d > 0).sum())
    return 1.0 if n == 0 else float(sum(math.comb(n, i) for i in range(k, n + 1)) / 2 ** n)


def bh(ps):
    ps = np.asarray(ps, float); o = np.argsort(ps); q = np.empty_like(ps); m = len(ps); prev = 1.0
    for r, i in reversed(list(enumerate(o, 1))):
        prev = min(prev, ps[i] * m / r); q[i] = prev
    return q


def score_entry(B, E, out, work, preds):
    U, genes, gi, ctl, base = prompt_parts(B, E, out, work); z = np.load(os.path.join(out, f"units_{E['id']}.npz")); sg = [str(g) for g in z["genes"]]
    W = read_safetensors(model_file(B, f"decoders/{E['decoder']}/model.safetensors", work)); col = np.array([gi[g] for g in sg]); P = {(p["unit"], p["kind"]): p for p in preds if p["entry"] == E["id"]}
    pos = {r["id"]: k for k, r in enumerate(U["units"])}; rows = []; listed = []
    for k, r in enumerate(U["units"]):
        tg = {t.upper() for t in r["targets"]}; keep = np.array([g not in tg for g in sg]); ms = (base[r["ctx"]] - ctl[r["ctx"]])[col]; dA, dB = z["dA"][k].astype(float), z["dB"][k].astype(float)
        o = dict(id=r["id"], ctx=r["ctx"], split=r["split"], bin=r["bin"], strength=r["strength"], r_rep=pr(dA[keep], dB[keep]), r_rep_res=pr((dA - ms)[keep], (dB - ms)[keep]), r_ms=np.nanmean([pr(ms[keep], dA[keep]), pr(ms[keep], dB[keep])]))
        pred = {}
        for kind in ("right", "wrong", "right2"):
            p = P.get((r["id"], kind))
            if p is None:
                continue
            pe, n = reconstruct(p["text"], genes, gi, base[r["ctx"]], W); d = (pe - ctl[r["ctx"]])[col]; pred[kind] = d; listed.append(n)
            o[f"r_{kind}"] = np.nanmean([pr(d[keep], dA[keep]), pr(d[keep], dB[keep])]); o[f"r_{kind}_res"] = np.nanmean([pr((d - ms)[keep], (dA - ms)[keep]), pr((d - ms)[keep], (dB - ms)[keep])])
            if "sep_gw" in z.files and kind in ("right", "wrong") and np.isfinite(z["sep_gw"][k]).any():
                o[f"r_{kind}_gw"] = pr(d[keep], z["sep_gw"][k].astype(float)[keep])
        if "right" in pred and "right2" in pred:
            o["r_self"] = pr(pred["right"][keep], pred["right2"][keep])
        if r["split"] == "EXAM":
            kB = pos.get(r["mismatch"], k); dBo = z["dB"][kB].astype(float); o["r_mismatch"] = pr(dA[keep], dBo[keep])
            if "sep_gw" in z.files and np.isfinite(z["sep_gw"][k]).any():
                o["r_sep"] = pr(z["sep_ess"][k].astype(float)[keep], z["sep_gw"][k].astype(float)[keep]); o["r_sep_mismatch"] = pr(z["sep_ess"][k].astype(float)[keep], z["sep_gw"][kB].astype(float)[keep])
        rows.append(o)
    return rows, dict(median_genes_listed=float(np.median(listed)) if listed else 0.0, empty_outputs=int(sum(x == 0 for x in listed)), predictions=len(listed))


def judge(eid, rows, prefix="CG10"):
    ex = [r for r in rows if r["split"] == "EXAM" and "r_right" in r and "r_wrong" in r]; v = lambda k: np.array([r.get(k, np.nan) for r in ex], float); res = {}
    def claim(cid, real, comp, rule, neg, gene):
        d = real - comp; ok = np.isfinite(d)
        if not ok.any():
            return
        p = sign_p(d[ok] + 0.01) if rule == "notworse" else sign_p(d[ok]); passed = p < 0.05 if rule == "notworse" else bool(p < 0.05 and np.median(d[ok]) >= 0.01)
        pn = sign_p((neg[0] - neg[1])[np.isfinite(neg[0] - neg[1])]); pg = sign_p((gene[0] - gene[1])[np.isfinite(gene[0] - gene[1])]); c_ok = bool(pn < 0.05 and pg < 0.05)
        res[cid] = dict(n=int(ok.sum()), median=float(np.nanmedian(real)), median_comparison=float(np.nanmedian(comp)), median_difference=float(np.median(d[ok])), share_of_comparison=float(np.nanmedian(real) / np.nanmedian(comp)) if np.nanmedian(comp) else None,
                        sign_p=p, passed=bool(passed), controls=dict(mismatch_below_true_pair_p=pn, right_beats_wrong_p=pg, ok=c_ok), verdict=("PASS" if passed else "FAIL") if c_ok else "VOID (controls)")
    claim(f"{prefix}-{eid}-REP", v("r_right"), v("r_rep"), "notworse", (v("r_rep"), v("r_mismatch")), (v("r_right"), v("r_wrong")))
    claim(f"{prefix}-{eid}-MS", v("r_right"), v("r_ms"), "gain", (v("r_rep"), v("r_mismatch")), (v("r_right"), v("r_wrong")))
    if np.isfinite(v("r_sep")).any():
        claim(f"{prefix}-{eid}-SEP", v("r_right_gw"), v("r_sep"), "notworse", (v("r_sep"), v("r_sep_mismatch")), (v("r_right_gw"), v("r_wrong_gw")))
    return res


def by_bin(rows):
    keys = ("r_rep", "r_right", "r_ms", "r_wrong", "r_rep_res", "r_right_res", "r_self", "r_sep", "r_right_gw"); out = {}
    for b in sorted({r["bin"] for r in rows}):
        R = [r for r in rows if r["bin"] == b and r["split"] == "EXAM"]
        out[str(b)] = dict(n=len(R), **{k: (float(np.nanmedian([r[k] for r in R if k in r])) if any(k in r for r in R) else None) for k in keys})
    return out


def clean(o):
    if isinstance(o, dict):
        return {k: clean(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [clean(v) for v in o]
    if isinstance(o, (float, np.floating)):
        return float(o) if np.isfinite(o) else None
    if isinstance(o, np.integer):
        return int(o)
    if isinstance(o, np.bool_):
        return bool(o)
    return o


def score_step(B, entries, work, out):
    pf = os.path.join(out, "predictions.jsonl"); preds = [json.loads(x) for x in open(pf)] if os.path.exists(pf) else []
    R = dict(what="CG10 results", code=code_sha(), model=B["settings"]["model"], revision=B["settings"]["revision"], entries={}, claims={}, skipped=[])
    for E in entries:
        if not os.path.exists(os.path.join(out, f"units_{E['id']}.json")):
            R["skipped"].append(E["id"]); continue
        rows, ps = score_entry(B, E, out, work, preds); info = json.load(open(os.path.join(out, f"units_{E['id']}.json")))["info"]
        R["entries"][E["id"]] = dict(dataset=E["dataset"], runs=info["runs"], counts={k: info[k] for k in ("units", "eligible", "contexts")}, parse=ps, by_strength=by_bin(rows),
                                     units=[{k: (round(x, 4) if isinstance(x, float) else x) for k, x in r.items()} for r in rows])
        R["claims"].update(judge(E["id"], rows, B.get("claim_prefix", "CG10")))
    ids = sorted(R["claims"]); q = bh([R["claims"][c]["sign_p"] for c in ids]) if ids else []
    for c, x in zip(ids, q):
        R["claims"][c]["bh_q"] = float(x); R["claims"][c]["counts"] = bool(R["claims"][c]["verdict"] == "PASS" and x < 0.10)
    rf = os.path.join(out, B.get("claim_prefix", "CG10") + "_results.json"); R["what"] = B.get("claim_prefix", "CG10") + " results"
    json.dump(clean(R), open(rf, "w"), indent=1); log("results:", rf)
    for c in ids:
        x = R["claims"][c]; log(f"  {c:26s} {x['verdict']:16s} CellGemma {x['median']:.3f} vs {x['median_comparison']:.3f} (n {x['n']}, q {x['bh_q']:.3g})")
    return R


# ---------------------------------------------------------------- main
APPROX_GB = dict(tahoe=0.1083, emeraldbay=0.4975, tisch=1.05)                  # GB per parquet piece (Tahoe, EmeraldBay) / per TISCH2 study


def plan_gb(E):
    gb = sum((f.get("bytes") or 0) for f in E.get("files", [])) / 1e9 + sum((f.get("bytes") or 0) for f in (E.get("separate") or {}).values()) / 1e9
    if E.get("parquet"):
        gb += APPROX_GB[E["adapter"]] * len(E["parquet"]["shards"])
    if E.get("tisch"):
        gb += APPROX_GB["tisch"] * len(E["tisch"]["datasets"]) / 2
    return gb


def data_step(B, entries, work, out):
    have = lambda E: os.path.exists(os.path.join(out, f"units_{E['id']}.json"))
    G = {E["id"]: plan_gb(E) for E in entries}; todo = [E for E in entries if not have(E)]
    log(f"PLAN: {len(entries)} datasets, {len(entries) - len(todo)} already done; about {sum(G[E['id']] for E in todo):.0f} GB still to download")
    for E in entries:
        log(f"  {E['id']:13s} {G[E['id']]:7.1f} GB  {'done' if have(E) else ''}")
    t0 = time.time(); done_gb = 0.0
    for i, E in enumerate(todo):
        print(); log(f"=== dataset {i + 1} of {len(todo)}: {E['id']} (about {G[E['id']]:.1f} GB) ===")
        if E.get("needs_user_file") and not os.path.exists(E["needs_user_file"]):
            log(E["id"], f"skipped: put the file at {E['needs_user_file']} (see the notebook)"); continue
        build_units(E, B, work, out)
        if E.get("separate") and have(E):
            k562_separate(E, B, work, out)
        done_gb += G[E["id"]]; left = sum(G[x["id"]] for x in todo[i + 1:]); el = time.time() - t0; rate = done_gb / el if el > 0 else 0
        log(f"OVERALL: {i + 1} of {len(todo)} datasets done, {done_gb:.0f} of {done_gb + left:.0f} GB, {hms(el)} so far" + (f", about {hms(left / rate)} left" if rate > 0 and left > 0 else ""))
        bar("OVERALL", done_gb * 1e9, (done_gb + left) * 1e9, t0, unit="GB", width=40); print()


def main():
    a = argparse.ArgumentParser(); a.add_argument("step", choices=["data", "predict", "score", "all", "pack"]); a.add_argument("--bundle", default=os.path.join(HERE, "bundle10.json")); a.add_argument("--work", default="/content/cg_work")
    a.add_argument("--out", default="/content/cg_out"); a.add_argument("--entries", default=""); x = a.parse_args(); B = json.load(open(x.bundle)); global BUNDLE; BUNDLE = os.path.abspath(x.bundle)
    want = [e.strip().upper() for e in x.entries.split(",") if e.strip()]; entries = [E for E in B["entries"] if not want or E["id"] in want]
    os.makedirs(x.out, exist_ok=True); os.makedirs(x.work, exist_ok=True); log("code", code_sha(), "entries", [E["id"] for E in entries])
    if x.step in ("data", "all"):
        data_step(B, entries, x.work, x.out)
    if x.step in ("predict", "all"):
        predict_step(B, entries, x.work, x.out)
    if x.step in ("score", "all"):
        score_step(B, entries, x.work, x.out)
    if x.step == "pack":
        pack_step(B, x.out)


if __name__ == "__main__":
    main()

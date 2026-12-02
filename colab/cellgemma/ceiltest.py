"""CGCEIL -- can CellGemma (Google DeepMind, 2026) predict a gene switch-off as well as a repeat of the experiment does?

Asked by the user: "what if we run the cellgemma on colab, just to get the predicted data for each cell type, at every variance, what is r
value of 2 independent physical runs, and compare it with r value by cellgemma, and see if it can deliver it?"

DATA (public, read at run time in Colab; nothing redistributed): CRISPRi Perturb-seq single-cell raw counts of the four cell types CellGemma
has decoders for -- K562 essential-gene screen and RPE1 (Replogle et al. 2022, figshare 20029387), HepG2 and Jurkat (Nadig et al. 2025, GEO
GSE264667); for K562 also the pooled files of the essential-gene screen and the genome-wide screen (two separate experiments with separate
transductions). MODEL: google/cellgemma-e4b at a pinned revision (bundle.json), run exactly as its model card says (prompt template, KG
sentence for a knockdown, top-1,000-gene Source and Mean Global prediction, do_sample, temperature 0.7, max_new_tokens 8,192), and its own
dataset decoder (k562, hepg2, jurkat, rpe1) to turn the ranked +GENE / -GENE list into expression. Pre-processing as the card: pseudobulk raw
counts, library-size normalise (to the median count per control cell of that screen), log1p.

THE TWO "PHYSICAL RUNS"
  halves      each switch-off's cells split by 10x lane (GEM group): lanes sorted, even-numbered lanes = half A, odd = half B, controls
              likewise. Separate captures, but the SAME transduction: cells of one clone fall into both halves, which makes halves agree
              a little more than truly separate experiments would (Huang 2026, arXiv 2610.32962: small in cell-line CRISPRi screens).
  separate    K562 only: essential-gene screen vs genome-wide screen (Replogle 2022): separate transductions, separate experiments.
Measured change of a gene = log1p(normalised pseudobulk of the switch-off's cells) - log1p(normalised pseudobulk of the control cells).
r = Pearson correlation over the measured genes that CellGemma's decoder knows (the switched-off gene itself left out).
  r_rep  = r(half A, half B)                                  what a repeat of the experiment delivers
  r_cg   = mean of r(CellGemma, half A), r(CellGemma, half B) what CellGemma delivers
  r_ms   = the same for the 'usual response' (the decoder's mean shift, the answer CellGemma starts from)
  residual versions (RES): the same after subtracting the usual response from every vector: the switch-off's own part.
  A perfect predictor would reach about sqrt(r_rep) against a half (reported, not a claim).

WHICH SWITCH-OFFS (fixed before the run; seeds in bundle.json): switch-offs with >= 15 cells in each half and a KG sentence in CellGemma's
file. DEV = target gene on an odd autosome (pipeline check only), EXAM = even autosome (the test); chromosome X / Y left out. 'At every
variance': the EXAM switch-offs are sorted by how strongly the cells responded (length of the pooled change vector) into 5 equal bins,
15 drawn per bin (75 per cell type); DEV 3 per bin. Each EXAM switch-off is also given to CellGemma with the KG sentence of another EXAM
gene (wrong gene; a derangement); 5 per bin are run twice (CellGemma's own run-to-run agreement).

CLAIMS (EXAM; one-sided sign tests over switch-offs; BH over all claims of the run; written to the ledger before the run)
  CG-<CELL>-REP  CELLGEMMA DELIVERS WHAT A REPEAT DELIVERS: r_cg is not worse than r_rep by more than 0.01 -- sign test on
                 (r_cg - r_rep + 0.01) > 0, p < 0.05.
  CG-<CELL>-RES  ... FOR THE SWITCH-OFF'S OWN PART (residual r's), same rule.
  CG-<CELL>-MS   CELLGEMMA BEATS THE USUAL RESPONSE: gain rule on r_cg - r_ms (sign test p < 0.05 AND median gain >= +0.01).
  CG-K562-SEP    CELLGEMMA DELIVERS WHAT A SEPARATE EXPERIMENT DELIVERS: r(CellGemma, genome-wide screen) vs r(essential screen,
                 genome-wide screen), rule as REP.
  Controls (a claim counts only if both hold): negative -- a switch-off's half A against ANOTHER switch-off's half B must agree less
  than the true pair (sign test p < 0.05; for SEP: screen A of X vs screen B of Y); gene check -- CellGemma with the right gene must
  beat CellGemma with a wrong gene on the claim's own r (sign test p < 0.05). Otherwise VOID.
CAVEAT: CellGemma was fine-tuned on these four screens and its held-out list is not published, so some EXAM switch-offs may have been
in its training. That can only help it: if it falls short of a repeat, the answer is a firm no; if it matches or beats a repeat, that
may be memory.

Run (Colab, GPU with >= 24 GB, e.g. L4 or A100):  python ceiltest.py --bundle bundle.json --work /content/cg_work --out OUTDIR STEP
  STEP = data (download, halves, selection; CPU) | predict (CellGemma; GPU; resumable) | score (CPU) | all
"""
import argparse
import hashlib
import json
import math
import os
import struct
import subprocess
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
CELLS = ("K562", "HEPG2", "JURKAT", "RPE1")


def code_sha():
    h = hashlib.sha256(open(os.path.join(HERE, "ceiltest.py"), "rb").read()); h.update(open(os.path.join(HERE, "bundle.json"), "rb").read()); return h.hexdigest()[:16]


def log(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


# ---------------------------------------------------------------- reading .h5ad with h5py only (old and new AnnData encodings)
def _s(x):
    return x.decode() if isinstance(x, bytes) else str(x)


def h5_col(g, name):
    import h5py
    x = g[name]
    if isinstance(x, h5py.Group):                                    # new categorical: categories + codes
        cats = np.array([_s(c) for c in x["categories"][:]], dtype=object); codes = x["codes"][:]
        return np.where(codes >= 0, cats[np.maximum(codes, 0)], None)
    v = x[:]
    if "__categories" in g and name in g["__categories"]:            # old categorical
        cats = np.array([_s(c) for c in g["__categories"][name][:]], dtype=object)
        return np.where(v >= 0, cats[np.maximum(v, 0)], None)
    if v.dtype.kind in "SOU":
        return np.array([_s(c) for c in v], dtype=object)
    return v


def h5_index(g):
    name = g.attrs.get("_index", "_index"); return h5_col(g, _s(name))


def h5_names(g):
    return [k for k in g.keys() if k != "__categories"]


class Rows:
    """row chunks of X: a dense dataset or a CSR group."""

    def __init__(self, f):
        import h5py
        X = f["X"]
        if isinstance(X, h5py.Dataset):
            self.dense = X; self.n, self.m = X.shape
        else:
            enc = _s(X.attrs.get("encoding-type", X.attrs.get("h5sparse_format", "csr_matrix")))
            if "csc" in enc:
                raise SystemExit("X is stored column-wise (CSC); reading it by cells would be too slow")
            self.dense = None; self.data, self.ind, self.ptr = X["data"], X["indices"], X["indptr"][:]
            shape = X.attrs.get("shape", X.attrs.get("h5sparse_shape")); self.n, self.m = int(shape[0]), int(shape[1])

    def chunk(self, i, j):
        if self.dense is not None:
            return np.asarray(self.dense[i:j], dtype=np.float32)
        import scipy.sparse as sp
        a, b = int(self.ptr[i]), int(self.ptr[j]); return sp.csr_matrix((self.data[a:b].astype(np.float32), self.ind[a:b], self.ptr[i:j + 1] - a), shape=(j - i, self.m))


def target_labels(o):
    """(symbol, ensembl or None) of each cell's target; 'non-targeting' for controls."""
    cols = set(h5_names(o))
    if "gene" in cols:
        sym = h5_col(o, "gene"); ens = h5_col(o, "gene_id") if "gene_id" in cols else np.array([None] * len(sym), dtype=object)
    else:
        key = "gene_transcript" if "gene_transcript" in cols else _s(o.attrs.get("_index", "_index"))
        gt = h5_col(o, key); parts = [str(x).split("_") for x in gt]
        sym = np.array([p[1] if len(p) > 2 else str(x) for p, x in zip(parts, gt)], dtype=object); ens = np.array([p[-1] if len(p) > 2 and p[-1].startswith("ENSG") else None for p in parts], dtype=object)
    return np.array([str(s).upper() if s is not None else "" for s in sym], dtype=object), ens


def gene_names(v):
    cols = set(h5_names(v)); idx = h5_index(v)
    sym = h5_col(v, "gene_name") if "gene_name" in cols else idx
    return np.array([str(s).upper() for s in sym], dtype=object)


def download(url, path, nbytes):
    if os.path.exists(path) and os.path.getsize(path) == nbytes:
        return path
    log("downloading", os.path.basename(path), f"({nbytes / 1e9:.1f} GB)")
    subprocess.run(["wget", "-c", "-q", "--show-progress", "-O", path, url], check=True)
    if os.path.getsize(path) != nbytes:
        raise SystemExit(f"{path}: size {os.path.getsize(path)} != expected {nbytes}")
    return path


# ---------------------------------------------------------------- step 1: data (halves, selection)
def pseudobulk(path, dset, chunk=16000):
    """sum raw counts per (target, half) and per (control, half); halves = GEM groups sorted, even index = A. Cell totals over the
    protein-coding genes CellGemma knows (dset), as the card subsets to them before normalising."""
    import h5py
    import scipy.sparse as sp
    f = h5py.File(path, "r"); o, v = f["obs"], f["var"]; sym, ens = target_labels(o); genes = gene_names(v); cols = set(h5_names(o))
    gcol = next((c for c in ("gem_group", "gemgroup", "gem", "lane") if c in cols), None)
    if gcol is None:
        raise SystemExit(f"no GEM-group column in obs; columns: {sorted(cols)}")
    gem = np.array([str(x) for x in h5_col(o, gcol)], dtype=object); lanes = sorted(set(gem), key=lambda s: (len(s), s)); half = np.array([lanes.index(g) % 2 for g in gem])
    tg = sorted(set(sym) - {"NON-TARGETING", ""}); key = {t: i for i, t in enumerate(tg)}; ctl = len(tg)
    gi = np.array([ctl if s == "NON-TARGETING" else key.get(s, -1) for s in sym]); grp = np.where(gi >= 0, gi * 2 + half, -1); G = 2 * (len(tg) + 1)
    R = Rows(f); S = np.zeros((G, R.m)); ncell = np.bincount(grp[grp >= 0], minlength=G); tot = np.zeros(R.n); t0 = time.time(); pc = np.array([g in dset for g in genes])
    for i in range(0, R.n, chunk):
        j = min(R.n, i + chunk); X = R.chunk(i, j); g = grp[i:j]; ok = g >= 0
        tot[i:j] = np.asarray(X[:, np.nonzero(pc)[0]].sum(1)).ravel()
        Ind = sp.csr_matrix((np.ones(int(ok.sum()), np.float32), (g[ok], np.nonzero(ok)[0])), shape=(G, j - i)); M = Ind @ X
        S += (M.toarray() if sp.issparse(M) else np.asarray(M)).astype(np.float64)
        if (i // chunk) % 5 == 0:
            log(f"  cells {j:,}/{R.n:,} ({time.time() - t0:.0f}s)")
    e_of = {}
    for s, e in zip(sym, ens):
        if e and s not in e_of:
            e_of[s] = str(e)
    return dict(S=S, ncell=ncell, targets=tg, target_ens=[e_of.get(t) for t in tg], genes=genes, lanes=len(lanes), cells=int(R.n), median_ctl_total=float(np.median(tot[gi == ctl])), half_of_control_cells=[int(((gi == ctl) & (half == h)).sum()) for h in (0, 1)])


def lognorm(counts, target):
    tot = counts.sum(-1, keepdims=True); return np.log1p(counts / np.maximum(tot, 1e-9) * target)


def chrom_of(B, sym, ens):
    return B["chrom_by_ens"].get(ens or "") or B["chrom_by_symbol"].get(sym)


def draw(rng, idx, n):
    idx = list(idx); return sorted(rng.choice(idx, min(n, len(idx)), replace=False).tolist()) if idx else []


def data_step(ct, B, work, out):
    spec = B["cells"][ct]; st = B["settings"]; rng = np.random.default_rng(st["seed"] + CELLS.index(ct)); os.makedirs(work, exist_ok=True)
    kg = json.load(open(fetch_model_file(B, "kg_sentences.json", work))); dec_genes = list(json.load(open(fetch_model_file(B, f"decoders/{spec['decoder']}/mean_delta_global.json", work))).keys())
    dset = {g.upper() for g in dec_genes}; path = download(spec["singlecell_url"], os.path.join(work, spec["singlecell_file"]), spec["singlecell_bytes"]); P = pseudobulk(path, dset)
    tg, S, n = P["targets"], P["S"], P["ncell"]; genes = list(P["genes"]); target = P["median_ctl_total"]; C = len(tg)
    gidx = [i for i, g in enumerate(genes) if g in dset]; sg = [genes[i] for i in gidx]          # subset to CellGemma's protein-coding genes, then normalise (the card's order)
    ctlA, ctlB = lognorm(S[2 * C, gidx], target), lognorm(S[2 * C + 1, gidx], target); ctl_all = lognorm(S[2 * C, gidx] + S[2 * C + 1, gidx], target)
    rows = []
    for i, t in enumerate(tg):
        e = P["target_ens"][i]; ch = chrom_of(B, t, e); nA, nB = int(n[2 * i]), int(n[2 * i + 1])
        if nA < st["min_cells_per_half"] or nB < st["min_cells_per_half"] or t not in kg or ch is None:
            continue
        split = "EXAM" if ch in B["exam_chroms"] else ("DEV" if ch in B["dev_chroms"] else None)
        if split is None:
            continue
        full = lognorm(S[2 * i, gidx] + S[2 * i + 1, gidx], target) - lognorm(S[2 * C, gidx] + S[2 * C + 1, gidx], target); keep = np.array([g != t for g in sg])
        rows.append(dict(i=i, symbol=t, ens=e, chrom=ch, split=split, cells_A=nA, cells_B=nB, strength=float(np.linalg.norm(full[keep]))))
    sel = []
    for split, per in (("EXAM", st["exam_per_bin"]), ("DEV", st["dev_per_bin"])):
        R = [r for r in rows if r["split"] == split]; s = np.array([r["strength"] for r in R]); edges = np.quantile(s, np.linspace(0, 1, st["bins"] + 1))
        for b in range(st["bins"]):
            inb = [k for k, x in enumerate(s) if (edges[b] <= x <= edges[b + 1]) and (b == st["bins"] - 1 or x < edges[b + 1])]
            for k in draw(rng, inb, per):
                sel.append(dict(R[k], bin=b + 1, bin_edges=[float(edges[b]), float(edges[b + 1])]))
    ex = [r for r in sel if r["split"] == "EXAM"]; perm = list(range(len(ex)))
    while any(p == k for k, p in enumerate(perm)):
        perm = rng.permutation(len(ex)).tolist()
    for k, r in enumerate(ex):
        r["wrong_symbol"] = ex[perm[k]]["symbol"]; r["mismatch_partner"] = ex[(k + 1) % len(ex)]["symbol"]
    twice = set()
    for b in range(1, st["bins"] + 1):
        twice.update(draw(rng, [k for k, r in enumerate(ex) if r["bin"] == b], st["twice_per_bin"]))
    for k, r in enumerate(ex):
        r["twice"] = k in twice
    dA = np.stack([lognorm(S[2 * r["i"], gidx], target) - ctlA for r in sel]); dB = np.stack([lognorm(S[2 * r["i"] + 1, gidx], target) - ctlB for r in sel])
    ctl_dec = {g: float(v) for g, v in zip(sg, ctl_all)}
    Z = dict(dA=dA.astype(np.float32), dB=dB.astype(np.float32), genes=np.array(sg))
    info = dict(cell=ct, cells=P["cells"], lanes=P["lanes"], control_cells_per_half=P["half_of_control_cells"], target_total=target, switch_offs=C, eligible=len(rows),
                eligible_exam=sum(r["split"] == "EXAM" for r in rows), selected=[{k: v for k, v in r.items() if k != "i"} for r in sel], scored_genes=len(sg))
    if ct == "K562":
        Z.update(sep_step(B, work, sel, sg, target, dset))
    np.savez_compressed(os.path.join(out, f"data_{ct}.npz"), **Z); json.dump(dict(info, control_on_decoder_genes=ctl_dec), open(os.path.join(out, f"data_{ct}.json"), "w"))
    os.remove(path); log(f"{ct}: {C:,} switch-offs, {len(rows):,} eligible, {len(sel)} selected, {len(sg):,} genes scored; single-cell file removed")


def sep_step(B, work, sel, sg, target, dset):
    """K562: the pooled files of the essential-gene and the genome-wide screen (separate experiments): change per selected EXAM switch-off."""
    import h5py
    out = {}
    for tag in ("ess", "gw"):
        spec = B["cells"]["K562"][f"bulk_{tag}"]; path = download(spec["url"], os.path.join(work, spec["file"]), spec["bytes"]); f = h5py.File(path, "r"); o = f["obs"]
        sym, _ = target_labels(o); nc = h5_col(o, "num_cells_filtered").astype(float); X = np.asarray(f["X"][:], dtype=np.float64); genes = list(gene_names(f["var"])); gi = {g: k for k, g in enumerate(genes)}
        pcs = np.array([k for k, g in enumerate(genes) if g in dset]); gi = {genes[k]: n_ for n_, k in enumerate(pcs)}     # the screen's protein-coding genes
        cols = np.array([gi.get(g, -1) for g in sg]); ok = cols >= 0; tot = X[:, pcs] * nc[:, None]      # X = mean counts per cell of each guide pair -> summed counts

        def pb(mask):
            v = np.full(len(sg), np.nan); c = tot[mask].sum(0)
            if c.sum() > 0:
                v[ok] = lognorm(c[None, :], target)[0][cols[ok]]          # normalised over the screen's protein-coding genes, as the single-cell pseudobulk
            return v
        ctl = pb(np.array([s == "NON-TARGETING" for s in sym])); D = np.full((len(sel), len(sg)), np.nan)
        for k, r in enumerate(sel):
            m = np.array([s == r["symbol"] for s in sym])
            if m.any() and r["split"] == "EXAM":
                D[k] = pb(m) - ctl
        out[f"sep_{tag}"] = D.astype(np.float32)
    return out


def fetch_model_file(B, name, work):
    p = os.path.join(work, "cellgemma", name)
    if not os.path.exists(p):
        os.makedirs(os.path.dirname(p), exist_ok=True); url = f"https://huggingface.co/{B['settings']['model']}/resolve/{B['settings']['revision']}/{name}"
        subprocess.run(["wget", "-q", "-O", p, url], check=True)
    return p


# ---------------------------------------------------------------- step 2: CellGemma predictions (GPU)
PREAMBLE = ("Examine how the single-cell sample, captured in 'Source:', responds transcriptionally to the perturbation under the stated experimental conditions. You are given the "
            "dataset-wide average prediction in 'Mean Global prediction:' and you need to predict the residual from that mean to the true final expression.")


def top_genes(vals, genes, k=1000):
    """the top-k genes with expression above zero, highest first (the card's top_genes)."""
    o = np.argsort(-vals, kind="stable"); return " ".join([genes[i] for i in o if vals[i] > 0][:k])


def prompt_parts(B, ct, out, work):
    spec = B["cells"][ct]; info = json.load(open(os.path.join(out, f"data_{ct}.json"))); md = {k.upper(): float(v) for k, v in json.load(open(fetch_model_file(B, f"decoders/{spec['decoder']}/mean_delta_global.json", work))).items()}
    genes = list(md.keys()); ctl = np.array([info["control_on_decoder_genes"].get(g, 0.0) for g in genes]); base = np.maximum(0.0, ctl + np.array([md[g] for g in genes]))
    return info, genes, ctl, base


def build_prompt(kg_text, genes, ctl, base, k):
    return f"{PREAMBLE}\n\nGene knockdown: {kg_text}\n\nSource: {top_genes(ctl, genes, k)}\n\nMean Global prediction: {top_genes(base, genes, k)}\nTarget: "


def jobs_for(info):
    J = []
    for r in info["selected"]:
        J.append((r["symbol"], "right", r["symbol"]))
        if r["split"] == "EXAM":
            J.append((r["symbol"], "wrong", r["wrong_symbol"]))
            if r.get("twice"):
                J.append((r["symbol"], "right2", r["symbol"]))
    split = {r["symbol"]: r["split"] for r in info["selected"]}; order = {("DEV", "right"): 0, ("EXAM", "right"): 1, ("EXAM", "wrong"): 2, ("EXAM", "right2"): 3}
    return sorted(J, key=lambda j: (order[(split[j[0]], j[1])], j[0]))           # the most useful first: a run stopped early still answers the main question


def predict_step(B, cells, work, out):
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer
    st = B["settings"]; kg = json.load(open(fetch_model_file(B, "kg_sentences.json", work))); pf = os.path.join(out, "predictions.jsonl"); done = set()
    if os.path.exists(pf):
        for line in open(pf):
            try:
                x = json.loads(line); done.add((x["cell"], x["symbol"], x["kind"]))
            except Exception:
                pass
    tok = AutoTokenizer.from_pretrained(st["model"], revision=st["revision"]); tok.padding_side = "left"
    try:
        model = AutoModelForCausalLM.from_pretrained(st["model"], revision=st["revision"], device_map="auto", dtype=torch.bfloat16).eval()
    except TypeError:
        model = AutoModelForCausalLM.from_pretrained(st["model"], revision=st["revision"], device_map="auto", torch_dtype=torch.bfloat16).eval()
    eot = tok.convert_tokens_to_ids("<turn|>"); bs = st["batch_size"]
    for ct in cells:
        info, genes, ctl, base = prompt_parts(B, ct, out, work); todo = [j for j in jobs_for(info) if (ct, j[0], j[1]) not in done]; log(f"{ct}: {len(todo)} predictions to make ({len(done)} already in {pf})")
        k = 0
        while k < len(todo):
            batch = todo[k:k + bs]; texts = [f"<bos><|turn>user\n{build_prompt(kg[g].strip(), genes, ctl, base, st['top_k'])}<turn|>\n<|turn>model\n" for _, _, g in batch]
            try:
                enc = tok(texts, return_tensors="pt", padding=True, add_special_tokens=False).to(model.device); torch.manual_seed(st["seed"] + k); t0 = time.time()
                with torch.no_grad():
                    o = model.generate(**enc, max_new_tokens=st["max_new_tokens"], do_sample=True, temperature=st["temperature"], pad_token_id=tok.pad_token_id, eos_token_id=[tok.eos_token_id, eot])
            except torch.cuda.OutOfMemoryError:
                torch.cuda.empty_cache(); bs = max(1, bs // 2); log(f"  out of GPU memory: batch size now {bs}"); continue
            L = enc["input_ids"].shape[1]
            with open(pf, "a") as f:
                for (sym, kind, given), row in zip(batch, o):
                    txt = tok.decode(row[L:], skip_special_tokens=True).strip(); f.write(json.dumps(dict(cell=ct, symbol=sym, kind=kind, given=given, text=txt, new_tokens=int((row[L:] != tok.pad_token_id).sum()), seconds=round(time.time() - t0, 1), batch_seed=st["seed"] + k)) + "\n")
            k += len(batch); log(f"  {ct}: {k}/{len(todo)} done ({time.time() - t0:.0f}s for {len(batch)})")


# ---------------------------------------------------------------- step 3: score (numpy only)
def read_safetensors(path):
    b = open(path, "rb").read(); n = struct.unpack("<Q", b[:8])[0]; hdr = json.loads(b[8:8 + n]); out = {}; base = 8 + n; dt = {"F32": np.float32, "F64": np.float64, "I64": np.int64}
    for k, v in hdr.items():
        if k == "__metadata__":
            continue
        a, c = v["data_offsets"]; out[k] = np.frombuffer(b[base + a:base + c], dtype=dt[v["dtype"]]).reshape(v["shape"])
    return out


def decoder_np(W, feats, ctrl):
    """the card's ExpressionDecoder in numpy (eval mode)."""
    x = np.concatenate([feats, ctrl[:, None]], 1).astype(np.float64)
    x = (x - W["bn0.running_mean"]) / np.sqrt(W["bn0.running_var"] + 1e-5) * W["bn0.weight"] + W["bn0.bias"]
    for i in (1, 3, 5):
        x = np.maximum(0.0, x @ W[f"mlp.{i}.weight"].T + W[f"mlp.{i}.bias"])
    x = (x @ W["mlp.7.weight"].T + W["mlp.7.bias"])[:, 0]; eps = 1e-6; c = ctrl - np.where(x >= 0, eps, -eps)
    neg = c * (np.exp(np.minimum(x / c, 88.0)) - 1.0); return np.where(x > 0, x, neg) + eps


def parse(text, gset):
    t = text.split(); up = [w[1:].upper() for w in t if w.startswith("+")]; down = [w[1:].upper() for w in t if w.startswith("-")]
    return [g for g in up if g in gset], [g for g in down if g in gset]


def reconstruct(text, genes, gi, base, W):
    up, down = parse(text, gi); res = np.zeros(len(genes))
    if up or down:
        F, cv, ix = [], [], []
        for is_up, L in ((1.0, up), (0.0, down)):
            for rank, g in enumerate(L):
                F.append([is_up, float(rank), float(len(up)), float(len(down))] + [0.0] * 7 + [1.0]); cv.append(base[gi[g]]); ix.append(gi[g])
        d = decoder_np(W, np.array(F), np.array(cv)); np.put(res, ix, d)      # a gene listed twice keeps its last value, as the card's code
    return base + res, len(up), len(down)


def pr(a, b):
    ok = np.isfinite(a) & np.isfinite(b)
    if ok.sum() < 10:
        return np.nan
    a, b = a[ok] - a[ok].mean(), b[ok] - b[ok].mean(); d = math.sqrt(float((a * a).sum() * (b * b).sum())); return float((a * b).sum() / d) if d > 0 else np.nan


def sign_p(diff):
    d = np.asarray([x for x in diff if np.isfinite(x) and x != 0]); n = len(d); k = int((d > 0).sum())
    if n == 0:
        return 1.0
    return float(sum(math.comb(n, i) for i in range(k, n + 1)) / 2 ** n)


def bh(ps):
    ps = np.asarray(ps, float); o = np.argsort(ps); q = np.empty_like(ps); m = len(ps); prev = 1.0
    for r, i in reversed(list(enumerate(o, 1))):
        prev = min(prev, ps[i] * m / r); q[i] = prev
    return q


def score_cell(B, ct, out, work, preds):
    info, genes, ctl, base = prompt_parts(B, ct, out, work); z = np.load(os.path.join(out, f"data_{ct}.npz")); sg = list(z["genes"]); gi = {g: k for k, g in enumerate(genes)}; gset = set(gi)
    W = read_safetensors(fetch_model_file(B, f"decoders/{B['cells'][ct]['decoder']}/model.safetensors", work)); col = np.array([gi[g] for g in sg]); ms = (base - ctl)[col]
    P = {(p["symbol"], p["kind"]): p for p in preds if p["cell"] == ct}; rows = []; parse_stats = []
    for k, r in enumerate(info["selected"]):
        keep = np.array([g != r["symbol"] for g in sg]); dA, dB = z["dA"][k].astype(float), z["dB"][k].astype(float)
        out_r = dict(symbol=r["symbol"], split=r["split"], bin=r["bin"], strength=r["strength"], r_rep=pr(dA[keep], dB[keep]), r_rep_res=pr((dA - ms)[keep], (dB - ms)[keep]),
                     r_ms=np.nanmean([pr(ms[keep], dA[keep]), pr(ms[keep], dB[keep])]))
        for kind in ("right", "wrong", "right2"):
            p = P.get((r["symbol"], kind))
            if p is None:
                continue
            pe, nu, nd = reconstruct(p["text"], genes, gi, base, W); d = (pe - ctl)[col]; parse_stats.append(nu + nd)
            out_r[f"r_{kind}"] = np.nanmean([pr(d[keep], dA[keep]), pr(d[keep], dB[keep])]); out_r[f"r_{kind}_res"] = np.nanmean([pr((d - ms)[keep], (dA - ms)[keep]), pr((d - ms)[keep], (dB - ms)[keep])]); out_r[f"pred_{kind}"] = d
            if ct == "K562" and "sep_gw" in z.files and kind in ("right", "wrong"):
                g_, e_ = z["sep_gw"][k].astype(float), z["sep_ess"][k].astype(float); out_r[f"r_{kind}_gw"] = pr(d[keep], g_[keep])
                if kind == "right":
                    out_r["r_sep"] = pr(e_[keep], g_[keep])
        rows.append(out_r)
    pos = {x["symbol"]: k for k, x in enumerate(info["selected"])}
    for kA, s in enumerate(info["selected"]):                               # negative control: half A of this switch-off against half B of another
        if s["split"] != "EXAM":
            continue
        r = rows[kA]; kB = pos[s["mismatch_partner"]]; keep = np.array([g != r["symbol"] for g in sg])
        dA, dBo = z["dA"][kA].astype(float), z["dB"][kB].astype(float); r["r_mismatch"] = pr(dA[keep], dBo[keep]); r["r_mismatch_res"] = pr((dA - ms)[keep], (dBo - ms)[keep])
        if "r_right2" in r and "pred_right" in r:
            r["r_self"] = pr(r["pred_right"][keep], r["pred_right2"][keep])
        if ct == "K562" and "sep_gw" in z.files:
            r["r_sep_mismatch"] = pr(z["sep_ess"][kA].astype(float)[keep], z["sep_gw"][kB].astype(float)[keep])
    for r in rows:
        for k_ in [k_ for k_ in r if k_.startswith("pred_")]:
            r.pop(k_)
    return rows, dict(median_genes_listed=float(np.median(parse_stats)) if parse_stats else 0.0, empty_outputs=int(sum(x == 0 for x in parse_stats)), predictions=len(parse_stats))


def judge(ct, rows):
    ex = [r for r in rows if r["split"] == "EXAM" and "r_right" in r and "r_wrong" in r]; v = lambda k: np.array([r.get(k, np.nan) for r in ex], float); res = {}
    def claim(cid, real, comp, kind, neg, gene, margin=0.01):
        d = real - comp; ok = np.isfinite(d)
        if kind == "notworse":
            p = sign_p(d[ok] + margin); passed = p < 0.05
        else:
            p = sign_p(d[ok]); passed = bool(p < 0.05 and np.median(d[ok]) >= margin)
        pn = sign_p((neg[0] - neg[1])[np.isfinite(neg[0] - neg[1])]); pg = sign_p((gene[0] - gene[1])[np.isfinite(gene[0] - gene[1])])
        c_ok = bool(pn < 0.05 and pg < 0.05)
        res[cid] = dict(n=int(ok.sum()), median=float(np.nanmedian(real)), median_comparison=float(np.nanmedian(comp)), median_difference=float(np.median(d[ok])) if ok.any() else None, sign_p=p, passed=bool(passed),
                        controls=dict(mismatch_below_true_pair_p=pn, right_gene_beats_wrong_gene_p=pg, ok=c_ok), verdict=("PASS" if passed else "FAIL") if c_ok else "VOID (controls)")
    claim(f"CG-{ct}-REP", v("r_right"), v("r_rep"), "notworse", (v("r_rep"), v("r_mismatch")), (v("r_right"), v("r_wrong")))
    claim(f"CG-{ct}-RES", v("r_right_res"), v("r_rep_res"), "notworse", (v("r_rep_res"), v("r_mismatch_res")), (v("r_right_res"), v("r_wrong_res")))
    claim(f"CG-{ct}-MS", v("r_right"), v("r_ms"), "gain", (v("r_rep"), v("r_mismatch")), (v("r_right"), v("r_wrong")))
    if ct == "K562" and np.isfinite(v("r_sep")).any():
        claim("CG-K562-SEP", v("r_right_gw"), v("r_sep"), "notworse", (v("r_sep"), v("r_sep_mismatch")), (v("r_right_gw"), v("r_wrong_gw")))
    return res


def by_bin(rows):
    keys = ("r_rep", "r_right", "r_ms", "r_wrong", "r_rep_res", "r_right_res", "r_self", "r_sep", "r_right_gw"); out = {}
    for b in sorted({r["bin"] for r in rows}):
        R = [r for r in rows if r["bin"] == b and r["split"] == "EXAM"]
        out[str(b)] = dict(n=len(R), strength=[float(np.min([r["strength"] for r in R])), float(np.max([r["strength"] for r in R]))] if R else None,
                           **{k: (float(np.nanmedian([r[k] for r in R if k in r])) if any(k in r for r in R) else None) for k in keys})
        if out[str(b)]["r_rep"] is not None:
            out[str(b)]["perfect_predictor_about"] = float(math.sqrt(max(out[str(b)]["r_rep"], 0.0)))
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


def score_step(B, cells, work, out):
    preds = [json.loads(x) for x in open(os.path.join(out, "predictions.jsonl"))] if os.path.exists(os.path.join(out, "predictions.jsonl")) else []
    R = dict(what="CGCEIL results", code=code_sha(), model=B["settings"]["model"], revision=B["settings"]["revision"], cells={}, claims={})
    for ct in cells:
        if not os.path.exists(os.path.join(out, f"data_{ct}.json")):
            continue
        rows, ps = score_cell(B, ct, out, work, preds); dev = [r for r in rows if r["split"] == "DEV" and "r_right" in r]
        R["cells"][ct] = dict(parse=ps, dev_pipeline_check=dict(n=len(dev), median_r_rep=float(np.nanmedian([r["r_rep"] for r in dev])) if dev else None), by_strength=by_bin(rows),
                              per_switch_off=[{k: (round(v, 4) if isinstance(v, float) else v) for k, v in r.items()} for r in rows])
        if any(r["split"] == "EXAM" and "r_right" in r for r in rows):
            R["claims"].update(judge(ct, rows))
    ids = sorted(R["claims"]); q = bh([R["claims"][c]["sign_p"] for c in ids]) if ids else []
    for c, x in zip(ids, q):
        R["claims"][c]["bh_q"] = float(x); R["claims"][c]["counts"] = bool(R["claims"][c]["verdict"] == "PASS" and x < 0.10)
    json.dump(clean(R), open(os.path.join(out, "CGCEIL_results.json"), "w"), indent=1)
    log("results written:", os.path.join(out, "CGCEIL_results.json"))
    for c in ids:
        x = R["claims"][c]; log(f"  {c:16s} {x['verdict']:16s} CellGemma {x['median']:.3f} vs {x['median_comparison']:.3f} (median difference {x['median_difference']:+.3f}, n {x['n']}, q {x['bh_q']:.3g})")
    return R


def main():
    a = argparse.ArgumentParser(); a.add_argument("step", choices=["data", "predict", "score", "all"]); a.add_argument("--bundle", default=os.path.join(HERE, "bundle.json")); a.add_argument("--work", default="/content/cg_work")
    a.add_argument("--out", default="/content/cg_out"); a.add_argument("--cells", default=",".join(CELLS)); x = a.parse_args()
    B = json.load(open(x.bundle)); cells = [c.strip().upper() for c in x.cells.split(",") if c.strip()]; os.makedirs(x.out, exist_ok=True); os.makedirs(x.work, exist_ok=True); log("code", code_sha())
    if x.step in ("data", "all"):
        for ct in cells:
            if os.path.exists(os.path.join(x.out, f"data_{ct}.json")):
                log(ct, "data already prepared"); continue
            data_step(ct, B, x.work, x.out)
    if x.step in ("predict", "all"):
        predict_step(B, cells, x.work, x.out)
    if x.step in ("score", "all"):
        score_step(B, cells, x.work, x.out)


if __name__ == "__main__":
    main()

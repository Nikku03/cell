"""CPU dry run of colab/cellgemma/ceil10.py on MADE-UP data (no real measurement, no CellGemma): every file format the test reads is written
small and fake (h5ad old dense, new CSR, column-stored CSC, int64 counts with mouse genes, raw.X log-normalised, parquet token lists with and
without a marker token, an uncompressed .gctx), then the data step, the scoring and the claim rules run on them. Two fake 'CellGemma' outputs:
ORACLE (lists each unit's true change beyond the usual response, ranked) and RANDOM (random gene lists). Pipeline checks only:
ORACLE must give no VOID claim and pass MS where the made-up effects are clear; RANDOM must pass nothing.
Run: python3 -I rem/atlas/cg10_trial.py [bundle10.json | bundleq.json]   (the quick version uses its own settings: 20 EXAM units, no DEV)
"""
import copy
import importlib.util
import json
import os
import shutil
import sys

import h5py
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.normpath(os.path.join(HERE, "..", ".."))
RAW = os.path.join(HERE, "_cache", "cellgemma_raw"); BUNDLE = sys.argv[1] if len(sys.argv) > 1 else "bundle10.json"; W = os.path.join(HERE, "_cache", "cg10_trial_" + BUNDLE.split(".")[0])
s_ = importlib.util.spec_from_file_location("ceil10", os.path.join(ROOT, "colab", "cellgemma", "ceil10.py")); C = importlib.util.module_from_spec(s_); s_.loader.exec_module(C)
NG = 1200                                                                                    # measured genes per made-up file


def put_col(grp, k, val, old):
    val = np.asarray(val)
    if val.dtype.kind in "OUS":
        s = np.array(["nan" if v is None else str(v) for v in val]); cats, codes = np.unique(s[s != "nan"], return_inverse=False), None
        codes = np.array([-1 if v == "nan" else int(np.searchsorted(cats, v)) for v in s], dtype=np.int32)
        if old:
            grp[k] = codes; grp.require_group("__categories")[k] = cats.astype("S")
        else:
            g2 = grp.create_group(k); g2["categories"] = cats.astype("S"); g2["codes"] = codes
    else:
        grp[k] = val


def write_h5ad(path, X, obs, var_index, var_cols=None, old=True, fmt="dense", raw=False):
    import scipy.sparse as sp
    with h5py.File(path, "w") as f:
        tgt = f.create_group("raw") if raw else f
        if fmt == "dense":
            tgt["X"] = X.astype(np.float32)
        else:
            M = sp.csr_matrix(X) if fmt in ("csr", "csr64") else sp.csc_matrix(X); g = tgt.create_group("X"); g.attrs["encoding-type"] = "csr_matrix" if fmt != "csc" else "csc_matrix"; g.attrs["shape"] = np.array(X.shape)
            g["data"] = M.data.astype(np.int64 if fmt == "csr64" else np.float32); g["indices"] = M.indices; g["indptr"] = M.indptr
        if raw:
            f["X"] = np.zeros((X.shape[0], 1), np.float32)
        o = f.create_group("obs"); v = tgt.create_group("var")
        o.attrs["_index"] = "cell"; o["cell"] = np.array([f"c{i}" for i in range(X.shape[0])], dtype="S")
        v.attrs["_index"] = "gene_symbol"; v["gene_symbol"] = np.array(var_index, dtype="S")
        for k, val in obs.items():
            put_col(o, k, val, old)
        for k, val in (var_cols or {}).items():
            put_col(v, k, val, old)


class Fake:
    """made-up truth: per context a base level, per unit an effect (shared part + own part, strength varies), cells drawn per run."""

    def __init__(self, genes, seed):
        self.rng = np.random.default_rng(seed); self.genes = genes; g = len(genes); self.shared = self.rng.normal(0, 0.12, g); self.base = {}; self.eff = {}

    def ctx_base(self, c):
        if c not in self.base:
            self.base[c] = self.rng.gamma(0.6, 2.0, len(self.genes))
        return self.base[c]

    def unit(self, c, p):
        if (c, p) not in self.eff:
            s = self.rng.uniform(0.05, 1.2); self.eff[(c, p)] = self.shared + self.rng.normal(0, 1, len(self.genes)) * s * 0.6
        return self.eff[(c, p)]

    def cells(self, c, p, n):
        lam = self.ctx_base(c) * (np.exp(self.unit(c, p)) if p else 1.0); return self.rng.poisson(lam[None, :] * self.rng.gamma(5, 0.2, (n, 1)))


def pick_genes(dec, n, seed):
    rng = np.random.default_rng(seed); g = sorted(dec); return [g[i] for i in sorted(rng.choice(len(g), n, replace=False))]


def targets(B, kg, k, seed):
    rng = np.random.default_rng(seed); cand = sorted(g for g in kg if B["chrom_by_symbol"].get(g) in [str(c) for c in range(1, 23)]); return [cand[i] for i in rng.choice(len(cand), k, replace=False)]


def cell_table(F, units, ctxs, per=(24, 24), ctrl_per=200):
    """rows: (ctx, pert, run) for every cell; pert '' = control."""
    X, lab = [], []
    for c in ctxs:
        for h in (0, 1):
            X.append(F.cells(c, "", ctrl_per)); lab += [(c, "", h)] * ctrl_per
    for c, p in units:
        for h in (0, 1):
            X.append(F.cells(c, p, per[h])); lab += [(c, p, h)] * per[h]
    return np.concatenate(X).astype(np.float32), lab


def make(E, B, kg, dec, out_dir):
    """writes the made-up file(s) of one entry and returns (entry as the test sees it, truth: unit id -> effect over the measured genes)."""
    genes = pick_genes(dec, NG, sum(map(ord, E["id"]))); F = Fake(genes, 11 + len(E["id"])); E = copy.deepcopy(E); a = E["adapter"]; rng = np.random.default_rng(5)
    def file(name):
        p = os.path.join(out_dir, name); E["files"] = [dict(url="file://none", file=name, bytes=None)]; return p
    if a == "pooled":
        T = targets(B, kg, 70, 4); E["files"] = []
        for tag, seed in (("ess", 500), ("gw", 900)):
            rows, names, nc = [], [], []
            for k, t in enumerate(T):
                n = int(rng.integers(40, 120)); rows.append(F.cells(E["context"], t, n).mean(0)); names.append(f"{k}_{t}_P1P2_ENSGFAKE"); nc.append(n)
            rows.append(F.cells(E["context"], "", 600).mean(0)); names.append("9999_non-targeting_non-targeting_non-targeting"); nc.append(600)
            write_h5ad(os.path.join(out_dir, f"pool_{tag}.h5ad"), np.array(rows), dict(gene_transcript=np.array(names, dtype=object), num_cells_filtered=np.array(nc, float)), genes, dict(gene_name=genes), old=True)
            E["files"].append(dict(url="file://none", file=f"pool_{tag}.h5ad", bytes=None))
        truth = {f"{E['context']}|{t}": F.unit(E["context"], t) for t in T}
    elif a == "screen":
        T = targets(B, kg, 70, 1); X, lab = cell_table(F, [(E["context"], t) for t in T], [E["context"]])
        gem = [h + 1 + 2 * int(rng.integers(0, 2)) for (_, _, h) in lab]                     # GEM groups 1..4: run A = 1, 3; run B = 2, 4
        write_h5ad(file("screen.h5ad"), X, dict(gene=np.array([p or "non-targeting" for _, p, _ in lab], dtype=object), gem_group=np.array(gem)), genes, dict(gene_name=genes), old=True)
        if E.get("separate"):
            for tag, seed in (("ess", 500), ("gw", 900)):
                rows, names, nc = [], [], []
                for k, t in enumerate(T):
                    rows.append(F.cells(E["context"], t, 60).mean(0)); names.append(f"{k}_{t}_P1P2_ENSGFAKE"); nc.append(60)
                rows.append(F.cells(E["context"], "", 600).mean(0)); names.append("9999_non-targeting_non-targeting_non-targeting"); nc.append(600)
                write_h5ad(os.path.join(out_dir, f"bulk_{tag}.h5ad"), np.array(rows), dict(gene_transcript=np.array(names, dtype=object), num_cells_filtered=np.array(nc, float)), genes, dict(gene_name=genes), old=True)
                E["separate"][tag] = dict(url="file://none", file=f"bulk_{tag}.h5ad", bytes=None)
        truth = {f"{E['context']}|{t}": F.unit(E["context"], t) for t in T}
    elif a == "norman":
        T = targets(B, kg, 60, 2); U = [t for t in T[:40]] + [f"{T[40 + i]}_{T[50 + i]}" for i in range(10)]
        keyf = lambda u: "+".join(sorted(u.split("_"))); X, lab = cell_table(F, [("K562", u) for u in U], ["K562"])
        gem = [h + 1 + 2 * int(rng.integers(0, 4)) for (_, _, h) in lab]; one = rng.random(len(lab)) > 0.05
        write_h5ad(file("norman.h5ad"), X, dict(perturbation=np.array([p or "control" for _, p, _ in lab], dtype=object), gemgroup=np.array(gem), number_of_cells=np.where(one, 1, 2), good_coverage=np.ones(len(lab), bool)), genes, old=False, fmt="csc")
        truth = {f"K562|{keyf(u)}": F.unit("K562", u) for u in U}
    elif a == "vcc":
        T = targets(B, kg, 60, 3); X, lab = cell_table(F, [("H1", t) for t in T], ["H1"]); batches = [f"Flex_{1 + i // 16}_{1 + i % 16:02d}" for i in range(48)]
        bt = [batches[2 * int(rng.integers(0, 24)) + h] for (_, _, h) in lab]
        write_h5ad(file("vcc.h5ad"), X, dict(target_gene=np.array([p or "non-targeting" for _, p, _ in lab], dtype=object), batch=np.array(bt, dtype=object)), genes, old=False, fmt="csr")
        truth = {f"H1|{t}": F.unit("H1", t) for t in T}
    elif a == "sciplex":
        drugs = [f"Drug{k}" for k in range(20)]; U = [(c, f"{d}@{dose}") for c in ("A549", "K562", "MCF7") for d in drugs for dose in (100, 10000)]
        X, lab = cell_table(F, U, ["A549", "K562", "MCF7"], per=(22, 22)); n = len(lab)
        mouse = ["Mfake" + str(i) for i in range(30)]; Xm = np.concatenate([X, rng.poisson(1.0, (n, 30))], 1); var = genes + mouse; ens = [f"ENSG{i:011d}" for i in range(NG)] + [f"ENSMUSG{i:011d}" for i in range(30)]
        cl = np.array([c for c, _, _ in lab], dtype=object); cl[:15] = None
        write_h5ad(file("sciplex.h5ad"), Xm, dict(cell_line=cl, replicate=np.array(["rep1" if h == 0 else "rep2" for _, _, h in lab], dtype=object), time=np.full(n, 24.0),
                                                  perturbation=np.array([p.split("@")[0] if p else "control" for _, p, _ in lab], dtype=object), dose_value=np.array([float(p.split("@")[1]) if p else 0.0 for _, p, _ in lab])),
                   var, dict(ensembl_id=np.array(ens, dtype=object)), old=False, fmt="csr64")
        E["smiles"] = {C.drug_key(d): "CCO" for d in drugs}; truth = {f"{c}|{p}": F.unit(c, p) for c, p in U}
    elif a == "dong":
        cts = [f"Type{k}" for k in range(10)]; conds = ["IFNb", "IFNg", "IFNb+ IFNg"]; U = [(c, p) for c in cts for p in conds]
        X, lab = cell_table(F, U, cts, per=(30, 30), ctrl_per=120); tot = X.sum(1); lg = np.log1p(X / np.maximum(tot[:, None], 1) * 2856)
        write_h5ad(file("dong.h5ad"), lg, dict(perturbation=np.array([p or "No stimulation" for _, p, _ in lab], dtype=object), cell_type0528=np.array([c for c, _, _ in lab], dtype=object), total_counts=tot.astype(float)),
                   genes, old=False, fmt="csr", raw=True)
        truth = {f"{c}|{p}": F.unit(c, p) for c, p in U}                               # halves are random in the test: made-up labels only set cell counts
    elif a in ("tahoe", "emeraldbay"):
        import pyarrow as pa
        import pyarrow.parquet as pq
        lines = [f"CVCL_{k:04d}" for k in range(6)]; drugs = [f"Drug{k}" for k in range(16)]; P = E["parquet"]
        tok = {g: 1000 + i for i, g in enumerate(genes)}; P["tok2sym"] = {str(t): g for g, t in tok.items()}; P["smiles"] = {C.drug_key(d): "CCO" for d in drugs}
        if a == "tahoe":
            samples = {}; U = [(c, f"{d}@5") for c in lines for d in drugs]
            for h in (0, 1):
                samples[f"smp_c{h}"] = ["", h]
                for k, d in enumerate(drugs):
                    samples[f"smp_{h}_{k}"] = [f"{d}@5", h]
            samples["smp_other"] = ["Other@5", -1]; P["samples"] = {k: v for k, v in samples.items() if v[1] >= 0}; P["plates"] = ["plate6", "plate14"]
        else:
            U = [(c, f"{d}@1") for c in lines for d in drugs[:10]] + [(c, f"{drugs[10 + i]}@0.5 + {drugs[i]}@1") for c in lines for i in range(5)]; P["control"] = "DMSO_TF"; P["exclude"] = ["DMSO_T0"]
        X, lab = cell_table(F, U, lines, per=(35, 35), ctrl_per=100); rows = []
        for (c, p, h), x in zip(lab, X):
            nz = np.nonzero(x)[0]; gl = [tok[genes[i]] for i in nz]; vl = [float(x[i]) for i in nz]
            if a == "tahoe":
                smp = "smp_c" + str(h) if p == "" else f"smp_{h}_{drugs.index(p.split('@')[0])}"; rows.append(dict(genes=[1] + gl, expressions=[-2.0] + vl, sample=smp, cell_line_id=c))
            else:
                order = rng.permutation(len(gl)); tup = [("DMSO_TF", 0.0, "uM")] if p == "" else [(x.split("@")[0], float(x.split("@")[1]), "uM") for x in reversed(p.split(" + "))]
                rows.append(dict(genes=[gl[i] for i in order], expressions=[vl[i] for i in order], drugname_drugconc=str(tup), cell_line=c, BARCODE_SUB_LIB_ID=f"01_01_05-lib_{300 + 2 * int(rng.integers(0, 10)) + (1 - h)}"))
        rows += [dict(rows[0], **({"sample": "smp_other"} if a == "tahoe" else {"drugname_drugconc": "[('DMSO_T0', 0.0, 'uM')]"}))] * 50
        shards = [0, 1]; P["shards"] = shards; os.makedirs(os.path.join(W, "work", "shards"), exist_ok=True); order = rng.permutation(len(rows))
        for s in shards:
            part = [rows[i] for i in order[s::2]]; cols = {k: [r[k] for r in part] for k in part[0]}
            t = pa.table({k: (pa.array(v, type=pa.list_(pa.int64())) if k == "genes" else pa.array(v, type=pa.list_(pa.float32() if a == "tahoe" else pa.float64())) if k == "expressions" else pa.array(v)) for k, v in cols.items()})
            pq.write_table(t, os.path.join(W, "work", "shards", P["pattern"].format(k=s).replace("/", "_")), row_group_size=500)
        truth = {f"{c}|{' + '.join(sorted(p.split(' + ')))}": F.unit(c, p) for c, p in U}
    elif a == "l1000":
        lines = ["MCF7", "A375"]; perts = [f"BRD-K{k:08d}" for k in range(30)]; L = E["l1000"]; plates = {}; units, dmso, prun = [], {}, {}
        lvl = {c: rng.normal(7, 2, NG) for c in lines}; cols, vals = [], []
        for c in lines:
            for h in (0, 1):
                for b in range(3):
                    pl = f"PL{b}_{c}_24H_X{h + 1}_B1"; pe = rng.normal(0, 0.3, NG); prun[pl] = [c, h]; dmso[pl] = []
                    for w in range(4):
                        i = f"{pl}:D{w:02d}"; cols.append(i); vals.append(lvl[c] + pe + rng.normal(0, 0.25, NG)); dmso[pl].append(i)
                    for k in range(b * 10, b * 10 + 10):
                        p = f"{perts[k]}@10"; i = f"{pl}:T{k:02d}"; eff = F.unit(c, p) * 0.8; cols.append(i); vals.append(lvl[c] + pe + eff + rng.normal(0, 0.25, NG)); units.append([c, p, h, i, pl])
        ent = [str(100 + i) for i in range(NG)]; L.update(units=units, dmso=dmso, plate_run=prun, names={p: f"compound{p[-3:]}" for p in perts}, smiles={p: "CCO" for p in perts}, entrez2sym=dict(zip(ent, genes)))
        path = os.path.join(W, "work", E["files"][0]["file"][:-3])
        with h5py.File(path, "w") as f:
            f["0/DATA/0/matrix"] = np.array(vals, np.float32); f["0/META/COL/id"] = np.array(cols, dtype="S"); f["0/META/ROW/id"] = np.array(ent, dtype="S")
        truth = {f"{c}|{p}": F.unit(c, p) * 0.8 for c in lines for p in [f"{q}@10" for q in perts]}
    elif a == "parse":
        import zipfile
        import scipy.sparse as sp
        cts = ["CD14_Mono", "NK_CD56low", "CD4_Naive_T_cell_"]; cyt = [k for k, v in E["parse"]["cytokine_genes"].items() if v][:14]; P = E["parse"]; P["cell_types"] = cts
        P["cytokine_genes"] = {k: P["cytokine_genes"][k] for k in cyt + ["LT-alpha2-beta1"]}; donors = [f"Donor{k}" for k in range(1, 13)]; zp = file("parse.zip")
        with zipfile.ZipFile(zp, "w", zipfile.ZIP_DEFLATED) as z:
            for ct in cts:
                for cy in ["PBS"] + cyt + ["LT-alpha2-beta1"]:
                    n = rng.integers(3, 30, 12); X = np.stack([F.cells(ct, "" if cy == "PBS" else cy, int(k)).sum(0) for k in n]); tmp = os.path.join(out_dir, "m.h5ad")
                    write_h5ad(tmp, X, dict(donor=np.array(donors, dtype=object), psbulk_n_cells=n.astype(float), cytokine=np.array([cy] * 12, dtype=object)), genes, old=False, fmt="csr")
                    z.write(tmp, P["member"].format(ct=ct, cy=cy)); os.remove(tmp)
        truth = {f"{ct}|{cy}": F.unit(ct, cy) for ct in cts for cy in cyt}
    elif a == "tisch":
        import csv
        import scipy.sparse as sp
        truth = {}
        for d in E["tisch"]["datasets"]:
            cts = [f"Type{k}" for k in range(10)]; pats = [f"P{k}" for k in range(6)]; tr = d["treated"][0]; treat = "aPD1" if d["prefix"].startswith("BCC") else "Ibrutinib"; rows, Xs = [], []
            for ct in cts:
                ctx = f"{d['prefix']}|{ct}"
                for pt in pats:
                    for when, p in ((d["control"][0], ""), (tr, treat)):
                        x = F.cells(ctx, p, 15); Xs.append(x)
                        rows += [{"Cell": f"{d['id']}_{ctx}_{pt}_{when}_{i}", "Patient": pt, d["time_col"]: when, d["treatment_col"]: treat if p else "None", d["ctx_col"]: ct} for i in range(len(x))]
                truth[f"{ctx}|{treat}"] = F.unit(ctx, treat)
            X = np.concatenate(Xs).astype(float); V = np.log1p(X / np.maximum(X.sum(1, keepdims=True), 1) * 1e4); order = rng.permutation(len(rows)); V = V[order]; rows = [rows[i] for i in order]
            M = sp.csr_matrix(V.astype(np.float32))
            with h5py.File(os.path.join(out_dir, d["id"] + "_expression.h5"), "w") as f:
                g = f.create_group("matrix"); g["data"] = M.data; g["indices"] = M.indices; g["indptr"] = M.indptr; g["shape"] = np.array([len(genes), len(rows)]); g["barcodes"] = np.array([r["Cell"] for r in rows], dtype="S")
                g["features/name"] = np.array(genes, dtype="S")
            with open(os.path.join(out_dir, d["id"] + "_meta.tsv"), "w", newline="") as fh:
                w = csv.DictWriter(fh, fieldnames=list(rows[0]), delimiter="\t"); w.writeheader(); w.writerows(rows)
    return E, truth, genes


def main():
    if os.path.exists(W):
        shutil.rmtree(W)
    os.makedirs(os.path.join(W, "work", "cellgemma")); B = json.load(open(os.path.join(ROOT, "colab", "cellgemma", BUNDLE))); C.BUNDLE = os.path.join(ROOT, "colab", "cellgemma", BUNDLE)
    os.symlink(os.path.join(RAW, "kg_sentences.json"), os.path.join(W, "work", "cellgemma", "kg_sentences.json")); os.symlink(os.path.join(RAW, "decoders"), os.path.join(W, "work", "cellgemma", "decoders"))
    kg = sorted(k.upper() for k in json.load(open(os.path.join(RAW, "kg_sentences.json")))); B["settings"].update(min_cells_per_half=10) if BUNDLE != "bundle10.json" else B["settings"].update(exam_per_bin=3, dev_per_bin=1, twice_per_bin=1, min_cells_per_half=10)
    checks = {}; out = os.path.join(W, "out"); os.makedirs(out); ents, truths = [], {}
    for E0 in B["entries"]:
        dec = sorted({g.upper() for g in json.load(open(os.path.join(RAW, "decoders", E0["decoder"], "mean_delta_global.json")))} & set(kg) if E0["adapter"] != "dong" else {g.upper() for g in json.load(open(os.path.join(RAW, "decoders", E0["decoder"], "mean_delta_global.json")))})
        if B.get("export_genes"):
            dec = sorted(set(dec) & set(B["export_genes"]))
        E, truth, genes = make(E0, B, kg, dec, os.path.join(W, "work")); E.pop("needs_user_file", None); ents.append(E); truths[E["id"]] = (truth, genes)
        C.data_step(B, [E], os.path.join(W, "work"), out)
        info = json.load(open(os.path.join(out, f"units_{E['id']}.json"))); z = np.load(os.path.join(out, f"units_{E['id']}.npz"))
        checks[E["id"]] = dict(units=info["info"]["units"], eligible=info["info"]["eligible"], exam=sum(r["split"] == "EXAM" for r in info["units"]), dev=sum(r["split"] == "DEV" for r in info["units"]),
                               genes_scored=int(len(z["genes"])), sep="sep_gw" in z.files, dtype=str(z["dA"].dtype), example_prompt_perturbation=C.pert_text(info["units"][0]["spec"], {k.upper(): v for k, v in json.load(open(os.path.join(RAW, "kg_sentences.json"))).items()})[:120])
        left = [p for p in os.listdir(os.path.join(W, "work")) if p.endswith((".h5ad", ".gctx", ".zip", ".h5", ".tsv")) or p == "shards" and os.listdir(os.path.join(W, "work", "shards"))]
        checks[E["id"]]["inputs_deleted_after_use"] = not left
    if B["settings"].get("export_cap"):
        return export_checks(B, ents, truths, checks, out)
    rng = np.random.default_rng(3)
    for name in ("ORACLE", "RANDOM"):
        o2 = os.path.join(W, "out_" + name); shutil.copytree(out, o2)
        with open(os.path.join(o2, "predictions.jsonl"), "w") as f:
            for E in ents:
                U, genes, gi, ctl, base = C.prompt_parts(B, E, o2, os.path.join(W, "work")); truth, tg = truths[E["id"]]; z = np.load(os.path.join(o2, f"units_{E['id']}.npz")); sg = [str(g) for g in z["genes"]]
                tix = {g.upper(): i for i, g in enumerate(tg)}
                for uid, kind, spec, c in C.jobs_for(U):
                    if name == "ORACLE":
                        given = uid if kind != "wrong" else next(r["wrong_id"] for r in U["units"] if r["id"] == uid)
                        eff = truth.get(given); t = np.zeros(len(genes))
                        if eff is not None:
                            for g in sg:
                                t[gi[g]] = eff[tix[g]] if g in tix else 0.0
                        ms = base[c] - ctl[c]; res = np.where(ctl[c] > 0, t - ms, 0.0); oo = np.argsort(-np.abs(res)); text = " ".join(("+" if res[i] > 0 else "-") + genes[i] for i in oo[:300] if res[i] != 0)
                    else:
                        text = " ".join(("+" if rng.random() < 0.5 else "-") + g for g in rng.choice(sg, 200, replace=False))
                    f.write(json.dumps(dict(entry=E["id"], unit=uid, kind=kind, text=text)) + "\n")
        R = C.score_step(B, ents, os.path.join(W, "work"), o2)
        checks[name] = {c: dict(verdict=x["verdict"], cellgemma=round(x["median"], 3), comparison=round(x["median_comparison"], 3), n=x["n"], controls_ok=x["controls"]["ok"]) for c, x in R["claims"].items()}
    ok_or = all(v["verdict"] != "VOID (controls)" for v in checks["ORACLE"].values()); ok_rnd = all(v["verdict"] != "PASS" for v in checks["RANDOM"].values())
    ms_pass = sorted(c for c, v in checks["ORACLE"].items() if c.endswith("-MS") and v["verdict"] == "PASS")
    checks["summary"] = dict(oracle_no_void=ok_or, random_passes_nothing=ok_rnd, oracle_ms_passes=ms_pass, entries=len(ents), all_inputs_deleted=all(checks[E["id"]]["inputs_deleted_after_use"] for E in ents))
    checks["pipeline_ok"] = bool(ok_or and ok_rnd and len(ms_pass) >= len(ents) - 2)
    os.makedirs(os.path.join(ROOT, "outputs", "cellgemma"), exist_ok=True); json.dump(checks, open(os.path.join(ROOT, "outputs", "cellgemma", "cg10_trial.json" if BUNDLE == "bundle10.json" else "cg10q_trial.json"), "w"), indent=1)
    print(json.dumps(checks["summary"], indent=1), "\npipeline_ok", checks["pipeline_ok"]); shutil.rmtree(W)


def export_checks(B, ents, truths, checks, out):
    """data-only export: pack, rejoin the parts as Claude will, and check that the two runs of a unit agree more than runs of different units,
    and that the saved change follows the made-up truth."""
    import hashlib
    import io
    import tarfile
    C.pack_step(B, out); pdir = os.path.join(out, "parts"); man = json.load(open(os.path.join(pdir, "cellbrain_data10_manifest.json")))
    data = b"".join(open(os.path.join(pdir, p["name"]), "rb").read() for p in man["parts"]); ok_sha = hashlib.sha256(data).hexdigest() == man["tar_sha256"]
    t = tarfile.open(fileobj=io.BytesIO(data)); res = {}
    for E in ents:
        z = np.load(io.BytesIO(t.extractfile(f"units_{E['id']}.npz").read())); U = json.loads(t.extractfile(f"units_{E['id']}.json").read()); truth, tg = truths[E["id"]]; ti = {g.upper(): i for i, g in enumerate(tg)}
        sg = [str(g) for g in z["genes"]]; col = np.array([ti.get(g, -1) for g in sg]); A, Bv = z["dA"].astype(float), z["dB"].astype(float); own, other, tr = [], [], []
        for k, r in enumerate(U["units"]):
            own.append(C.pr(A[k], Bv[k])); other.append(C.pr(A[k], Bv[(k + 1) % len(U["units"])]))
            eff = truth.get(r["id"])
            if eff is not None:
                tr.append(C.pr(A[k][col >= 0], eff[col[col >= 0]]))
        res[E["id"]] = dict(units=len(U["units"]), dtype=str(z["dA"].dtype), r_own_runs=round(float(np.nanmedian(own)), 3), r_other_unit=round(float(np.nanmedian(other)), 3), r_truth=round(float(np.nanmedian(tr)), 3) if tr else None, sep="sep_gw" in z.files)
    ok = ok_sha and all(v["r_own_runs"] > v["r_other_unit"] + 0.1 and v["dtype"] == "float16" for v in res.values())
    out_j = dict(entries=checks, export=res, parts=len(man["parts"]), tar_mb=round(man["tar_bytes"] / 1e6, 2), rejoined_sha_ok=ok_sha, pipeline_ok=bool(ok))
    json.dump(out_j, open(os.path.join(ROOT, "outputs", "cellgemma", "cgx_trial.json"), "w"), indent=1); print(json.dumps(res, indent=1), "\nparts", len(man["parts"]), "sha ok", ok_sha, "\npipeline_ok", ok); shutil.rmtree(W)


if __name__ == "__main__":
    main()

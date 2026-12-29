"""CPU dry run of colab/cellgemma/ceiltest.py on MADE-UP data (no real measurement, no CellGemma): checks the data reading (both .h5ad encodings),
the halves, the selection, the numpy decoder and the scoring. Two fake 'CellGemma' outputs: ORACLE (lists the true switch-off-specific changes,
ranked) must score high, pass the gene check and the mismatch control; RANDOM (random gene lists) must not pass. Shows pipeline checks only.
Run: python3 -I rem/atlas/cgceil_trial.py"""
import importlib.util
import json
import os
import shutil
import sys

import h5py
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.normpath(os.path.join(HERE, "..", ".."))
RAW = os.path.join(HERE, "_cache", "cellgemma_raw"); W = sys.argv[1] if len(sys.argv) > 1 else os.path.join(HERE, "_cache", "cgceil_trial")
s_ = importlib.util.spec_from_file_location("ceiltest", os.path.join(ROOT, "colab", "cellgemma", "ceiltest.py")); ct = importlib.util.module_from_spec(s_); s_.loader.exec_module(ct)


def write_h5ad(path, X, obs, var_names, old=True, sparse=False):
    with h5py.File(path, "w") as f:
        if sparse:
            import scipy.sparse as sp
            M = sp.csr_matrix(X); g = f.create_group("X"); g.attrs["encoding-type"] = "csr_matrix"; g.attrs["shape"] = np.array(X.shape)
            g["data"], g["indices"], g["indptr"] = M.data.astype(np.float32), M.indices, M.indptr
        else:
            f["X"] = X.astype(np.float32)
        o = f.create_group("obs"); v = f.create_group("var")
        o.attrs["_index"] = "cell"; o["cell"] = np.array([f"c{i}" for i in range(X.shape[0])], dtype="S")
        v.attrs["_index"] = "gene_id"; v["gene_id"] = np.array([f"ENSGFAKE{i:05d}" for i in range(len(var_names))], dtype="S")
        for grp, cols in ((o, obs), (v, {"gene_name": var_names})):
            for k, val in cols.items():
                val = np.asarray(val)
                if val.dtype.kind in "OUS":
                    cats, codes = np.unique(val.astype(str), return_inverse=True)
                    if old:
                        grp[k] = codes.astype(np.int32); grp.require_group("__categories")[k] = cats.astype("S")
                    else:
                        g2 = grp.create_group(k); g2["categories"] = cats.astype("S"); g2["codes"] = codes.astype(np.int32)
                else:
                    grp[k] = val


def make(B):
    rng = np.random.default_rng(7); md = json.load(open(os.path.join(RAW, "decoders", "k562", "mean_delta_global.json"))); kg = json.load(open(os.path.join(RAW, "kg_sentences.json")))
    genes = [g for g in list(md)[:20000] if g.upper() in B["chrom_by_symbol"]][:1200]
    targets = [g for g in kg if B["chrom_by_symbol"].get(g.upper()) in [str(c) for c in range(1, 23)] and g not in genes][:120]
    base = rng.gamma(0.6, 2.0, len(genes)); shared = rng.normal(0, 0.15, len(genes)); strength = rng.uniform(0, 1.2, len(targets)); spec = rng.normal(0, 1, (len(targets), len(genes))) * strength[:, None] * 0.6
    def cells(n, eff, noise_seed):
        r = np.random.default_rng(noise_seed); lam = base * np.exp(eff); return r.poisson(np.broadcast_to(lam, (n, len(genes))) * r.gamma(5, 0.2, (n, 1)))
    Xs, lab, gem = [], [], []
    for k, t in enumerate(targets):
        Xs.append(cells(48, shared + spec[k], 100 + k)); lab += [t] * 48; gem += list(np.tile([1, 2, 3, 4], 12))
    Xs.append(cells(600, 0.0 * shared, 1)); lab += ["non-targeting"] * 600; gem += list(np.tile([1, 2, 3, 4], 150))
    X = np.concatenate(Xs).astype(np.float32); truth = {t: shared + spec[k] for k, t in enumerate(targets)}
    sc = os.path.join(W, "sc.h5ad"); write_h5ad(sc, X, dict(gene=np.array(lab, dtype=object), gem_group=np.array(gem)), genes, old=True)
    sc2 = os.path.join(W, "sc_new_sparse.h5ad"); write_h5ad(sc2, X, dict(gene=np.array(lab, dtype=object), gem_group=np.array(gem)), genes, old=False, sparse=True)
    for tag, seed in (("ess", 500), ("gw", 900)):                      # two 'separate experiments': pooled mean counts per cell
        rows, names, nc = [], [], []
        for k, t in enumerate(targets):
            rows.append(cells(60, shared + spec[k], seed + k).mean(0)); names.append(f"{k}_{t}_P1P2_ENSGFAKE"); nc.append(60)
        rows.append(cells(600, 0.0 * shared, seed).mean(0)); names.append("9999_non-targeting_non-targeting_non-targeting"); nc.append(600)
        write_h5ad(os.path.join(W, f"bulk_{tag}.h5ad"), np.array(rows), dict(gene_transcript=np.array(names, dtype=object), num_cells_filtered=np.array(nc, float)), genes, old=True)
    return genes, targets, truth, sc, sc2


def main():
    if os.path.exists(W):
        shutil.rmtree(W)
    os.makedirs(os.path.join(W, "cellgemma", "decoders", "k562")); B = json.load(open(os.path.join(ROOT, "colab", "cellgemma", "bundle.json")))
    for f in ("kg_sentences.json", "decoders/k562/mean_delta_global.json", "decoders/k562/model.safetensors"):
        os.symlink(os.path.join(RAW, f), os.path.join(W, "cellgemma", f))
    genes, targets, truth, sc, sc2 = make(B); checks = {}
    for label, path in (("old dense", sc), ("new sparse", sc2)):                    # both encodings must give the same pseudobulk
        P = ct.pseudobulk(path, {g.upper() for g in genes}); checks[f"read {label}"] = dict(targets=len(P["targets"]), lanes=P["lanes"], S_sum=float(P["S"].sum()))
    assert checks["read old dense"]["S_sum"] == checks["read new sparse"]["S_sum"], "the two encodings disagree"
    B["settings"].update(exam_per_bin=4, dev_per_bin=1, twice_per_bin=1, min_cells_per_half=10)
    k = B["cells"]["K562"]; k.update(singlecell_file="sc.h5ad", singlecell_bytes=os.path.getsize(sc))
    k["bulk_ess"].update(file="bulk_ess.h5ad", bytes=os.path.getsize(os.path.join(W, "bulk_ess.h5ad"))); k["bulk_gw"].update(file="bulk_gw.h5ad", bytes=os.path.getsize(os.path.join(W, "bulk_gw.h5ad")))
    out = os.path.join(W, "out"); os.makedirs(out); shutil.copy(sc, sc + ".keep"); ct.data_step("K562", B, W, out); os.rename(sc + ".keep", sc)
    info = json.load(open(os.path.join(out, "data_K562.json"))); checks["selection"] = dict(eligible=info["eligible"], selected=len(info["selected"]), exam=sum(r["split"] == "EXAM" for r in info["selected"]))
    _, dgenes, ctl, base = ct.prompt_parts(B, "K562", out, W); ms = base - ctl; rng = np.random.default_rng(3)
    def oracle(sym):
        t = np.zeros(len(dgenes)); gi = {g: i for i, g in enumerate(dgenes)}
        for g, x in zip([g.upper() for g in genes], truth[sym]):
            t[gi[g]] = x
        res = t - ms; o = np.argsort(-np.abs(res)); return " ".join(("+" if res[i] > 0 else "-") + dgenes[i] for i in o[:400] if res[i] != 0)
    def random_text(sym):
        return " ".join(("+" if rng.random() < 0.5 else "-") + g for g in rng.choice([g.upper() for g in genes], 300, replace=False))
    for name, fn in (("ORACLE", oracle), ("RANDOM", random_text)):
        o2 = os.path.join(W, "out_" + name); shutil.copytree(out, o2)
        with open(os.path.join(o2, "predictions.jsonl"), "w") as f:
            for sym, kind, given in ct.jobs_for(info):
                f.write(json.dumps(dict(cell="K562", symbol=sym, kind=kind, given=given, text=fn(given))) + "\n")
        R = ct.score_step(B, ["K562"], W, o2); checks[name] = {c: dict(verdict=x["verdict"], cellgemma=round(x["median"], 3), comparison=round(x["median_comparison"], 3), controls=x["controls"]) for c, x in R["claims"].items()}
    ok = all(v["verdict"] != "VOID (controls)" for v in checks["ORACLE"].values()) and all(v["verdict"] != "PASS" for v in checks["RANDOM"].values()) and checks["ORACLE"]["CG-K562-MS"]["verdict"] == "PASS"
    checks["pipeline_ok"] = bool(ok); json.dump(checks, open(os.path.join(ROOT, "outputs", "cellgemma", "cgceil_trial.json"), "w"), indent=1); print(json.dumps(checks, indent=1)); shutil.rmtree(W)


if __name__ == "__main__":
    main()

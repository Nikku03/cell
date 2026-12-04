"""MARKOVBANK -- the small input bundle for the Markov-chain test (MC1) that runs in Colab (colab/markov/mc1.py).

Asked by the user: "build the markov chain and for test we can use l4 gpu from colab".

The bank stays on this computer. The notebook downloads the big tables itself (Nadig et al. 2025 fold-change tables, figshare
29498366, CC BY 4.0) and CollecTRI (via OmniPath, academic licence; the user downloads it). This bundle carries only small, openly
licensed pieces, so that the Colab run reproduces the bank's exact gene mapping and test sets:
  measured          the brain's 8,248 measured genes (Ensembl; the rows every response is read on)
  cols_<T>          the knockdown columns of each table and the Ensembl ids the bank gave them (HGNC, CC0)
  chrom             chromosome of every knocked-down gene (GENCODE 46 via the bank)
  exported_<S>      genes of the units exported for BR10 / CL10 (excluded from the fresh test sets, as in CL11)
  brain_genes       the 3,740 switch-offs the brain's folds cover (scored in AI2; excluded from the fresh K562 genome-wide set)
  hgnc_sym/ali      HGNC symbol and alias -> Ensembl (CC0), to map CollecTRI's symbols
  complex_*         Complex Portal human complexes (CC0), membership lists
  pathway_*         Reactome pathways of 2-100 genes (CC BY 4.0), membership lists
  ppi_a / ppi_b     Human Protein Atlas consensus protein interactions (CC BY-SA 3.0)
  rna_<cell>        RNA level per gene: K562, HepG2, Jurkat from DepMap 24Q4 (CC BY 4.0), hTERT-RPE1 from the HPA (CC BY-SA 3.0)
Run: python3 -I rem/atlas/markovbank.py      (writes colab/markov/mc_bundle.npz and mc_bundle_info.json)
     python3 -I rem/atlas/markovbank.py kin <agarwal Additional file 2 xlsx> <mathieson Supplementary Data 2 xlsx>   (kin_bundle.npz, see kin())
"""
from __future__ import annotations

import hashlib
import importlib.util
import json
import os
import re
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
R = lambda *p: os.path.normpath(os.path.join(HERE, "..", "..", *p))
OUTD = R("colab", "markov")


def _load(name):
    argv = sys.argv; sys.argv = [sys.argv[0]]
    s = importlib.util.spec_from_file_location(name, os.path.join(HERE, name + ".py")); m = importlib.util.module_from_spec(s); s.loader.exec_module(m)
    sys.argv = argv; return m


def main():
    c10 = _load("celltype10"); cbb, b10 = c10.cbb, c10.b10; fx = b10.fx; os.makedirs(OUTD, exist_ok=True); A = {}
    A["measured"] = c10.gene_space().astype(str)
    tabs = {"K562GW": "XCELL_K562GW", "K562ESS": "XCELL_K562ESS", "HEPG2ESS": "XCELL_HEPG2ESS", "JURKATESS": "XCELL_JURKATESS", "RPE1ESS": "XCELL_RPE1ESS"}
    allk = set()
    for t, L in tabs.items():
        z = np.load(cbb.layer(L)[1]); A[f"cols_{t}"] = z["cols"].astype(str); A[f"colsens_{t}"] = z["cols_ens"].astype(str); allk |= {e for e in A[f"colsens_{t}"] if e}
    W = np.load(cbb.layer("GENEWHOLE_K562")[1]); ch = dict(zip(W["gene"].astype(str), W["chrom"].astype(str))); ks = sorted(e for e in allk if e in ch)
    A["chrom_gene"] = np.array(ks); A["chrom"] = np.array([ch[e] for e in ks])
    z = np.load(cbb.layer("PERTURB10_RUNS")[1])
    for s, E in (("K562ESS", "NADIG_K562"), ("HEPG2ESS", "NADIG_HEPG2"), ("JURKATESS", "NADIG_JURKAT"), ("RPE1ESS", "NADIG_RPE1")):
        A[f"exported_{s}"] = np.array(sorted({e for t in json.loads(str(z[f"units_{E}"]))["targets"] for e in t["ensembl"]}))
    A["brain_genes"] = np.array(sorted(fx.data()["genes"].astype(str)))
    H = cbb.hgnc(); A["hgnc_sym_k"], A["hgnc_sym_v"] = np.array(list(H["sym"].keys())), np.array(list(H["sym"].values()))
    A["hgnc_ali_k"], A["hgnc_ali_v"] = np.array(list(H["ali"].keys())), np.array(list(H["ali"].values()))
    for n, key, lo, hi in (("SETS_COMPLEX", "complex", 2, 10 ** 9), ("SETS_PATHWAY", "pathway", 2, 100)):
        sets = [sorted(set(re.findall(r"ENSG\d+", str(v["members"])))) for v in json.load(open(cbb.layer(n)[1])).values()]
        sets = [m for m in sets if lo <= len(m) <= hi]; A[f"{key}_gene"] = np.array([g for m in sets for g in m]); A[f"{key}_set"] = np.array([i for i, m in enumerate(sets) for _ in m], np.int32)
    p = np.load(cbb.layer("PPI_HPA")[1]); A["ppi_a"], A["ppi_b"] = p["a"].astype(str), p["b"].astype(str)
    E = np.load(cbb.layer("EXPR_DEPMAP")[1]); ec = {c: j for j, c in enumerate(E["cols"].astype(str))}; er = E["rows"].astype(str)
    Hx = np.load(cbb.layer("EXPR_HPA_CELLLINES")[1]); hc = {c: j for j, c in enumerate(Hx["cols"].astype(str))}; hr = Hx["rows"].astype(str)
    for cell, (X, rows, j) in {"K562": (E["X"], er, ec["ACH-000551"]), "HepG2": (E["X"], er, ec["ACH-000739"]), "Jurkat": (E["X"], er, ec["ACH-000995"]),
                               "RPE1": (Hx["X"], hr, hc["hTERT-RPE1"])}.items():
        A[f"rna_{cell}_gene"] = rows; A[f"rna_{cell}"] = np.asarray(X[:, j], np.float16)
    f = os.path.join(OUTD, "mc_bundle.npz"); np.savez_compressed(f, **A)
    info = dict(file="mc_bundle.npz", bytes=os.path.getsize(f), sha256=hashlib.sha256(open(f, "rb").read()).hexdigest(),
                counts={k: int(len(v)) for k, v in A.items()},
                sources={"Nadig 2025 (figshare 29498366)": "CC BY 4.0 -- downloaded by the notebook", "CollecTRI via OmniPath": "academic licence -- downloaded by the notebook",
                         "HGNC": "CC0", "Complex Portal": "CC0", "Reactome": "CC BY 4.0", "Human Protein Atlas (interactions, hTERT-RPE1 RNA)": "CC BY-SA 3.0",
                         "DepMap 24Q4 (K562, HepG2, Jurkat RNA)": "CC BY 4.0", "GENCODE 46 (chromosomes)": "open"})
    json.dump(info, open(os.path.join(OUTD, "mc_bundle_info.json"), "w"), indent=1); print(json.dumps({k: v for k, v in info.items() if k != "counts"}, indent=1)); print(info["counts"])


def kin(agarwal_xlsx, mathieson_xlsx):
    """KIN1 rates from the literature (both CC BY 4.0): per-gene mRNA and protein half-lives in hours -> colab/markov/kin_bundle.npz.
    mRNA: Agarwal & Kelley 2022 Genome Biol 23:245 (doi 10.1186/s13059-022-02811-x), Additional file 2, 'human' sheet: 54 half-life
      datasets (log scale, units differ between labs). Each dataset is z-scored over genes; a gene's value is the mean z over the datasets
      that measured it, mapped to hours as 10^(log10(9 h) + 0.25 z) -- 9 h is the median of the K562 4sU dataset (Bazzini), 0.25 its
      spread in log10 units.
    protein: Mathieson et al. 2018 Nat Commun 9:689 (doi 10.1038/s41467-018-03106-1), Supplementary Data 2, 'high qual' sheet: the median
      over the human primary cells (B, NK, hepatocytes, monocytes; both replicates) of the half-life in hours; mouse neurons left out."""
    import pandas as pd
    c10 = _load("celltype10"); cbb = c10.cbb; H = cbb.hgnc()
    d = pd.read_excel(agarwal_xlsx, sheet_name="human"); cols = [c for c in d.columns if c not in ("Ensembl Gene Id", "Gene name")]
    V = d[cols].apply(pd.to_numeric, errors="coerce"); Z = (V - V.mean()) / V.std(); z = Z.mean(axis=1, skipna=True); n = Z.notna().sum(axis=1)
    ens = d["Ensembl Gene Id"].astype(str).str.split(".").str[0]; ok = (n >= 1) & ens.str.startswith("ENSG")
    m_gene, m_hl, m_n = ens[ok].values, (10 ** (np.log10(9.0) + 0.25 * z[ok].values)).astype(np.float32), n[ok].values.astype(np.int16)
    pm = pd.read_excel(mathieson_xlsx, sheet_name="protein half lives high qual"); hc = [c for c in pm.columns if c.endswith("half_life") and not c.startswith("Mouse")]
    pv = pm[hc].apply(pd.to_numeric, errors="coerce").median(axis=1, skipna=True); pe = np.array([H["sym"].get(str(g)) or H["ali"].get(str(g)) or "" for g in pm.gene_name])
    okp = (pe != "") & np.isfinite(pv.values) & (pv.values > 0)
    A = dict(mrna_gene=np.array(m_gene).astype(str), mrna_hl_h=m_hl, mrna_datasets=m_n, prot_gene=pe[okp].astype(str), prot_hl_h=pv.values[okp].astype(np.float32))
    f = os.path.join(OUTD, "kin_bundle.npz"); np.savez_compressed(f, **A)
    info = dict(file="kin_bundle.npz", bytes=os.path.getsize(f), sha256=hashlib.sha256(open(f, "rb").read()).hexdigest(), mrna_genes=int(len(m_gene)), mrna_median_h=float(np.median(m_hl)),
                protein_genes=int(okp.sum()), protein_median_h=float(np.median(pv.values[okp])),
                sources={"Agarwal & Kelley 2022 Genome Biol, Additional file 2 (doi 10.1186/s13059-022-02811-x)": "CC BY 4.0",
                         "Mathieson et al. 2018 Nat Commun, Supplementary Data 2 (doi 10.1038/s41467-018-03106-1)": "CC BY 4.0"})
    json.dump(info, open(os.path.join(OUTD, "kin_bundle_info.json"), "w"), indent=1); print(json.dumps(info, indent=1))


if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "kin":
        kin(sys.argv[2], sys.argv[3])
    else:
        main()

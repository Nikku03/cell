"""GENEWHOLE -- the whole K562 cell, gene by gene, as one layer of the memory bank.

Asked by the user: "how about you also add the other cell data we have about the whole cell, and also let brain work and
learn on it. and then test".

Until now the brain's lessons about genes saw only what sits on the DNA at a gene's start (marks, methylation, openness)
and the 3D fold. The bank holds much more about the same cell. This builder reads it -- only through the bank's layer facts
(cellbrain_bank.layer, which refuses a file whose checksum changed) -- and writes one table, one row per gene of the K562
gene list (K562_PMA_3D, 19,989 genes), in named GROUPS of columns:

  gene_body   log10 length of the gene; log10 bp of its introns                               (GENCODE via K562_PMA_3D)
  rna         K562 RNA level at 0 h (log2 TPM+1, Bond 2023) and in DepMap (log2 TPM+1); share of the gene's RNA in
              the nucleus (nuclear / nuclear + cytosolic, ENCODE fractions; genes with >= 2 TPM in the two); how much
              of the gene is being read against how much is made (log2 intron / exon signal, replicate 1 only)
  protein     K562 protein: ProCan (log2 intensity, DIA-MS), CCLE (log2 relative to the other lines, TMT); the gene's
              protein-over-RNA offset across ProCan lines
  function    K562: DepMap Chronos gene effect (negative = needed to grow); knockdown influence = number of measured
              genes that change (-log10 p > 3) when this gene is knocked down (Replogle 2022 genome-wide Perturb-seq);
              knockdown sensitivity = number of knockdowns that change this gene
  switches    K562 enhancer-gene links (e2gmap: number, summed score, best score); number of TFs that regulate the gene
              and number of genes it regulates (CollecTRI)
  network     number of complexes (Complex Portal), pathways (Reactome), interaction partners (HPA consensus), paralogs
              (Ensembl) and the best paralog identity; partners that are present in K562 (cell map); the 11 rooms of
              the cell the protein is seen in (HPA + OpenCell)
  elsewhere   share of 1,324 DNase samples of other cells and tissues (K562 left out) in which the gene's start is open;
              HPA cell-cycle dependence of the protein (U2OS)
Missing values stay missing (NaN) and every partly measured source has a 'measured' column in its group.
Answers for the lessons are columns of the same table (rna_level, protein_procan, chronos, ko_influence); the learner
(wholelearn.py) states for every lesson which groups it may see, so that no lesson sees its own answer.
(Not to be confused with wholecell.py, an earlier test that predicts the whole cell's response to each knockdown.)

Run: python3 -I rem/atlas/genewhole.py build | bank
"""

from __future__ import annotations
import importlib.util
import json
import os
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
R = lambda *p: os.path.normpath(os.path.join(HERE, "..", "..", *p))


def _load(name):
    argv = sys.argv; sys.argv = [sys.argv[0]]
    s = importlib.util.spec_from_file_location(name, os.path.join(HERE, name + ".py")); m = importlib.util.module_from_spec(s); s.loader.exec_module(m)
    sys.argv = argv; return m


cbb = _load("cellbrain_bank")
OUT = os.path.join(cbb.LAY, "genewhole_k562.npz")
REPORT = R("outputs", "genewhole", "genewhole_report.json")
K562 = "ACH-000551"
SOURCES = ["K562_PMA_3D", "RNA_FRACTIONS_ENCODE", "EXPR_DEPMAP", "PROT_PROCAN", "PROT_CCLE", "PROTEIN_OFFSET_PROCAN", "DEP_DEPMAP", "XCELL_K562GW", "E2G_MAP", "RNA_ENCODE_HUMAN",
           "REG_COLLECTRI", "SETS_COMPLEX", "SETS_PATHWAY", "PPI_HPA", "PARALOGS_ENSEMBL", "CELLMAP_LINES", "PROMOTER_OPEN_HUMAN", "TIMING_HPA_CCD"]
ROOMS = ["nucleoplasm", "nucleolus", "nuclear_membrane", "cytosol", "mitochondria", "er", "golgi", "vesicles", "plasma_membrane", "cytoskeleton", "centrosome"]


def path(name):
    return cbb.layer(name)[1]


def lookup(rows, genes):
    r = {str(x): i for i, x in enumerate(rows)}; return np.array([r.get(g, -1) for g in genes])


def take(v, ii):
    out = np.full(len(ii), np.nan); ok = ii >= 0; out[ok] = np.asarray(v, float)[ii[ok]]; return out


def count(keys, genes):
    u, c = np.unique(np.asarray(keys).astype(str), return_counts=True); d = dict(zip(u, c)); return np.array([d.get(g, 0) for g in genes], float)


def build():
    t0 = time.time(); Z = np.load(path("K562_PMA_3D")); genes = Z["gene"].astype(str); n = len(genes); C, G = {}, {}

    def put(group, name, v):
        C[name] = np.asarray(v, float); G[name] = group
    # gene body
    span = Z["span"].astype(float); put("gene_body", "log10_gene_length", np.log10(np.maximum(span[:, 1] - span[:, 0], 1))); put("gene_body", "log10_intron_bp", np.log10(1 + Z["intron_bp"].astype(float)))
    # rna
    cols = [str(c) for c in Z["rna_cols"]]; tp = Z["tpm"].astype(float); it = Z["intron"].astype(float)
    put("rna", "rna_level", np.log2(1 + tp[:, [c.split("_")[0] == "0" for c in cols]].mean(1)))
    c1 = cols.index("0_1"); put("rna", "reading_over_made", np.where(np.isfinite(it[:, c1]), np.log2((it[:, c1] + 0.5) / (tp[:, c1] + 1)), np.nan)); put("rna", "reading_measured", np.isfinite(it[:, c1]))
    z = np.load(path("EXPR_DEPMAP")); put("rna", "rna_level_depmap", take(z["X"][:, list(z["cols"]).index(K562)], lookup(z["rows"], genes)))
    z = np.load(path("RNA_FRACTIONS_ENCODE")); fc = [str(c) for c in z["cols"]]; X = z["X"].astype(float); ii = lookup(z["rows"], genes)
    nuc = take(X[:, [fc.index("K562_nuclear_rep1"), fc.index("K562_nuclear_rep2")]].mean(1), ii); cyt = take(X[:, [fc.index("K562_cytosolic_rep1"), fc.index("K562_cytosolic_rep2")]].mean(1), ii)
    ok = (nuc + cyt) >= 2; put("rna", "nuclear_share", np.where(ok, nuc / np.maximum(nuc + cyt, 1e-9), np.nan)); put("rna", "nuclear_share_measured", ok)
    # protein
    for name, key, col in (("PROT_PROCAN", "protein_procan", "X"), ("PROT_CCLE", "protein_ccle_relative", "X")):
        z = np.load(path(name)); v = take(z[col][:, list(z["cols"]).index(K562)], lookup(z["rows"], genes)); put("protein", key, v); put("protein", key + "_measured", np.isfinite(v))
    z = np.load(path("PROTEIN_OFFSET_PROCAN")); v = take(z["offset"], lookup(z["genes"], genes)); put("protein", "protein_over_rna_offset", v)
    # function
    z = np.load(path("DEP_DEPMAP")); v = take(z["X"][:, list(z["cols"]).index(K562)], lookup(z["rows"], genes)); put("function", "chronos", v); put("function", "chronos_measured", np.isfinite(v))
    z = np.load(path("XCELL_K562GW")); nlp = z["nlp"].astype(np.float32); hit = np.nan_to_num(nlp) > 3
    v = take(np.log1p(hit.sum(0)), lookup(z["cols_ens"], genes)); put("function", "ko_influence", v); put("function", "knocked_down", np.isfinite(v))
    v = take(np.log1p(hit.sum(1)), lookup(z["rows"], genes)); put("function", "ko_sensitivity", v); put("function", "measured_in_screen", np.isfinite(v)); del nlp, hit
    # switches
    e = np.load(os.path.join(path("E2G_MAP"), "K562.npz")); gcols = np.load(path("RNA_ENCODE_HUMAN"), allow_pickle=True)["cols"].astype(str); eg = gcols[e["gene"]]; sc = e["score"].astype(float)
    put("switches", "enhancer_links", np.log1p(count(eg, genes))); s = {}; mx = {}
    for g_, x in zip(eg, sc):
        s[g_] = s.get(g_, 0.0) + x; mx[g_] = max(mx.get(g_, 0.0), x)
    put("switches", "enhancer_score_sum", np.log1p([s.get(g, 0.0) for g in genes])); put("switches", "enhancer_best", [mx.get(g, 0.0) for g in genes])
    z = np.load(path("REG_COLLECTRI")); pairs = sorted(set(zip(z["tf"].astype(str), z["target"].astype(str))))
    put("switches", "tf_regulators", np.log1p(count([t for _, t in pairs], genes))); put("switches", "tf_targets", np.log1p(count([f for f, _ in pairs], genes)))
    # network
    for name, key in (("SETS_COMPLEX", "complexes"), ("SETS_PATHWAY", "pathways")):
        d = json.load(open(path(name))); put("network", key, np.log1p(count([m for v in d.values() for m in v["members"]], genes)))
    z = np.load(path("PPI_HPA")); put("network", "partners", np.log1p(count(np.r_[z["a"].astype(str), z["b"].astype(str)], genes)))
    z = np.load(path("PARALOGS_ENSEMBL")); a = z["a"].astype(str); put("network", "paralogs", np.log1p(count(a, genes))); best = {}
    for g_, x in zip(a, z["id_a"].astype(float)):
        best[g_] = max(best.get(g_, 0.0), x)
    put("network", "paralog_best_identity", [best.get(g, 0.0) / 100 for g in genes])
    z = np.load(path("CELLMAP_LINES")); ii = lookup(z["genes"], genes); ci = list(z["cells"].astype(str)).index("K562"); put("network", "partners_present_k562", np.log1p(take(z["active_partners"][:, ci], ii)))
    rm = z["rooms"]
    for j, r in enumerate(ROOMS):
        put("network", "room_" + r, np.where(ii >= 0, rm[np.maximum(ii, 0), j], 0))
    # elsewhere
    z = np.load(path("PROMOTER_OPEN_HUMAN")); nc = int(z["n_cols"]); bits = np.unpackbits(z["bits"], axis=1)[:, :nc].astype(bool); bio = z["col_biosample"].astype(str); keep = np.char.find(np.char.lower(bio), "k562") < 0
    put("elsewhere", "start_open_elsewhere", take(bits[:, keep].mean(1), lookup(z["rows"], genes)))
    d = json.load(open(path("TIMING_HPA_CCD"))); put("elsewhere", "cell_cycle_protein", [1.0 if str(d.get(g, {}).get("protein")) == "Yes" else 0.0 for g in genes])
    names = list(C); M = np.stack([C[k] for k in names], 1).astype(np.float32)
    np.savez_compressed(OUT, gene=genes, chrom=Z["chrom"].astype(str), tss=Z["tss"], X=M, cols=np.array(names), groups=np.array([G[k] for k in names]))
    rep = dict(built=cbb.now(), genes=int(n), columns=len(names), groups={g: [k for k in names if G[k] == g] for g in dict.fromkeys(G.values())},
               measured={k: int(np.isfinite(C[k]).sum()) for k in names}, keep_dnase_samples=int(keep.sum()), seconds=round(time.time() - t0))
    os.makedirs(os.path.dirname(REPORT), exist_ok=True); json.dump(rep, open(REPORT, "w"), indent=1); print(json.dumps({k: v for k, v in rep.items() if k != "measured"}, indent=1))


def bank():
    refs = tuple(cbb.layer(n)[0].ref for n in SOURCES); rep = json.load(open(REPORT))
    f = cbb.layer_fact("GENEWHOLE_K562", 1, "genewhole", OUT, f"{rep['genes']} genes of the K562 gene list", f"{rep['columns']} columns in groups: " + ", ".join(rep["groups"]),
                       "log2 / log1p / share / Chronos; NaN = not measured", inputs=refs, tier="derived", extra=dict(groups=rep["groups"]))
    n = cbb.bank().add_many([f]); print(n, "fact written:", f.ref)


if __name__ == "__main__":
    {"build": build, "bank": bank}[sys.argv[1]]()

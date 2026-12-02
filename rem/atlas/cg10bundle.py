"""Builds colab/cellgemma/bundle10.json for the all-10 CellGemma test (colab/cellgemma/ceil10.py), and its notebook colab/cellgemma_ceiling10.ipynb.

Asked by the user: "ok, add all 10 and then we can run the proper test" ... "get only the fine final data. so, no raw data" (chosen: the
published, quality-filtered cell-count / expression tables).
The bundle fixes, before any run: the model and its revision; the generation settings of the model card; for every entry its files (URLs,
exact sizes, pinned dataset revisions), its two runs, its decoder and library depth (CellGemma report, Table M.4), its DEV / EXAM rule and
its prompt kind; the selection (bins, numbers, seed, minimum cells); the gene alias map (dataset spelling -> CellGemma's knowledge-graph
spelling, HGNC); gene -> chromosome (HGNC location, bank layer GENEWHOLE_K562 first); drug SMILES (sci-Plex: GEO GSM4150378 table; Tahoe and
EmeraldBay: their drug tables; L1000: GSE70138 pert_info); the L1000 profiles used (replicate plates X1 / X2, 24 h, 6 cell lines, 400
treatments each, seeded) and each plate's DMSO wells; the Tahoe wells of plates 6 and 14; the claim texts.
Small metadata tables were fetched into rem/atlas/_cache/cg10_meta (untrusted data, read as tables only).
Run: python3 -I rem/atlas/cg10bundle.py bundle | notebook COMMIT
"""
import ast
import hashlib
import json
import os
import re
import sys

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
ROOT = os.path.normpath(os.path.join(HERE, "..", ".."))
CG = os.path.join(ROOT, "colab", "cellgemma"); NB = os.path.join(ROOT, "colab", "cellgemma_ceiling10.ipynb"); META = os.path.join(HERE, "_cache", "cg10_meta"); RAW = os.path.join(HERE, "_cache", "cellgemma_raw")
FS = "https://ndownloader.figshare.com/files/"; GEO = "https://ftp.ncbi.nlm.nih.gov/geo/series/GSE264nnn/GSE264667/suppl/"
TAHOE = "https://huggingface.co/datasets/tahoebio/Tahoe-100M/resolve/349e2a55f5538a3e73b32a06c6bdd8e9e87011e8/"
EMERALD = "https://huggingface.co/datasets/tahoebio/EmeraldBay/resolve/752eb8f0d68765fe554194b6c003dfb782ad661d/"
SEED = 20261202
L1000_LINES = ["MCF7", "A375", "HA1E", "HT29", "PC3", "HELA"]; L1000_PER_LINE = 400
TAHOE_PLATES = {"plate6": (446, 704), "plate14": (2560, 2780)}

CLAIMS = {
    "REP": "CELLGEMMA DELIVERS WHAT A REPEAT OF THE EXPERIMENT DELIVERS ({e}): over the EXAM units, r(CellGemma, run) is not worse than r(run A, run B) by more than 0.01 -- "
           "one-sided sign test on (r_cg - r_rep + 0.01) > 0, p < 0.05. Runs: {runs}. r = Pearson over the measured genes CellGemma's decoder knows (targeted genes left out).",
    "MS": "CELLGEMMA BEATS THE USUAL RESPONSE ({e}): gain rule on r_cg - r(mean shift, run) over the EXAM units (one-sided sign test p < 0.05 AND median gain >= +0.01).",
    "SEP": "CELLGEMMA DELIVERS WHAT A SEPARATE EXPERIMENT DELIVERS (K562): r(CellGemma, genome-wide screen) not worse than r(essential screen, genome-wide screen) by more than 0.01 "
           "(sign test as REP); separate transductions.",
}
CONTROLS = ("a claim counts only if (negative) a unit's run A agrees less with ANOTHER unit's run B than with its own (sign test p < 0.05; SEP: essential screen of X vs genome-wide "
            "screen of Y) and (perturbation check) CellGemma told the right perturbation beats CellGemma told a wrong one on the claim's own r (sign test p < 0.05); otherwise VOID. "
            "BH over all claims of the run; a claim counts if PASS and q < 0.10.")


def gene_maps(kg_names):
    """alias: any HGNC symbol / alias / previous symbol (upper) -> the spelling in CellGemma's knowledge graph (when unambiguous);
    chrom: that spelling -> chromosome."""
    import cellbrain_bank as cbb
    h = pd.read_csv(os.path.join(HERE, "hgnc_complete_set.txt"), sep="\t", dtype=str, usecols=["symbol", "alias_symbol", "prev_symbol", "location", "ensembl_gene_id"])
    W = np.load(cbb.layer("GENEWHOLE_K562")[1]); ch_ens = dict(zip(W["gene"].astype(str), W["chrom"].astype(str)))
    K = set(kg_names); owners = {}; genes = []
    for r in h.itertuples():
        names = [str(r.symbol).upper()] + [a.upper() for col in (r.alias_symbol, r.prev_symbol) if isinstance(col, str) for a in col.split("|")]
        loc = str(r.location) if isinstance(r.location, str) else ""; m = re.match(r"^(\d+|X|Y)", loc); ch = ch_ens.get(str(r.ensembl_gene_id)) or (m.group(1) if m else None)
        genes.append((names, ch))
        for n in set(names):
            owners.setdefault(n, set()).add(len(genes) - 1)
    approved = {g[0][0] for g in genes}; alias, chrom = {}, {}
    for i, (names, ch) in enumerate(genes):
        kgn = [n for n in names if n in K]; canon = names[0] if names[0] in K else (kgn[0] if len(set(kgn)) == 1 else names[0])
        if ch:
            chrom.setdefault(canon, ch)
        for n in set(names):
            if n != canon and n not in K and len(owners[n]) == 1 and n not in approved:
                alias[n] = canon
    alias.update({"KIAA1804": "MAP3K21", "C3ORF72": "FOXL2NB", "C19ORF26": "CBARP"})
    return alias, chrom


def decoder_genes(d):
    return {g.upper() for g in json.load(open(os.path.join(RAW, "decoders", d, "mean_delta_global.json")))}


def tok_map(path, dec, alias, e2s):
    g = pd.read_parquet(path); out = {}
    for s, e, t in zip(g.gene_symbol.astype(str), g.ensembl_id.astype(str), g.token_id.astype(int)):
        for cand in (s.upper(), str(e2s.get(e, "")).upper()):
            c = alias.get(cand, cand)
            if c in dec:
                out[str(t)] = c; break
    return out


def drug_smiles(names, smiles):
    out = {}
    for n, s in zip(names, smiles):
        if isinstance(s, str) and s.strip() and s.strip() not in ("restricted", "-666", "nan"):
            s = re.sub(r"\s*\|.*$", "", s.strip())
            for k in {re.sub(r"[^a-z0-9]", "", str(n).lower()), re.sub(r"[^a-z0-9]", "", re.sub(r"\s+(mesylate|hydrochloride|hcl|citrate|sulfate|maleate|tosylate)$", "", str(n).strip(), flags=re.I).lower())}:
                out.setdefault(k, s)
    return out


def tahoe_part(dec, alias, e2s):
    s = pd.read_parquet(os.path.join(META, "tahoe_sample.parquet")); d = pd.read_parquet(os.path.join(META, "tahoe_drug.parquet")); samples = {}; half = {p: k for k, p in enumerate(TAHOE_PLATES)}
    for smp, plate, dc in zip(s["sample"], s.plate, s.drugname_drugconc):
        if plate not in half:
            continue
        t = ast.literal_eval(dc); assert len(t) == 1 and t[0][2] == "uM"; name, conc = str(t[0][0]).strip(), float(t[0][1])
        samples[smp] = ["" if name == "DMSO_TF" else f"{name}@{conc:g}", half[plate]]
    shards = sorted({k for a, b in TAHOE_PLATES.values() for k in range(a, b + 1)})
    return dict(base=TAHOE, pattern="data/train-{k:05d}-of-03388.parquet", shards=shards, plates=list(TAHOE_PLATES), samples=samples, smiles=drug_smiles(d.drug.str.strip(), d.canonical_smiles),
                tok2sym=tok_map(os.path.join(META, "tahoe_gene.parquet"), dec, alias, e2s))


def emerald_part(dec, alias, e2s):
    d = pd.read_parquet(os.path.join(META, "emerald_drug.parquet"))
    return dict(base=EMERALD, pattern="expression_data/train-{k:05d}-of-00116.parquet", shards=list(range(116)), control="DMSO_TF", exclude=["DMSO_T0"], smiles=drug_smiles(d.drug.str.strip(), d["canonical-smiles"]),
                tok2sym=tok_map(os.path.join(META, "emerald_gene.parquet"), dec, alias, e2s))


def l1000_part(dec, alias):
    I = pd.read_csv(os.path.join(META, "l1000_inst.txt.gz"), sep="\t", dtype=str); I["rep"] = I.det_plate.str.extract(r"_X(\d)")[0]
    P = pd.read_csv(os.path.join(META, "l1000_pert.txt.gz"), sep="\t", dtype=str); G = pd.read_csv(os.path.join(META, "l1000_gene.txt.gz"), sep="\t", dtype=str)
    t = I[(I.pert_type == "trt_cp") & (I.pert_time == "24.0") & I.cell_id.isin(L1000_LINES) & I.rep.isin(["1", "2"])].copy(); t["key"] = t.pert_id + "@" + t.pert_dose.astype(float).map(lambda x: f"{x:g}")
    reps = t.groupby(["cell_id", "key"]).rep.agg(lambda r: set(r)); both = reps[reps.apply(lambda s: s == {"1", "2"})]; rng = np.random.default_rng(SEED); keep = set()
    for c in L1000_LINES:
        ks = sorted(k for cc, k in both.index if cc == c); keep.update((c, ks[i]) for i in sorted(rng.choice(len(ks), min(L1000_PER_LINE, len(ks)), replace=False)))
    t = t[[(c, k) in keep for c, k in zip(t.cell_id, t.key)]].sort_values("inst_id"); units = [[c, k, int(r) - 1, i, p] for c, k, r, i, p in zip(t.cell_id, t.key, t.rep, t.inst_id, t.det_plate)]
    plates = sorted(set(t.det_plate)); dm = I[(I.pert_type == "ctl_vehicle") & I.det_plate.isin(plates)].sort_values("inst_id"); dmso = {p: list(g.inst_id) for p, g in dm.groupby("det_plate")}
    prun = {p: [c, int(r) - 1] for p, c, r in t[["det_plate", "cell_id", "rep"]].drop_duplicates().itertuples(index=False)}
    pid = set(t.pert_id); Pp = P[P.pert_id.isin(pid)]; names = dict(zip(Pp.pert_id, Pp.pert_iname)); sm = {}
    for p, s in zip(Pp.pert_id, Pp.canonical_smiles):
        if isinstance(s, str) and s not in ("restricted", "-666"):
            sm[p] = s
    e2s = {}
    for e, s in zip(G.pr_gene_id, G.pr_gene_symbol):
        c = alias.get(str(s).upper(), str(s).upper())
        if c in dec:
            e2s[str(e)] = c
    return dict(units=units, dmso=dmso, plate_run=prun, names=names, smiles=sm, entrez2sym=e2s, lines=L1000_LINES, per_line=L1000_PER_LINE, time_h=24)


def sciplex_smiles():
    h = pd.read_csv(os.path.join(META, "sciplex_hash.txt.gz"), sep="\t", dtype=str); h = h[h.name.notna()].drop_duplicates("name"); return drug_smiles(h.name, h.SMILES)


def entries(alias, e2s):
    f = lambda url, file, n: dict(url=url, file=file, bytes=n)
    E = [
        dict(id="NADIG_K562", dataset="Replogle et al. 2022 Cell (figshare 20029387, CC BY 4.0): K562 essential-gene CRISPRi screen, filtered single cells", adapter="screen", decoder="k562", depth=12142, context="K562",
             files=[f(FS + "35773219", "K562_essential_raw_singlecell_01.h5ad", 10661879995)],
             separate=dict(ess=f(FS + "35773070", "K562_essential_raw_bulk_01.h5ad", 79766954), gw=f(FS + "35774443", "K562_gwps_raw_bulk_01.h5ad", 374587922))),
        dict(id="NADIG_HEPG2", dataset="Nadig et al. 2025 Nat Genet (GEO GSE264667): HepG2 essential-gene CRISPRi screen, filtered single cells", adapter="screen", decoder="hepg2", depth=12142, context="HepG2",
             files=[f(GEO + "GSE264667_hepg2_raw_singlecell_01.h5ad", "GSE264667_hepg2_raw_singlecell_01.h5ad", 5614460941)]),
        dict(id="NADIG_JURKAT", dataset="Nadig et al. 2025 Nat Genet (GEO GSE264667): Jurkat essential-gene CRISPRi screen, filtered single cells", adapter="screen", decoder="jurkat", depth=12142, context="Jurkat",
             files=[f(GEO + "GSE264667_jurkat_raw_singlecell_01.h5ad", "GSE264667_jurkat_raw_singlecell_01.h5ad", 9366490264)]),
        dict(id="NADIG_RPE1", dataset="Replogle et al. 2022 Cell (figshare 20029387, CC BY 4.0): RPE1 essential-gene CRISPRi screen, filtered single cells", adapter="screen", decoder="rpe1", depth=12142, context="RPE1",
             files=[f(FS + "35775606", "rpe1_raw_singlecell_01.h5ad", 8700873216)]),
        dict(id="NORMAN", dataset="Norman et al. 2019 Science: K562 CRISPRa singles and pairs (scPerturb, Zenodo 13350497, filtered)", adapter="norman", decoder="norman", depth=12441,
             files=[f("https://zenodo.org/records/13350497/files/NormanWeissman2019_filtered.h5ad?download=1", "NormanWeissman2019_filtered.h5ad", 698680199)]),
        dict(id="VCC", dataset="Virtual Cell Challenge 2025 (Arc Institute): H1 CRISPRi, held-out test file", adapter="vcc", decoder="vcc", depth=52343,
             files=[f("https://storage.googleapis.com/arc-institute-virtual-cell-atlas/virtual-cell-challenge/2025/test/adata_Test.h5ad", "vcc_adata_Test.h5ad", 11950739168)]),
        dict(id="SCIPLEX", dataset="Srivatsan et al. 2020 Science, sci-Plex 3 (scPerturb, Zenodo 13350497, CC BY 4.0): A549, K562, MCF7, 188 drugs x 4 doses, 24 h", adapter="sciplex", decoder="sciplex", depth=1063,
             min_cells_per_half=20, files=[f("https://zenodo.org/records/13350497/files/SrivatsanTrapnell2020_sciplex3.h5ad?download=1", "SrivatsanTrapnell2020_sciplex3.h5ad", 2526631614)], smiles=sciplex_smiles()),
        dict(id="L1000", dataset="LINCS L1000 phase II (GEO GSE70138), level 3 profiles, 24 h, 6 cell lines", adapter="l1000", decoder="l1000", depth=None, min_cells_per_half=1, min_control_per_half=2,
             files=[f("https://ftp.ncbi.nlm.nih.gov/geo/series/GSE70nnn/GSE70138/suppl/GSE70138_Broad_LINCS_Level3_INF_mlr12k_n345976x12328_2017-03-06.gctx.gz", "GSE70138_Level3_INF_n345976x12328.gctx.gz", 13540497238)],
             l1000=l1000_part(decoder_genes("l1000"), alias)),
        dict(id="TAHOE", dataset="Tahoe-100M (Hugging Face tahoebio/Tahoe-100M, CC0): plates 6 and 14 (the same 93 drugs at 5 uM, ~50 cancer lines)", adapter="tahoe", decoder="tahoe", depth=1543, min_cells_per_half=30,
             files=[], parquet=tahoe_part(decoder_genes("tahoe"), alias, e2s)),
        dict(id="EMERALDBAY", dataset="EmeraldBay (Hugging Face tahoebio/EmeraldBay, CC BY 4.0): drugs and combinations, ~50 cancer lines", adapter="emeraldbay", decoder="emeraldbay", depth=1988, min_cells_per_half=20,
             files=[], parquet=emerald_part(decoder_genes("emeraldbay"), alias, e2s)),
        dict(id="DONG", dataset="Dong et al. 2023 (CINEMA-OT): PBMC + IFN-beta / IFN-gamma / both (pertpy example data)", adapter="dong", decoder="dong", depth=2856, min_cells_per_half=15,
             files=[f("https://exampledata.scverse.org/pertpy/dong_2023.h5ad", "dong_2023.h5ad", 136633188)], cytokine_genes={"IFNb": ["IFNB1"], "IFNg": ["IFNG"], "IFNb+ IFNg": ["IFNB1", "IFNG"]}),
    ]
    return E


def bundle():
    import cellbrain_bank as cbb
    kg = [k.upper() for k in json.load(open(os.path.join(RAW, "kg_sentences.json")))]; alias, chrom = gene_maps(kg); e2s = cbb.hgnc()["e2s"]
    ents = entries(alias, e2s)
    B = dict(what="CG10: can CellGemma predict a perturbation as well as a repeat of the experiment does? All 10 of its datasets (colab/cellgemma/ceil10.py)",
             settings=dict(model="google/cellgemma-e4b", revision="6212145e0131d3744171739ea5232afc6aaa7c76", temperature=0.7, max_new_tokens=8192, top_k=1000, batch_size=8,
                           seed=SEED, bins=5, exam_per_bin=8, dev_per_bin=2, twice_per_bin=2, min_cells_per_half=15),
             entries=ents, dev_chroms=[str(c) for c in range(1, 23, 2)], exam_chroms=[str(c) for c in range(2, 23, 2)], alias=alias, chrom_by_symbol=chrom,
             claims={**{f"CG10-{E['id']}-{k}": CLAIMS[k].format(e=E["id"], runs=E.get("runs", "see the entry")) for E in ents for k in ("REP", "MS")}, "CG10-NADIG_K562-SEP": CLAIMS["SEP"]}, controls=CONTROLS)
    os.makedirs(CG, exist_ok=True); json.dump(B, open(os.path.join(CG, "bundle10.json"), "w"), sort_keys=True, separators=(",", ":"))
    h = hashlib.sha256(open(os.path.join(CG, "ceil10.py"), "rb").read()); h.update(open(os.path.join(CG, "bundle10.json"), "rb").read())
    print("bundle written:", os.path.getsize(os.path.join(CG, "bundle10.json")) // 1000, "kB;", len(alias), "aliases,", len(chrom), "chromosomes; code sha", h.hexdigest()[:16])
    for E in ents:
        x = {k: (len(v) if isinstance(v, (dict, list)) else v) for k, v in (E.get("parquet") or E.get("l1000") or {}).items() if k in ("shards", "samples", "tok2sym", "smiles", "units", "dmso", "entrez2sym")}
        print(f"  {E['id']:12s} {E['adapter']:10s} decoder {E['decoder']:10s} depth {E['depth']}", x or "", f"smiles {len(E['smiles'])}" if "smiles" in E else "")


if __name__ == "__main__":
    {"bundle": lambda: bundle()}[sys.argv[1]]()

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


PARSE_CYTOKINES = {   # Parse cytokine name -> gene(s) written in the prompt (model card: "the cytokine as its gene name followed by that gene's knowledge-graph sentence";
                      # two-chain cytokines: each chain in turn, as for combinations); None = left out (LT-alpha2-beta1: the same genes as LT-alpha1-beta2)
    "4-1BBL": ["TNFSF9"], "ADSF": ["RETN"], "APRIL": ["TNFSF13"], "BAFF": ["TNFSF13B"], "C5a": ["C5"], "CD27L": ["CD70"], "CD30L": ["TNFSF8"], "CD40L": ["CD40LG"], "CT-1": ["CTF1"],
    "Decorin": ["DCN"], "EGF": ["EGF"], "EPO": ["EPO"], "FGF-beta": ["FGF2"], "FLT3L": ["FLT3LG"], "FasL": ["FASLG"], "G-CSF": ["CSF3"], "GDNF": ["GDNF"], "GITRL": ["TNFSF18"],
    "GM-CSF": ["CSF2"], "HGF": ["HGF"], "IFN-alpha1": ["IFNA1"], "IFN-beta": ["IFNB1"], "IFN-epsilon": ["IFNE"], "IFN-gamma": ["IFNG"], "IFN-lambda1": ["IFNL1"], "IFN-lambda2": ["IFNL2"],
    "IFN-lambda3": ["IFNL3"], "IFN-omega": ["IFNW1"], "IGF-1": ["IGF1"], "IL-1-alpha": ["IL1A"], "IL-1-beta": ["IL1B"], "IL-10": ["IL10"], "IL-11": ["IL11"], "IL-12": ["IL12A", "IL12B"],
    "IL-13": ["IL13"], "IL-15": ["IL15"], "IL-16": ["IL16"], "IL-17A": ["IL17A"], "IL-17B": ["IL17B"], "IL-17C": ["IL17C"], "IL-17D": ["IL17D"], "IL-17E": ["IL25"], "IL-17F": ["IL17F"],
    "IL-19": ["IL19"], "IL-1Ra": ["IL1RN"], "IL-2": ["IL2"], "IL-20": ["IL20"], "IL-21": ["IL21"], "IL-22": ["IL22"], "IL-23": ["IL23A", "IL12B"], "IL-24": ["IL24"], "IL-26": ["IL26"],
    "IL-27": ["IL27", "EBI3"], "IL-3": ["IL3"], "IL-31": ["IL31"], "IL-32-beta": ["IL32"], "IL-33": ["IL33"], "IL-34": ["IL34"], "IL-35": ["IL12A", "EBI3"], "IL-36-alpha": ["IL36A"],
    "IL-36Ra": ["IL36RN"], "IL-4": ["IL4"], "IL-5": ["IL5"], "IL-6": ["IL6"], "IL-7": ["IL7"], "IL-8": ["CXCL8"], "IL-9": ["IL9"], "LIF": ["LIF"], "LIGHT": ["TNFSF14"],
    "LT-alpha1-beta2": ["LTA", "LTB"], "LT-alpha2-beta1": None, "Leptin": ["LEP"], "M-CSF": ["CSF1"], "Noggin": ["NOG"], "OSM": ["OSM"], "OX40L": ["TNFSF4"], "PRL": ["PRL"],
    "PSPN": ["PSPN"], "RANKL": ["TNFSF11"], "SCF": ["KITLG"], "TL1A": ["TNFSF15"], "TNF-alpha": ["TNF"], "TPO": ["THPO"], "TRAIL": ["TNFSF10"], "TSLP": ["TSLP"], "TWEAK": ["TNFSF12"], "VEGF": ["VEGFA"]}
PARSE_CELL_TYPES = ["B_cell", "CD14_Mono", "CD16_Mono", "CD4_Memory_T_cell_", "CD4_Naive_T_cell_", "CD4_T_cell", "CD8_Memory_T_cell", "CD8_Naive_T_cell", "CD8_T_cell", "Granulocyte", "HSPC", "ILC",
                    "Intermediate_B_cell", "MAIT", "Mono", "NKT", "NK_CD56hi", "NK_CD56low", "Naive_B_cell", "Plasmablast", "Platelet", "Treg", "cDC", "pDC"]
TISCH_SETS = [dict(id="BCC_GSE123813_aPD1", prefix="BCC tumour", time_col="TimePoint", control=["pre"], treated=["post"], treatment_col="Treatment", ctx_col="Celltype (minor-lineage)", meta_bytes=9554230),
              dict(id="CLL_GSE111014", prefix="CLL blood", time_col="TimePoint", control=["d0"], treated=["d30", "d120", "d150", "d280"], treatment_col="Treatment", ctx_col="Celltype (minor-lineage)", meta_bytes=4403797)]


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
        dict(id="PARSE", dataset="Parse 10M PBMC (Oesinghaus et al. 2025; Parse Biosciences, CC BY-NC 4.0): 12 donors x 90 cytokines, published per-donor pseudobulk tables", adapter="parse", decoder="parse", depth=52998,
             min_cells_per_half=30, files=[f("https://parse-wget.s3.us-west-2.amazonaws.com/10m/pseudobulks_20260203.zip", "parse_pseudobulks_20260203.zip", 6219160912)],
             parse=dict(member="pseudobulks/pbulk_{ct}_{cy}.h5ad", cell_types=PARSE_CELL_TYPES, cytokine_genes=PARSE_CYTOKINES)),
        dict(id="TISCH", dataset="TISCH2 (tisch.compbio.cn): BCC tumours before / after anti-PD-1 (Yost 2019, GSE123813) and CLL blood before / after ibrutinib (Rendeiro 2020, GSE111014)", adapter="tisch", decoder="tisch",
             depth=None, min_cells_per_half=20, min_control_per_half=20, files=[],
             tisch=dict(datasets=[dict(d, h5=f"https://tisch.compbio.cn/static/data/{d['id']}/{d['id']}_expression.h5", meta=f"https://tisch.compbio.cn/static/data/{d['id']}/{d['id']}_CellMetainfo_table.tsv") for d in TISCH_SETS])),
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


VER = {"full": dict(bundle="bundle10.json", nb="cellgemma_ceiling10.ipynb", prefix="CG10", out="cellbrain_cellgemma10"),
       "quick": dict(bundle="bundleq.json", nb="cellgemma_quick.ipynb", prefix="CG10Q", out="cellbrain_cellgemma_quick"),
       "export": dict(bundle="bundlex.json", nb="cellbrain_data10.ipynb", prefix="CGX", out="cellbrain_data10")}
QUICK_RUNS = {"K562_SEP": "two completely separate experiments (the essential-gene screen vs the genome-wide screen; separate transductions and controls), from their published summary tables",
              "NORMAN": "10x GEM groups even vs odd", "SCIPLEX": "the paper's two replicates (separate wells and culture plates)",
              "PARSE": "donors 1, 3, 5, ... vs donors 2, 4, 6, ... (separate people), each against its own PBS cells",
              "TISCH": "the patients of each study in two groups, after vs before treatment within each group", "DONG": "random halves of one sample (the weakest repeat)"}


def code_sha(ver="full"):
    h = hashlib.sha256(open(os.path.join(CG, "ceil10.py"), "rb").read()); h.update(open(os.path.join(CG, VER[ver]["bundle"]), "rb").read()); return h.hexdigest()[:16]


def export():
    """data-only export for the cellbrain (user: "don't run the cellgemma, we just need data of other 10 cell types that i can give to you and we can
    run it with brain and memory bank"; chose all 10 CellGemma datasets): the 13 tested loaders, no CellGemma, up to 150 units per dataset,
    both runs' change over the cellbrain's 8,248 response genes (layer CELLRESP2_K562, as symbols)."""
    import cellbrain_bank as cbb
    B = json.load(open(os.path.join(CG, "bundle10.json"))); z = np.load(cbb.layer("CELLRESP2_K562")[1]); e2s = cbb.hgnc()["e2s"]; al = B["alias"]
    genes = []
    for e in z["measured"].astype(str):
        s_ = str(e2s.get(e, "")).upper()
        if s_:
            genes.append(al.get(s_, s_))
    B.update(what="cellbrain data export: the 13 CellGemma-dataset loaders without CellGemma; both runs' measured change per unit over the cellbrain's response genes (colab/cellgemma/ceil10.py)",
             claim_prefix="CGX", claims={}, export_genes=sorted(set(genes)), export_genes_ensembl=z["measured"].astype(str).tolist())
    B["settings"] = dict(seed=SEED, bins=5, export_cap=150, min_cells_per_half=15)
    json.dump(B, open(os.path.join(CG, "bundlex.json"), "w"), sort_keys=True, separators=(",", ":")); print("export bundle written:", len(set(genes)), "of", len(z["measured"]), "response genes have a symbol; code sha", code_sha("export"))


def notebook_export(commit):
    V = VER["export"]; B = json.load(open(os.path.join(CG, V["bundle"]))); code = code_sha("export"); ids = ",".join(E["id"] for E in B["entries"])
    md = lambda t: dict(cell_type="markdown", metadata={}, source=t)
    py = lambda t: dict(cell_type="code", metadata={}, execution_count=None, outputs=[], source=t)
    cells = [
        md("# Data for the cellbrain: 10 perturbation datasets, two runs each (no GPU needed)\n\n"
           "This notebook downloads the published, quality-filtered tables of the 10 datasets CellGemma was trained on (13 entries: gene switch-offs in K562, HepG2, Jurkat, RPE1 "
           "and H1 stem cells; gene switch-ons; drugs in A549, MCF7, ~50 cancer lines and 6 L1000 lines; cytokines on blood cell types; cancer patients before / after treatment; interferons). "
           "For up to 150 perturbations per dataset it keeps the **two separate measured runs** of the change each perturbation causes, over the 8,248 genes the cellbrain predicts, and saves "
           "them to your Google Drive in small pieces (8 MB each, so Claude can read them).\n\n"
           "**You need** a normal Colab runtime (CPU is fine; *High-RAM* helps) and about 60 GB of free disk. It downloads about 170 GB in pieces (each file deleted after use): "
           "expect a few hours. Progress bars show each download (size, speed, time left), each dataset being read, and an OVERALL line with the time left for everything. "
           "Everything is saved to Drive as it goes: if Colab stops, run the notebook again and it continues where it left off (finished datasets are kept). Keep the browser tab open."),
        py(f'# Settings\nCOMMIT = "{commit}"\nEXPECTED_CODE = "{code}"\nENTRIES = "{ids}"   # remove names to skip datasets\n'
           f'OUT = "/content/drive/MyDrive/{V["out"]}"   # the data pieces are kept here\n\n'
           'import shutil\nprint("free disk: %.0f GB" % (shutil.disk_usage("/content").free / 1e9))\n'
           'from google.colab import drive\ndrive.mount("/content/drive")\nimport os; os.makedirs(OUT, exist_ok=True); print("saving to", OUT)'),
        py('# Libraries (a minute)\n!pip -q install -U h5py scipy pyarrow\nprint("ok")'),
        py('# Download the code and its fixed settings from GitHub, and check they are the recorded version\nimport hashlib, urllib.request\n'
           'BASE = f"https://raw.githubusercontent.com/Nikku03/cell/{COMMIT}/colab/cellgemma/"\nos.makedirs("/content/cg", exist_ok=True)\n'
           f'for f in ["ceil10.py", "{V["bundle"]}"]:\n    urllib.request.urlretrieve(BASE + f, f"/content/cg/{{f}}")\n'
           f'h = hashlib.sha256(open("/content/cg/ceil10.py", "rb").read()); h.update(open("/content/cg/{V["bundle"]}", "rb").read())\n'
           'assert h.hexdigest()[:16] == EXPECTED_CODE, "the downloaded code is not the recorded version"\nprint("code ok:", EXPECTED_CODE)'),
        py('# Step 1: the data (each dataset: download, split into the two runs, keep up to 150 perturbations; a few hours in all)\n'
           f'!cd /content/cg && python ceil10.py data --bundle {V["bundle"]} --entries $ENTRIES --work /content/cg_work --out "$OUT"'),
        py('# Step 2: cut into 8 MB pieces for Claude (a minute)\n'
           f'!cd /content/cg && python ceil10.py pack --bundle {V["bundle"]} --work /content/cg_work --out "$OUT"\n'
           'import json\nm = json.load(open(f"{OUT}/parts/cellbrain_data10_manifest.json"))\n'
           'print(len(m["files"]), "files in", len(m["parts"]), "pieces,", round(m["tar_bytes"] / 1e6, 1), "MB -- tell Claude it is ready")'),
    ]
    nb = dict(cells=cells, metadata=dict(colab=dict(provenance=[]), kernelspec=dict(name="python3", display_name="Python 3"), language_info=dict(name="python")), nbformat=4, nbformat_minor=0)
    path = os.path.join(ROOT, "colab", V["nb"]); json.dump(nb, open(path, "w"), indent=1); print("notebook", os.path.relpath(path, ROOT), "written for commit", commit, "code", code)


def quick():
    """the quick version (user: "is there easier and faster way" ... "do it"): 6 small datasets, 20 EXAM units each, no DEV, no second asking."""
    B = json.load(open(os.path.join(CG, "bundle10.json"))); by = {E["id"]: E for E in B["entries"]}; K = by["NADIG_K562"]
    k562 = dict(id="K562_SEP", dataset="Replogle et al. 2022 Cell (figshare 20029387, CC BY 4.0): K562 essential-gene screen and K562 genome-wide screen, published per-switch-off summary tables",
                adapter="pooled", decoder="k562", depth=12142, context="K562", min_cells_per_half=25, files=[K["separate"]["ess"], K["separate"]["gw"]])
    ents = [k562] + [by[i] for i in ("NORMAN", "SCIPLEX", "PARSE", "TISCH", "DONG")]
    B.update(what="CG10Q (quick version of CG10): can CellGemma predict a perturbation as well as a repeat of the experiment does? 6 small datasets (colab/cellgemma/ceil10.py)", entries=ents, claim_prefix="CG10Q",
             claims={f"CG10Q-{E['id']}-{k}": CLAIMS[k].format(e=E["id"], runs=QUICK_RUNS[E["id"]]) for E in ents for k in ("REP", "MS")})
    B["settings"].update(exam_per_bin=4, dev_per_bin=0, twice_per_bin=0, batch_size=16)
    json.dump(B, open(os.path.join(CG, "bundleq.json"), "w"), sort_keys=True, separators=(",", ":")); print("quick bundle written:", [E["id"] for E in ents], "code sha", code_sha("quick"))


def notebook(commit, ver="full"):
    V = VER[ver]; q = ver == "quick"; B = json.load(open(os.path.join(CG, V["bundle"]))); code = code_sha(ver); ids = ",".join(E["id"] for E in B["entries"]); user = [E for E in B["entries"] if E.get("needs_user_file")]
    md = lambda t: dict(cell_type="markdown", metadata={}, source=t)
    py = lambda t: dict(cell_type="code", metadata={}, execution_count=None, outputs=[], source=t)
    cells = [
        md(("# Can CellGemma predict a perturbation as well as repeating the experiment? (quick version: 6 small datasets)\n\n" if q else "# Can CellGemma predict a perturbation as well as repeating the experiment? (all 10 datasets)\n\n") +
           "This notebook runs Google DeepMind's **CellGemma** on every dataset it was trained on and asks one question per dataset: when cells are perturbed "
           "(a gene switched off or on, a drug, a cytokine, a treatment), does CellGemma's predicted change of the cell's genes match the measurement **as well as a second run "
           "of the same experiment** does?\n\n"
           "* **Two runs**: for each dataset the most independent repeat its published, quality-filtered tables allow (different wells or plates where they exist; "
           "otherwise separate sequencing lanes or libraries; for one dataset only random halves of the cells).\n"
           "* **r**: how closely two lists of gene changes agree (1 = the same, 0 = unrelated).\n"
           + ("* At every strength of effect: 5 groups from barely visible to very strong, 4 perturbations each, per dataset (20 per dataset).\n\n"
              "**You need** a Colab GPU with at least 24 GB (Runtime > Change runtime type > **A100** or **L4**) and about 40 GB of free disk. "
              "Step 1 downloads about 11 GB of data (plus the 16 GB model in step 2); in all about 1-2 hours on an A100. " if q else
              "* At every strength of effect: 5 groups from barely visible to very strong, 8 perturbations each, per dataset.\n\n"
              "**You need** a Colab GPU with at least 24 GB (Runtime > Change runtime type > **A100** or **L4**) and about 60 GB of free disk. "
              "Step 1 downloads about 170 GB in pieces (each file is deleted after use) and takes a few hours; step 2 (CellGemma) takes several hours. ") +
           "Everything is saved to your Google Drive as it goes: if Colab stops, run the notebook again and it continues where it left off.\n\n"
           "The test and its pass/fail rules were written down before the run (ledger, commit below)."),
        py(f'# Settings\nCOMMIT = "{commit}"\nEXPECTED_CODE = "{code}"\nENTRIES = "{ids}"   # remove names to skip datasets\n'
           f'OUT = "/content/drive/MyDrive/{V["out"]}"   # results and predictions are kept here\n\n'
           'import subprocess, shutil\nprint(subprocess.run(["nvidia-smi", "--query-gpu=name,memory.total", "--format=csv,noheader"], capture_output=True, text=True).stdout or "no GPU found: choose an A100 or L4 runtime")\n'
           'print("free disk: %.0f GB" % (shutil.disk_usage("/content").free / 1e9))\n'
           'from google.colab import drive\ndrive.mount("/content/drive")\nimport os; os.makedirs(OUT, exist_ok=True); print("saving to", OUT)'),
        py('# Libraries (a minute)\n!pip -q install -U "transformers>=4.57" accelerate safetensors huggingface_hub h5py scipy pyarrow\nimport transformers; print("transformers", transformers.__version__)'),
        py('# Download the test code and its fixed settings from GitHub, and check they are the declared version\nimport hashlib, urllib.request\n'
           'BASE = f"https://raw.githubusercontent.com/Nikku03/cell/{COMMIT}/colab/cellgemma/"\nos.makedirs("/content/cg", exist_ok=True)\n'
           f'for f in ["ceil10.py", "{V["bundle"]}"]:\n    urllib.request.urlretrieve(BASE + f, f"/content/cg/{{f}}")\n'
           f'h = hashlib.sha256(open("/content/cg/ceil10.py", "rb").read()); h.update(open("/content/cg/{V["bundle"]}", "rb").read())\n'
           'assert h.hexdigest()[:16] == EXPECTED_CODE, "the downloaded code is not the declared version"\nprint("code ok:", EXPECTED_CODE)'),
    ]
    if user:
        cells.append(md("**Optional files you download yourself.** " + " ".join(E.get("user_note", "") for E in user) + " If a file is not there, that dataset is skipped and the rest still runs."))
    cells += [
        py('# Step 1: measured data (each dataset: download, split into the two runs, pick the perturbations; ' + ('about 20-30 minutes)\n' if q else 'a few hours in all)\n') +
           f'!cd /content/cg && python ceil10.py data --bundle {V["bundle"]} --entries $ENTRIES --work /content/cg_work --out "$OUT"'),
        py('# Step 2: CellGemma\'s predictions (GPU; ' + ('about an hour' if q else 'several hours') + '; saved to Drive as they come -- re-run this cell to continue after a stop)\n' +
           f'!cd /content/cg && python ceil10.py predict --bundle {V["bundle"]} --entries $ENTRIES --work /content/cg_work --out "$OUT"'),
        py('# Step 3: compare and judge (a few minutes)\n' + f'!cd /content/cg && python ceil10.py score --bundle {V["bundle"]} --entries $ENTRIES --work /content/cg_work --out "$OUT"\n'
           f'import json\nR = json.load(open(f"{{OUT}}/{V["prefix"]}_results.json"))\nfor c, x in sorted(R["claims"].items()):\n'
           '    print(f"{c:26s} {x[\'verdict\']:16s} CellGemma {x[\'median\']:.3f}  vs  {x[\'median_comparison\']:.3f}")\n'
           f'print("\\nResults file:", f"{{OUT}}/{V["prefix"]}_results.json", "-- tell Claude it is ready")'),
    ]
    nb = dict(cells=cells, metadata=dict(accelerator="GPU", colab=dict(provenance=[], gpuType="A100"), kernelspec=dict(name="python3", display_name="Python 3"), language_info=dict(name="python")), nbformat=4, nbformat_minor=0)
    path = os.path.join(ROOT, "colab", V["nb"]); json.dump(nb, open(path, "w"), indent=1); print("notebook", os.path.relpath(path, ROOT), "written for commit", commit, "code", code)


def declare(commit):
    """ledger: a note retiring the never-run CG-* claims, then one declare line per CG10 claim (code sha + commit)."""
    from datetime import datetime, timezone
    B = json.load(open(os.path.join(CG, "bundle10.json"))); code = code_sha(); at = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"); L = os.path.join(HERE, "cellbrain_ledger.jsonl")
    old = sorted({json.loads(x)["id"] for x in open(L) if '"op": "declare"' in x and '"id": "CG-' in x})
    lines = [dict(at=at, id="CG-SUPERSEDED", op="note", text=f"The {len(old)} CG-* claims (4-cell-type CellGemma ceiling test, commit 1df9bdbd) were never run; they are withdrawn and replaced by the CG10 claims "
                  f"below (same question, all 10 CellGemma datasets, 40 EXAM units per entry). Withdrawn: {', '.join(old)}.")]
    st = B["settings"]; caveat = ("CellGemma was fine-tuned on these datasets and its held-out lists are not published (VCC: the challenge's held-out test targets only): falling short of a repeat is a firm no, "
                                  "matching or beating it may be memory. Repeats from one transduction or well share clones (favours the repeat a little); EmeraldBay and Dong repeats are halves of one sample.")
    for cid, text in sorted(B["claims"].items()):
        lines.append(dict(at=at, id=cid, op="declare", claim=text, controls=B["controls"], caveat=caveat, code_sha=code, commit=commit,
                          settings=str({k: st[k] for k in sorted(st)}), run="Colab notebook colab/cellgemma_ceiling10.ipynb (user's GPU); results read back from the user's Google Drive (cellbrain_cellgemma10/CG10_results.json)"))
    with open(L, "a") as f:
        for x in lines:
            f.write(json.dumps(x, sort_keys=True) + "\n")
    print(len(lines) - 1, "claims declared; code", code, "commit", commit)


def declare_quick(commit):
    """ledger: a note that the user chose the quick version, then one declare line per CG10Q claim."""
    from datetime import datetime, timezone
    B = json.load(open(os.path.join(CG, "bundleq.json"))); code = code_sha("quick"); at = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"); L = os.path.join(HERE, "cellbrain_ledger.jsonl")
    lines = [dict(at=at, id="CG10Q-CHOSEN", op="note", text="Asked 'is there easier and faster way', the user chose the quick version ('do it'): CG10Q = the CG10 test on 6 small datasets (K562 two separate screens from their "
                  "summary tables, Norman, sci-Plex, Parse, TISCH2, Dong), 20 EXAM units each (4 per strength bin), no DEV units, no second asking; about 11 GB of data and ~240 predictions instead of ~170 GB and ~1,300. "
                  "The 27 CG10 claims stay declared but are not being run now.")]
    st = B["settings"]; caveat = ("CellGemma was fine-tuned on these datasets and its held-out lists are not published: falling short of a repeat is a firm no, matching or beating it may be memory. "
                                  "With 20 units per dataset only clear differences can pass. Norman's repeat shares a transduction (favours the repeat a little); Dong's repeat is two halves of one sample.")
    for cid, text in sorted(B["claims"].items()):
        lines.append(dict(at=at, id=cid, op="declare", claim=text, controls=B["controls"], caveat=caveat, code_sha=code, commit=commit,
                          settings=str({k: st[k] for k in sorted(st)}), run=f"Colab notebook colab/{VER['quick']['nb']} (user's GPU); results read back from the user's Google Drive ({VER['quick']['out']}/CG10Q_results.json)"))
    with open(L, "a") as f:
        for x in lines:
            f.write(json.dumps(x, sort_keys=True) + "\n")
    print(len(lines) - 1, "claims declared; code", code, "commit", commit)


if __name__ == "__main__":
    {"bundle": lambda: bundle(), "quick": lambda: quick(), "export": lambda: export(), "notebook_export": lambda: notebook_export(sys.argv[2]), "notebook": lambda: notebook(sys.argv[2], sys.argv[3] if len(sys.argv) > 3 else "full"), "declare": lambda: declare(sys.argv[2]),
     "declare_quick": lambda: declare_quick(sys.argv[2])}[sys.argv[1]]()

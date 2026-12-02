"""LINESBANK -- everything we can find about the cell lines and cell types of the 10 CellGemma datasets, as compact bank layers.

Asked by the user: "get all the data that you can find for these cell lines, like which genes are active and any experimental data
for processes and chromosome folding or epigenetics or anything".
TARGETS: K562, HepG2, Jurkat, hTERT-RPE1, H1 hESC, A549, MCF7, A375, HA1E, HeLa, HT-29, PC-3, the 54 Tahoe / EmeraldBay cancer lines
(52 in DepMap; LS174T and hTERT-HPNE are not), and the blood cell types of Parse / Dong (covered by the bank's CELLxGENE layer).
ALREADY IN THE BANK (not refetched): expression (EXPR_DEPMAP 58/60 lines, EXPR_HPA_CELLLINES incl. hTERT-RPE1, Jurkat, HeLa),
dependency (DEP_DEPMAP 48/60), proteins (PROT_PROCAN 52, PROT_CCLE 40), promoter accessibility (PROMOTER_OPEN_HUMAN: HepG2, A549, MCF-7,
H1, HeLa-S3, PC-3, HT-29, Jurkat, Panc1, blood cell types), active genes per blood cell type (ACTIVE_GENES_CELLTYPE).
THIS SCRIPT ADDS (each file streamed from its source, only our lines kept, nothing large saved):
  depmap  DepMap 24Q4 (figshare 27993248, CC BY 4.0): copy number per gene (OmicsCNGene), damaging and hotspot mutations, genome
          signatures (MSI, ploidy, whole-genome doubling, CIN, aneuploidy), fusions -> LINES_DNA
          CCLE 2019 (data.broadinstitute.org/ccle): promoter DNA methylation (RRBS, TSS +-1 kb), 225 metabolites, 42 global histone
          marks, 214 RPPA (phospho-)proteins -> LINES_CCLE2019
          PRISM repurposing 20Q2 secondary screen (figshare 20564034, CC BY 4.0): drug AUC -> LINES_DRUGS
  epi, hic  ENCODE / 4DN epigenetics and folding (added when their manifests are ready)
hTERT-RPE1 is represented in DepMap by six single-cell-derived clones (RPE1-ss6/48/51/77/111/119, ACH-002462..002467).
Run: python3 -I rem/atlas/linesbank.py depmap
"""
from __future__ import annotations

import csv
import gzip
import io
import json
import os
import re
import sys
import time
import urllib.request

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import cellbrain_bank as cbb

R = lambda *p: os.path.normpath(os.path.join(HERE, "..", "..", *p))
OUT = R("outputs", "linesbank"); MODEL = os.path.join(HERE, "_cache", "paralog", "depmap", "raw", "Model.csv")
FS = "https://ndownloader.figshare.com/files/"; CCLE = "https://data.broadinstitute.org/ccle/"
NAMED = {"K562": "ACH-000551", "HepG2": "ACH-000739", "Jurkat": "ACH-000995", "A549": "ACH-000681", "MCF7": "ACH-000019", "A375": "ACH-000219", "HeLa": "ACH-001086",
         "HT-29": "ACH-000552", "PC-3": "ACH-000090", "HA1E": "ACH-001310"}
RPE1_CLONES = [f"ACH-00{n}" for n in range(2462, 2468)]
RRIDS = ("CVCL_0028 CVCL_0069 CVCL_0099 CVCL_0131 CVCL_0152 CVCL_0179 CVCL_0186 CVCL_0218 CVCL_0292 CVCL_0293 CVCL_0332 CVCL_0334 CVCL_0359 CVCL_0366 CVCL_0371 CVCL_0397 CVCL_0399 "
         "CVCL_0428 CVCL_0459 CVCL_0480 CVCL_0504 CVCL_0546 CVCL_0950 CVCL_1055 CVCL_1056 CVCL_1094 CVCL_1097 CVCL_1098 CVCL_1118 CVCL_1119 CVCL_1125 CVCL_1239 CVCL_1285 CVCL_1381 "
         "CVCL_1478 CVCL_1495 CVCL_1517 CVCL_1531 CVCL_1547 CVCL_1550 CVCL_1571 CVCL_1577 CVCL_1635 CVCL_1666 CVCL_1693 CVCL_1715 CVCL_1716 CVCL_1717 CVCL_1724 CVCL_1731").split()


def models():
    import pandas as pd
    M = pd.read_csv(MODEL, dtype=str); by_rrid = dict(zip(M.RRID, M.ModelID)); ids = list(NAMED.values()) + [by_rrid[r] for r in RRIDS if r in by_rrid] + RPE1_CLONES
    ids = list(dict.fromkeys(ids)); info = M.set_index("ModelID"); name = {m: (info.loc[m, "CellLineName"] if m in info.index else m) for m in ids}
    ccle = {m: info.loc[m, "CCLEName"] for m in ids if m in info.index and isinstance(info.loc[m, "CCLEName"], str)}
    return ids, name, ccle


def stream(url, gz=False):
    r = urllib.request.urlopen(urllib.request.Request(url, headers={"User-Agent": "cellbrain-linesbank"}), timeout=300); b = io.BufferedReader(r, 1 << 20)
    return io.TextIOWrapper(gzip.GzipFile(fileobj=b) if gz else b, newline="", encoding="utf-8", errors="replace")


def num_or_nan(x):
    try:
        return float(x)
    except ValueError:
        return np.nan


def gene_ens(col):
    """'SYMBOL (Entrez)' -> Ensembl (HGNC via Entrez, else symbol)."""
    H = cbb.hgnc(); m = re.match(r"^(.*?) \((\d+)\)$", col.strip())
    if m:
        return H["ent"].get(m.group(2)) or cbb.to_ens(m.group(1))
    return cbb.to_ens(col.strip())


def rows_matrix(url, keep, dtype=np.float32, gz=False):
    """matrix with models as rows ('' first header, then gene columns): our rows only."""
    t0 = time.time(); f = stream(url, gz); rd = csv.reader(f); head = next(rd); rows = {}
    for line in rd:
        if line and line[0] in keep:
            rows[line[0]] = np.array([num_or_nan(x) for x in line[1:]], dtype)
    f.close(); print(f"  {url.rsplit('/', 1)[-1]}: {len(rows)} of {len(keep)} lines ({time.time() - t0:.0f} s)", flush=True); return head[1:], rows


def depmap():
    t0 = time.time(); os.makedirs(OUT, exist_ok=True); ids, name, ccle = models(); keep = set(ids); rep = dict(lines={m: name[m] for m in ids}, tables={})
    # copy number (relative, per gene) and mutations
    cols, CN = rows_matrix(FS + "51065324", keep); ens = [gene_ens(c) for c in cols]; okg = np.array([e is not None for e in ens])
    have = [m for m in ids if m in CN]; X = np.stack([CN[m] for m in have], 1)[okg].astype(np.float16); g_cn = np.array([e for e in ens if e])
    cols, DM = rows_matrix(FS + "51065747", keep, np.float32); ensd = [gene_ens(c) for c in cols]; okd = np.array([e is not None for e in ensd])
    hd = [m for m in ids if m in DM]; D = np.stack([DM[m] for m in hd], 1)[okd]; anyd = np.nansum(D, 1) > 0; D = np.nan_to_num(D[anyd]).astype(np.int8); g_d = np.array([e for e in ensd if e])[anyd]
    cols, HM = rows_matrix(FS + "51065750", keep, np.float32); hh = [m for m in ids if m in HM]; Hm = np.nan_to_num(np.stack([HM[m] for m in hh], 1)).astype(np.int8); g_h = np.array([gene_ens(c) or c for c in cols])
    f = stream(FS + "51065726"); rd = csv.reader(f); head = next(rd); sig = {r[0]: r[1:] for r in rd if r and r[0] in keep}; f.close()
    f = stream(FS + "51065693"); rd = csv.reader(f); fh = next(rd); fus = [r for r in rd if r and r[0] in keep]; f.close()
    lay = cbb.save_layer("LINES_DNA", cn=X, cn_genes=g_cn, cn_lines=np.array(have), dmg=D, dmg_genes=g_d, dmg_lines=np.array(hd), hot=Hm, hot_genes=g_h, hot_lines=np.array(hh),
                         sig=np.array([[sig[m][j] if m in sig else "" for j in range(len(head) - 1)] for m in ids]), sig_cols=np.array(head[1:]), sig_lines=np.array(ids),
                         fusions=np.array([json.dumps(dict(zip(fh, r))) for r in fus]), line_names=np.array([name[m] for m in ids]), line_ids=np.array(ids))
    rep["tables"]["LINES_DNA"] = dict(copy_number=dict(lines=len(have), genes=int(len(g_cn))), damaging_mutations=dict(lines=len(hd), genes_mutated_in_any=int(len(g_d))), hotspot=dict(lines=len(hh), genes=int(len(g_h))),
                                       signatures=dict(lines=len(sig), cols=head[1:]), fusions=len(fus), path=os.path.relpath(lay, R()))
    # CCLE 2019: RRBS promoter methylation, metabolomics, global histone marks, RPPA
    by_ccle = {v: k for k, v in ccle.items()}; f = stream(CCLE + "CCLE_RRBS_TSS1kb_20181022.txt.gz", gz=True); rd = csv.reader(f, delimiter="\t"); head = next(rd)
    lc = [(j, by_ccle[c]) for j, c in enumerate(head) if c in by_ccle]; per = {}
    for r in rd:
        g = r[0].split("_")[0]; e = cbb.to_ens(g)
        if not e:
            continue
        v = np.array([num_or_nan(r[j]) for j, _ in lc], np.float32); per.setdefault(e, []).append(v)
    f.close(); gm = sorted(per); Mth = np.stack([np.nanmean(np.stack(per[g]), 0) for g in gm]).astype(np.float16); m_lines = [m for _, m in lc]
    import pandas as pd
    def small_csv(fn, idcol_candidates):
        d = pd.read_csv(stream(CCLE + fn)); idc = next(c for c in idcol_candidates if c in d.columns); return d, idc
    met, idm = small_csv("CCLE_metabolomics_20190502.csv", ["DepMap_ID"]); met = met[met[idm].isin(keep)]
    chm, idh = small_csv("CCLE_GlobalChromatinProfiling_20181130.csv", ["BroadID", "DepMap_ID"]); chm = chm[chm[idh].isin(keep)]
    rp = pd.read_csv(stream(CCLE + "CCLE_RPPA_20181003.csv")); rp = rp.rename(columns={rp.columns[0]: "CCLE_ID"}); rp = rp[rp.CCLE_ID.isin(by_ccle)]; rp.insert(0, "ModelID", rp.CCLE_ID.map(by_ccle))
    num = lambda d, drop: (d.drop(columns=[c for c in drop if c in d.columns]).apply(pd.to_numeric, errors="coerce"))
    Mm = num(met, ["CCLE_ID", "DepMap_ID"]); Hc = num(chm, ["CellLineName", "BroadID", "DepMap_ID", "CCLE_ID"]); Rp = num(rp, ["ModelID", "CCLE_ID"])
    lay2 = cbb.save_layer("LINES_CCLE2019", meth=Mth, meth_genes=np.array(gm), meth_lines=np.array(m_lines), metab=Mm.values.astype(np.float32), metab_names=np.array(Mm.columns), metab_lines=np.array(met[idm]),
                          histone=Hc.values.astype(np.float32), histone_names=np.array(Hc.columns), histone_lines=np.array(chm[idh]), rppa=Rp.values.astype(np.float32), rppa_names=np.array(Rp.columns), rppa_lines=np.array(rp.ModelID),
                          line_names=np.array([name[m] for m in ids]), line_ids=np.array(ids))
    rep["tables"]["LINES_CCLE2019"] = dict(promoter_methylation=dict(lines=len(m_lines), genes=len(gm)), metabolites=dict(lines=int(len(met)), n=int(Mm.shape[1])), global_histone=dict(lines=int(len(chm)), marks=int(Hc.shape[1])),
                                            rppa=dict(lines=int(len(rp)), antibodies=int(Rp.shape[1])), path=os.path.relpath(lay2, R()))
    # PRISM repurposing 20Q2 secondary screen: drug AUC
    f = stream(FS + "36794595"); rd = csv.DictReader(f); auc = {}
    for r in rd:
        if r.get("depmap_id") in keep and r.get("auc") not in (None, "", "NA"):
            auc.setdefault((r["name"], r["depmap_id"]), []).append(float(r["auc"]))
    f.close(); drugs = sorted({d for d, _ in auc}); dl = [m for m in ids if any((d, m) in auc for d in drugs)]
    A = np.full((len(drugs), len(dl)), np.nan, np.float32); di = {d: i for i, d in enumerate(drugs)}; li = {m: j for j, m in enumerate(dl)}
    for (d, m), v in auc.items():
        A[di[d], li[m]] = np.mean(v)
    lay3 = cbb.save_layer("LINES_DRUGS", auc=A, drugs=np.array(drugs), lines=np.array(dl), line_names=np.array([name[m] for m in dl]))
    rep["tables"]["LINES_DRUGS"] = dict(drugs=len(drugs), lines=len(dl), filled=float(np.isfinite(A).mean()), path=os.path.relpath(lay3, R()))
    facts = [cbb.layer_fact("LINES_DNA", 1, "depmap24q4", lay, "genes (Ensembl)", "our 60 DepMap lines + 6 hTERT-RPE1 clones", "relative copy number; mutation counts 0/1/2; signatures", tier="reported"),
             cbb.layer_fact("LINES_CCLE2019", 1, "ccle2019", lay2, "genes / metabolites / histone marks / antibodies", "our lines in CCLE 2019", "RRBS beta (TSS +-1 kb); metabolite levels; relative histone-mark levels; RPPA", tier="reported"),
             cbb.layer_fact("LINES_DRUGS", 1, "prism20q2", lay3, "drugs", "our lines in PRISM 20Q2", "dose-response AUC", tier="reported")]
    cbb.bank().add_many(facts); rep["layer_facts"] = [x.ref for x in facts]; rep["seconds"] = round(time.time() - t0)
    json.dump(rep, open(os.path.join(OUT, "lines_depmap.json"), "w"), indent=1); print(json.dumps({k: v for k, v in rep.items() if k != "lines"}, indent=1)[:3000])


# ---------------------------------------------------------------- chromosome folding (ENCODE Hi-C pipeline outputs, 4DN; GRCh38 only)
ENC = lambda acc, ext: f"https://www.encodeproject.org/files/{acc}/@@download/{acc}.{ext}"
D4N = lambda path: f"https://4dn-open-data-public.s3.amazonaws.com/fourfront-webprod/wfoutput/{path}"
FOLD = {   # line: (source note, compartments, loops, domains or boundaries)
    "HepG2": ("ENCODE ENCSR194SRI in situ Hi-C", ("e10", ENC("ENCFF824KPR", "bigWig")), ENC("ENCFF050EKS", "bedpe.gz"), ("dom", ENC("ENCFF018XKF", "bedpe.gz"))),
    "Jurkat": ("ENCODE ENCSR510GJG in situ Hi-C", ("e10", ENC("ENCFF622IVH", "bigWig")), ENC("ENCFF110AVR", "bedpe.gz"), ("dom", ENC("ENCFF646QPU", "bedpe.gz"))),
    "hTERT-RPE1": ("ENCODE ENCSR624AJS in situ Hi-C (DXZ4 deleted on the active X: chrX altered)", ("e10", ENC("ENCFF329NBA", "bigWig")), ENC("ENCFF273BSZ", "bedpe.gz"), ("dom", ENC("ENCFF901IPR", "bedpe.gz"))),
    "MCF7": ("ENCODE ENCSR660LPJ intact Hi-C", ("e10", ENC("ENCFF698BJI", "bigWig")), ENC("ENCFF797NNQ", "bedpe.gz"), ("dom", ENC("ENCFF164AGX", "bedpe.gz"))),
    "PC-3": ("ENCODE ENCSR038TZA intact Hi-C", ("e10", ENC("ENCFF726BYY", "bigWig")), ENC("ENCFF805JNA", "bedpe.gz"), ("dom", ENC("ENCFF682EJU", "bedpe.gz"))),
    "PANC-1": ("ENCODE ENCSR584RBV intact Hi-C", ("e10", ENC("ENCFF784MXZ", "bigWig")), ENC("ENCFF079LXU", "bedpe.gz"), ("dom", ENC("ENCFF470IXV", "bedpe.gz"))),
    "NCI-H460": ("ENCODE ENCSR489OCU (Dekker) + 4DN boundaries", ("e10", ENC("ENCFF973GUN", "bigWig")), None, ("bnd", D4N("21c53083-8060-4b8b-b2bf-4a2d37559066/4DNFICC87V6X.bed.gz"))),
    "RPMI-7951": ("ENCODE ENCSR862OGI (Dekker)", ("e10", ENC("ENCFF414PDG", "bigWig")), None, None),
    "A549": ("ENCODE ENCSR444WCZ (Dekker); loops already in A549_DEX_3D", ("e10", ENC("ENCFF575RNT", "bigWig")), None, None),
    "H1": ("4DN 4DNES2M5JIGV in situ Hi-C", ("tab", D4N("7e81b327-8493-464d-b9eb-18420a3ee2d6/4DNFIU4WODLD.txt.gz")), D4N("84a33bd6-f64f-4e88-b691-656e0e242f61/4DNFI3O1OTN4.bedpe.gz"), ("bnd", D4N("e6e5aea1-1df7-4422-a5a8-10b10e5cd9e0/4DNFI5INXRCH.bed.gz"))),
    "HeLa": ("4DN 4DNESCMX7L58 deep HeLa-S3 Hi-C (Dekker); the 4DNESOS3TILT compartment table barely follows gene density (checked) and is not used", ("e10", D4N("5cb5e48c-bc21-43f0-85ae-11c00228e41a/4DNFIF8EZ6YY.bw")), None,
             ("bnd", D4N("2cd7ce5d-5647-4a31-a147-b890e9fb7c98/4DNFIKKZD99T.bed.gz"))),
    "CD14 monocyte": ("ENCODE ENCSR236EYO intact Hi-C", ("e10", ENC("ENCFF276GMO", "bigWig")), ENC("ENCFF214LRJ", "bedpe.gz"), ("dom", ENC("ENCFF992XHP", "bedpe.gz"))),
    "naive CD4 T cell": ("ENCODE ENCSR215PTV intact Hi-C", ("e10", ENC("ENCFF746ZIG", "bigWig")), ENC("ENCFF971TUI", "bedpe.gz"), ("dom", ENC("ENCFF701YHF", "bedpe.gz"))),
    "B cell": ("ENCODE ENCSR847RHU intact Hi-C", ("e10", ENC("ENCFF613LLS", "bigWig")), ENC("ENCFF281CTW", "bedpe.gz"), ("dom", ENC("ENCFF517WPD", "bedpe.gz"))),
    "NK cell": ("ENCODE ENCSR971CJS intact Hi-C", ("e10", ENC("ENCFF029WLQ", "bigWig")), ENC("ENCFF492SAH", "bedpe.gz"), ("dom", ENC("ENCFF179PEC", "bedpe.gz"))),
}
CHROMS = [f"chr{c}" for c in list(range(1, 23)) + ["X"]]
GRCH38 = dict(zip(CHROMS, [248956422, 242193529, 198295559, 190214555, 181538259, 170805979, 159345973, 145138636, 138394717, 133797422, 135086622, 133275309, 114364328, 107043718,
                           101991189, 90338345, 83257441, 80373285, 58617616, 64444167, 46709983, 50818468, 156040895]))
BIN = 100_000


def fetch(url, path):
    for k in range(4):
        r = os.system(f"curl -sSfL --retry 4 -o '{path}' '{url}'")
        if r == 0 and os.path.getsize(path) > 0:
            return path
        time.sleep(5 * (k + 1))
    raise SystemExit(f"download failed: {url}")


def grid():
    ch, st = [], []
    for c in CHROMS:
        n = GRCH38[c] // BIN + 1; ch += [c] * n; st += list(range(0, n * BIN, BIN))
    return np.array(ch), np.array(st, np.int64)


def genes_tss():
    W = np.load(cbb.layer("GENEWHOLE_K562")[1]); ch = np.array(["chr" + str(c) for c in W["chrom"].astype(str)]); return W["gene"].astype(str), ch, W["tss"].astype(np.int64)


def compartments(kind, path, bch, bst, gene_bins):
    """E1 per 100 kb bin, each chromosome turned so that gene-dense bins are positive, then z-scored genome-wide."""
    v = np.full(len(bch), np.nan)
    if kind == "e10":
        import pyBigWig
        bw = pyBigWig.open(path); have = bw.chroms()
        for c in CHROMS:
            if c not in have:
                continue
            idx = np.nonzero(bch == c)[0]; L = have[c]; n = len(idx); edges = [min(L, i * BIN) for i in range(n + 1)]
            for k, i in enumerate(idx):
                a, b = edges[k], edges[k + 1]
                if b > a:
                    m = bw.stats(c, a, b, type="mean")[0]; v[i] = np.nan if (m is None or m == 0) else m
        bw.close()
    else:
        import pandas as pd
        t = pd.read_csv(path, sep="\t", compression="gzip"); key = {(c, s): i for i, (c, s) in enumerate(zip(bch, bst))}; E = {}
        for name in ("E1", "E2", "E3"):                                                  # per chromosome: the eigenvector that follows gene density best
            if name in t.columns:
                x = np.full(len(bch), np.nan)
                for c, s, e in zip(t.iloc[:, 0].astype(str), t.iloc[:, 1].astype(np.int64), pd.to_numeric(t[name], errors="coerce")):
                    i = key.get((c, int(s) // BIN * BIN))
                    if i is not None:
                        x[i] = e
                E[name] = x
        for c in CHROMS:
            m = bch == c; best, bv = None, -1.0
            for name, x in E.items():
                k = m & np.isfinite(x)
                if k.sum() > 10:
                    rr = abs(np.corrcoef(x[k], gene_bins[k])[0, 1])
                    if np.isfinite(rr) and rr > bv:
                        best, bv = name, rr
            if best:
                v[m] = E[best][m]
    for c in CHROMS:                                                                     # orient by gene density (also for the 4DN table, checked)
        m = (bch == c) & np.isfinite(v)
        if m.sum() > 10:
            r = np.corrcoef(v[m], gene_bins[m])[0, 1]
            if np.isfinite(r) and r < 0:
                v[bch == c] = -v[bch == c]
    ok = np.isfinite(v); v[ok] = (v[ok] - v[ok].mean()) / (v[ok].std() + 1e-12); return v


def read_pairs(path):
    """bedpe (ENCODE: two '#' header lines; 4DN: a header row): anchor midpoints (chrom, pos) of both ends."""
    out = []
    with gzip.open(path, "rt") as f:
        for line in f:
            if line.startswith("#") or line.lower().startswith(("chrom", "chr1\tx1")):
                continue
            p = line.rstrip("\n").split("\t")
            try:
                out.append((p[0], (int(p[1]) + int(p[2])) // 2)); out.append((p[3], (int(p[4]) + int(p[5])) // 2))
            except (ValueError, IndexError):
                continue
    return out


def read_bounds(kind, path):
    out = []
    with gzip.open(path, "rt") as f:
        for line in f:
            if line.startswith("#") or line.lower().startswith(("chrom", "track")):
                continue
            p = line.rstrip("\n").split("\t")
            try:
                if kind == "dom":
                    out += [(p[0], int(p[1])), (p[0], int(p[2]))]
                else:
                    out.append((p[0], (int(p[1]) + int(p[2])) // 2))
            except (ValueError, IndexError):
                continue
    return out


def per_gene_count(points, gch, gtss, w):
    from collections import defaultdict
    by = defaultdict(list)
    for c, x in points:
        by[c].append(x)
    by = {c: np.sort(np.array(v)) for c, v in by.items()}; n = np.zeros(len(gch), np.int16); d = np.full(len(gch), np.nan, np.float32)
    for c, arr in by.items():
        m = np.nonzero(gch == c)[0]
        if not len(m):
            continue
        t = gtss[m]; n[m] = np.searchsorted(arr, t + w, "right") - np.searchsorted(arr, t - w, "left"); j = np.clip(np.searchsorted(arr, t), 1, len(arr) - 1)
        d[m] = np.minimum(np.abs(arr[j] - t), np.abs(arr[j - 1] - t)) / 1000.0
    return n, d


def hic():
    t0 = time.time(); tmp = os.path.join(HERE, "_cache", "linesfold_tmp"); os.makedirs(tmp, exist_ok=True); os.makedirs(OUT, exist_ok=True)
    bch, bst = grid(); g, gch, gtss = genes_tss(); key = {(c, s): i for i, (c, s) in enumerate(zip(bch, bst))}
    gene_bins = np.zeros(len(bch)); gb = np.array([key.get((c, int(t) // BIN * BIN), -1) for c, t in zip(gch, gtss)])
    np.add.at(gene_bins, gb[gb >= 0], 1.0)
    lines = list(FOLD); C = np.full((len(lines), len(bch)), np.nan, np.float32); G_comp = np.full((len(g), len(lines)), np.nan, np.float16)
    G_loop = np.full((len(g), len(lines)), -1, np.int16); G_bd = np.full((len(g), len(lines)), np.nan, np.float16); lay = {}; rep = {}
    for j, L in enumerate(lines):
        note, comp, loops, dom = FOLD[L]; info = dict(source=note)
        p = fetch(comp[1], os.path.join(tmp, "comp" + (".bw" if comp[0] == "e10" else ".txt.gz"))); C[j] = compartments(comp[0], p, bch, bst, gene_bins); os.remove(p)
        G_comp[gb >= 0, j] = C[j][gb[gb >= 0]]; info["compartment_bins"] = int(np.isfinite(C[j]).sum())
        if loops:
            p = fetch(loops, os.path.join(tmp, "loops.bedpe.gz")); A = read_pairs(p); os.remove(p); n, _ = per_gene_count(A, gch, gtss, 10_000); G_loop[:, j] = n
            lay[f"loop_chrom_{j}"] = np.array([c for c, _ in A]); lay[f"loop_pos_{j}"] = np.array([x for _, x in A], np.int64); info["loops"] = len(A) // 2; info["genes_with_loop_anchor_10kb"] = int((n > 0).sum())
        if dom:
            p = fetch(dom[1], os.path.join(tmp, "dom.gz")); Bd = read_bounds(dom[0], p); os.remove(p); _, d = per_gene_count(Bd, gch, gtss, 0); G_bd[:, j] = d
            lay[f"bound_chrom_{j}"] = np.array([c for c, _ in Bd]); lay[f"bound_pos_{j}"] = np.array([x for _, x in Bd], np.int64); info["boundaries"] = len(Bd); info["median_kb_gene_to_boundary"] = float(np.nanmedian(d))
        rep[L] = info; print(L, json.dumps(info), flush=True)
    os.rmdir(tmp)
    path = cbb.save_layer("LINES_FOLD", comp=C.astype(np.float16), bin_chrom=bch, bin_start=bst, lines=np.array(lines), genes=g, gene_comp=G_comp, gene_loop_anchors_10kb=G_loop, gene_kb_to_boundary=G_bd, **lay)
    f = cbb.layer_fact("LINES_FOLD", 1, "hic_lines", path, "100 kb bins / genes (Ensembl, TSS from GENEWHOLE_K562)", f"{len(lines)} cell lines / blood cell types",
                       "compartment E1 (z, gene-dense = +); loop anchors within 10 kb of the TSS; kb from the TSS to the nearest domain boundary", tier="reported", extra=dict(sources={k: v["source"] for k, v in rep.items()}))
    cbb.bank().add_many([f]); json.dump(dict(lines=rep, layer=os.path.relpath(path, R()), layer_fact=f.ref, seconds=round(time.time() - t0)), open(os.path.join(OUT, "lines_fold.json"), "w"), indent=1)
    print("layer", os.path.relpath(path, R()), f"({round(time.time() - t0)} s)")


if __name__ == "__main__":
    {"depmap": depmap, "hic": hic}[sys.argv[1]]()

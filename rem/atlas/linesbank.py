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


# ---------------------------------------------------------------- epigenetics (histone marks, open chromatin, ENCODE RNA; GRCh38 peak files only)
# manifest from the ENCODE REST API / ChIP-Atlas search (2026-12-02); hg19-only files (RRBS, Repli-seq) are left out. ENCFF = ENCODE, SRX/DRX = ChIP-Atlas hg38 MACS2 peaks (q < 1e-5).
EPI_MANIFEST = """
HepG2: K4me3=ENCFF185WOB K27ac=ENCFF580KMC K4me1=ENCFF532AGT K27me3=ENCFF853KUB K36me3=ENCFF489ZNJ K9me3=ENCFF353MWR DNase=ENCFF748QCZ ATAC=ENCFF439EIO RNA=ENCFF863QWG
Jurkat: K4me3=ENCFF305JOT DNase=ENCFF340IYE RNA=ENCFF279WMO K27ac=SRX398094 K4me1=SRX4637974 K27me3=SRX1162904 K36me3=SRX8336402 K9me3=SRX9350612
hTERT-RPE1: K4me3=SRX16811335 K27ac=SRX16811328 K4me1=SRX11051025 K27me3=SRX16811340 K36me3=SRX16811334 K9me3=SRX16811327 ATAC=SRX23086839
H1: K4me3=ENCFF456NIF K27ac=ENCFF162HPV K4me1=ENCFF006PXB K27me3=ENCFF305KNA K36me3=ENCFF422MTS K9me3=ENCFF348GGB DNase=ENCFF643ZJV RNA=ENCFF910OBU
A549: K4me3=ENCFF982HNO K27ac=ENCFF130XKG K4me1=ENCFF451LUT K27me3=ENCFF558VHL K36me3=ENCFF922QNX K9me3=ENCFF674FAR DNase=ENCFF302JWZ ATAC=ENCFF899OMR RNA=ENCFF244DNJ
MCF7: K4me3=ENCFF625APE K27ac=ENCFF784QFH K4me1=ENCFF583NFB K27me3=ENCFF140SFK K36me3=ENCFF096RZT K9me3=ENCFF098LYR DNase=ENCFF522NDW ATAC=ENCFF821OEF RNA=ENCFF721BRA
A375: RNA=ENCFF446MZM K4me3=SRX2896727 K27ac=SRX2896725 K4me1=SRX1829871 K27me3=SRX10020161 ATAC=SRX9350641
HeLa: K4me3=ENCFF310XFO K27ac=ENCFF392EDT K4me1=ENCFF360CQR K27me3=ENCFF512TQI K36me3=ENCFF054TNJ K9me3=ENCFF712ATO DNase=ENCFF024UJN RNA=ENCFF300TMZ
HT-29: DNase=ENCFF094XEJ RNA=ENCFF046QVS K4me3=SRX8848876 K27ac=SRX1272784 K36me3=SRX1538800 K9me3=SRX8848948
PC-3: K4me3=ENCFF765EBO K27ac=ENCFF302MFG K4me1=ENCFF080LBO K27me3=ENCFF123QID K36me3=ENCFF036BNP K9me3=ENCFF133DLL DNase=ENCFF698OMW ATAC=ENCFF811MOZ RNA=ENCFF617JTM
K562: K4me3=ENCFF616DLO K27ac=ENCFF706DHK K4me1=ENCFF135ZLM K27me3=ENCFF578EES K36me3=ENCFF829XLF K9me3=ENCFF963GZJ DNase=ENCFF274YGF ATAC=ENCFF333TAT RNA=ENCFF928NYA
PANC-1: K4me3=ENCFF540FNZ K27ac=ENCFF396BLZ K4me1=ENCFF124YNL K27me3=ENCFF722WLN K36me3=ENCFF022DZS K9me3=ENCFF139NZI DNase=ENCFF842AOT ATAC=ENCFF182SSP RNA=ENCFF710IFD
A-172: DNase=ENCFF693MBQ RNA=ENCFF575QDK
LoVo: DNase=ENCFF067XYT K27ac=SRX5343521 K27me3=SRX11865076
NCI-H460: DNase=ENCFF777QZB RNA=ENCFF147QDQ K4me3=SRX17537535 K27ac=SRX17537543 K27me3=SRX17537550 K9me3=SRX17537559
RKO: DNase=ENCFF778MLM K4me3=SRX286204 K27ac=SRX6802695 K4me1=SRX5893313
SW 480: DNase=ENCFF489FBK K4me3=SRX11354207 K27ac=SRX1272796 K4me1=SRX1568642 K36me3=SRX3394269
H4: DNase=ENCFF299PRU RNA=ENCFF391NQS
RPMI-7951: DNase=ENCFF270QRU RNA=ENCFF676GUE
SHP-77: DNase=ENCFF713NZR ATAC=SRX20108274
AN3 CA: K4me3=SRX25759873 K27ac=SRX25759871 K27me3=SRX25759872 ATAC=SRX16712065
SK-MEL-2: K4me3=SRX8848898 K27ac=SRX2537511 K4me1=SRX2537505 K9me3=SRX8849015
AsPC-1: K27ac=SRX4179935 ATAC=SRX13711118
BT-474: K4me3=SRX4547370 K27ac=SRX9419939 K4me1=SRX1671750 ATAC=SRX15209128
BxPC-3: K27ac=SRX11665054 ATAC=SRX16046828
COLO 205: K4me3=SRX8848872 K27ac=SRX3001755 K4me1=SRX1568640 K9me3=SRX8848944 DNase=SRX1892839
HCT-15: K4me3=SRX8848875 K27ac=SRX1272792 K9me3=SRX8848947 ATAC=SRX11243859
Hs 578T: K4me3=SRX8848813 K27ac=SRX15236027 K9me3=SRX8848981 ATAC=SRX19067190
J82: K27ac=SRX17608306
KATO III: K27ac=SRX1474438 K4me1=SRX7668910 ATAC=SRX24335668
LS 180: K27ac=SRX1272804
MIA PaCa-2: K4me3=SRX825382 K27ac=SRX16694170 K4me1=SRX825375 K9me3=SRX825389 ATAC=SRX22486893
A427: K4me3=DRX015219 K27ac=DRX015223 K4me1=DRX015220 K27me3=DRX015222 K36me3=DRX015221 K9me3=DRX015217
A-498: K4me3=SRX2055055 K27ac=SRX3051134 K4me1=SRX2055057 K9me3=SRX8848817
C-33 A: K4me3=SRX13965902 K27ac=SRX13965903
C32: K9me3=SRX3630750
CFPAC-1: K4me3=SRX825380 K27ac=SRX10000142 K4me1=SRX825408 K9me3=SRX21154898 ATAC=SRX6441756
HOP-62: K4me3=SRX8848881 K27ac=SRX8848917 K9me3=SRX8848953
LOX IMVI: K4me3=SRX7556043 K27ac=SRX8848930 K27me3=SRX109450 K9me3=SRX8849011
NCI-H23: K4me3=SRX8848884 K27ac=SRX8848920 K9me3=SRX8848956
NCI-H2122: ATAC=DRX284474
Panc 03.27: K27ac=SRX11665058
SW48: K27ac=SRX2631832
CD14 monocyte: K4me3=ENCFF247CME K27ac=ENCFF560PQQ K4me1=ENCFF493TKQ K27me3=ENCFF946MXS K36me3=ENCFF832YGL K9me3=ENCFF880MAU DNase=ENCFF229GYW RNA=ENCFF752WBS
naive CD4 T cell: K4me3=ENCFF763AZX K27ac=ENCFF315DZA K4me1=ENCFF755YZR K27me3=ENCFF950DIK K36me3=ENCFF859TBL K9me3=ENCFF416SMV DNase=ENCFF844TKP ATAC=ENCFF685MCV RNA=ENCFF138SCI
memory CD4 T cell: K4me3=ENCFF597GQH K27ac=ENCFF112ULV K4me1=ENCFF916DQB K27me3=ENCFF293PQN K36me3=ENCFF570ZXQ K9me3=ENCFF265SFU DNase=ENCFF985UCI RNA=ENCFF171CVM
CD4 T cell: K4me3=ENCFF093RDC K27ac=ENCFF068XUG K4me1=ENCFF708OJC K27me3=ENCFF310UPS K36me3=ENCFF687BTK K9me3=ENCFF255BCT DNase=ENCFF538PLU ATAC=ENCFF246KRE RNA=ENCFF785OAV
CD8 T cell: K4me3=ENCFF820IRX K27ac=ENCFF243EDS K4me1=ENCFF910JUF K27me3=ENCFF515XPE K36me3=ENCFF430GVA K9me3=ENCFF320HLH DNase=ENCFF953UPF ATAC=ENCFF035XXI RNA=ENCFF494PJN
naive CD8 T cell: K4me3=ENCFF630DIM K27ac=ENCFF386AGH K4me1=ENCFF172NMG K27me3=ENCFF748LGZ K36me3=ENCFF468EIC K9me3=ENCFF256SIR DNase=ENCFF386GNZ ATAC=ENCFF555UEL RNA=ENCFF957MGN
memory CD8 T cell: K4me3=ENCFF193UKF K27ac=ENCFF828PQG K4me1=ENCFF259QGX K27me3=ENCFF367HSC K36me3=ENCFF657WMR K9me3=ENCFF520ETQ DNase=ENCFF041GGN RNA=ENCFF810CIO
regulatory T cell: K4me3=ENCFF499SSL K27ac=ENCFF923PVW K4me1=ENCFF867IZM K27me3=ENCFF754QEF K36me3=ENCFF074KGG K9me3=ENCFF428MEK DNase=ENCFF074WON ATAC=ENCFF754GUE RNA=ENCFF189KUN
B cell: K4me3=ENCFF258BVG K27ac=ENCFF696LOT K4me1=ENCFF094MJC K27me3=ENCFF758DRC K36me3=ENCFF571FZW K9me3=ENCFF646JMJ DNase=ENCFF938ICV ATAC=ENCFF421XIL RNA=ENCFF192WQE
naive B cell: K4me3=ENCFF258VSY K27ac=ENCFF957BIX K4me1=ENCFF520CBN K27me3=ENCFF451FZM K36me3=ENCFF102GQZ K9me3=ENCFF007VVW DNase=ENCFF677GRU ATAC=ENCFF839DEM RNA=ENCFF417QDC
memory B cell: K4me3=ENCFF268EEV K27ac=ENCFF789ROC K4me1=ENCFF036ZMQ K27me3=ENCFF462UOX K36me3=ENCFF874FJV K9me3=ENCFF344RWA DNase=ENCFF370BCZ ATAC=ENCFF888IRH
NK cell: K4me3=ENCFF189TPP K27ac=ENCFF569DYR K4me1=ENCFF675KHE K27me3=ENCFF521WWB K36me3=ENCFF364GQG K9me3=ENCFF766EZE DNase=ENCFF016INZ ATAC=ENCFF040SJW RNA=ENCFF909IYD
immature NK cell: K4me3=ENCFF380JSE K27ac=ENCFF435WFW K4me1=ENCFF062KWE K27me3=ENCFF974MYY K36me3=ENCFF707AGU K9me3=ENCFF458IAA DNase=ENCFF759GQR RNA=ENCFF425CHS
monocyte-derived dendritic cell: K4me3=ENCFF377KNQ K27ac=ENCFF412GGM K4me1=ENCFF820WPR K27me3=ENCFF399YNP K36me3=ENCFF811CCR K9me3=ENCFF573EKZ DNase=ENCFF824FZV
CD1c+ dendritic cell: DNase=ENCFF459MDW
CD34+ progenitor: K4me3=ENCFF975KHG K27ac=ENCFF995MWX K4me1=ENCFF951GXB K27me3=ENCFF616AIT K36me3=ENCFF888VXA K9me3=ENCFF487OLH DNase=ENCFF667AVX RNA=ENCFF199WJV
"""
METH_MANIFEST = {"HepG2": "ENCFF690FNR", "H1": "ENCFF434CNG", "A549": "ENCFF948WVD", "HeLa": "ENCFF754RAW", "K562": "ENCFF660IHA", "CD14 monocyte": "ENCFF689TNG", "T cell": "ENCFF953DKC",
                 "B cell": "ENCFF703XLD", "NK cell": "ENCFF491ZQM", "CD34+ progenitor": "ENCFF649RBS"}
MARKS = ["K4me3", "K27ac", "K4me1", "K27me3", "K36me3", "K9me3", "DNase", "ATAC"]; BODY = ["K36me3", "K27me3", "K9me3"]; KB = 1000


def epi_manifest():
    M = {}
    for line in EPI_MANIFEST.strip().splitlines():
        name, rest = line.split(":", 1); M[name.strip()] = dict(x.split("=") for x in rest.split())
    return M


def gene_coords():
    A = np.load(cbb.layer("A549_DEX_3D")[1]); return A["gene"].astype(str), np.array(["chr" + c for c in A["chrom"].astype(str)]), A["tss"].astype(np.int64), A["span"].astype(np.int64)


def peak_url(acc):
    return ENC(acc, "bed.gz") if acc.startswith("ENCFF") else f"https://chip-atlas.dbcls.jp/data/hg38/eachData/bed05/{acc}.05.bed"


def read_peaks(url):
    """peaks (chrom, start, end, signal); signal = narrowPeak column 7 where present, else 1."""
    data = urllib.request.urlopen(urllib.request.Request(url, headers={"User-Agent": "cellbrain-linesbank"}), timeout=300).read()
    if data[:2] == b"\x1f\x8b":
        data = gzip.decompress(data)
    out = {}
    for line in data.decode("utf-8", "replace").splitlines():
        if not line or line[0] in "#t" or line.startswith("browser"):
            continue
        p = line.split("\t")
        try:
            s, e = int(p[1]), int(p[2]); v = float(p[6]) if len(p) >= 7 and p[6] not in (".", "") else 1.0
        except (ValueError, IndexError):
            continue
        out.setdefault(p[0], []).append((s, e, v if v > 0 else 1.0))
    return {c: np.array(v, float) for c, v in out.items()}, len(data)


def promoter_body(P, gch, gtss, gspan, w=2000):
    """per gene: max peak signal within TSS +- w; share of the gene body (1 kb bins) under a peak."""
    prom = np.zeros(len(gch), np.float32); body = np.zeros(len(gch), np.float32)
    for c, arr in P.items():
        m = np.nonzero(gch == c)[0]
        if not len(m):
            continue
        n = int(max(arr[:, 1].max(), gspan[m].max()) // KB + 2); sig = np.zeros(n, np.float32)
        for s, e, v in arr:
            a, b = int(s) // KB, int(e) // KB + 1; seg = sig[a:b]; np.maximum(seg, v, out=seg)
        cov = np.concatenate([[0], np.cumsum(sig > 0)])
        for i in m:
            t = gtss[i]; prom[i] = sig[max(0, (t - w) // KB):(t + w) // KB + 1].max()
            a, b = gspan[i][0] // KB, gspan[i][1] // KB + 1; body[i] = (cov[b] - cov[a]) / max(b - a, 1)
    return prom, body


def read_rna(acc):
    data = urllib.request.urlopen(urllib.request.Request(ENC(acc, "tsv"), headers={"User-Agent": "cellbrain-linesbank"}), timeout=300).read().decode("utf-8", "replace").splitlines(); out = {}
    for line in data[1:]:
        p = line.split("\t")
        if p and p[0].startswith("ENSG"):
            try:
                out[p[0].split(".")[0]] = float(p[5])
            except (ValueError, IndexError):
                pass
    return out


def epi():
    t0 = time.time(); M = epi_manifest(); g, gch, gtss, gspan = gene_coords(); cols, prom, body, bcols, rna_cols, rna = [], [], [], [], [], []; rep = {}; nbytes = 0
    for L, files in M.items():
        info = {}
        for mark in MARKS:
            if mark not in files:
                continue
            acc = files[mark]
            try:
                P, nb = read_peaks(peak_url(acc)); nbytes += nb
            except Exception as e:
                info[mark] = f"failed: {str(e)[:60]}"; continue
            p_, b_ = promoter_body(P, gch, gtss, gspan); cols.append(f"{L}|{mark}|{acc}"); prom.append(p_)
            if mark in BODY:
                bcols.append(f"{L}|{mark}|{acc}"); body.append(b_)
            info[mark] = dict(acc=acc, peaks=int(sum(len(v) for v in P.values())), genes_with_promoter_peak=int((p_ > 0).sum()))
        if "RNA" in files:
            try:
                r = read_rna(files["RNA"]); rna_cols.append(f"{L}|{files['RNA']}"); rna.append(np.array([r.get(x, np.nan) for x in g], np.float32)); info["RNA"] = dict(acc=files["RNA"], genes=len(r))
            except Exception as e:
                info["RNA"] = f"failed: {str(e)[:60]}"
        rep[L] = info; print(L, json.dumps({k: (v if isinstance(v, str) else v.get("genes_with_promoter_peak", v.get("genes"))) for k, v in info.items()}), f"({time.time() - t0:.0f} s)", flush=True)
    path = cbb.save_layer("LINES_EPI", genes=g, prom=np.stack(prom, 1).astype(np.float16), prom_cols=np.array(cols), body=np.stack(body, 1).astype(np.float16), body_cols=np.array(bcols),
                          rna_tpm=np.stack(rna, 1).astype(np.float32), rna_cols=np.array(rna_cols))
    f = cbb.layer_fact("LINES_EPI", 1, "epi_lines", path, "protein-coding genes (Ensembl; TSS and span GRCh38)", f"{len(M)} cell lines / blood cell types: {len(cols)} mark files, {len(rna_cols)} RNA-seq",
                       "promoter: max peak signal within TSS +- 2 kb (0 = no peak); body: share of 1 kb bins under a peak (K36me3, K27me3, K9me3); RNA: TPM", tier="reported")
    cbb.bank().add_many([f]); json.dump(dict(lines=rep, layer=os.path.relpath(path, R()), layer_fact=f.ref, mark_files=len(cols), rna_files=len(rna_cols), downloaded_mb=round(nbytes / 1e6), seconds=round(time.time() - t0)),
                                         open(os.path.join(OUT, "lines_epi.json"), "w"), indent=1)
    print("layer", os.path.relpath(path, R()), len(cols), "mark files", len(rna_cols), "RNA", f"({round(time.time() - t0)} s)")


def meth():
    """promoter DNA methylation (mean % over CpGs within TSS +- 1 kb) from ENCODE WGBS, each file streamed (never saved)."""
    t0 = time.time(); g, gch, gtss, _ = gene_coords(); out = {}; rep = {}
    win = {}
    for i, (c, t) in enumerate(zip(gch, gtss)):
        win.setdefault(c, []).append((t - 1000, t + 1000, i))
    win = {c: (np.array([w[0] for w in v]), np.array([w[1] for w in v]), np.array([w[2] for w in v])) for c, v in win.items()}
    for L, acc in METH_MANIFEST.items():
        s_ = np.zeros(len(g)); n_ = np.zeros(len(g)); f = stream(ENC(acc, "bed.gz"), gz=True); rows = 0; cur = None
        for line in f:
            p = line.split("\t")
            if len(p) < 11 or p[0] not in win:
                continue
            rows += 1; c = p[0]; pos = int(p[1])
            if cur != c:
                cur = c; ws, we, wi = win[c]; o = np.argsort(ws); ws, we, wi = ws[o], we[o], wi[o]
            k = np.searchsorted(ws, pos, "right"); j = k - 1
            while j >= 0 and pos - ws[j] < 2000:
                if pos < we[j]:
                    try:
                        cov = float(p[9]); pc = float(p[10])
                    except ValueError:
                        break
                    if cov >= 5:
                        s_[wi[j]] += pc; n_[wi[j]] += 1
                j -= 1
        f.close(); v = np.where(n_ >= 3, s_ / np.maximum(n_, 1), np.nan).astype(np.float32); out[L] = v; rep[L] = dict(acc=acc, cpg_rows=rows, genes=int(np.isfinite(v).sum()), median_pct=float(np.nanmedian(v)))
        print(L, json.dumps(rep[L]), f"({time.time() - t0:.0f} s)", flush=True)
    path = cbb.save_layer("LINES_METH", genes=g, meth=np.stack([out[L] for L in out], 1).astype(np.float16), lines=np.array(list(out)), files=np.array([METH_MANIFEST[L] for L in out]))
    f = cbb.layer_fact("LINES_METH", 1, "epi_lines", path, "protein-coding genes (Ensembl)", f"{len(out)} cell lines / blood cell types (ENCODE WGBS, GRCh38)", "mean % CpG methylation within TSS +- 1 kb (CpGs with >= 5 reads; genes with >= 3 CpGs)", tier="reported")
    cbb.bank().add_many([f]); json.dump(dict(lines=rep, layer=os.path.relpath(path, R()), layer_fact=f.ref, seconds=round(time.time() - t0)), open(os.path.join(OUT, "lines_meth.json"), "w"), indent=1)
    print("layer", os.path.relpath(path, R()), f"({round(time.time() - t0)} s)")


if __name__ == "__main__":
    {"depmap": depmap, "hic": hic, "epi": epi, "meth": meth}[sys.argv[1]]()

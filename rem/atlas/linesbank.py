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


if __name__ == "__main__":
    {"depmap": depmap}[sys.argv[1]]()

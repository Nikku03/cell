"""EPIBANK -- the epigenetic layer for the folding work (G23, epitest.py): marks on the histones, methylation of the DNA,
where the stop-sign protein could bind, and when each stretch of DNA is copied.

Asked by the user: "we also have constant epigenetics influencing it. like methylation, demethylation and many more" ->
"we need to do this and also we need to consider the masking of genes and also how protein and dna bind, where the dna
splitting is prohibited or dna polymerase can't attach".
Cell types: K562, HCT116, GM12878, IMR-90, HepG2 (hg38; 25 kb bins over the autosomes). Sources, all ENCODE (free use)
unless said; each file is read as data:
  motifs   every clear CTCF motif in the genome (JASPAR MA0139.1, relative score >= 0.8, both strands; UCSC hg38.2bit),
           not only the ones under a measured peak.
  marks    peaks of H3K27ac, H3K4me1, H3K4me3, H3K36me3, H3K27me3, H3K9me3 per cell type -> share of each bin covered.
           K562: the files of G19 (loopcodebank.MARKS); others: the first ENCODE experiment by accession of the plain
           cell line with a default GRCh38 peak file.
  wgbs     whole-genome bisulfite sequencing (methylation of single CpGs): K562, GM12878, IMR-90, HepG2 (none in ENCODE
           for HCT116). The first experiment by accession; its 'methylation state at CpG' bed of the lowest replicate.
           Kept: per bin, per motif site (motif +- 20 bp) and per promoter (TSS +- 500 bp): methylated reads, reads, CpGs.
  repli    Repli-seq (Hansen et al. 2010; UW): share of each stretch copied in G1b, S1, S2, S3, S4, G2 (hg19) -> one
           timing value per 50 kb bin (0.917 G1b + 0.750 S1 + 0.583 S2 + 0.417 S3 + 0.250 S4 + 0 G2; high = early), lifted
           to hg38 with the UCSC chain (bin centres) and averaged in 100 kb bins. K562, GM12878, IMR-90, HepG2.
  wgbs_hct116  ENCODE has no WGBS of HCT116, so for the bins only: Blattler et al. 2014 Genome Biology 15:469 (GEO
           GSE60106, sample GSM1465024 'HCT116 whole genome bisulfite sequence'; hg19, lifted to hg38 per CpG; no
           licence stated -> local only): methylated reads, reads, CpGs per 25 kb bin.
Layer: EPI_ENCODE (npz; kept in the local cache).

Run: python3 -I rem/atlas/epibank.py motifs | marks | wgbs | wgbs_hct116 | repli | build | bank      (committed before it ran)
"""

from __future__ import annotations
import gzip
import importlib.util
import json
import os
import sys
import time
import urllib.parse
import urllib.request

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
R = lambda *p: os.path.normpath(os.path.join(HERE, "..", "..", *p))
argv = sys.argv; sys.argv = [sys.argv[0]]
_s = importlib.util.spec_from_file_location("foldsim2bank", os.path.join(HERE, "foldsim2bank.py")); f2b = importlib.util.module_from_spec(_s); _s.loader.exec_module(f2b)
sys.argv = argv
lb, xb, cbb = f2b.lb, f2b.xb, f2b.cbb

RAW = os.path.join(HERE, "_cache", "epi")
CELLS = {"k562": "K562", "hct116": "HCT116", "gm12878": "GM12878", "imr90": "IMR-90", "hepg2": "HepG2"}
WGBS_CELLS = ("k562", "gm12878", "imr90", "hepg2")
MARKS = list(lb.MARKS)                                                     # H3K27ac, H3K4me1, H3K4me3, H3K36me3, H3K27me3, H3K9me3
REPLI = dict(k562=dict(G1b="ENCFF001GRX", S1="ENCFF001GSF", S2="ENCFF001GSJ", S3="ENCFF001GSN", S4="ENCFF001GSP", G2="ENCFF001GSB"),
             gm12878=dict(G1b="ENCFF001GNK", S1="ENCFF001GNR", S2="ENCFF001GNT", S3="ENCFF001GNX", S4="ENCFF001GOA", G2="ENCFF001GNN"),
             imr90=dict(G1b="ENCFF001GRA", S1="ENCFF001GRG", S2="ENCFF001GRJ", S3="ENCFF001GRM", S4="ENCFF001GRQ", G2="ENCFF001GRD"),
             hepg2=dict(G1b="ENCFF001GPC", S1="ENCFF001GPK", S2="ENCFF001GPO", S3="ENCFF001GPU", S4="ENCFF001GPX", G2="ENCFF001GPF"))
RT_W = dict(G1b=0.917, S1=0.750, S2=0.583, S3=0.417, S4=0.250, G2=0.0)
CHAIN = "https://hgdownload.soe.ucsc.edu/goldenPath/hg19/liftOver/hg19ToHg38.over.chain.gz"
AUTO, BIN = f2b.AUTO, 25000
PAD_MOTIF, PAD_PROM = 20, 500
cbb.SRC["blattler2014"] = ("Blattler et al. 2014 Genome Biology: WGBS of HCT116 (GEO GSE60106)", "https://doi.org/10.1186/s13059-014-0469-0", "no licence stated (local only)")
cbb.LOCAL_ONLY.add("blattler2014")
cbb.SRC["encode_epi"] = ("ENCODE: histone ChIP-seq peaks, WGBS and Repli-seq of K562, HCT116, GM12878, IMR-90, HepG2", "https://www.encodeproject.org", "ENCODE: free use")


def lengths():
    F = np.load(os.path.join(cbb.LAY, "foldsim_k562_maps.npz")); return dict(zip(map(str, F["chrom_names"]), map(int, F["chrom_len"])))


def bins():
    """25 kb bins over the autosomes: (chrom array, start array, {chrom: first bin index})."""
    Ln = lengths(); ch, st, off = [], [], {}
    for c in AUTO:
        n = Ln[c] // BIN + 1; off[c] = sum(len(x) for x in ch); ch.append(np.full(n, c)); st.append(np.arange(n) * BIN)
    return np.concatenate(ch), np.concatenate(st), off


def search(params):
    u = "https://www.encodeproject.org/search/?" + urllib.parse.urlencode(params) + "&status=released&limit=all&frame=embedded&format=json"
    return json.loads(urllib.request.urlopen(urllib.request.Request(u, headers={"Accept": "application/json", "User-Agent": "cellbrain/1.0"}), timeout=300).read())["@graph"]


# ---------------------------------------------------------------- motifs
def motifs():
    out = os.path.join(RAW, "motif", "sites.npz"); os.makedirs(os.path.dirname(out), exist_ok=True)
    W = lb.pwm(); L = W.shape[1]; Wf = np.ascontiguousarray(W.T.astype(np.float32)); Wb = np.ascontiguousarray(W[::-1, ::-1].T.astype(np.float32)); mx, mn = float(W.max(0).sum()), float(W.min(0).sum()); thr = mn + lb_rel() * (mx - mn); tb = lb.TwoBit(lb.TWOBIT); rows = []
    for c in AUTO:
        arr, size = tb.chrom("chr" + c); P, S, D = [], [], []
        for s in range(0, size, 4_000_000):
            seq = lb.TwoBit.window(arr, s, min(size, s + 4_000_000 + L - 1)); n = len(seq) - L + 1
            if n <= 0:
                break
            sp = np.zeros(n, np.float32); sm = np.zeros(n, np.float32)
            for k in range(L):
                x = seq[k:k + n]; sp += np.take(Wf[k], x); sm += np.take(Wb[k], x)
            for sc, d in ((sp, 1), (sm, -1)):
                i = np.nonzero(sc >= thr)[0]; P.append(s + i); S.append(sc[i]); D.append(np.full(len(i), d))
        P, S, D = np.concatenate(P), np.concatenate(S), np.concatenate(D); o = np.argsort(P, kind="stable"); P, S, D = P[o], S[o], D[o]
        keep = np.ones(len(P), bool)                           # hits within 10 bp of a better one are the same site
        for i in range(1, len(P)):
            j = i - 1
            while j >= 0 and not keep[j]:
                j -= 1
            if j >= 0 and P[i] - P[j] <= 10:
                if S[i] > S[j]:
                    keep[j] = False
                else:
                    keep[i] = False
        rows.append((np.full(int(keep.sum()), c), P[keep], D[keep], S[keep])); print("motifs chr" + c, int(keep.sum()), flush=True)
    np.savez_compressed(out, chrom=np.concatenate([r[0] for r in rows]), pos=np.concatenate([r[1] for r in rows]).astype(np.int64), strand=np.concatenate([r[2] for r in rows]).astype(np.int8),
                        score=np.concatenate([r[3] for r in rows]).astype(np.float32), max=mx, min=mn)


def lb_rel():
    return 0.8                                                 # the 'clear motif' bar of G19 (loopcodetest.REL)


# ---------------------------------------------------------------- histone marks
def hist_file(cell, mark):
    g = search({"type": "Experiment", "assay_title": "Histone ChIP-seq", "target.label": mark, "biosample_ontology.term_name": cell})
    for e in sorted(g, key=lambda e: e["accession"]):
        if e.get("biosample_summary", "").strip() != "Homo sapiens " + cell:
            continue
        fl = sorted((f for f in e["files"] if f.get("status") == "released" and f.get("assembly") == "GRCh38" and f.get("file_format") == "bed" and f.get("preferred_default")
                     and "peaks" in f.get("output_type", "")), key=lambda f: (f["output_type"] != "replicated peaks", f["accession"]))
        if fl:
            return e["accession"], fl[0]["accession"]
    raise SystemExit(f"no {mark} peak file for {cell}")


def read_peaks(path):
    ch, st, en = [], [], []
    for l in gzip.open(path, "rt"):
        f = l.split("\t", 3); c = f[0].replace("chr", "")
        if c in AUTO:
            ch.append(c); st.append(int(f[1])); en.append(int(f[2]))
    return np.array(ch), np.array(st, np.int64), np.array(en, np.int64)


def cover(ch, st, en, off, n):
    """share of every 25 kb bin covered by the intervals (overlapping intervals are merged first)."""
    v = np.zeros(n)
    for c in AUTO:
        m = ch == c; s, e = st[m], en[m]; o = np.argsort(s); s, e = s[o], np.maximum.accumulate(e[o])
        if not len(s):
            continue
        new = np.r_[True, s[1:] > e[:-1]]; s0 = s[new]; e0 = np.r_[e[np.nonzero(new)[0][1:] - 1], e[-1]]
        for a, b in zip(s0, e0):
            b0, b1 = a // BIN, (b - 1) // BIN
            if b0 == b1:
                v[off[c] + b0] += b - a
            else:
                v[off[c] + b0] += (b0 + 1) * BIN - a; v[off[c] + b1] += b - b1 * BIN; v[off[c] + b0 + 1:off[c] + b1] += BIN
    return v / BIN


def marks():
    d = os.path.join(RAW, "marks", "raw"); os.makedirs(d, exist_ok=True); mp = os.path.join(RAW, "marks", "files.json"); files = json.load(open(mp)) if os.path.exists(mp) else {}
    bc, bs, off = bins(); out = {}
    for k, cell in CELLS.items():
        C = np.zeros((len(bc), len(MARKS)), np.float32)
        for q, m in enumerate(MARKS):
            key = f"{k}_{m}"
            if key not in files:
                files[key] = dict(experiment="G19", file=lb.MARKS[m]) if k == "k562" else dict(zip(("experiment", "file"), hist_file(cell, m))); json.dump(files, open(mp, "w"), indent=1)
            acc = files[key]["file"]; p = os.path.join(d, f"{key}_{acc}.bed.gz")
            if not os.path.exists(p):
                xb.fetch(lb.ENC.format(acc, "bed.gz"), p)
            ch, st, en = read_peaks(p); C[:, q] = cover(ch, st, en, off, len(bc)); print("marks", key, acc, len(ch), round(float(C[:, q].mean()), 4), flush=True)
            if k == "k562":
                out[f"peaks_k562_{m}_chrom"], out[f"peaks_k562_{m}_start"], out[f"peaks_k562_{m}_stop"] = ch, st, en
        out[f"cov_{k}"] = C
    np.savez_compressed(os.path.join(RAW, "marks", "cover.npz"), bin_chrom=bc, bin_start=bs, mark_names=np.array(MARKS), **out)


# ---------------------------------------------------------------- methylation
def wgbs_file(cell):
    g = search({"type": "Experiment", "assay_title": "WGBS", "biosample_ontology.term_name": cell})
    for e in sorted(g, key=lambda e: e["accession"]):
        if e.get("biosample_summary", "").strip() != "Homo sapiens " + cell:
            continue
        fl = sorted((f for f in e["files"] if f.get("status") == "released" and f.get("assembly") == "GRCh38" and f.get("file_format") == "bed" and f.get("output_type") == "methylation state at CpG"),
                    key=lambda f: (min(f.get("biological_replicates") or [9]), -f.get("file_size", 0), f["accession"]))
        if fl:
            return e["accession"], fl[0]["accession"]
    raise SystemExit("no WGBS CpG file for " + cell)


def windows(ch, start, width):
    """per chromosome: sorted window starts and their row numbers, for a nearest-window-to-the-left lookup."""
    out = {}
    for c in AUTO:
        ix = np.nonzero(ch == c)[0]; o = np.argsort(start[ix], kind="stable"); out[c] = (start[ix][o], ix[o])
    return out, width


def wgbs():
    import pandas as pd
    d = os.path.join(RAW, "wgbs"); os.makedirs(d, exist_ok=True); mp = os.path.join(d, "files.json"); files = json.load(open(mp)) if os.path.exists(mp) else {}
    bc, bs, off = bins(); M = np.load(os.path.join(RAW, "motif", "sites.npz")); Z = np.load(os.path.join(cbb.LAY, "k562_pma_3d.npz"))
    sets = dict(motif=windows(M["chrom"], M["pos"] - PAD_MOTIF, 19 + 2 * PAD_MOTIF) + (len(M["pos"]),), prom=windows(Z["chrom"], Z["tss"].astype(np.int64) - PAD_PROM, 2 * PAD_PROM) + (len(Z["tss"]),))
    for k in WGBS_CELLS:
        out = os.path.join(d, k + ".npz")
        if os.path.exists(out):
            continue
        if k not in files:
            files[k] = dict(zip(("experiment", "file"), wgbs_file(CELLS[k]))); json.dump(files, open(mp, "w"), indent=1)
        acc = files[k]["file"]; tmp = os.path.join(d, f"tmp_{acc}.bed.gz"); t0 = time.time()
        if not os.path.exists(tmp):
            xb.fetch(lb.ENC.format(acc, "bed.gz"), tmp)
        A = {"bin": np.zeros((len(bc), 3))}
        for s, (_, _, n) in sets.items():
            A[s] = np.zeros((n, 3))                            # methylated reads, reads, CpG records
        rows = 0
        for df in pd.read_csv(tmp, sep="\t", header=None, usecols=[0, 1, 9, 10], dtype={0: str, 1: np.int64, 9: np.float64, 10: np.float64}, chunksize=4_000_000):
            rows += len(df); cc = df[0].str.replace("chr", "", regex=False).values; pos, cov, pct = df[1].values, df[9].values, df[10].values
            for c in pd.unique(cc):
                if c not in off:
                    continue
                m = cc == c; p, w, y = pos[m], cov[m], cov[m] * pct[m] / 100.0; v = np.stack([y, w, np.ones(len(p))], 1); np.add.at(A["bin"], off[c] + p // BIN, v)
                for s, (wn, width, _) in sets.items():
                    st, ix = wn[c]
                    if len(st):
                        i = np.searchsorted(st, p, side="right") - 1; ok = (i >= 0) & (p < st[np.maximum(i, 0)] + width); np.add.at(A[s], ix[i[ok]], v[ok])
        np.savez_compressed(out, **{f"{s}_{q}": A[s][:, j].astype(np.float32) for s in A for j, q in enumerate(("meth", "reads", "cpgs"))}); os.remove(tmp)
        tot = A["bin"].sum(0); print("wgbs", k, acc, rows, "rows; genome methylation", round(float(tot[0] / tot[1]), 3), "motif sites with CpGs", int((A["motif"][:, 2] > 0).sum()), f"({time.time() - t0:.0f}s)", flush=True)


HCT_WGBS = ("https://ftp.ncbi.nlm.nih.gov/geo/samples/GSM1465nnn/GSM1465024/suppl/"
            "GSM1465024_ResultCount_C166TACXX_1_WIT1251A53.hg19_rCRSchrm.fa.realign.mdups.recal.cpg.filtered.sort.CG.6plus2.bed.gz")


def wgbs_hct116():
    import pandas as pd
    d = os.path.join(RAW, "wgbs_hct116"); os.makedirs(os.path.join(d, "raw"), exist_ok=True); tmp = os.path.join(d, "raw", "GSM1465024_HCT116_WGBS.hg19.bed.gz"); bc, bs, off = bins(); ch = chain(); Ln = lengths()
    if not os.path.exists(tmp):
        xb.fetch(HCT_WGBS, tmp)
    A = np.zeros((len(bc), 3)); rows = lost = 0
    for df in pd.read_csv(tmp, sep="\t", header=None, skiprows=1, usecols=[0, 1, 6, 7], dtype={0: str, 1: np.int64, 6: np.float64, 7: np.float64}, chunksize=4_000_000):
        rows += len(df); cc = df[0].str.replace("chr", "", regex=False).values; pos, pct, cov = df[1].values, df[6].values, df[7].values
        for c in pd.unique(cc):
            if c in off:
                m = cc == c; q = lift(ch[c], pos[m]); ok = (q >= 0) & (q < Ln[c]); lost += int((~ok).sum()); w = cov[m][ok]
                np.add.at(A, off[c] + q[ok] // BIN, np.stack([w * pct[m][ok] / 100.0, w, np.ones(int(ok.sum()))], 1))
    np.savez_compressed(os.path.join(RAW, "wgbs", "hct116.npz"), **{f"bin_{q}": A[:, j].astype(np.float32) for j, q in enumerate(("meth", "reads", "cpgs"))})
    print("wgbs hct116 (Blattler 2014)", rows, "rows;", lost, "not lifted; genome methylation", round(float(A[:, 0].sum() / A[:, 1].sum()), 3), flush=True)


# ---------------------------------------------------------------- replication timing
def chain():
    p = os.path.join(RAW, "repli", "hg19ToHg38.over.chain.gz")
    if not os.path.exists(p):
        xb.fetch(CHAIN, p)
    B = {c: [] for c in AUTO}; cur = None
    for l in gzip.open(p, "rt"):
        f = l.split()
        if not f:
            cur = None
        elif f[0] == "chain":
            t, q = f[2].replace("chr", ""), f[7].replace("chr", ""); cur = [t, int(f[5]), int(f[10]), f[9], int(f[8])] if t == q and t in B and f[4] == "+" else None
        elif cur is not None:
            n = int(f[0]); B[cur[0]].append((cur[1], n, cur[2], cur[3] == "+", cur[4])); cur[1] += n + (int(f[1]) if len(f) == 3 else 0); cur[2] += n + (int(f[2]) if len(f) == 3 else 0)
    out = {}
    for c, b in B.items():
        b = sorted(b); out[c] = tuple(np.array(x) for x in zip(*b))
    return out


def lift(ch, x):
    ts, n, qs, plus, qsize = ch; i = np.searchsorted(ts, x, side="right") - 1; ok = (i >= 0) & (x < ts[np.maximum(i, 0)] + n[np.maximum(i, 0)]); i = np.maximum(i, 0)
    q = qs[i] + (x - ts[i]); q = np.where(plus[i], q, qsize[i] - q - 1); return np.where(ok, q, -1)


def repli():
    import pyBigWig
    d = os.path.join(RAW, "repli"); os.makedirs(d, exist_ok=True); A = np.load(os.path.join(cbb.LAY, "loopcode_k562.npz")); bc, bs = A["bin_chrom"], A["bin_start"]; ch = None
    key = {(c, int(s)): i for i, (c, s) in enumerate(zip(bc, bs))}
    for k, ph in REPLI.items():
        out = os.path.join(d, k + ".npz")
        if os.path.exists(out):
            continue
        ch = ch or chain(); rt = {}
        for name, acc in ph.items():
            p = os.path.join(d, f"tmp_{acc}.bigWig"); xb.fetch(lb.ENC.format(acc, "bigWig"), p); bw = pyBigWig.open(p)
            for c in AUTO:
                n = bw.chroms()["chr" + c] // 50000; v = np.array(bw.stats("chr" + c, 0, n * 50000, nBins=n, type="mean"), float); rt[c] = rt.get(c, 0) + RT_W[name] * np.nan_to_num(v)
                rt[c + "_ok"] = rt.get(c + "_ok", 0) + np.isfinite(v)
            bw.close(); os.remove(p)
        s, cnt = np.zeros(len(bc)), np.zeros(len(bc))
        for c in AUTO:
            ok = rt[c + "_ok"] == len(ph); x = lift(ch[c], np.arange(len(rt[c])) * 50000 + 25000); ok &= x >= 0
            ix = np.array([key.get((c, int(q) // 100000 * 100000), -1) for q in x[ok]]); g = ix >= 0; np.add.at(s, ix[g], rt[c][ok][g]); np.add.at(cnt, ix[g], 1)
        v = np.where(cnt > 0, s / np.maximum(cnt, 1), np.nan); np.savez_compressed(out, rt=v.astype(np.float32)); print("repli", k, "bins with timing", int(np.isfinite(v).sum()), "of", len(v), flush=True)


# ---------------------------------------------------------------- layer
def build():
    C = np.load(os.path.join(RAW, "marks", "cover.npz")); M = np.load(os.path.join(RAW, "motif", "sites.npz")); out = {k: C[k] for k in C.files}; info = dict(bins=int(len(C["bin_chrom"])), motif_sites=int(len(M["pos"])))
    for f in M.files:
        out["motif_" + f] = M[f]
    for k in WGBS_CELLS:
        W = np.load(os.path.join(RAW, "wgbs", k + ".npz"))
        for f in W.files:
            out[f"wgbs_{k}_{f}"] = W[f]
        out[f"rt_{k}"] = np.load(os.path.join(RAW, "repli", k + ".npz"))["rt"]
        info[k] = dict(genome_methylation=float(W["bin_meth"].sum() / W["bin_reads"].sum()), motif_sites_with_cpg=int((W["motif_cpgs"] > 0).sum()), promoters_with_cpg=int((W["prom_cpgs"] > 0).sum()),
                       timing_bins=int(np.isfinite(out[f"rt_{k}"]).sum()))
    H = np.load(os.path.join(RAW, "wgbs", "hct116.npz"))
    for f in H.files:
        out[f"wgbs_hct116_{f}"] = H[f]
    info["hct116"] = dict(genome_methylation=float(H["bin_meth"].sum() / H["bin_reads"].sum()), source="Blattler 2014, GSM1465024 (local only)")
    info["mark_cover"] = {k: [round(float(x), 4) for x in C[f"cov_{k}"].mean(0)] for k in CELLS}
    info["files"] = dict(marks=json.load(open(os.path.join(RAW, "marks", "files.json"))), wgbs=json.load(open(os.path.join(RAW, "wgbs", "files.json"))), repli=REPLI)
    np.savez_compressed(os.path.join(cbb.LAY, "epi_encode.npz"), **out); json.dump(info, open(os.path.join(RAW, "build_info.json"), "w"), indent=1); print(json.dumps({k: v for k, v in info.items() if k != "files"})[:900])


def bank():
    info = json.load(open(os.path.join(RAW, "build_info.json")))
    raws = [cbb.layer_fact("EPI_RAW_MARKS", 1, "encode_epi", os.path.join(RAW, "marks"), "downloaded peak files; coverage per bin", "-", "as published"),
            cbb.layer_fact("EPI_RAW_WGBS", 1, "encode_epi", os.path.join(RAW, "wgbs"), "methylated reads / reads per bin, motif site, promoter", "-", "read counts"),
            cbb.layer_fact("EPI_RAW_REPLI", 1, "encode_epi", os.path.join(RAW, "repli"), "replication timing per 100 kb bin (hg38)", "-", "0 late - 1 early"),
            cbb.layer_fact("EPI_RAW_WGBS_HCT116", 1, "blattler2014", os.path.join(RAW, "wgbs_hct116", "raw"), "downloaded table (hg19)", "-", "percent methylated; reads"),
            cbb.layer_fact("EPI_RAW_MOTIF", 1, "encode_epi", os.path.join(RAW, "motif"), "clear CTCF motifs in the genome", "-", "log2-odds")]
    a = cbb.layer_fact("EPI_ENCODE", 1, "encode_epi", os.path.join(cbb.LAY, "epi_encode.npz"), "6 marks x 5 cell types per 25 kb bin; methylation and replication timing for 4; genome-wide CTCF motifs", "-",
                       "fraction; read counts; timing", inputs=tuple(r.ref for r in raws), tier="derived")
    n = cbb.bank().add_many(raws + [a]); rep = dict(added=time.strftime("%Y-%m-%d"), facts_written=n, layers={f.entity: f.ref for f in raws + [a]}, build=info)
    json.dump(rep, open(R("outputs", "cellbrain", "epi_report.json"), "w"), indent=1, default=int); print(json.dumps(rep, default=int)[:300])


if __name__ == "__main__":
    {"motifs": motifs, "marks": marks, "wgbs": wgbs, "wgbs_hct116": wgbs_hct116, "repli": repli, "build": build, "bank": bank}[sys.argv[1]]()

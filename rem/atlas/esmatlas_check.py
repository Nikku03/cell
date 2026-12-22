"""ESM Atlas check -- asked by the user: "what about esmatlas?"

The ESM Atlas (Biohub, v1, public S3 bucket esm-protein-atlas, CC BY 4.0) holds, for about 6.8 billion protein sequences of all life,
16,384 sparse-autoencoder features of the ESMC 6B protein language model (max-pooled over the protein and per position), and predicted
structures for 1.1 billion. A protein is found by the MD5 of its sequence: folder = first hex digit, 16 files per next two hex digits
(file number = int(hex digits 2-3) * 16 + 0..15), each file sorted by hash with min / max per row group. Human UniProt proteins are in.

This script answers one question before anything is built: do the atlas features tell which proteins belong together better than the
knowledge cycle 2 (know.py) already holds? It fetches the max-pooled features of a few hundred human proteins that sit in known
complexes (range reads only) and compares, on those proteins, how well each kind of knowledge separates same-complex pairs from other
pairs (AUC). Public data only; no screen data is touched.

Run:  python3 esmatlas_check.py <know_cache dir with uniprot_human.tsv.gz + know.npz> <work dir> [n proteins, default 450]
"""
from __future__ import annotations

import gzip
import hashlib
import io
import os
import struct
import sys
import threading
import time
import urllib.parse
from concurrent.futures import ThreadPoolExecutor

import numpy as np

R = lambda *p: os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", *p)
sys.path.insert(0, R("colab", "xdata"))
import remote  # noqa: E402

BUCKET = "https://esm-protein-atlas.s3.us-west-2.amazonaws.com/"
FASTA = "https://rest.uniprot.org/uniprotkb/stream?" + urllib.parse.urlencode(dict(query="(organism_id:9606) AND (reviewed:true)", format="fasta", compressed="true"))
STAT = dict(req=0, bytes=0); LOCK = threading.Lock()


def get(key, a, b):
    v = remote.get_range(BUCKET + key, a, b)
    with LOCK:
        STAT["req"] += 1; STAT["bytes"] += len(v)
    return v


class Buf(io.RawIOBase):
    """a remote parquet file: its footer in memory, everything else by range request"""

    def __init__(self, key):
        self.key = key; self.n = remote.size_of(BUCKET + key); tail = get(key, max(0, self.n - 65536), self.n - 1); fl = struct.unpack("<I", tail[-8:-4])[0] + 8
        if fl > len(tail):
            tail = get(key, self.n - fl, self.n - 1)
        self.t0 = self.n - len(tail); self.tail = tail; self.pos = 0

    def readable(self):
        return True

    def seekable(self):
        return True

    def tell(self):
        return self.pos

    def seek(self, o, w=0):
        self.pos = o if w == 0 else self.pos + o if w == 1 else self.n + o; return self.pos

    def read(self, k=-1):
        k = self.n - self.pos if k < 0 else k; a, b = self.pos, min(self.n, self.pos + k)
        if b <= a:
            return b""
        v = self.tail[a - self.t0:b - self.t0] if a >= self.t0 else get(self.key, a, b - 1); self.pos = b; return v

    def readinto(self, buf):
        v = self.read(len(buf)); buf[:len(v)] = v; return len(v)


def find(key, h, cols):
    import pyarrow.parquet as pq
    p = pq.ParquetFile(Buf(key)); md = p.metadata; ci = [i for i in range(md.row_group(0).num_columns) if md.row_group(0).column(i).path_in_schema == "protein_hash"][0]; lo, hi = 0, md.num_row_groups - 1
    while lo < hi:                                                         # first row group whose largest hash is >= h
        mid = (lo + hi) // 2
        if md.row_group(mid).column(ci).statistics.max < h:
            lo = mid + 1
        else:
            hi = mid
    st = md.row_group(lo).column(ci).statistics
    if not (st.min <= h <= st.max):
        return None
    hs = p.read_row_group(lo, columns=["protein_hash"]).column(0).to_pylist()
    if h not in hs:
        return None
    t = p.read_row_group(lo, columns=cols); return {c: t.column(c)[hs.index(h)].as_py() for c in cols}


def lookup(seq):
    """-> the protein's max-pooled feature record (bytes of a small .npz: col, data, scale, shape 1 x 16384) or None"""
    h = hashlib.md5(seq.encode()).hexdigest(); base = int(h[1:3], 16) * 16

    def one(j):
        try:
            return j if find(f"v1/sequences/deduplicated_{h[0]}/{base + j:04d}.parquet", h, ["header"]) else None
        except Exception:
            return None
    with ThreadPoolExecutor(16) as ex:
        hit = [j for j in ex.map(one, range(16)) if j is not None]
    if not hit:
        return None
    r = find(f"v1/sae/data_shards/deduplicated_{h[0]}_{base + hit[0]:04d}.parquet", h, ["max_pooled"]); return r["max_pooled"] if r else None


def main():
    import pandas as pd
    from scipy import sparse
    cache, work, N = sys.argv[1], sys.argv[2], int(sys.argv[3]) if len(sys.argv) > 3 else 450; os.makedirs(work, exist_ok=True)
    K = np.load(os.path.join(cache, "know.npz")); kg = K["genes"].astype(str); gi = {g: i for i, g in enumerate(kg)}; Z = np.load(R("colab", "markov", "mc_bundle.npz")); f = os.path.join(work, "esmatlas_mini.npz")
    if not os.path.exists(f):
        fa = os.path.join(work, "human.fasta.gz")
        if not os.path.exists(fa):
            import urllib.request
            open(fa, "wb").write(urllib.request.urlopen(FASTA, timeout=600).read())
        seqs, acc = {}, None
        for line in gzip.open(fa, "rt"):
            if line[0] == ">":
                acc = line.split("|")[1]; seqs[acc] = []
            else:
                seqs[acc].append(line.strip())
        seqs = {a: "".join(v) for a, v in seqs.items()}; U = pd.read_csv(os.path.join(cache, "uniprot_human.tsv.gz"), sep="\t", dtype=str).fillna("")
        B = np.load(R("colab", "xdata", "xdata_bundle.npz")); sym = dict(zip(B["hgnc_sym_k"].astype(str), B["hgnc_sym_v"].astype(str))); acc_of, sets = {}, {}
        for a, g in zip(U.iloc[:, 0], U.iloc[:, 1]):
            if sym.get(g) in gi and a in seqs:
                acc_of.setdefault(sym[g], a)
        for g, s in zip(Z["complex_gene"].astype(str), Z["complex_set"]):
            if g in acc_of:
                sets.setdefault(int(s), set()).add(g)
        rng = np.random.default_rng(1); order = [s for s in sorted(sets) if 4 <= len(sets[s]) <= 12]; rng.shuffle(order); used = set()
        for s in order:
            new = [g for g in sorted(sets[s]) if g not in used]
            if len(new) >= 4:
                used |= set(new[:8])
            if len(used) >= N:
                break
        glist = sorted(used); t0 = time.time()

        def one(g):
            try:
                return g, lookup(seqs[acc_of[g]])
            except Exception:
                return g, None
        with ThreadPoolExecutor(6) as ex:
            out = dict(ex.map(one, glist))
        found = [g for g in glist if out[g] is not None]; rows, cols, data = [], [], []
        for i, g in enumerate(found):
            d = np.load(io.BytesIO(out[g]), allow_pickle=False); rows += [i] * len(d["col"]); cols += d["col"].astype(int).tolist(); data += (d["data"].astype(np.float32) * float(d["scale"][0]) / 255).tolist()
        np.savez_compressed(f, genes=np.array(found), rows=np.array(rows), cols=np.array(cols), data=np.array(data, np.float32), asked=len(glist), seconds=round(time.time() - t0), requests=STAT["req"], gb=round(STAT["bytes"] / 1e9, 2))
    m = np.load(f); genes = m["genes"].astype(str); n = len(genes); X = sparse.csr_matrix((m["data"], (m["rows"], m["cols"])), shape=(n, 16384)); pos = {g: i for i, g in enumerate(genes)}; sets = {}
    print(f"found {n} of {int(m['asked'])} proteins in the atlas; {int(m['seconds'])} s, {int(m['requests'])} requests, {float(m['gb'])} GB; active features per protein (median): {int(np.median(np.asarray((X != 0).sum(1)).ravel()))} of 16,384")
    for g, s in zip(Z["complex_gene"].astype(str), Z["complex_set"]):
        if g in pos:
            sets.setdefault(int(s), set()).add(pos[g])
    same = np.zeros((n, n), bool)
    for v in sets.values():
        v = sorted(v); same[np.ix_(v, v)] = True
    iu = np.triu_indices(n, 1); y = same[iu]; print("pairs", len(y), "of which in one complex", int(y.sum()))

    def auc(sim):
        s = sim[iu]; ok = np.isfinite(s); s, yy = s[ok], y[ok]; r = s.argsort().argsort().astype(float); n1 = yy.sum(); return (r[yy].mean() - (n1 - 1) / 2) / (len(s) - n1)

    def cosm(M):
        M = sparse.csr_matrix(M); M = sparse.diags(1 / (np.sqrt(np.asarray(M.multiply(M).sum(1)).ravel()) + 1e-9)) @ M; return np.asarray((M @ M.T).todense())
    idf = np.log((n + 1) / (np.asarray((X != 0).sum(0)).ravel() + 1)); T = np.asarray((sparse.diags(1 / (np.sqrt(np.asarray(X.multiply(X).sum(1)).ravel()) + 1e-9)) @ X @ sparse.diags(idf)).todense())
    u, s_, _ = np.linalg.svd(T, full_matrices=False); V = u[:, :64] * s_[:64]; V /= np.linalg.norm(V, axis=1, keepdims=True) + 1e-9
    res = {"ESM Atlas features, plain": auc(cosm(X)), "ESM Atlas features, rare features count more": auc(cosm(X @ sparse.diags(idf))), "ESM Atlas features, on / off only": auc(cosm((X != 0).astype(np.float32) @ sparse.diags(idf))),
           "ESM Atlas features, reduced to 64 numbers": auc(V @ V.T)}; ix = np.array([gi[g] for g in genes])
    for b in ("sequence", "annotation", "partners", "dependency", "expression"):
        M = K[b][ix].astype(np.float32); has = K["has_" + b][ix]; sim = M @ M.T; sim[~has] = np.nan; sim[:, ~has] = np.nan; res[f"cycle 2 already has: {b}"] = auc(sim)
    for k, v in res.items():
        print(f"  {k:46s} AUC {v:.3f}")


if __name__ == "__main__":
    main()

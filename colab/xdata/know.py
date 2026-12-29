"""KNOW -- cycle 2 of the aim: the AI obtains knowledge about the genes themselves -- what each protein is made of, what it is said to
do, where it sits, who it works with, how cells depend on it -- and uses it to connect the dots between genes.

Asked by the user: "what about the alpha genome database, and other types of data bases that can tell the features of proteins and also
potentially their function".

WHAT IS OBTAINED (all public, no key, no cost; kept on Drive in know_cache/):
  sequence    UniProt's per-protein embeddings of the human proteome (ProtT5 protein language model, 1,024 numbers per protein):
              what the protein is made of; proteins of one family or fold lie close together
  annotation  UniProtKB/Swiss-Prot, reviewed human entries: keywords, Gene Ontology terms (function, process, place), InterPro domains,
              protein families, subcellular location
  text        the "Function" paragraph curators wrote for each protein, read by the reading neurons (PubMedBERT, as in webeyes.py)
  partners    STRING v12: which proteins work together (combined score >= 400)
  dependency  DepMap 24Q4: how much each of about 1,100 cell lines needs each gene (CRISPR gene effect) -- genes needed together
  expression  DepMap 24Q4: each gene's RNA level across the cell lines -- genes switched on together
  + three numbers per protein: AlphaMissense mean pathogenicity (from the AlphaFold team: how badly the protein tolerates changes),
    length, how much is annotated
  Not used: AlphaGenome (it reads DNA letters and predicts gene regulation; it says nothing about what a protein does, and its weights
  need accepted terms and a token); the AlphaFold 3-D structure files themselves (5 GB; the sequence embedding carries the fold family).
HOW THE AI USES IT
  each kind of knowledge -> 64 numbers per gene -> its 20 most alike genes. TRUST (training rows only, the test genes left out): for
  each kind, how well the average response of a gene's look-alikes in the same screen matches the gene's own response; a kind counts by
  trust = (its agreement / the best kind's agreement)^2, nothing below 0.02. Two new evidence sources for the AI1 design:
    similar_here   what switching off the look-alike genes did in this same screen
    similar_k562   what switching off the look-alike genes did in the genome-wide K562 screen
  and the knowledge numbers of the switched-off gene as direct inputs (16 per kind + 3).
PRACTICE GATES, written first (ledger KNOW-1; share = r / ceiling, ceiling >= 0.45; PASS = median paired gain >= +0.05, one-sided sign
  test p < 0.05, controls p < 0.05):
    K-GENE  A GENE NOBODY HAS MEASURED: every row of the genes on chromosomes 3, 11, 19 is removed from every screen (training and
            evidence); scored on those genes in HCT116 + H1. AI with knowledge vs the best of {AI without knowledge (same training),
            hand-built learner without and with the knowledge sources, usual}; control: the knowledge of a wrong gene
    K-PERT  practice switch-offs of HCT116 + H1 measured in other cell types: AI with knowledge vs the best of {phase 4 AI, hand-built
            learner without and with the knowledge sources, usual}; control: wrong switch-off
    K-CELL  never-seen HCT116 + Jurkat, nothing measured: AI with knowledge vs the best of {phase 4 AI, carry-over, generic, nearest};
            control: wrong atlas in each cell type
  Information: what the knowledge is worth for a brand-new gene (best method with it minus best method without it), per cell type
  (also the four older cell types), sources alone without the direct inputs, each kind of knowledge on its own.
  Practice data only; the sealed final-test data stay closed.
Run (Colab, L4):  python3 know.py run --data .../cellbrain_data --models .../cellbrain_ai --out .../cellbrain_ai --bundle ... --mc ...
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import sys
import time
import urllib.parse

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import ai1x as A  # noqa: E402
import selfdx as S  # noqa: E402

log = A.log
UNIPROT = "https://rest.uniprot.org/uniprotkb/stream?" + urllib.parse.urlencode(dict(
    query="(organism_id:9606) AND (reviewed:true)", format="tsv", compressed="true",
    fields="accession,gene_primary,gene_names,length,keyword,go_id,xref_interpro,protein_families,cc_subcellular_location,cc_function,xref_ensembl"))
URLS = dict(uniprot=UNIPROT, emb="https://ftp.uniprot.org/pub/databases/uniprot/current_release/knowledgebase/embeddings/UP000005640_9606/per-protein.h5",
            string_links="https://stringdb-downloads.org/download/protein.links.v12.0/9606.protein.links.v12.0.txt.gz",
            string_info="https://stringdb-downloads.org/download/protein.info.v12.0/9606.protein.info.v12.0.txt.gz",
            am="https://storage.googleapis.com/dm_alphamissense/AlphaMissense_gene_hg38.tsv.gz")
FILES = dict(uniprot="uniprot_human.tsv.gz", emb="per-protein.h5", string_links="string_links.txt.gz", string_info="string_info.txt.gz", am="am_gene.tsv.gz")
READER = "NeuML/pubmedbert-base-embeddings"
BLOCKS = ["sequence", "annotation", "text", "partners", "dependency", "expression"]
PLAIN = dict(sequence="what the protein is made of (ProtT5)", annotation="what is recorded about it (keywords, GO, domains, place)", text="what curators wrote it does (read by the reading neurons)",
             partners="who it works with (STRING)", dependency="which genes cells need together (DepMap)", expression="which genes are switched on together (DepMap)")
DIM, KNN, KKEEP, KIN, MIN_TRUST = 64, 20, 30, 16, 0.02
NEWGENE_CH = A.PRACTICE_NEW                                  # chromosomes whose genes are "measured by nobody" in the K-GENE test


# ---------------------------------------------------------------- OBTAIN: knowledge about every human protein-coding gene
def _pca(X, k):
    X = X - X.mean(0); U, S_, _ = np.linalg.svd(X, full_matrices=False); return (U[:, :k] * S_[:k]).astype(np.float32)


def _unit(X):
    return (X / (np.linalg.norm(X, axis=1, keepdims=True) + 1e-9)).astype(np.float32)


def gather(bundle, cache, work, dev="cpu", depmap=True, text_limit=None):
    """-> dict(genes, <block> [n x 64, unit rows; zero where unknown], has_<block>, scal [n x 3], log); cached as know.npz"""
    os.makedirs(cache, exist_ok=True); f = os.path.join(cache, "know.npz")
    if os.path.exists(f):
        z = np.load(f); return {k: z[k] for k in z.files}
    import pandas as pd
    from scipy import sparse
    from scipy.sparse.linalg import svds
    B = np.load(bundle); sym = dict(zip(B["hgnc_sym_k"].astype(str), B["hgnc_sym_v"].astype(str))); ali = dict(zip(B["hgnc_ali_k"].astype(str), B["hgnc_ali_v"].astype(str)))
    ens = lambda s: sym.get(s) or sym.get(str(s).upper()) or ali.get(s) or ali.get(str(s).upper()) or ""
    P = {k: A.fetch(URLS[k], os.path.join(cache, FILES[k])) for k in FILES}; L = dict(files={k: hashlib.sha256(open(v, "rb").read()).hexdigest()[:16] for k, v in P.items()})
    U = pd.read_csv(P["uniprot"], sep="\t", dtype=str).fillna(""); U.columns = ["acc", "gene", "names", "length", "kw", "go", "ipr", "fam", "loc", "fun", "enst"]
    U["ens"] = [ens(g) or next((e for e in (ens(x) for x in n.split()) if e), "") for g, n in zip(U.gene, U.names)]
    U = U[U.ens != ""].copy(); U["len"] = U.length.astype(int); U = U.sort_values("len", ascending=False).drop_duplicates("ens").sort_values("ens").reset_index(drop=True)
    genes = U.ens.to_numpy(str); gi = {g: i for i, g in enumerate(genes)}; n = len(genes); L["proteins"] = int(n); out = dict(genes=genes)

    def put(name, idx, X):                                            # rows idx of the gene list get the block's unit vectors
        M = np.zeros((n, DIM), np.float32); M[idx, :X.shape[1]] = _unit(X); has = np.zeros(n, bool); has[idx] = True
        out[name] = M.astype(np.float16); out["has_" + name] = has; L[name] = int(has.sum())
    # sequence: UniProt per-protein ProtT5 embeddings
    import h5py
    with h5py.File(P["emb"], "r") as h:
        idx = [i for i, a in enumerate(U.acc) if a in h]; E = np.stack([np.asarray(h[U.acc[i]], np.float32) for i in idx])
    put("sequence", np.array(idx), _pca(E, DIM))
    # annotation: keywords, GO terms, domains, families, places -> tf-idf -> 64 numbers
    split = lambda s, sep: [x.strip() for x in s.split(sep) if x.strip()]
    locs = lambda s: [x.split("{")[0].strip(" .;") for x in s.replace("SUBCELLULAR LOCATION:", "").split(".") if x.strip() and not x.strip().startswith("Note=")]
    terms = [["kw:" + x for x in split(a, ";") if x not in ("Reference proteome", "Proteomics identification", "3D-structure", "Alternative splicing", "Direct protein sequencing")]
             + ["go:" + x for x in split(b, ";")] + ["ipr:" + x for x in split(c, ";")] + ["fam:" + x for x in split(d, ",")] + ["loc:" + x for x in locs(e) if x]
             for a, b, c, d, e in zip(U.kw, U.go, U.ipr, U.fam, U["loc"])]
    cnt = {}
    for ts in terms:
        for x in set(ts):
            cnt[x] = cnt.get(x, 0) + 1
    vocab = {x: j for j, x in enumerate(sorted(x for x, c in cnt.items() if 3 <= c <= 0.2 * n))}
    ri = [i for i, ts in enumerate(terms) for x in set(ts) if x in vocab]; ci = [vocab[x] for ts in terms for x in set(ts) if x in vocab]
    idf = np.log(n / np.array([cnt[x] for x in sorted(vocab, key=vocab.get)], float)); T = sparse.csr_matrix((idf[ci], (ri, ci)), shape=(n, len(vocab)), dtype=np.float32)
    nt = np.asarray((T != 0).sum(1)).ravel(); rown = np.sqrt(np.asarray(T.multiply(T).sum(1)).ravel()) + 1e-9; T = sparse.diags(1 / rown) @ T
    u, s_, _ = svds(T, k=DIM, random_state=0); idx = np.nonzero(nt >= 3)[0]; put("annotation", idx, (u * s_)[idx][:, ::-1]); L["annotation_terms"] = len(vocab)
    # text: what curators wrote the protein does, read by the reading neurons
    try:
        txt = [re.sub(r"\{ECO:[^}]*\}|\(PubMed:[^)]*\)", "", x.replace("FUNCTION:", " ")).strip() for x in U.fun]; idx = np.array([i for i, x in enumerate(txt) if len(x) >= 40][:text_limit])
        import torch
        from transformers import AutoModel, AutoTokenizer
        tok = AutoTokenizer.from_pretrained(READER); mod = AutoModel.from_pretrained(READER).to(dev).eval(); E = []
        with torch.no_grad():
            for i in range(0, len(idx), 64):
                x = tok([txt[j] for j in idx[i:i + 64]], padding=True, truncation=True, max_length=192, return_tensors="pt").to(dev); h_ = mod(**x).last_hidden_state; m = x["attention_mask"][:, :, None].float()
                E.append(((h_ * m).sum(1) / m.sum(1)).float().cpu().numpy())
        del mod; put("text", idx, _pca(np.concatenate(E), DIM)); L["reader_weights"] = READER
    except Exception as e:  # the reading neurons are an extra: without them the other kinds of knowledge still work
        out["text"] = np.zeros((n, DIM), np.float16); out["has_text"] = np.zeros(n, bool); L["text"] = 0; L["text_error"] = str(e)[:200]; log("know: reading neurons not available", str(e)[:200])
    # partners: STRING network -> spectral coordinates
    info = pd.read_csv(P["string_info"], sep="\t", dtype=str); sid = {a: gi[e] for a, e in zip(info.iloc[:, 0], (ens(x) for x in info.iloc[:, 1])) if e in gi}
    lk = pd.concat([c[c.combined_score >= 400] for c in pd.read_csv(P["string_links"], sep=" ", chunksize=2_000_000)]); a_ = lk.protein1.map(sid); b_ = lk.protein2.map(sid); ok = a_.notna() & b_.notna()
    a_, b_, w = a_[ok].to_numpy(int), b_[ok].to_numpy(int), lk.combined_score[ok].to_numpy(np.float32) / 1000
    Ad = sparse.csr_matrix((w, (a_, b_)), shape=(n, n)); Ad = Ad.maximum(Ad.T); deg = np.asarray(Ad.sum(1)).ravel(); idx = np.nonzero(deg > 0)[0]
    Dn = sparse.diags(1 / np.sqrt(np.maximum(deg, 1e-9))); u, s_, _ = svds((Dn @ Ad @ Dn).astype(np.float32), k=DIM, random_state=0); put("partners", idx, (u * s_)[idx][:, ::-1]); L["string_edges"] = int(Ad.nnz // 2)
    # dependency and expression across cell lines (DepMap; the same files the cell atlas uses)
    for name, key, fn in (("dependency", "dep", "dep.csv"), ("expression", "expr", "expr.csv")):
        if not depmap:
            out[name] = np.zeros((n, DIM), np.float16); out["has_" + name] = np.zeros(n, bool); L[name] = 0; continue
        os.makedirs(work, exist_ok=True); T_ = pd.read_csv(A.fetch(A.DEPMAP[key], os.path.join(work, fn)), index_col=0); col = np.array([gi.get(ens(str(c).split(" (")[0]), -1) for c in T_.columns])
        V = T_.to_numpy(np.float32)[:, col >= 0].T; idx = col[col >= 0]; _, first = np.unique(idx, return_index=True); V, idx = V[first], idx[first]; mu = np.nanmean(V, 1, keepdims=True)
        V = np.where(np.isfinite(V), V, mu); sd = V.std(1); keep = sd > 1e-6; V = (V[keep] - V[keep].mean(1, keepdims=True)) / sd[keep, None]; put(name, idx[keep], _pca(V, DIM)); L[name + "_cell_lines"] = int(T_.shape[0]); del T_, V
    # three numbers: AlphaMissense mean pathogenicity, length, how much is annotated
    am = pd.read_csv(P["am"], sep="\t", comment="#"); amd = dict(zip(am.iloc[:, 0].str.split(".").str[0], am.iloc[:, 1].astype(float))); sc = np.zeros((n, 3), np.float32)
    amv = np.array([np.mean([amd[t] for t in (x.split(".")[0].split(" ")[0] for x in s.split(";") if x.strip()) if t in amd] or [np.nan]) for s in U.enst]); L["alphamissense"] = int(np.isfinite(amv).sum())
    sc[:, 0] = np.where(np.isfinite(amv), (amv - np.nanmean(amv)) / np.nanstd(amv), 0); ll = np.log(U.len.to_numpy(float)); sc[:, 1] = (ll - ll.mean()) / ll.std(); la = np.log1p(nt); sc[:, 2] = (la - la.mean()) / la.std()
    out["scal"] = sc; out["log"] = np.array(json.dumps(L)); np.savez_compressed(f, **out); log("know: obtained", json.dumps(L)); return out


# ---------------------------------------------------------------- USE: the knowledge inside the AI
class kn:
    """run a block with AI1's number of sources and knowledge inputs set (6, 0 = the AI as it always was)"""

    def __init__(self, ns=6, kd=0):
        self.ns, self.kd = ns, kd

    def __enter__(self):
        self.old = (A.NS, A.KD); A.NS, A.KD = self.ns, self.kd

    def __exit__(self, *a):
        A.NS, A.KD = self.old


class KnowEngine(A.Engine):
    """AI1's engine + two sources made from the look-alike genes (similar_here, similar_k562) + the knowledge vector of the
    switched-off gene. With A.NS == 6 it behaves exactly like the engine without knowledge."""

    def attach(self, Kn):
        t = self.t; D = self.D; r = D.r; dev = self.dev; genes = Kn["genes"].astype(str); gi = {g: i for i, g in enumerate(genes)}; npert = len(D.pertn)
        pg = np.array([gi.get(p[3:], -1) if p.startswith("ko:") else -1 for p in D.pertn]); self.pg = pg; have = np.nonzero(pg >= 0)[0]; self.nb = {}
        for b in BLOCKS:                                                     # per kind of knowledge: each gene's 20 most alike genes among the switched-off genes
            hb = have[Kn["has_" + b][pg[have]]]
            if len(hb) <= KNN:
                continue
            V = t.tensor(Kn[b][pg[hb]].astype(np.float32), device=dev); idx = -np.ones((npert, KNN), int); sim = np.zeros((npert, KNN), np.float32)
            for a in range(0, len(hb), 2048):
                s_ = V[a:a + 2048] @ V.T; s_[t.arange(len(s_), device=dev), t.arange(a, a + len(s_), device=dev)] = -9; v, j = s_.topk(KNN, dim=1)
                idx[hb[a:a + 2048]] = hb[j.cpu().numpy()]; sim[hb[a:a + 2048]] = v.clamp(min=0).cpu().numpy()
            self.nb[b] = (idx, sim)
        RP = -np.ones((len(D.dsn), npert), int)                              # the row of (screen, switched-off gene)
        for i in np.nonzero(r["kind"] == 0)[0][::-1]:
            RP[r["ds"][i], r["perti"][i]] = i
        self.RP = t.tensor(RP, device=dev); cols = []
        for b in BLOCKS:                                                     # direct inputs: 16 numbers per kind + known flags + 3 numbers
            x = np.zeros((npert, KIN), np.float32); x[have] = Kn[b][pg[have]].astype(np.float32)[:, :KIN]; hb = np.zeros(npert, bool); hb[have] = Kn["has_" + b][pg[have]]
            sd = x[hb].std(0) + 1e-9 if hb.any() else 1.0; cols += [np.where(hb[:, None], x / sd, 0.0), hb[:, None].astype(np.float32)]
        sc = np.zeros((npert, 3), np.float32); sc[have] = Kn["scal"][pg[have]]; KV = np.concatenate(cols + [sc], 1).astype(np.float32); self.kdim = KV.shape[1]
        perm = have.copy(); np.random.default_rng(A.SEED + 41).shuffle(perm); self.wrong_of = np.arange(npert); self.wrong_of[have] = perm      # the knowledge of a wrong gene
        self.KV = {"right": t.tensor(KV, device=dev), "wrong": t.tensor(KV[self.wrong_of], device=dev)}; self.KNW = {}; self.know_mode = "right"
        for b in self.nb:
            self.KNW["only:" + b] = self._lists({b: 1.0})
        return dict(switched_off_genes_with_knowledge=int(len(have)), of=int(sum(p.startswith("ko:") for p in D.pertn)), kinds=list(self.nb), inputs=int(self.kdim))

    def _lists(self, trust):
        """look-alike lists from the kinds of knowledge, each weighted by its trust: [npert x KKEEP] indices (-1 = none) and weights"""
        from scipy import sparse
        t = self.t; npert = len(self.pg); M = sparse.csr_matrix((npert, npert), dtype=np.float32)
        for b, w in trust.items():
            if w > 0 and b in self.nb:
                idx, sim = self.nb[b]; ok = idx >= 0; M = M + sparse.csr_matrix((sim[ok] * w, (np.nonzero(ok)[0], idx[ok])), shape=(npert, npert))
        KN = -np.ones((npert, KKEEP), int); KW = np.zeros((npert, KKEEP), np.float32)
        for p in np.unique(M.nonzero()[0]):
            a, e = M.indptr[p], M.indptr[p + 1]; o = np.argsort(-M.data[a:e])[:KKEEP]; KN[p, :len(o)] = M.indices[a:e][o]; KW[p, :len(o)] = M.data[a:e][o]
        return t.tensor(KN, device=self.dev), t.tensor(KW, device=self.dev)

    def set_trust(self, trust):
        KN, KW = self._lists(trust); self.KNW["right"] = (KN, KW); w = t_ = self.t.tensor(self.wrong_of, device=self.dev); KNw = KN[w].clone()
        KNw[KNw == self.t.arange(len(w), device=self.dev)[:, None]] = -1; self.KNW["wrong"] = (KNw, KW[t_])

    def kvec(self, b):
        return self.KV["wrong" if self.know_mode == "wrong" else "right"][self.perti[b]]

    def sources(self, b, zs=False):
        src, fl = super().sources(b, zs)
        if A.NS == 6:
            return src, fl
        t = self.t; KN, KW = self.KNW[self.know_mode]; p = self.perti[b]; kn_, kw = KN[p], KW[p]; knz = kn_.clamp(min=0); d = int(self.ds[b[0]])

        def nb(rows, keep):                                                  # weighted average over the look-alikes' rows that are in the pool; little evidence is shrunk toward 0
            rz = rows.clamp(min=0); w = kw * ((kn_ >= 0) & (rows >= 0) & self.inpool[rz] & keep).float()
            S_ = (self.Yc0[rz].float() * w[:, :, None]).sum(1); C = (self.M[rz].float() * w[:, :, None]).sum(1)
            return t.where(C > 0.02, S_ / C.clamp(min=1), t.zeros_like(S_)), (C > 0.02).any(1).float()
        if not zs:
            src[:, 6], fl[:, 6] = nb(self.RP[d][knz], t.ones_like(knz, dtype=t.bool))
        g = self.RP[self.gwi][knz]; other = self.cellcode[g.clamp(min=0)] != self.cellcode[b][:, None]
        src[:, 7], fl[:, 7] = nb(g, other if zs else t.ones_like(other))
        return src, fl


def block_trust(D, X, rng, held):
    """how well does each kind of knowledge tell which genes behave alike? Training rows only, the K-GENE test genes left out of rows and
    pool: the correlation of a switch-off's response (minus the screen's usual) with the average response of its look-alikes in the
    same screen, by that kind alone. Also given: the complexes + pathways the AI already used ("related")."""
    import torch as t
    r = D.r; base = (r["split"] == 0) & ~held; X.set_pool(base); kd = [d for d, n in enumerate(D.dsn) if n != A.TAHOE]; out = {}; rows = []
    for d in kd:
        k = np.nonzero((r["ds"] == d) & base & (r["ceil"] >= A.MIN_CEIL))[0]; rows.append(np.sort(rng.choice(k, 300, replace=False)) if len(k) > 300 else k)

    def agree(col):
        v = []
        with t.no_grad():
            for sub in rows:
                for i in range(0, len(sub), 64):
                    b = t.tensor(sub[i:i + 64], device=X.dev); s_, f = X.sources(b); a = A.rowr(s_[:, col].cpu().numpy(), (X.Y[b].float() - s_[:, 0]).cpu().numpy()); a[f[:, col].cpu().numpy() < 0.5] = np.nan; v.append(a)
        v = np.concatenate(v) if v else np.zeros(0); return A.med(v), round(float(np.isfinite(v).mean()), 3) if len(v) else 0.0
    with kn(8, 0):
        for b in X.nb:
            X.know_mode = "only:" + b; out[b] = agree(6)
        X.know_mode = "only:" + next(iter(X.nb)); rel = agree(3)
    best = max([v[0] for v in out.values() if v[0] is not None] or [0.0]); trust = {}
    for b, (a, _) in out.items():
        w = float(np.clip(a / best, 0, 1) ** 2) if a is not None and best > 0 else 0.0; trust[b] = 0.0 if w < MIN_TRUST else round(w, 4)
    X.set_trust(trust); X.know_mode = "right"
    with kn(8, 0):
        comb = agree(6)
    return dict(agreement={b: v[0] for b, v in out.items()}, has_lookalikes_measured={b: v[1] for b, v in out.items()}, already_known_complexes_and_pathways=rel[0], all_kinds_together=comb[0],
                all_kinds_together_coverage=comb[1], trust=trust)


def fit_lin(m, rng, dss, ns, drop=(), n=1500):
    """the hand-built learner (as ai1x.fit_linear); drop = sources set to nothing while fitting -- for a gene nobody has measured the
    learner is fitted without 'same switch-off elsewhere' and 'the gene in K562', as it will have to predict"""
    D = m.D; r = D.r; W = {}
    for d in dss:
        rows = np.nonzero((r["ds"] == d) & (r["split"] == 0) & m.use)[0]
        if len(rows) < 8:
            continue
        rows = np.sort(rng.choice(rows, min(n, len(rows)), replace=False)); Am = np.zeros((ns - 1, ns - 1)); bv = np.zeros(ns - 1)
        for a in range(0, len(rows), 256):
            Sx, _ = A.src_np(m, rows[a:a + 256]); Sx[:, list(drop)] = 0; Y = D.Y[rows[a:a + 256]].astype(np.float32); mk = np.isfinite(Y); T = np.where(mk, Y - Sx[:, 0], 0.0)
            Z = Sx[:, 1:] * mk[:, None, :]; Am += np.einsum("bsg,btg->st", Z, Z); bv += np.einsum("bsg,bg->s", Z, T)
        W[d] = np.linalg.solve(Am + 1e-3 * np.eye(ns - 1) * max(np.trace(Am), 1e-6) / (ns - 1), bv)
    return W


def run(a):
    import torch
    t0 = time.time(); trial = a.step == "trial"; os.makedirs(a.out, exist_ok=True); rng = np.random.default_rng(A.SEED + 51); dev = "cuda" if torch.cuda.is_available() else "cpu"
    Kn = gather(a.bundle, os.path.join(a.out, "know_cache"), a.work, dev, depmap=not a.no_depmap, text_limit=a.text_limit); steps, ev_ = (a.steps or 40, (a.steps or 40) // 2) if trial else (A.MAX_STEPS, A.EVAL_EVERY)
    D = A.Data(a.data, a.bundle, a.mc, a.work, max_rows=(a.max_rows or 60) if trial else None, depmap=not a.no_depmap); X = KnowEngine(D, dev); r = D.r; R = dict(code=a.code, device=dev, trial=trial, obtained=json.loads(str(Kn["log"])))
    R["attached"] = X.attach(Kn); KD = X.kdim; log("attached", json.dumps(R["attached"]))
    kdrow = r["kind"] == 0; held = kdrow & np.isin(r["chrom"], sorted(NEWGENE_CH)); pk = kdrow & (r["ceil"] >= A.MIN_CEIL)
    gp = np.nonzero(pk & (r["split"] == 2) & np.isin(r["cellname"], ["HCT116", "H1"]))[0]; old = np.nonzero(pk & held & (r["split"] == 0))[0]      # brand-new genes: HCT116 + H1 (gate), the four older cell types (information)
    if len(old) > 2000:
        old = np.sort(rng.choice(old, 2000, replace=False))
    cellrows = {}
    for cell in A.NEW:
        rows = np.nonzero((r["cellname"] == cell) & pk & (r["split"] == 0))[0]; cellrows[cell] = np.sort(rng.choice(rows, 1500, replace=False)) if len(rows) > 1500 else rows
    tried = {r["tg"][i][0] for i in np.nonzero(kdrow)[0]}
    for ds, _ in A.SCREENS:
        f = os.path.join(a.data, "screens", f"{ds}.npz")
        if os.path.exists(f):
            tried |= {x for x in A.opn(f)["target"].astype(str) if x}
    R["genes"] = dict(with_knowledge=int(len(Kn["genes"])), tried_in_our_screens=len(tried), tried_with_knowledge=len(tried & set(Kn["genes"].astype(str))), never_tried_by_anyone_we_hold=len(set(Kn["genes"].astype(str)) - tried))
    # CONNECT THE DOTS: which kind of knowledge tells which genes behave alike (training rows, test genes left out)
    R["trust"] = block_trust(D, X, rng, held); log("trust", json.dumps(R["trust"])); R["fit"] = {}; skip = {i for tk, i in D.ivocab.items() if tk.startswith("gene:") and tk[5:] in {r["tg"][j][0] for j in np.nonzero(held)[0]}}

    def fit(name, excl, ns, kd, newgene=False):
        with kn(ns, kd):
            m = A.Model(D, X, "KNOW-" + name, excl); m.kn = (ns, kd)
            if newgene:
                m.use = m.use & ~held; m.tok_skip = skip
            m.fit(steps, ev_); torch.save(dict(state=m.net.state_dict(), hist=m.hist, best=m.best, code=a.code, ns=ns, kd=kd), os.path.join(a.out, f"know_{name}.pt"))
        R["fit"][name] = dict(best_val=round(m.best, 4), steps=m.hist[-1]["step"] if m.hist else 0); return m

    def sh(m, rows, mode="right", **kw):
        X.know_mode = mode
        with kn(*m.kn):
            out = S.share(D, S.pred(m, rows, **kw), rows)
        X.know_mode = "right"; return out

    def learner(m, rows, ns, mode="right", drop=()):
        """hand-built learner on m's training rows with ns sources; also the usual response and usual + similar_here alone"""
        X.know_mode = mode
        with kn(ns, 0):
            S.pool(m); W = fit_lin(m, rng, sorted(set(r["ds"][rows].tolist())), ns, drop); Sx, _ = S.src(m, rows); Sx[:, list(drop)] = 0
            lin = S.share(D, np.stack([Sx[k, 0] + W.get(int(r["ds"][i]), np.zeros(ns - 1)) @ Sx[k, 1:] for k, i in enumerate(rows)]), rows) if len(rows) else np.zeros(0)
            extra = (S.share(D, Sx[:, 0], rows), S.share(D, Sx[:, 0] + Sx[:, 6], rows) if ns > 6 else None)
        X.know_mode = "right"; return lin, extra
    R["screens"], R["gates"] = {}, {}; note = lambda name, rows, d: R["screens"].__setitem__(name, dict(n=int(len(rows)), share={k: A.med(v) for k, v in d.items()}))
    # ---- K-GENE: a gene nobody has measured
    m0 = fit("NEWGENE-0", None, 6, 0, True); S.pool(m0); g0 = dict(ai0=sh(m0, gp)); l0, (us, _) = learner(m0, gp, 6, drop=(2, 5)); o0 = dict(ai0=sh(m0, old)) if len(old) else {}; lo0 = learner(m0, old, 6, drop=(2, 5))[0] if len(old) else None; S.free(m0)
    mS = fit("NEWGENE-S", None, 8, 0, True); S.pool(mS); gS = sh(mS, gp); oS = sh(mS, old) if len(old) else None; S.free(mS)
    mK = fit("NEWGENE-K", None, 8, KD, True); S.pool(mK); gK = sh(mK, gp); gW = sh(mK, gp, "wrong"); lK, (_, alone) = learner(mK, gp, 8, drop=(2, 5)); oK = sh(mK, old) if len(old) else None; loK = learner(mK, old, 8, drop=(2, 5))[0] if len(old) else None
    kinds = {}
    for b in X.nb:
        kinds[b] = A.med(learner(mK, gp, 8, "only:" + b, drop=(2, 5))[0])
    S.free(mK); d = dict(ai=gK, ai_without_knowledge=g0["ai0"], learner_without_knowledge=l0, learner_with_knowledge=lK, usual=us, wrong=gW, ai_sources_only=gS, usual_plus_lookalikes=alone)
    note("a gene nobody has measured (HCT116, H1)", gp, d); R["gates"]["K-GENE"] = A.gate([(gp, d)], ["ai_without_knowledge", "learner_without_knowledge", "learner_with_knowledge", "usual"], ["wrong"])
    R["learner_with_one_kind_of_knowledge"] = kinds; with_, without = ("ai", "learner_with_knowledge"), ("ai_without_knowledge", "learner_without_knowledge", "usual")
    bw = max(with_, key=lambda k: A.med(d[k]) or -9); R["gates"]["info-worth-of-knowledge-new-gene"] = dict(A.gate([(gp, dict(d, ai=d[bw]))], list(without), []), best_with=bw)
    for cell in ("HCT116", "H1"):
        k = r["cellname"][gp] == cell; R["gates"][f"info-K-GENE-{cell}"] = A.gate([(gp[k], {x: v[k] for x, v in d.items()})], ["ai_without_knowledge", "learner_without_knowledge", "learner_with_knowledge", "usual"], ["wrong"])
    if len(old):
        do = dict(ai=oK, ai_without_knowledge=o0["ai0"], learner_without_knowledge=lo0, learner_with_knowledge=loK, ai_sources_only=oS); note("a gene nobody has measured (K562, RPE1, Jurkat, HepG2)", old, do)
        R["gates"]["info-K-GENE-older-cell-types"] = A.gate([(old, do)], ["ai_without_knowledge", "learner_without_knowledge", "learner_with_knowledge"], [])
        R["new_gene_by_cell"] = {c: dict(n=int((r["cellname"][old] == c).sum()), with_knowledge=A.med(oK[r["cellname"][old] == c]), without=A.med(o0["ai0"][r["cellname"][old] == c])) for c in sorted(set(r["cellname"][old]))}
    # ---- K-PERT: switch-offs measured in other cell types;  K-CELL: never-seen cell types
    with kn(6, 0):
        P4 = S.load_or_fit(D, X, "MAIN", None, a.models, steps, ev_); P4.kn = (6, 0); S.pool(P4)
    p4 = sh(P4, gp); l6, (us, _) = learner(P4, gp, 6); S.free(P4)
    M = fit("MAIN-K", None, 8, KD); S.pool(M); l8, _ = learner(M, gp, 8); S.pool(M); d = dict(ai=sh(M, gp), phase4=p4, learner=l6, learner_with_knowledge=l8, usual=us, wrong_knowledge=sh(M, gp, "wrong")); wrong = np.full(len(gp), np.nan)
    with kn(*M.kn):
        for k, sub in S.by_ds(D, gp):
            wrong[k] = S.share(D, M.predict(sub, pert_from=np.roll(sub, 1)), sub)
    d["wrong"] = wrong; S.free(M); note("practice switch-offs measured elsewhere (HCT116, H1)", gp, d); R["gates"]["K-PERT"] = A.gate([(gp, d)], ["phase4", "learner", "learner_with_knowledge", "usual"], ["wrong"])
    R["gates"]["info-K-PERT-right-vs-wrong-knowledge"] = A.gate([(gp, d)], ["wrong_knowledge"], []); parts, cells = [], []
    for cell in A.NEW:
        rows = cellrows[cell]
        if len(rows) < 5:
            continue
        with kn(6, 0):
            P4 = S.load_or_fit(D, X, f"NEW-{cell}", cell, a.models, steps, ev_); P4.kn = (6, 0); S.pool(P4); Sx, _ = S.src(P4, rows, zs=True); car = A.carry_np(P4, rows)
            d = dict(phase4=S.share(D, S.pred(P4, rows, zs=True), rows), carry=S.share(D, np.where(np.isfinite(car), car, Sx[:, 0]), rows), generic=S.share(D, Sx[:, 0], rows), nearest=S.share(D, A.nearest_np(D, X, rows, cell, car), rows))
        del Sx; S.free(P4); m = fit(f"NEW-{cell}-K", cell, 8, KD); S.pool(m); d["ai"] = sh(m, rows, zs=True); d["wrong"] = sh(m, rows, zs=True, cell_from=D.cfn.index("cell:" + A.NEW[cell])); d["wrong_knowledge"] = sh(m, rows, "wrong", zs=True)
        S.free(m); parts.append((rows, d)); cells.append(cell); note(f"never-seen {cell}, nothing measured", rows, d)
    g = A.gate(parts, ["phase4", "carry", "generic", "nearest"], ["wrong"])
    if "controls" in g:
        g["controls_by_cell"] = {c: A.gate([p], ["phase4"], ["wrong"]).get("controls", {}).get("wrong") for c, p in zip(cells, parts)}
        g["verdict"] = "PASS" if g["verdict"] == "PASS" and len(parts) == len(A.NEW) and all(v and v["pass"] for v in g["controls_by_cell"].values()) else "FAIL"
    R["gates"]["K-CELL"] = g; R["seconds"] = round(time.time() - t0); R["report"] = report(R)
    f = os.path.join(a.out, "know.json" if not trial else "know_trial.json"); json.dump(R, open(f, "w"), indent=1, default=float)
    lf = os.path.join(a.out, "aim_logbook.json"); book = json.load(open(lf)) if os.path.exists(lf) else []
    book.append(dict(cycle=len(book) + 1, at=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), code=a.code, trial=trial, what="knowledge about the genes' proteins", obtained=R["obtained"], trust=R["trust"],
                     gates={k: g_.get("verdict") for k, g_ in R["gates"].items() if k.startswith("K-")}, screens=R["screens"])); json.dump(book, open(lf, "w"), indent=1, default=float)
    print("\n" + "\n".join(R["report"])); print("\nsaved:", f, "| logbook:", lf); return R


def report(R):
    o, tr, g = R["obtained"], R["trust"], R["genes"]; js = lambda d: ", ".join(f"{k} {v}" for k, v in (d or {}).items())
    L = ["CYCLE: the AI obtains knowledge about the genes themselves (practice data only; 1.0 = as good as a repeat)",
         f"OBTAINED: {o['proteins']} human proteins. Known per kind: " + ", ".join(f"{b} {o.get(b, 0)}" for b in BLOCKS) + f"; AlphaMissense {o.get('alphamissense')}"
         + (f"  [reading neurons not available: {o['text_error']}]" if o.get("text_error") else ""),
         f"  of the {g['tried_in_our_screens']} genes our screens tried, {g['tried_with_knowledge']} have knowledge; {g['never_tried_by_anyone_we_hold']} more human genes were never tried in any screen we hold",
         "CONNECT THE DOTS -- do look-alike genes behave alike? (agreement of a switch-off with the average of its look-alikes in the same screen; training rows)",
         "  " + "; ".join(f"{b} ({PLAIN[b]}): {tr['agreement'].get(b)}, measured look-alikes for {tr['has_lookalikes_measured'].get(b)} of the rows" for b in tr["agreement"]),
         f"  the complexes and pathways the AI already used: {tr['already_known_complexes_and_pathways']}; all kinds together, by trust ({js(tr['trust'])}): {tr['all_kinds_together']}"]
    for name, x in R.get("screens", {}).items():
        L.append(f"  {name} ({x['n']}): " + js(x["share"]))
    if R.get("learner_with_one_kind_of_knowledge"):
        L.append("  a gene nobody has measured, hand-built learner with one kind of knowledge only: " + js(R["learner_with_one_kind_of_knowledge"]))
    if R.get("new_gene_by_cell"):
        L.append("  a gene nobody has measured, by older cell type (AI with -> without knowledge): " + ", ".join(f"{c} {v['with_knowledge']} vs {v['without']} ({v['n']})" for c, v in R["new_gene_by_cell"].items()))
    for k, x in R.get("gates", {}).items():
        if k in ("K-GENE", "K-PERT", "K-CELL"):
            L.append(f"{k}: {x.get('verdict')} -- AI with knowledge {x.get('share', {}).get('ai')}, best other ({x.get('best_baseline')}) {x.get('share', {}).get(x.get('best_baseline'))}, paired gain {x.get('median_gain')} (p {x.get('sign_p')})"
                     + (f"; controls {json.dumps({c_: (v['median_gain'], v['sign_p']) for c_, v in x.get('controls', {}).items()})}" if x.get("controls") else ""))
        elif k.startswith("info-") and x.get("n"):
            L.append(f"  {k}: " + (f"best with knowledge = {x['best_with']}, " if x.get("best_with") else "") + f"vs {x.get('best_baseline')}: paired gain {x.get('median_gain')} (p {x.get('sign_p')})")
    return L


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("step", choices=["run", "trial", "gather"]); ap.add_argument("--data"); ap.add_argument("--models"); ap.add_argument("--out", required=True)
    ap.add_argument("--bundle", required=True); ap.add_argument("--mc"); ap.add_argument("--work", default="/content/ai1x_work"); ap.add_argument("--code", default="")
    ap.add_argument("--no-depmap", action="store_true"); ap.add_argument("--text-limit", type=int); ap.add_argument("--steps", type=int); ap.add_argument("--max-rows", type=int)      # the last three: trials only
    a = ap.parse_args()
    if a.step == "gather":
        import torch
        z = gather(a.bundle, os.path.join(a.out, "know_cache"), a.work, "cuda" if torch.cuda.is_available() else "cpu", depmap=not a.no_depmap, text_limit=a.text_limit); print(json.dumps(json.loads(str(z["log"])), indent=1)); return
    run(a)


if __name__ == "__main__":
    main()

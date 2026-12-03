"""AI1 -- the brain as one AI model: a neural network that learns from all the perturbation data and the cell-line atlas at once.

Asked by the user (after CL11 showed the atlas adds nothing to the hand-built learner): "we need to make brain a ai model. so, let it
learn from it".

WHAT IT LEARNS FROM (DEV half only: switch-offs whose gene is on an odd autosome; DEV units of the CellGemma datasets)
  K562 genome-wide screen (XCELL_K562GW, ~4,900 DEV switch-offs), the four Nadig screens (K562 essential, HepG2, Jurkat, RPE1; ~1,000
  DEV switch-offs each), and the DEV units of NORMAN, VCC, SCIPLEX, L1000, TAHOE, EMERALDBAY, PARSE. Responses over the brain's 8,248
  genes (log fold change; CellGemma units: mean of the two runs).
WHAT IT SEES FOR ONE PERTURBATION IN ONE CELL (inputs)
  perturbation  its links (protein complexes, pathways <= 100 genes, drug mechanism / name, cytokine) as learnt token vectors; the K562
                genome-wide response of its gene / targets (64 main patterns); the same switch-off measured in the OTHER screens (other
                cell types; 64 patterns); how active / essential / open its targets are in this cell (atlas)
  cell          per gene, the atlas of this cell: RNA activity rank, open promoter, promoter H3K4me3 / H3K27ac / H3K4me1 / H3K27me3,
                gene-body H3K36me3, copy number, CRISPR dependency, Hi-C compartment, promoter methylation (each with a 'known' flag)
  gene          a learnt vector per gene and the gene's place in the K562 genome-wide response patterns (32)
  this dataset  its usual response, its context's usual response, the response of related perturbations seen in it (as CL10's learner)
MODEL         prediction[g] = base(g, cell) + sum_s source_s[g] * (gate_s(g, cell) + gate_s(perturbation)) + <perturbation vector, gene vector>
              sources: usual, context, related, related-here, K562 response, other-cell response. Gene side and perturbation side are
              small neural networks (2 layers, 64 / 128 units); trained with Adam on 1 - Pearson r per perturbation; a quarter of the
              screen batches hide the dataset's own data (no usual / related responses, generic dataset vector) so the network also
              learns to predict a cell type from its atlas alone. Early stopping on DEV validation chromosomes 3, 11, 19 (and a quarter
              of the CellGemma DEV units). Locked after fitting.
MODELS        MAIN (everything) and NEW-<CELL> for HepG2, Jurkat and RPE1: trained with that cell type left out entirely (its screen is
              neither a target nor an input anywhere).
TESTS (claims written down before scoring; r over measured genes, target gene left out)
  AI1-<SCREEN>-BRAIN   K562 / HepG2 / Jurkat / RPE1, the fresh switch-offs (EXAM chromosomes, not exported; scored once in CL11): the AI
                       beats the current brain (CL10/CL11 learner V0): gain rule (one-sided sign test p < 0.05 AND median gain >= +0.01)
  AI1-<ENTRY>-BRAIN    NORMAN, VCC, SCIPLEX, L1000, TAHOE, EMERALDBAY, PARSE EXAM units (fourth look: BR10, CL10, CL11): the AI beats V0
                       (r = mean over the two runs): gain rule
    control (else VOID): the AI with the right perturbation beats the AI given another perturbation of the same set (sign p < 0.05)
  AI1-NEW-<CELL>       HepG2, Jurkat, RPE1 fresh switch-offs, predicted by the model that never saw that cell type: beats the same
                       switch-off's average response in the other screens (carry-over): gain rule
    control (else VOID): the right cell's atlas beats a wrong one (HepG2 <- Jurkat's, Jurkat <- RPE1's, RPE1 <- HepG2's): sign p < 0.05
  BH over all AI1 claims; counts if PASS and q < 0.10.
Run: python3 -I rem/atlas/brainai.py fit | trial | declare | test
"""
from __future__ import annotations

import hashlib
import importlib.util
import json
import os
import re
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
R = lambda *p: os.path.normpath(os.path.join(HERE, "..", "..", *p))


def _load(name):
    argv = sys.argv; sys.argv = [sys.argv[0]]
    s = importlib.util.spec_from_file_location(name, os.path.join(HERE, name + ".py")); m = importlib.util.module_from_spec(s); s.loader.exec_module(m)
    sys.argv = argv; return m


c11 = _load("celltype11"); c10 = c11.c10; b10 = c10.b10; cbb, gx, Fact = c10.cbb, c10.gx, c10.Fact
LEDGER = c10.LEDGER; OUT = R("outputs", "brainai"); CACHE = os.path.join(cbb.HOME, "brainai")
FITJ, TRIALJ, TESTJ = (os.path.join(OUT, f) for f in ("ai1_fit.json", "ai1_trial.json", "ai1_tests.json"))
SCREENS, THIRD = c11.SCREENS, c11.THIRD
CELL = {"NADIG_K562": "K562", "NADIG_HEPG2": "HepG2", "NADIG_JURKAT": "Jurkat", "NADIG_RPE1": "RPE1", "GW": "K562"}
NEW = ["NADIG_HEPG2", "NADIG_JURKAT", "NADIG_RPE1"]; WRONG = {"NADIG_HEPG2": "Jurkat", "NADIG_JURKAT": "RPE1", "NADIG_RPE1": "HepG2"}
DATASETS = ["GW"] + SCREENS + THIRD; ZS = set(["GW"] + SCREENS)
DEVCH = set(c10.DEVCH); EXAMCH = {str(c) for c in range(2, 23, 2)}; VALCH = {"3", "11", "19"}
SEED = b10.SEED + 101; NPC, NGL, K, HG, HP = 64, 32, 32, 64, 128
NS = 6                                                                  # sources: usual, context, related, related_here, k562, other cells
MAX_STEPS, EVAL_EVERY, PATIENCE, BATCH, LR, ZS_SHARE = 8000, 400, 5, 32, 2e-3, 0.25
FEATS = ["act", "open", "k4me3", "k27ac", "k4me1", "k27me3", "k36me3", "cn", "dep", "comp", "meth"]; NF = 2 * len(FEATS)


def code_sha():
    h = hashlib.sha256()
    for f in ("brainai.py", "celltype11.py", "celltype10.py", "brain10.py"):
        h.update(open(os.path.join(HERE, f), "rb").read())
    for f in (b10.BUNDLE, os.path.join(b10.SRC, "manifest.json")):
        h.update(open(f, "rb").read())
    for n in ("PERTURB10_RUNS", "XCELL_K562GW", "XCELL_K562ESS", "XCELL_HEPG2ESS", "XCELL_JURKATESS", "XCELL_RPE1ESS", "LINES_EPI", "LINES_FOLD", "LINES_METH", "LINES_DNA",
              "DEP_DEPMAP", "EXPR_DEPMAP", "EXPR_HPA_CELLLINES", "ACTIVE_GENES_CELLTYPE"):
        fs = cbb.bank().facts(f"LAYER-{n}", "layer")
        if fs:
            h.update(fs[-1].value["sha256"].encode())
    return h.hexdigest()[:16]


def norm(s):
    return re.sub(r"[^a-z0-9]", "", str(s).lower())


# ---------------------------------------------------------------- the atlas of a cell, per gene: 11 values + 11 'known' flags
class Feats:
    def __init__(self, AT):
        self.AT = AT; G = AT.G; self.G = G; L = lambda n: np.load(cbb.layer(n)[1]); self.cache = {}
        e = L("LINES_EPI"); self.er = AT._rows(e["genes"].astype(str)); self.prom = e["prom"]; self.pc = [c.split("|") for c in e["prom_cols"].astype(str)]; self.body = e["body"]; self.bc = [c.split("|") for c in e["body_cols"].astype(str)]
        f = L("LINES_FOLD"); self.fr = AT._rows(f["genes"].astype(str)); self.comp = f["gene_comp"]; self.fl = [norm(x) for x in f["lines"].astype(str)]
        m = L("LINES_METH"); self.mr = AT._rows(m["genes"].astype(str)); self.meth = m["meth"]; self.ml = [norm(x) for x in m["lines"].astype(str)]
        d = L("LINES_DNA"); self.cr = AT._rows(d["cn_genes"].astype(str)); self.cn = d["cn"]; self.cl = {x: j for j, x in enumerate(d["cn_lines"].astype(str))}
        p = L("DEP_DEPMAP"); self.dr = AT._rows(p["rows"].astype(str)); self.dep = p["X"]; self.dl = {x: j for j, x in enumerate(p["cols"].astype(str))}
        import pandas as pd
        M = pd.read_csv(os.path.join(HERE, "_cache", "paralog", "depmap", "raw", "Model.csv"), dtype=str); self.mname = dict(zip(M.ModelID, M.CellLineName))
        self.epinames = {norm(c[0]): c[0] for c in self.pc}

    def names(self, ctx):
        dm = c11.DEPMAP.get(ctx) or self.AT.rrid.get(ctx) or ("ACH-002462" if ctx == "RPE1" else None)
        epi = c11.EPI.get(ctx) or c11.BLOOD_EPI.get(ctx) or (self.epinames.get(norm(self.mname.get(dm, ""))) if dm else None)
        return dm, epi

    @staticmethod
    def _blood(n, pool):
        if n in pool:
            return n
        for key, tgt in (("tcell", "tcell"), ("nk", "nkcell"), ("bcell", "bcell"), ("cd14", "cd14monocyte"), ("monocyte", "cd14monocyte"), ("cd34", "cd34progenitor")):
            if key in n and tgt in pool:
                return tgt
        return None

    def _col(self, X, rows, j, f=lambda v: v):
        v = np.full(self.G, np.nan, np.float32); ok = rows >= 0; v[ok] = f(np.asarray(X[rows[ok], j], np.float32)); return v

    def _mark(self, epi, mark, body=False):
        cols, X = (self.bc, self.body) if body else (self.pc, self.prom)
        js = [i for i, c in enumerate(cols) if c[0] == epi and c[1] == mark]
        if not js:
            return None
        v = np.full(self.G, np.nan, np.float32); ok = self.er >= 0; v[ok] = np.log1p(np.asarray(X[self.er[ok]][:, js], np.float32).max(1))
        nz = v[np.isfinite(v) & (v > 0)]; return np.clip(v / max(float(np.percentile(nz, 99)) if len(nz) > 50 else 1.0, 1e-6), 0, 1.5)

    def of(self, ctx):
        if ctx in self.cache:
            return self.cache[ctx]
        dm, epi = self.names(ctx); V = {}
        a = self.AT.act(ctx); V["act"] = None if a is None else a.astype(np.float32)
        if epi:
            ms = {m: self._mark(epi, m) for m in ("K4me3", "K27ac", "K4me1", "K27me3", "DNase", "ATAC")}
            op = [ms[m] for m in ("K4me3", "K27ac", "DNase", "ATAC") if ms[m] is not None]
            if op:
                S_ = np.stack(op); mx = np.where(np.isfinite(S_), S_, -1.0).max(0); V["open"] = np.where(np.isfinite(S_).any(0), (mx > 0).astype(np.float32), np.nan).astype(np.float32)
            else:
                V["open"] = None
            for m in ("K4me3", "K27ac", "K4me1", "K27me3"):
                V[m.lower()] = ms[m]
            V["k36me3"] = self._mark(epi, "K36me3", body=True)
            n = norm(epi); fl = self._blood(n, self.fl); ml = self._blood(n, self.ml)
            V["comp"] = self._col(self.comp, self.fr, self.fl.index(fl), lambda v: np.clip(v, -3, 3) / 3) if fl else None
            V["meth"] = self._col(self.meth, self.mr, self.ml.index(ml), lambda v: v / 100.0) if ml else None
        if dm in self.cl:
            V["cn"] = self._col(self.cn, self.cr, self.cl[dm], lambda v: np.clip(np.log2(np.maximum(v, 0.05)), -2, 2) / 2)
        if dm in self.dl:
            V["dep"] = self._col(self.dep, self.dr, self.dl[dm], lambda v: np.clip(v, -2, 1))
        X = np.zeros((self.G, NF), np.float32)
        for i, k in enumerate(FEATS):
            v = V.get(k)
            if v is not None:
                ok = np.isfinite(v); X[ok, i] = v[ok]; X[ok, len(FEATS) + i] = 1.0
        self.cache[ctx] = X; return X

    def coverage(self, ctx):
        X = self.of(ctx); return {k: round(float(X[:, len(FEATS) + i].mean()), 2) for i, k in enumerate(FEATS)}


# ---------------------------------------------------------------- the data: every row is one perturbation in one cell
class Data:
    def __init__(self):
        t0 = time.time(); self.meas = c10.gene_space(); G = len(self.meas); self.G = G; mi = {g: i for i, g in enumerate(self.meas)}; self.mi = mi
        self.GT = c10.gene_tokens(); MOA = c10.drug_moa(); self.AT = c11.Atlas(); self.F = Feats(self.AT); self.tab = {}
        for E, L in list(c10.TABLE.items()) + [("GW", "XCELL_K562GW")]:
            T = np.load(cbb.layer(L)[1]); rc = np.array([mi.get(g, -1) for g in T["rows"].astype(str)]); X = np.full((G, T["lfc"].shape[1]), np.nan, np.float32); ok = rc >= 0
            X[rc[ok]] = np.asarray(T["lfc"], np.float32)[ok]; self.tab[E] = (X, {e: j for j, e in enumerate(T["cols_ens"].astype(str))})
        W = np.load(cbb.layer("GENEWHOLE_K562")[1]); ch = dict(zip(W["gene"].astype(str), W["chrom"].astype(str))); z = np.load(cbb.layer("PERTURB10_RUNS")[1])
        rows = []; gw = self.tab["GW"][1]
        for E in ["GW"] + SCREENS:
            used = set() if E == "GW" else {e for t in json.loads(str(z[f"units_{E}"]))["targets"] for e in t["ensembl"]}
            for e, j in self.tab[E][1].items():
                c = ch.get(e)
                if c in DEVCH:
                    split = "val" if c in VALCH else "train"
                elif c in EXAMCH and E != "GW" and e not in used:
                    split = "exam"
                else:
                    continue
                rows.append(dict(E=E, ctx=CELL[E], id=e, tg=[e], tok=frozenset({f"gene:{e}"} | self.GT.get(e, set())), ytab=(E, j), split=split,
                                 kgw=None if (E == "GW" or e not in gw) else ("GW", gw[e])))
        for E in THIRD:
            U = json.loads(str(z[f"units_{E}"])); col = z[f"col_{E}"]; A, Bv, bank = z[f"dA_{E}"].astype(np.float32), z[f"dB_{E}"].astype(np.float32), z[f"bank_{E}"].astype(np.float32)
            def full(v):
                x = np.full(G, np.nan, np.float32); ok = col >= 0; x[col[ok]] = v[ok]; return x
            for k, u in enumerate(U["units"]):
                tg = U["targets"][k]["ensembl"]; kg = bank[k] if np.isfinite(bank[k]).sum() > 10 else None
                split = "exam" if u["split"] == "EXAM" else ("val" if int(hashlib.md5(u["id"].encode()).hexdigest(), 16) % 4 == 0 else "train")
                rows.append(dict(E=E, ctx=c11.ctx_of(E, u["ctx"]), id=u["id"], k=k, tg=list(tg), tok=frozenset(c10.unit_tokens(E, u, tg, self.GT, MOA)), split=split, kgw=kg,
                                 y=full((A[k] + Bv[k]) / 2) if split != "exam" else None, A=full(A[k]) if split == "exam" else None, B=full(Bv[k]) if split == "exam" else None))
        for i, r in enumerate(rows):
            r["_i"] = i
        self.rows = rows; toks = sorted({t for r in rows for t in r["tok"]}); self.ti = {t: i for i, t in enumerate(toks)}
        cnt = {}
        for r in rows:
            if r["split"] == "train":
                for t in r["tok"]:
                    if not t.startswith("gene:"):
                        cnt[t] = cnt.get(t, 0) + 1
        self.vocab = {t: i for i, t in enumerate(sorted(t for t, n in cnt.items() if n >= 2))}
        Xg = self.tab["GW"][0]; trc = [j for e, j in self.tab["GW"][1].items() if ch.get(e) in DEVCH and ch.get(e) not in VALCH]; M = np.nan_to_num(Xg[:, trc])
        U_, S_, _ = np.linalg.svd(M - M.mean(1, keepdims=True), full_matrices=False); self.PC = U_[:, :NPC].astype(np.float32); gl = U_[:, :NGL] * S_[:NGL]
        self.GL = ((gl - gl.mean(0)) / (gl.std(0) + 1e-9)).astype(np.float32); self.secs = round(time.time() - t0)

    def y(self, r):
        if "ytab" in r:
            E, j = r["ytab"]; v = self.tab[E][0][:, j].copy()
        else:
            v = r["y"].copy() if r["y"] is not None else np.nanmean([r["A"], r["B"]], 0)
        for e in r["tg"]:
            if e in self.mi:
                v[self.mi[e]] = np.nan
        return v

    def kgw(self, r):
        k = r["kgw"]
        if k is None:
            return None
        v = self.tab["GW"][0][:, k[1]] if isinstance(k, tuple) else k
        return np.where(np.isfinite(v), v - np.nanmean(v), 0.0).astype(np.float32)

    def oth(self, r, allowed):
        vs = [self.tab[S][0][:, self.tab[S][1][e]] for S in allowed if S != r["E"] for e in r["tg"] if e in self.tab[S][1]]
        if not vs:
            return None
        S_ = np.stack(vs); n = np.isfinite(S_).sum(0); v = np.where(n > 0, np.nansum(S_, 0) / np.maximum(n, 1), np.nan); return np.where(np.isfinite(v), v - np.nanmean(v), 0.0).astype(np.float32)

    def tgt(self, r, ctx):
        X = self.F.of(ctx); ix = [self.mi[e] for e in r["tg"] if e in self.mi]; return X[ix].mean(0) if ix else np.zeros(NF, np.float32)


class Pool:
    """a dataset's training rows: usual / context / related / related-here responses for any row (its own row left out)."""
    def __init__(self, D, idx):
        from scipy import sparse
        self.idx = list(idx); n = len(self.idx); Y = np.stack([D.y(D.rows[i]) for i in self.idx]) if n else np.zeros((0, D.G), np.float32)
        self.C = np.isfinite(Y).astype(np.float32); self.M = np.nan_to_num(Y).astype(np.float32); self.S, self.Cs = self.M.sum(0), self.C.sum(0)
        ctx = [D.rows[i]["ctx"] for i in self.idx]; self.ctxs = sorted(set(ctx)); self.ci = np.array([self.ctxs.index(c) for c in ctx], int); self.multi = len(self.ctxs) > 1
        self.Sc = np.stack([self.M[self.ci == k].sum(0) for k in range(len(self.ctxs))]) if n else None; self.Cc = np.stack([self.C[self.ci == k].sum(0) for k in range(len(self.ctxs))]) if n else None
        self.pos = {i: k for k, i in enumerate(self.idx)}; self.D = D
        self.T = sparse.csr_matrix((np.ones(sum(len(D.rows[i]["tok"]) for i in self.idx), np.float32),
                                    ([k for k, i in enumerate(self.idx) for _ in D.rows[i]["tok"]], [D.ti[t] for i in self.idx for t in D.rows[i]["tok"]])), shape=(n, len(D.ti)))

    def sources(self, rws):
        """for each row: (usual, [context, related, related_here] deviations, present flags[4]); NaN -> 0."""
        from scipy import sparse
        B = len(rws); G = self.D.G; out = np.zeros((B, 4, G), np.float32); fl = np.zeros((B, 4), np.float32); mus = np.zeros((B, G), np.float32)
        if not self.idx:
            return mus, out, fl
        Tq = sparse.csr_matrix((np.ones(sum(len(r["tok"]) for r in rws), np.float32), ([b for b, r in enumerate(rws) for _ in r["tok"]], [self.D.ti[t] for r in rws for t in r["tok"]])), shape=(B, len(self.D.ti)))
        link = (Tq @ self.T.T).toarray().astype(np.float32); me = [self.pos.get(r["_i"], -1) for r in rws]
        for b, k in enumerate(me):
            if k >= 0:
                link[b, k] = 0.0
        num, den = link @ self.M, link @ self.C; has = link.sum(1) > 0
        if self.multi:
            cq = np.array([self.ctxs.index(r["ctx"]) if r["ctx"] in self.ctxs else -1 for r in rws]); lh = link * (self.ci[None, :] == cq[:, None]); nh, dh = lh @ self.M, lh @ self.C; hh = lh.sum(1) > 0
        for b, r in enumerate(rws):
            k = me[b]; s, c = (self.S - self.M[k], self.Cs - self.C[k]) if k >= 0 else (self.S, self.Cs)
            mu = np.where(c > 0, s / np.maximum(c, 1e-9), np.nan); mus[b] = np.nan_to_num(mu); fl[b, 0] = 1.0
            def dev(v, j):
                out[b, j] = np.where(np.isfinite(v) & np.isfinite(mu), v - mu, 0.0); fl[b, j] = 1.0
            if self.multi and cq[b] >= 0:
                sc, cc = self.Sc[cq[b]].copy(), self.Cc[cq[b]].copy()
                if k >= 0:
                    sc -= self.M[k]; cc -= self.C[k]
                if cc.max() > 0:
                    dev(np.where(cc > 0, sc / np.maximum(cc, 1e-9), np.nan), 1)
            if has[b]:
                dev(np.where(den[b] > 0, num[b] / np.maximum(den[b], 1e-9), np.nan), 2)
            if self.multi and hh[b]:
                dev(np.where(dh[b] > 0, nh[b] / np.maximum(dh[b], 1e-9), np.nan), 3)
        return mus, out, fl


# ---------------------------------------------------------------- the network
def torch_mods():
    import torch
    import torch.nn as nn
    torch.set_num_threads(4)

    class Net(nn.Module):
        def __init__(self, G, V, nE, PC, GL):
            super().__init__()
            self.register_buffer("PC", torch.tensor(PC)); self.register_buffer("GL", torch.tensor(GL))
            self.gemb = nn.Embedding(G, 16); self.eemb = nn.Embedding(nE + 1, 8); self.tok = nn.EmbeddingBag(max(V, 1), 32, mode="mean")
            self.g = nn.Sequential(nn.Linear(16 + NGL + NF + 8, HG), nn.GELU(), nn.Linear(HG, HG), nn.GELU()); self.gh = nn.Linear(HG, K + 1 + NS)
            self.p = nn.Sequential(nn.Linear(32 + 2 * (NPC + 1) + NF + 4 + 8, HP), nn.GELU(), nn.Dropout(0.1), nn.Linear(HP, HP), nn.GELU()); self.ph = nn.Linear(HP, K + NS)
            with torch.no_grad():
                for m in (self.gh, self.ph):
                    m.weight.mul_(0.1); m.bias.zero_()
                self.gh.bias[K + 1] = 1.0; self.gh.bias[K + 2:K + 1 + NS] = 0.3
                nn.init.normal_(self.gemb.weight, std=0.1); nn.init.normal_(self.tok.weight, std=0.1)

        def gene_side(self, Fx, e):
            G = Fx.shape[0]; h = self.g(torch.cat([self.gemb.weight, self.GL, Fx, self.eemb.weight[e].expand(G, -1)], 1)); return self.gh(h)

        def forward(self, b):
            pin = torch.cat([self.tok(b["tok"], b["off"]), b["kgw"] @ self.PC, b["hk"][:, None], b["oth"] @ self.PC, b["ho"][:, None], b["tgt"], b["fl"], self.eemb(b["e"])], 1)
            ph = self.ph(self.p(pin)); phi, alpha = ph[:, :K], ph[:, K:]
            gs = torch.stack([self.gene_side(b["Fx"][u], int(b["ue"][u])) for u in range(len(b["Fx"]))])[b["gi"]]   # B x G x (K+1+NS)
            psi, base, a = gs[..., :K], gs[..., K], gs[..., K + 1:]
            src = b["src"]                                                                                          # B x NS x G
            return base + (src * (a.transpose(1, 2) + alpha[:, :, None])).sum(1) + (psi * phi[:, None, :]).sum(2)

    return torch, nn, Net


def pearson_t(torch, yh, y, m):
    n = m.sum(1).clamp(min=2); a = (yh - (yh * m).sum(1, keepdim=True) / n[:, None]) * m; c = (y - (y * m).sum(1, keepdim=True) / n[:, None]) * m
    return (a * c).sum(1) / torch.sqrt((a * a).sum(1) * (c * c).sum(1) + 1e-8)


class Brain:
    """one network with its data plumbing: which datasets / screens it may see, its pools, batching and prediction."""
    def __init__(self, D, name, exclude=None):
        self.D, self.name, self.exclude = D, name, exclude; self.torch, nn, Net = torch_mods(); torch = self.torch
        self.sets = [E for E in DATASETS if E != exclude]; self.allowed = [S for S in SCREENS if S != exclude]; self.eid = {E: i for i, E in enumerate(DATASETS)}; self.generic = len(DATASETS)
        torch.manual_seed(SEED + (0 if exclude is None else sum(map(ord, exclude))))
        self.net = Net(D.G, len(D.vocab), len(DATASETS), D.PC, D.GL); self.pools = {}

    def make_pools(self, splits):
        D = self.D; self.pools = {E: Pool(D, [r["_i"] for r in D.rows if r["E"] == E and r["split"] in splits]) for E in self.sets}

    def batch(self, rws, zero_shot=False, atlas_ctx=None, pert_from=None):
        """tensors for a list of rows; zero_shot hides the dataset's own data; atlas_ctx swaps the cell's atlas; pert_from swaps each row's perturbation."""
        torch = self.torch; D = self.D; B = len(rws); G = D.G; E = rws[0]["E"]; src = np.zeros((B, NS, G), np.float32); fl = np.zeros((B, 4), np.float32)
        if not zero_shot and E in self.pools:
            mus, dv, fl = self.pools[E].sources(rws if pert_from is None else [dict(p, _i=-1, ctx=r["ctx"]) for p, r in zip(pert_from, rws)])
            src[:, 0], src[:, 1:4] = mus, dv[:, 1:4]
        P = pert_from or rws; kg = np.zeros((B, G), np.float32); ot = np.zeros((B, G), np.float32); hk = np.zeros(B, np.float32); ho = np.zeros(B, np.float32); tg = np.zeros((B, NF), np.float32)
        toks, off = [], []
        for b, (p, r) in enumerate(zip(P, rws)):
            ctx = atlas_ctx or r["ctx"]; v = D.kgw(p); o = D.oth(dict(p, E=r["E"]), self.allowed)
            if v is not None:
                kg[b] = v; hk[b] = 1.0
            if o is not None:
                ot[b] = o; ho[b] = 1.0
            tg[b] = D.tgt(p, ctx); off.append(len(toks)); toks += [D.vocab[t] for t in p["tok"] if t in D.vocab]
        src[:, 4], src[:, 5] = kg, ot; ctxs = sorted({atlas_ctx or r["ctx"] for r in rws}); e = self.generic if zero_shot else self.eid[E]
        return dict(tok=torch.tensor(toks, dtype=torch.long), off=torch.tensor(off, dtype=torch.long), kgw=torch.tensor(kg), hk=torch.tensor(hk), oth=torch.tensor(ot), ho=torch.tensor(ho),
                    tgt=torch.tensor(tg), fl=torch.tensor(fl), e=torch.full((B,), e, dtype=torch.long), src=torch.tensor(src),
                    Fx=[torch.tensor(D.F.of(c)) for c in ctxs], ue=[e] * len(ctxs), gi=torch.tensor([ctxs.index(atlas_ctx or r["ctx"]) for r in rws], dtype=torch.long))

    def predict(self, rws, **kw):
        torch = self.torch; self.net.eval(); out = []
        with torch.no_grad():
            for i in range(0, len(rws), 64):
                ch = rws[i:i + 64]; kw2 = dict(kw)
                if kw.get("pert_from") is not None:
                    kw2["pert_from"] = kw["pert_from"][i:i + 64]
                out.append(self.net(self.batch(ch, **kw2)).numpy())
        return np.concatenate(out) if out else np.zeros((0, self.D.G), np.float32)

    def fit(self, log):
        torch = self.torch; D = self.D; rng = np.random.default_rng(SEED + (0 if self.exclude is None else 7)); self.make_pools({"train"})
        tr = {E: [r for r in D.rows if r["E"] == E and r["split"] == "train"] for E in self.sets}; va = {E: [r for r in D.rows if r["E"] == E and r["split"] == "val"] for E in self.sets}
        sets = [E for E in self.sets if len(tr[E]) >= 5]; pE = np.sqrt([len(tr[E]) for E in sets]); pE /= pE.sum()
        opt = torch.optim.Adam(self.net.parameters(), lr=LR, weight_decay=1e-5); best, best_state, bad, hist = -1e9, None, 0, []; t0 = time.time()
        for step in range(1, MAX_STEPS + 1):
            self.net.train(); E = sets[int(rng.choice(len(sets), p=pE))]; pick = rng.choice(len(tr[E]), size=min(BATCH, len(tr[E])), replace=False); rws = [tr[E][i] for i in pick]
            zs = E in ZS and rng.random() < ZS_SHARE; b = self.batch(rws, zero_shot=zs); y = np.stack([D.y(r) for r in rws]); m = np.isfinite(y)
            yh = self.net(b); r = pearson_t(torch, yh, torch.tensor(np.nan_to_num(y)), torch.tensor(m.astype(np.float32))); loss = (1 - r).mean()
            opt.zero_grad(); loss.backward(); opt.step()
            if step % EVAL_EVERY == 0:
                med = {E2: float(np.nanmedian(self.score(va[E2]))) for E2 in sets if va[E2]}; s = float(np.mean(list(med.values())))
                hist.append(dict(step=step, val=round(s, 4), loss=round(loss.item(), 4), secs=round(time.time() - t0)))
                log(f"{self.name} step {step} val {s:.4f} " + " ".join(f"{k}:{v:.3f}" for k, v in med.items()) + f" ({time.time() - t0:.0f} s)")
                if s > best + 1e-4:
                    best, best_state, bad = s, {k: v.clone() for k, v in self.net.state_dict().items()}, 0
                else:
                    bad += 1
                    if bad >= PATIENCE:
                        break
        self.net.load_state_dict(best_state); return dict(best_val=best, steps=step, history=hist)

    def score(self, rws, **kw):
        if not rws:
            return np.array([])
        P = self.predict(rws, **kw); return np.array([b10.pr(P[i], self.D.y(r)) for i, r in enumerate(rws)])

    def save(self):
        os.makedirs(CACHE, exist_ok=True); f = os.path.join(CACHE, f"{self.name}.pt"); self.torch.save(self.net.state_dict(), f); return hashlib.sha256(open(f, "rb").read()).hexdigest()[:16]

    def load(self):
        self.net.load_state_dict(self.torch.load(os.path.join(CACHE, f"{self.name}.pt"))); self.net.eval()


def models(D):
    return [Brain(D, "main")] + [Brain(D, f"new_{E}", exclude=E) for E in NEW]


# ---------------------------------------------------------------- 1: fit (DEV only) + DEV check
def linear_dev(D, Bm, E):
    """CL10-style linear learner (usual + one weight per source: context, related, related-here, K562), fitted on train rows, on val rows."""
    pool = Bm.pools[E]; tr = [r for r in D.rows if r["E"] == E and r["split"] == "train"]; va = [r for r in D.rows if r["E"] == E and r["split"] == "val"]
    def X(rws):
        mus, dv, _ = pool.sources(rws); kg = np.stack([D.kgw(r) if D.kgw(r) is not None else np.zeros(D.G, np.float32) for r in rws]); return mus, np.concatenate([dv[:, 1:4], kg[:, None]], 1)
    XtX, Xty = np.zeros((4, 4)), np.zeros(4)
    for i in range(0, len(tr), 64):
        rws = tr[i:i + 64]; mus, S = X(rws)
        for b, r in enumerate(rws):
            y = D.y(r); ok = np.isfinite(y); A = S[b][:, ok].T / np.sqrt(ok.sum()); t = (y - mus[b])[ok] / np.sqrt(ok.sum()); XtX += A.T @ A; Xty += A.T @ t
    w = np.linalg.solve(XtX + 1e-6 * np.eye(4) * max(np.trace(XtX), 1e-9) / 4, Xty); out = []
    for i in range(0, len(va), 64):
        rws = va[i:i + 64]; mus, S = X(rws)
        for b, r in enumerate(rws):
            y = D.y(r); out.append((b10.pr(mus[b] + np.tensordot(w, S[b], 1), y), b10.pr(mus[b], y)))
    return np.array(out, float).reshape(-1, 2), w


def fit():
    t0 = time.time(); os.makedirs(OUT, exist_ok=True); D = Data(); log = lambda s: print(s, flush=True)
    out = dict(code=code_sha(), at=cbb.now(), rows={E: {s: sum(r["E"] == E and r["split"] == s for r in D.rows) for s in ("train", "val", "exam")} for E in DATASETS},
               vocab=len(D.vocab), data_seconds=D.secs, atlas_coverage={c: D.F.coverage(c) for c in ["K562", "HepG2", "Jurkat", "RPE1", "H1", "A549", "MCF7", "CD14_Mono", "CVCL_0023"]}, models={})
    log(json.dumps(out["rows"])); log(json.dumps(out["atlas_coverage"]))
    for Bm in models(D):
        info = Bm.fit(log); info["weights_sha"] = Bm.save(); dev = {}
        for E in Bm.sets:
            va = [r for r in D.rows if r["E"] == E and r["split"] == "val"]
            if not va:
                continue
            ai = Bm.score(va); lin, w = linear_dev(D, Bm, E); ok = np.isfinite(ai) & np.isfinite(lin[:, 0])
            dev[E] = dict(n=int(ok.sum()), ai=float(np.median(ai[ok])), linear=float(np.median(lin[ok, 0])), usual=float(np.median(lin[ok, 1])), ai_better_share=float(np.mean(ai[ok] > lin[ok, 0])),
                          linear_weights=dict(zip(["context", "related", "related_here", "k562"], np.round(w, 3).tolist())))
            log(f"  DEV {E}: {json.dumps({k: (round(v, 3) if isinstance(v, float) else v) for k, v in dev[E].items()})}")
        info["dev_val"] = dev
        if Bm.exclude:
            E = Bm.exclude; hold = [r for r in D.rows if r["E"] == E and r["split"] in ("train", "val")]; ai = Bm.score(hold, zero_shot=True)
            wr = Bm.score(hold, zero_shot=True, atlas_ctx=WRONG[E]); ot = np.array([b10.pr(D.oth(r, Bm.allowed), D.y(r)) if D.oth(r, Bm.allowed) is not None else np.nan for r in hold])
            kg = np.array([b10.pr(D.kgw(r), D.y(r)) if D.kgw(r) is not None else np.nan for r in hold]); ok = np.isfinite(ai) & np.isfinite(ot)
            info["dev_new_cell"] = dict(n=int(ok.sum()), ai_new=float(np.median(ai[ok])), carry_over=float(np.median(ot[ok])), k562=float(np.nanmedian(kg)), ai_new_wrong_atlas=float(np.nanmedian(wr)),
                                        ai_better_share=float(np.mean(ai[ok] > ot[ok])), right_atlas_better_share=float(np.mean((ai > wr)[np.isfinite(ai) & np.isfinite(wr)])))
            log(f"  DEV new cell {E}: {json.dumps({k: (round(v, 3) if isinstance(v, float) else v) for k, v in info['dev_new_cell'].items()})}")
        out["models"][Bm.name] = info; json.dump(out, open(FITJ, "w"), indent=1, default=float)
    out["seconds"] = round(time.time() - t0); json.dump(out, open(FITJ, "w"), indent=1, default=float)


# ---------------------------------------------------------------- the EXAM rows and their scores
def exam_rows(D, E):
    return [r for r in D.rows if r["E"] == E and r["split"] == "exam"]


def third_r(D, r, v):
    keep = np.array([g not in set(r["tg"]) for g in D.meas]); return np.nanmean([b10.pr(np.where(keep, v, np.nan), r["A"]), b10.pr(np.where(keep, v, np.nan), r["B"])])


def ai_scores(D, Ms, rng):
    """AI predictions on every EXAM row: main (right / wrong perturbation); new-cell models (right / wrong atlas) and carry-over."""
    main = Ms[0]; main.make_pools({"train", "val"}); res = {}
    for E in SCREENS + THIRD:
        rws = exam_rows(D, E); pf = [rws[(i + 1 + int(rng.integers(len(rws) - 1))) % len(rws)] for i in range(len(rws))]
        P, Pw = main.predict(rws), main.predict(rws, pert_from=pf); sc = (lambda r, v: b10.pr(v, D.y(r))) if E in SCREENS else (lambda r, v: third_r(D, r, v))
        res[E] = [dict(id=r["id"], r_ai=sc(r, P[i]), r_ai_wrong_pert=sc(r, Pw[i])) for i, r in enumerate(rws)]
    for Bm in Ms[1:]:
        E = Bm.exclude; Bm.make_pools({"train", "val"}); rws = exam_rows(D, E); P, Pw = Bm.predict(rws, zero_shot=True), Bm.predict(rws, zero_shot=True, atlas_ctx=WRONG[E]); byid = {x["id"]: x for x in res[E]}
        for i, r in enumerate(rws):
            o = D.oth(r, Bm.allowed); k = D.kgw(r); x = byid[r["id"]]
            x.update(r_new=b10.pr(P[i], D.y(r)), r_new_wrong_atlas=b10.pr(Pw[i], D.y(r)), r_carry=b10.pr(o, D.y(r)) if o is not None else np.nan, r_k562=b10.pr(k, D.y(r)) if k is not None else np.nan)
    return res


def gain(rows, a, b, ctl_a, ctl_b, ctl_name):
    x = np.array([r.get(a, np.nan) for r in rows], float); y = np.array([r.get(b, np.nan) for r in rows], float); d = x - y; ok = np.isfinite(d)
    p = b10.sign_p(d[ok]); passed = bool(p < 0.05 and np.median(d[ok]) >= 0.01)
    ca = np.array([r.get(ctl_a, np.nan) for r in rows], float); cb = np.array([r.get(ctl_b, np.nan) for r in rows], float); dc = (ca - cb)[np.isfinite(ca - cb)]; pc = b10.sign_p(dc)
    return dict(n=int(ok.sum()), median=float(np.median(x[ok])), median_comparison=float(np.median(y[ok])), median_difference=float(np.median(d[ok])), sign_p=p, passed=passed,
                controls={f"{ctl_name}_p": pc, f"median_{ctl_b}": float(np.nanmedian(cb)), "ok": bool(pc < 0.05)}, verdict=("PASS" if passed else "FAIL") if pc < 0.05 else "VOID (controls)")


def load_models():
    D = Data(); Ms = models(D)
    for Bm in Ms:
        Bm.load()
    return D, Ms


# ---------------------------------------------------------------- 2: trial (EXAM, controls only)
def trial():
    F = json.load(open(FITJ))
    if F["code"] != code_sha():
        raise SystemExit("the code changed since the fit")
    D, Ms = load_models(); res = ai_scores(D, Ms, np.random.default_rng(SEED + 1)); out = dict(code=code_sha(), at=cbb.now(), note="controls only; no claim numbers shown", controls={})
    for E, rows in res.items():
        a = np.array([r["r_ai"] for r in rows]); w = np.array([r["r_ai_wrong_pert"] for r in rows]); d = (a - w)[np.isfinite(a - w)]
        out["controls"][f"{E} right vs wrong perturbation"] = dict(n=len(d), p=b10.sign_p(d))
        if E in NEW:
            a = np.array([r["r_new"] for r in rows]); w = np.array([r["r_new_wrong_atlas"] for r in rows]); d = (a - w)[np.isfinite(a - w)]
            out["controls"][f"{E} new cell: right vs wrong atlas"] = dict(n=len(d), p=b10.sign_p(d))
    for k, v in out["controls"].items():
        print(f"{k:50s} n {v['n']:5d}  p {v['p']:.3g}  {'ok' if v['p'] < 0.05 else 'FAILS'}")
    json.dump(out, open(TRIALJ, "w"), indent=1, default=float)


# ---------------------------------------------------------------- 3: declare; 4: test (once)
TEXT = {"BRAIN_A": "{E} (fresh switch-offs on EXAM chromosomes, not exported; scored once before in CL11): THE BRAIN AS ONE AI MODEL BEATS THE CURRENT BRAIN (the CL10/CL11 learner V0) -- r(AI, measured) minus r(V0, measured): gain rule (one-sided sign test p < 0.05 AND median gain >= +0.01).",
        "BRAIN_B": "{E} (EXAM units; fourth look after BR10, CL10, CL11): THE BRAIN AS ONE AI MODEL BEATS THE CURRENT BRAIN (V0) -- r(AI, run) minus r(V0, run), mean over the two runs: gain rule.",
        "NEW": "{E} (fresh switch-offs): THE AI MODEL THAT NEVER SAW THIS CELL TYPE PREDICTS IT FROM ITS ATLAS BETTER THAN CARRYING OVER the same switch-off's average response in the other screens -- r(AI-new, measured) minus r(carry-over, measured): gain rule."}
CTL = {"BRAIN": "VOID unless the AI with the right perturbation beats the AI given another perturbation of the same set (one-sided sign test p < 0.05); BH over all AI1 claims; counts if PASS and q < 0.10.",
       "NEW": "VOID unless the right cell's atlas beats a wrong cell's atlas (HepG2 <- Jurkat, Jurkat <- RPE1, RPE1 <- HepG2; one-sided sign test p < 0.05); BH over all AI1 claims; counts if PASS and q < 0.10."}


def declare():
    F = json.load(open(FITJ)); have = {json.loads(x)["id"] for x in open(LEDGER) if '"op": "declare"' in x}; commit = gx._git("rev-parse", "HEAD").stdout.strip(); new = []
    if F["code"] != code_sha():
        raise SystemExit("the code changed since the fit")
    ws = {k: v["weights_sha"] for k, v in F["models"].items()}
    with open(LEDGER, "a") as f:
        for E in SCREENS + THIRD + [f"NEW-{CELL[x]}" for x in NEW]:
            k = "NEW" if E.startswith("NEW-") else ("BRAIN_A" if E in SCREENS else "BRAIN_B"); cid = f"AI1-{E}" if k == "NEW" else f"AI1-{E}-BRAIN"
            if cid not in have:
                f.write(json.dumps(dict(op="declare", id=cid, at=cbb.now(), code_sha=code_sha(), commit=commit, claim=TEXT[k].format(E=E), controls=CTL["NEW" if k == "NEW" else "BRAIN"], model_weights_sha=ws), sort_keys=True) + "\n"); new.append(cid)
    print(len(new), "declared at", commit, "code", code_sha())


def test():
    head = gx._git("show", "HEAD:rem/atlas/cellbrain_ledger.jsonl").stdout; dec = {}
    for x in head.splitlines():
        if x.strip():
            j = json.loads(x)
            if j["op"] == "declare" and j["id"].startswith("AI1-"):
                dec[j["id"]] = j
    if not dec or any(v["code_sha"] != code_sha() for v in dec.values()):
        raise SystemExit("AI1 claims not declared in HEAD, or the code changed since")
    if any(json.loads(x)["op"] == "result" and json.loads(x)["id"].startswith("AI1-") for x in open(LEDGER)):
        raise SystemExit("already tested")
    t0 = time.time(); D, Ms = load_models()
    F = json.load(open(FITJ))
    for Bm in Ms:
        if hashlib.sha256(open(os.path.join(CACHE, f"{Bm.name}.pt"), "rb").read()).hexdigest()[:16] != F["models"][Bm.name]["weights_sha"]:
            raise SystemExit(f"weights of {Bm.name} changed since the fit")
    res = ai_scores(D, Ms, np.random.default_rng(SEED + 1)); print("AI scored", f"({time.time() - t0:.0f} s)", flush=True)
    AT = D.AT; GT, MOA = D.GT, c10.drug_moa(); claims, desc = {}, {}
    for E in SCREENS + THIRD:                                                                                     # the current brain (V0) on the same rows
        Tr, Q, _, U = c11.sets(E, GT, MOA); w0 = np.array(json.load(open(os.path.join(c11.OUT, f"w_{E}.json")))["w0"]); byid = {x["id"]: x for x in res[E]}
        if E in SCREENS:
            for q in c11.fresh_queries(E, Tr, U):
                if q["e"] in byid:
                    keep = np.array([g != q["e"] for g in D.meas]); y = np.where(keep, q["y"], np.nan); mu, _ = c10.sources(Tr, q)
                    byid[q["e"]].update(r_v0=b10.pr(c11.pred(Tr, AT, c11.S0, w0, q), y), r_usual=b10.pr(mu, y))
        else:
            rr = {r["k"]: r for r in exam_rows(D, E)}; units = U["units"]
            for q in Q:
                r = rr[q["k"]]; byid[r["id"]]["r_v0"] = third_r(D, r, c11.pred(Tr, AT, c11.S0, w0, q))
        rows = res[E]; claims[f"AI1-{E}-BRAIN"] = gain(rows, "r_ai", "r_v0", "r_ai", "r_ai_wrong_pert", "right_beats_wrong_perturbation")
        if E in NEW:
            claims[f"AI1-NEW-{CELL[E]}"] = gain(rows, "r_new", "r_carry", "r_new", "r_new_wrong_atlas", "right_atlas_beats_wrong_atlas")
        desc[E] = dict(n=len(rows), **{k: b10.med(rows, k)[0] for k in ("r_ai", "r_v0", "r_usual", "r_ai_wrong_pert", "r_new", "r_new_wrong_atlas", "r_carry", "r_k562") if b10.med(rows, k)[0] is not None})
        print(E, json.dumps({k: (round(v, 3) if isinstance(v, float) else v) for k, v in desc[E].items()}), f"({time.time() - t0:.0f} s)", flush=True)
    ids = sorted(c for c in claims if c in dec); ps = np.array([claims[c]["sign_p"] for c in ids]); o = np.argsort(ps); qv = np.empty_like(ps); prev = 1.0
    for rnk, i in reversed(list(enumerate(o, 1))):
        prev = min(prev, ps[i] * len(ps) / rnk); qv[i] = prev
    for c, x in zip(ids, qv):
        claims[c]["bh_q"] = float(x); claims[c]["counts"] = bool(claims[c]["verdict"] == "PASS" and x < 0.10)
    claims = {c: claims[c] for c in ids}
    json.dump(dict(code=code_sha(), at=cbb.now(), claims=claims, description=desc), open(TESTJ, "w"), indent=1, default=float); t = cbb.now()
    cbb.bank().add_many([Fact(f"CLAIM-{c}", "brainai_test", claims[c], t[:10], t, "derived", {"name": "brainai", "code_sha": code_sha()}, inputs=(cbb.layer("PERTURB10_RUNS")[0].ref, cbb.layer("LINES_EPI")[0].ref)) for c in claims])
    with open(LEDGER, "a") as f:
        for c in ids:
            f.write(json.dumps(dict(op="result", id=c, at=t, code_sha=code_sha(), **claims[c]), sort_keys=True, default=float) + "\n")
    for c in ids:
        x = claims[c]; print(f"{c:26s} {x['verdict']:16s} {x['median']:.3f} vs {x['median_comparison']:.3f} (diff {x['median_difference']:+.4f}, n {x['n']}, q {x['bh_q']:.3g})")


def smoke():
    """a few steps on DEV to check shapes and speed (no files written)."""
    global MAX_STEPS, EVAL_EVERY
    MAX_STEPS, EVAL_EVERY = 30, 15; D = Data(); print("data", D.secs, "s; rows", len(D.rows), "vocab", len(D.vocab), flush=True)
    print(json.dumps({c: D.F.coverage(c) for c in ["K562", "HepG2", "Jurkat", "RPE1", "H1", "CVCL_0023", "CD14_Mono"]}))
    Bm = Brain(D, "smoke"); t0 = time.time(); info = Bm.fit(lambda s: print(s, flush=True)); print("30 steps", round(time.time() - t0), "s", info["best_val"])


if __name__ == "__main__":
    {"fit": fit, "trial": trial, "declare": declare, "test": test, "smoke": smoke}[sys.argv[1]]()

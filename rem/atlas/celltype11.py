"""CL11 -- does the cell-line atlas help the brain learn each cell type?

Asked by the user: "Test it" (after the cell-line atlas, linesbank.py: "if you want the brain to use these, I can add them as inputs
to each cell type's learner and test whether they help").

TWO LEARNERS per dataset, trained on the same DEV data as CL10 (celltype10.py), one weight per source, least squares:
  V0 (CL10)   usual response + context + related perturbations (+ in the same context) + K562 memory + locked brain
  V1 (+atlas) V0 + seven sources made with the atlas of the cell type the perturbation is in:
                act      which genes are active there (rank of RNA level, 0-1: DepMap; H1: ENCODE RNA; hTERT-RPE1: HPA; blood
                         cell types: CELLxGENE mean expression) -- a gene that is off cannot fall, so source x act damps them:
                         related x act, K562 x act, brain x act
                tgt      how active the switched-off gene / the drug's target genes are there (mean act over targets): related x
                         tgt, K562 x tgt, brain x tgt
                open     open promoters there (any H3K4me3 / H3K27ac / DNase / ATAC peak within 2 kb, LINES_EPI): related x open
TESTS
  A. FRESH (never scored before): the bank's full screen tables of K562 (essential), HepG2, Jurkat and RPE1 -- every switch-off on an
     EXAM chromosome (even autosomes) that was NOT among the 150 exported units (those were scored in BR10 and CL10). Truth = the
     table's measured change (log2 fold change, all cells pooled; no repeat available). r over measured genes, target left out.
     CL11-<SCREEN>-ATLAS   V1 beats V0: gain rule (one-sided sign test p < 0.05 AND median gain >= +0.01)
     CL11-<SCREEN>-USUAL   V1 beats the usual response (the table's DEV average): gain rule
  B. THIRD LOOK (the EXAM units of PERTURB10_RUNS, scored in BR10 and CL10): NORMAN, VCC, SCIPLEX, L1000, TAHOE, EMERALDBAY, PARSE
     (datasets with an atlas for their contexts; K562-screen sets are covered by A). r = mean over the two runs.
     CL11-<ENTRY>-ATLAS    V1 beats V0: gain rule
  Control for every claim (else VOID): V1 made with the RIGHT cell type's atlas beats V1 made with ANOTHER cell type's atlas (one-sided
  sign test p < 0.05) -- the help must come from knowing this cell type, not from adding sources. BH over all CL11 claims.
Run: python3 -I rem/atlas/celltype11.py fit | declare | test
"""
from __future__ import annotations

import hashlib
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


c10 = _load("celltype10"); b10 = c10.b10; cbb, gx, Fact = c10.cbb, c10.gx, c10.Fact
LEDGER = c10.LEDGER; OUT = R("outputs", "celltype11"); FITJ, TESTJ = os.path.join(OUT, "cl11_fit.json"), os.path.join(OUT, "cl11_tests.json")
SCREENS = ["NADIG_K562", "NADIG_HEPG2", "NADIG_JURKAT", "NADIG_RPE1"]; THIRD = ["NORMAN", "VCC", "SCIPLEX", "L1000", "TAHOE", "EMERALDBAY", "PARSE"]
S0 = list(c10.SOURCES); S1 = S0 + ["related*act", "k562*act", "brain*act", "related*tgt", "k562*tgt", "brain*tgt", "related*open"]
DEPMAP = {"K562": "ACH-000551", "HepG2": "ACH-000739", "Jurkat": "ACH-000995", "A549": "ACH-000681", "MCF7": "ACH-000019", "A375": "ACH-000219", "HELA": "ACH-001086", "HT29": "ACH-000552",
          "PC3": "ACH-000090", "HA1E": "ACH-001310"}
EPI = {"K562": "K562", "HepG2": "HepG2", "Jurkat": "Jurkat", "RPE1": "hTERT-RPE1", "H1": "H1", "A549": "A549", "MCF7": "MCF7", "A375": "A375", "HELA": "HeLa", "HT29": "HT-29", "PC3": "PC-3"}
BLOOD = {"B_cell": "B cell", "CD14_Mono": "classical monocyte", "CD16_Mono": "non-classical monocyte", "CD4_Memory_T_cell_": "CD4-positive, alpha-beta memory T cell",
         "CD4_Naive_T_cell_": "naive thymus-derived CD4-positive, alpha-beta T cell", "CD4_T_cell": "CD4-positive, alpha-beta T cell", "CD8_Memory_T_cell": "CD8-positive, alpha-beta memory T cell",
         "CD8_Naive_T_cell": "naive thymus-derived CD8-positive, alpha-beta T cell", "CD8_T_cell": "CD8-positive, alpha-beta T cell", "Granulocyte": "granulocyte", "HSPC": "hematopoietic stem cell",
         "ILC": "innate lymphoid cell", "Intermediate_B_cell": "memory B cell", "MAIT": "mucosal invariant T cell", "Mono": "monocyte", "NKT": "mature NK T cell",
         "NK_CD56hi": "CD16-negative, CD56-bright natural killer cell, human", "NK_CD56low": "CD16-positive, CD56-dim natural killer cell, human", "Naive_B_cell": "naive B cell",
         "Plasmablast": "plasmablast", "Platelet": "platelet", "Treg": "regulatory T cell", "cDC": "conventional dendritic cell", "pDC": "plasmacytoid dendritic cell"}
BLOOD_EPI = {"B_cell": "B cell", "CD14_Mono": "CD14 monocyte", "CD4_Memory_T_cell_": "memory CD4 T cell", "CD4_Naive_T_cell_": "naive CD4 T cell", "CD4_T_cell": "CD4 T cell",
             "CD8_Memory_T_cell": "memory CD8 T cell", "CD8_Naive_T_cell": "naive CD8 T cell", "CD8_T_cell": "CD8 T cell", "Treg": "regulatory T cell", "Naive_B_cell": "naive B cell",
             "Intermediate_B_cell": "memory B cell", "NK_CD56low": "NK cell", "NK_CD56hi": "immature NK cell", "HSPC": "CD34+ progenitor"}
ENTRY_CTX = {"NADIG_K562": "K562", "NADIG_HEPG2": "HepG2", "NADIG_JURKAT": "Jurkat", "NADIG_RPE1": "RPE1", "VCC": "H1", "NORMAN": "K562"}


def code_sha():
    h = hashlib.sha256()
    for f in ("celltype11.py", "celltype10.py", "brain10.py", "cellfluid.py", "celllearn.py", "linesbank.py"):
        h.update(open(os.path.join(HERE, f), "rb").read())
    for f in (b10.BUNDLE, os.path.join(b10.SRC, "manifest.json")):
        h.update(open(f, "rb").read())
    for n in ("LINES_EPI", "EXPR_DEPMAP", "EXPR_HPA_CELLLINES", "ACTIVE_GENES_CELLTYPE"):
        fs = cbb.bank().facts(f"LAYER-{n}", "layer")
        if fs:
            h.update(fs[-1].value["sha256"].encode())
    return h.hexdigest()[:16]


# ---------------------------------------------------------------- the atlas of a context, over the brain's genes
class Atlas:
    def __init__(self):
        self.meas = c10.gene_space(); G = len(self.meas); self.G = G; self.cache = {}
        import pandas as pd
        M = pd.read_csv(os.path.join(HERE, "_cache", "paralog", "depmap", "raw", "Model.csv"), dtype=str); self.rrid = dict(zip(M.RRID, M.ModelID))
        self.mi = {g: i for i, g in enumerate(self.meas)}
        self.E = np.load(cbb.layer("EXPR_DEPMAP")[1]); self.EX = np.asarray(self.E["X"]); self.Erows = self.E["rows"].astype(str); self.ec = {c: j for j, c in enumerate(self.E["cols"].astype(str))}; self.er = self._rows(self.E["rows"].astype(str))
        self.H = np.load(cbb.layer("EXPR_HPA_CELLLINES")[1]); self.HX = np.asarray(self.H["X"]); self.hc = {c: j for j, c in enumerate(self.H["cols"].astype(str))}; self.hr = self._rows(self.H["rows"].astype(str))
        self.A = np.load(cbb.layer("ACTIVE_GENES_CELLTYPE")[1]); self.AX = np.asarray(self.A["mean"]); self.ac = {c: j for j, c in enumerate(self.A["col_names"].astype(str))}; self.ar = self._rows(self.A["rows"].astype(str))
        P = np.load(cbb.layer("LINES_EPI")[1]); self.P = dict(prom=np.asarray(P["prom"]), rna_tpm=np.asarray(P["rna_tpm"])); self.pr = self._rows(P["genes"].astype(str)); self.pcols = list(P["prom_cols"].astype(str)); self.rcols = list(P["rna_cols"].astype(str))

    def _rows(self, ens):
        idx = {g: i for i, g in enumerate(ens)}; return np.array([idx.get(g, -1) for g in self.meas])

    @staticmethod
    def _rank(v):
        out = np.full(len(v), np.nan); ok = np.isfinite(v)
        if ok.sum() > 10:
            r = np.argsort(np.argsort(v[ok])); out[ok] = r / max(ok.sum() - 1, 1)
        return out

    def _take(self, X, rows, j):
        v = np.full(self.G, np.nan); ok = rows >= 0; v[ok] = np.asarray(X[rows[ok], j], float); return v

    def act(self, ctx):
        """rank of each brain gene's RNA level in this context (0-1); NaN if no atlas."""
        key = ("act", ctx)
        if key not in self.cache:
            v = None
            if ctx in DEPMAP or str(ctx).startswith("CVCL_"):
                m = DEPMAP.get(ctx) or self.rrid.get(ctx)
                if m in self.ec:
                    v = self._take(self.EX, self.er, self.ec[m])
            elif ctx == "RPE1":
                v = self._take(self.HX, self.hr, self.hc["hTERT-RPE1"])
            elif ctx == "H1":
                j = next(i for i, c in enumerate(self.rcols) if c.startswith("H1|")); v = np.full(self.G, np.nan); ok = self.pr >= 0; v[ok] = np.log1p(self.P["rna_tpm"][self.pr[ok], j])
            elif ctx in BLOOD:
                v = self._take(self.AX, self.ar, self.ac[BLOOD[ctx]])
            self.cache[key] = self._rank(v) if v is not None else None
        return self.cache[key]

    def open(self, ctx):
        key = ("open", ctx)
        if key not in self.cache:
            name = EPI.get(ctx) or BLOOD_EPI.get(ctx); v = None
            if name:
                js = [i for i, c in enumerate(self.pcols) if c.split("|")[0] == name and c.split("|")[1] in ("K4me3", "K27ac", "DNase", "ATAC")]
                if js:
                    v = np.full(self.G, np.nan); ok = self.pr >= 0; v[ok] = (np.asarray(self.P["prom"][self.pr[ok]][:, js], float).max(1) > 0).astype(float)
            self.cache[key] = v
        return self.cache[key]

    def tgt(self, ctx, tg_ens):
        a = self.act(ctx)
        if a is None or not tg_ens:
            return None
        mi = self.mi; v = [a[mi[e]] for e in tg_ens if e in mi and np.isfinite(a[mi[e]])]
        if not v:
            m = DEPMAP.get(ctx) or self.rrid.get(ctx)                                                                  # targets outside the brain's genes: rank among all DepMap genes
            if m in self.ec:
                key = ("rankall", m)
                if key not in self.cache:
                    self.cache[key] = (self._rank(np.asarray(self.EX[:, self.ec[m]], float)), {g: i for i, g in enumerate(self.Erows)})
                rk, idx = self.cache[key]; v = [rk[idx[e]] for e in tg_ens if e in idx and np.isfinite(rk[idx[e]])]
        return float(np.mean(v)) if v else None


def sources1(Tr, q, AT, exclude=None, atlas_ctx=None):
    """V1 sources: CL10's five plus seven made with the atlas of `atlas_ctx` (default: q's own context)."""
    mu, D = c10.sources(Tr, q, exclude); ctx = atlas_ctx or q["actx"]; a = AT.act(ctx); o = AT.open(ctx); t = AT.tgt(ctx, q.get("tg", []))
    a0 = np.nan_to_num(a, nan=0.5) if a is not None else None; o0 = np.nan_to_num(o, nan=0.0) if o is not None else None
    for s in ("related", "k562", "brain"):
        D[f"{s}*act"] = D[s] * a0 if (D[s] is not None and a0 is not None) else None
        D[f"{s}*tgt"] = D[s] * t if (D[s] is not None and t is not None) else None
    D["related*open"] = D["related"] * o0 if (D["related"] is not None and o0 is not None) else None
    return mu, D


def fit_w(Tr, AT, names, rows=None):
    rows = range(len(Tr)) if rows is None else rows; k = len(names); XtX = np.zeros((k, k)); Xty = np.zeros(k)
    for i in rows:
        mu, D = sources1(Tr, Tr[i], AT, exclude=i); y = Tr[i]["y"]; ok = np.isfinite(y) & np.isfinite(mu)
        if ok.sum() < 10:
            continue
        X = np.stack([(D[s] if D[s] is not None else np.zeros_like(mu))[ok] for s in names], 1) / np.sqrt(ok.sum()); t = (y - mu)[ok] / np.sqrt(ok.sum()); XtX += X.T @ X; Xty += X.T @ t
    return np.linalg.solve(XtX + 1e-6 * np.eye(k) * max(np.trace(XtX), 1e-9) / k, Xty)


def pred(Tr, AT, names, w, q, atlas_ctx=None):
    mu, D = sources1(Tr, q, AT, atlas_ctx=atlas_ctx); out = mu.copy()
    for s, wj in zip(names, w):
        if D[s] is not None:
            out = out + wj * D[s]
    return out


def ctx_of(E, r_ctx):
    return ENTRY_CTX.get(E, r_ctx)


def wrong_ctx(E, ctx, others, rng):
    if E in ENTRY_CTX:
        return {"K562": "HepG2", "HepG2": "K562", "Jurkat": "HepG2", "RPE1": "K562", "H1": "K562"}[ctx]
    pool = [c for c in others if c != ctx]; return pool[int(rng.integers(len(pool)))] if pool else ctx


def sets(E, GT, MOA):
    Tr, Q, src = c10.entry_sets(E, GT, MOA); z = np.load(cbb.layer("PERTURB10_RUNS")[1]); U = json.loads(str(z[f"units_{E}"]))
    if E in c10.TABLE:                                                                        # table rows: ctx = the screen's cell type; targets = the switched-off gene
        for t in Tr:
            t["actx"] = ctx_of(E, None); t["tg"] = [x[5:] for x in t["tok"] if x.startswith("gene:")]
    else:
        dev = [k for k, r in enumerate(U["units"]) if r["split"] == "DEV"]
        for t, k in zip(Tr, dev):
            t["actx"] = ctx_of(E, U["units"][k]["ctx"]); t["tg"] = U["targets"][k]["ensembl"]
    for q in Q:
        q["actx"] = ctx_of(E, U["units"][q["k"]]["ctx"]); q["tg"] = U["targets"][q["k"]]["ensembl"]
    return Tr, Q, src, U


def fresh_queries(E, Tr, U):
    """table switch-offs on EXAM chromosomes not among the exported units (never scored)."""
    T = np.load(cbb.layer(c10.TABLE[E])[1]); meas = c10.gene_space(); mi = {g: i for i, g in enumerate(meas)}; rows = T["rows"].astype(str); rc = np.array([mi.get(g, -1) for g in rows])
    W = np.load(cbb.layer("GENEWHOLE_K562")[1]); ch = dict(zip(W["gene"].astype(str), W["chrom"].astype(str))); used = {e for t in U["targets"] for e in t["ensembl"]}
    K = np.load(cbb.layer("XCELL_K562GW")[1]); kc = {e: j for j, e in enumerate(K["cols_ens"].astype(str))}; brain_one = c10.brain_forecaster(); GT = c10.gene_tokens(); out = []
    for j, e in enumerate(T["cols_ens"].astype(str)):
        if ch.get(e) not in [str(c) for c in range(2, 23, 2)] or e in used:
            continue
        y = np.full(len(meas), np.nan); ok = rc >= 0; y[rc[ok]] = T["lfc"][ok, j].astype(float)
        out.append(dict(e=e, y=y, ctx=E, actx=ctx_of(E, None), tg=[e], tok={f"gene:{e}"} | GT.get(e, set()), k562=K["lfc"][:, kc[e]].astype(float) if e in kc else np.full(len(meas), np.nan), brain=brain_one(e)))
    return out


# ---------------------------------------------------------------- 1: fit (DEV): weights of V0 and V1; DEV check by halves incl. the wrong-atlas control
def fit():
    t0 = time.time(); os.makedirs(OUT, exist_ok=True); GT = c10.gene_tokens(); MOA = c10.drug_moa(); AT = Atlas(); out = dict(code=code_sha(), at=cbb.now(), entries={})
    for E in SCREENS + THIRD:
        Tr, Q, src, U = sets(E, GT, MOA); w0 = fit_w(Tr, AT, S0); w1 = fit_w(Tr, AT, S1); rng = np.random.default_rng(b10.SEED + 11 + sum(map(ord, E))); idx = rng.permutation(len(Tr)); h1, h2 = idx[::2], idx[1::2]
        ctxs = sorted({t["actx"] for t in Tr}); chk = []
        for a_, b_ in ((h1, h2), (h2, h1)):
            sub = [Tr[i] for i in a_]; v0 = fit_w(sub, AT, S0); v1 = fit_w(sub, AT, S1)
            for i in b_:
                y = Tr[i]["y"]; wc = wrong_ctx(E, Tr[i]["actx"], ctxs, rng)
                chk.append((b10.pr(pred(sub, AT, S1, v1, Tr[i]), y), b10.pr(pred(sub, AT, S0, v0, Tr[i]), y), b10.pr(pred(sub, AT, S1, v1, Tr[i], atlas_ctx=wc), y)))
        chk = np.array(chk, float); ok = np.isfinite(chk).all(1)
        have = {s: int(sum(sources1(Tr, q, AT)[1][s] is not None for q in Tr[:200])) for s in S1[len(S0):]}
        out["entries"][E] = dict(training=len(Tr), source=src, weights_v0=dict(zip(S0, np.round(w0, 4).tolist())), weights_v1=dict(zip(S1, np.round(w1, 4).tolist())), atlas_sources_present_in_first_200=have,
                                 dev_check=dict(units=int(ok.sum()), median_r_v1=float(np.median(chk[ok, 0])), median_r_v0=float(np.median(chk[ok, 1])), median_r_v1_wrong_atlas=float(np.median(chk[ok, 2])),
                                                v1_better_share=float(np.mean(chk[ok, 0] > chk[ok, 1])), right_atlas_better_share=float(np.mean(chk[ok, 0] > chk[ok, 2]))))
        json.dump(dict(w0=w0.tolist(), w1=w1.tolist()), open(os.path.join(OUT, f"w_{E}.json"), "w")); print(E, json.dumps(out["entries"][E]["dev_check"]), flush=True)
    out["seconds"] = round(time.time() - t0); json.dump(out, open(FITJ, "w"), indent=1)


TEXT = {"ATLAS_A": "{E} (FRESH switch-offs never scored before): THE CELL-LINE ATLAS HELPS THE BRAIN LEARN THIS CELL TYPE -- r(V1 with the atlas, measured) minus r(V0 without): gain rule (one-sided sign test p < 0.05 AND median gain >= +0.01) over the table's EXAM-chromosome switch-offs not among the exported units.",
        "USUAL_A": "{E} (FRESH): THE ATLAS-INFORMED LEARNER BEATS THE USUAL RESPONSE -- r(V1, measured) minus r(the table's DEV average, measured): gain rule.",
        "ATLAS_B": "{E} (THIRD LOOK at the exported EXAM units): THE CELL-LINE ATLAS HELPS -- r(V1, run) minus r(V0, run) (mean over the two runs): gain rule."}


def declare():
    F = json.load(open(FITJ)); have = {json.loads(x)["id"] for x in open(LEDGER) if '"op": "declare"' in x}; commit = gx._git("rev-parse", "HEAD").stdout.strip(); new = []
    if F["code"] != code_sha():
        raise SystemExit("the code changed since the fit")
    ctl = "VOID unless V1 with the right cell type's atlas beats V1 with another cell type's atlas (one-sided sign test p < 0.05); BH over all CL11 claims; counts if PASS and q < 0.10."
    with open(LEDGER, "a") as f:
        for E in SCREENS + THIRD:
            for k in (("ATLAS_A", "USUAL_A") if E in SCREENS else ("ATLAS_B",)):
                cid = f"CL11-{E}-{k.split('_')[0]}"
                if cid not in have:
                    f.write(json.dumps(dict(op="declare", id=cid, at=cbb.now(), code_sha=code_sha(), commit=commit, claim=TEXT[k].format(E=E), controls=ctl, weights_v1=F["entries"][E]["weights_v1"],
                                            caveat=("fresh: never scored in BR10 / CL10; truth = pooled table (no repeat)" if E in SCREENS else "third look at these EXAM units (BR10, CL10)")), sort_keys=True) + "\n"); new.append(cid)
    print(len(new), "declared at", commit, "code", code_sha())


def gain_claim(rows, a, b, wrong):
    x = np.array([r[a] for r in rows], float); y = np.array([r[b] for r in rows], float); wv = np.array([r.get(wrong, np.nan) for r in rows], float); d = x - y; ok = np.isfinite(d)
    p = b10.sign_p(d[ok]); passed = bool(p < 0.05 and np.median(d[ok]) >= 0.01); dw = (x - wv)[np.isfinite(x - wv)]; pw = b10.sign_p(dw); c_ok = bool(pw < 0.05)
    return dict(n=int(ok.sum()), median=float(np.nanmedian(x)), median_comparison=float(np.nanmedian(y)), median_difference=float(np.median(d[ok])), sign_p=p, passed=passed,
                controls=dict(right_atlas_beats_wrong_atlas_p=pw, median_r_wrong_atlas=float(np.nanmedian(wv)), ok=c_ok), verdict=("PASS" if passed else "FAIL") if c_ok else "VOID (controls)")


def test():
    head = gx._git("show", "HEAD:rem/atlas/cellbrain_ledger.jsonl").stdout; dec = {}
    for x in head.splitlines():
        if x.strip():
            j = json.loads(x)
            if j["op"] == "declare" and j["id"].startswith("CL11-"):
                dec[j["id"]] = j
    if not dec or any(v["code_sha"] != code_sha() for v in dec.values()):
        raise SystemExit("CL11 claims not declared in HEAD, or the code changed since")
    if any(json.loads(x)["op"] == "result" and json.loads(x)["id"].startswith("CL11-") for x in open(LEDGER)):
        raise SystemExit("already tested")
    GT = c10.gene_tokens(); MOA = c10.drug_moa(); AT = Atlas(); res, desc = {}, {}; t0 = time.time()
    for E in SCREENS + THIRD:
        Tr, Q, _, U = sets(E, GT, MOA); W = json.load(open(os.path.join(OUT, f"w_{E}.json"))); w0, w1 = np.array(W["w0"]), np.array(W["w1"]); rng = np.random.default_rng(b10.SEED + 17 + sum(map(ord, E)))
        ctxs = sorted({t["actx"] for t in Tr} | {q["actx"] for q in Q}); rows = []
        if E in SCREENS:
            for q in fresh_queries(E, Tr, U):
                keep = np.array([g != q["e"] for g in c10.gene_space()]); y = np.where(keep, q["y"], np.nan); mu, _ = c10.sources(Tr, q); wc = wrong_ctx(E, q["actx"], ctxs, rng)
                rows.append(dict(id=q["e"], r_v1=b10.pr(pred(Tr, AT, S1, w1, q), y), r_v0=b10.pr(pred(Tr, AT, S0, w0, q), y), r_usual=b10.pr(mu, y), r_v1_wrong=b10.pr(pred(Tr, AT, S1, w1, q, atlas_ctx=wc), y)))
            res[f"CL11-{E}-ATLAS"] = gain_claim(rows, "r_v1", "r_v0", "r_v1_wrong"); res[f"CL11-{E}-USUAL"] = gain_claim(rows, "r_v1", "r_usual", "r_v1_wrong")
        else:
            UA, A, Bv, _, genes = b10.entry_data(E); z = np.load(cbb.layer("PERTURB10_RUNS")[1]); col = z[f"col_{E}"]; keepc = col[col >= 0]; units = UA["units"]
            for q in Q:
                tg = set(UA["targets"][q["k"]]["symbols"]); keep = np.array([g not in tg for g in genes]); a, b = A[q["k"]][keep], Bv[q["k"]][keep]; wc = wrong_ctx(E, q["actx"], ctxs, rng)
                f = lambda v: np.nanmean([b10.pr(v[keepc][keep], a), b10.pr(v[keepc][keep], b)])
                rows.append(dict(id=units[q["k"]]["id"], r_v1=f(pred(Tr, AT, S1, w1, q)), r_v0=f(pred(Tr, AT, S0, w0, q)), r_v1_wrong=f(pred(Tr, AT, S1, w1, q, atlas_ctx=wc))))
            res[f"CL11-{E}-ATLAS"] = gain_claim(rows, "r_v1", "r_v0", "r_v1_wrong")
        desc[E] = dict(n=len(rows), **{k: b10.med(rows, k)[0] for k in ("r_v1", "r_v0", "r_usual", "r_v1_wrong")}); print(E, json.dumps({k: (round(v, 3) if isinstance(v, float) else v) for k, v in desc[E].items()}), f"({time.time() - t0:.0f} s)", flush=True)
    ids = sorted(res); ps = np.array([res[c]["sign_p"] for c in ids]); o = np.argsort(ps); qv = np.empty_like(ps); prev = 1.0
    for rnk, i in reversed(list(enumerate(o, 1))):
        prev = min(prev, ps[i] * len(ps) / rnk); qv[i] = prev
    for c, x in zip(ids, qv):
        res[c]["bh_q"] = float(x); res[c]["counts"] = bool(res[c]["verdict"] == "PASS" and x < 0.10)
    json.dump(dict(code=code_sha(), at=cbb.now(), claims=res, description=desc), open(TESTJ, "w"), indent=1, default=float); t = cbb.now()
    cbb.bank().add_many([Fact(f"CLAIM-{c}", "celltype11_test", res[c], t[:10], t, "derived", {"name": "celltype11", "code_sha": code_sha()}, inputs=(cbb.layer("PERTURB10_RUNS")[0].ref, cbb.layer("LINES_EPI")[0].ref)) for c in res])
    with open(LEDGER, "a") as f:
        for c in ids:
            f.write(json.dumps(dict(op="result", id=c, at=t, code_sha=code_sha(), **res[c]), sort_keys=True, default=float) + "\n")
    for c in ids:
        x = res[c]; print(f"{c:26s} {x['verdict']:16s} {x['median']:.3f} vs {x['median_comparison']:.3f} (diff {x['median_difference']:+.4f}, n {x['n']}, q {x['bh_q']:.3g}; wrong atlas {x['controls']['median_r_wrong_atlas']:.3f})")


if __name__ == "__main__":
    {"fit": fit, "declare": declare, "test": test}[sys.argv[1]]()

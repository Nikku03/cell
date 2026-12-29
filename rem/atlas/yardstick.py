"""YARDSTICK (plan phase 1, rem/atlas/PLAN_SIGNAL.md) -- score predictions as a share of what the experiment itself can deliver, on
perturbations that carry signal. Practice data (DEV) only: nothing here reads an EXAM row.

Asked by the user: "make a plan of action" ... "follow the plan and build it".

CEILING. A measured response x = true response + noise. Its reliability R = var(true) / var(x). A perfect prediction (the true
response) correlates with x at sqrt(R); no model can do better on average. So:
  two runs a, b of the same perturbation (PERTURB10_RUNS):  R_run = r(a, b); scoring against one run, ceiling = sqrt(R_run)
  pooled table (both runs together; XCELL_* screens):        R_pool = 2 R_run / (1 + R_run)  (Spearman-Brown); ceiling = sqrt(R_pool)
  tables without two runs: from the standard errors, R_se = 1 - mean(se^2) / var(lfc) over the measured genes. On the DEV units that
    have both, R_se ranks perturbations like the two runs do (Spearman 0.92-0.98 in the four screens) but is far lower in absolute
    terms (DESeq2 standard errors include more than measurement noise), so R_pool for every switch-off = an increasing (isotonic)
    map of R_se fitted per screen on its DEV two-run units.
  K562 genome-wide: no two runs here; its repeat is the independent K562 essential screen of the same gene:
    r(GW, ESS) = sqrt(R_gw x R_ess) -> R_gw = r^2 / R_ess on the overlapping switch-offs, then isotonic in R_se as above. This
    assumes the two experiments measure the same true response (different labs / days make R_gw look lower, the ceiling lower and
    shares higher); the half-cell replicates of plan phase 2 replace it.
SIGNAL: a perturbation counts if its ceiling >= 0.45 (R >= 0.2; a repeat would agree at r >= 0.2). Fixed here, on DEV.
SCORE: share = r(prediction, measured) / ceiling, per perturbation; summary = median over the perturbations with signal; the old
median r over all perturbations is reported next to it. Also r over the genes that respond (|z| >= 3 in the measurement).
PASS RULE for later claims (written now): over the perturbations with signal, model share minus comparison share: one-sided sign test
p < 0.05 AND median gain >= +0.05 (five points of the ceiling); controls as in each test (wrong perturbation; wrong cell).
STOP RULE (plan): the yardstick must separate known-good from known-bad on DEV -- the independent K562 screen (good) above the usual
response, the usual response above a wrong perturbation's response (bad), each by a sign test p < 0.05 -- else it is fixed before
going on.
Run: python3 -I rem/atlas/yardstick.py ceilings | rescore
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


ai = _load("brainai"); c10, b10, cbb = ai.c10, ai.b10, ai.cbb
OUT = R("outputs", "yardstick"); CACHE = os.path.join(cbb.HOME, "yardstick"); MIN_CEIL = 0.45; Z_RESP = 3.0; GAIN = 0.05
SCREENS = {"NADIG_K562": "XCELL_K562ESS", "NADIG_HEPG2": "XCELL_HEPG2ESS", "NADIG_JURKAT": "XCELL_JURKATESS", "NADIG_RPE1": "XCELL_RPE1ESS"}
SET_OF = {"GW": "XCELL_K562GW", **SCREENS}


def code_sha():
    h = hashlib.sha256(open(os.path.join(HERE, "yardstick.py"), "rb").read()); h.update(ai.code_sha().encode()); return h.hexdigest()[:16]


def rel_se(x, s):
    ok = np.isfinite(x) & np.isfinite(s)
    if ok.sum() < 50:
        return np.nan
    v = float(np.var(x[ok])); return float(np.clip(1 - np.mean(s[ok] ** 2) / v, 0, 1)) if v > 0 else np.nan


def sb(r):
    r = max(float(r), 0.0); return 2 * r / (1 + r)


class Tables:
    def __init__(self):
        self.meas = c10.gene_space(); self.mi = {g: i for i, g in enumerate(self.meas)}; G = len(self.meas); self.X, self.S, self.ens = {}, {}, {}
        for E, L in SET_OF.items():
            T = np.load(cbb.layer(L)[1]); rc = np.array([self.mi.get(g, -1) for g in T["rows"].astype(str)]); ok = rc >= 0
            X = np.full((G, T["lfc"].shape[1]), np.nan, np.float32); S = X.copy(); X[rc[ok]] = np.asarray(T["lfc"], np.float32)[ok]; S[rc[ok]] = np.asarray(T["se"], np.float32)[ok]
            self.X[E], self.S[E], self.ens[E] = X, S, T["cols_ens"].astype(str)
        W = np.load(cbb.layer("GENEWHOLE_K562")[1]); self.ch = dict(zip(W["gene"].astype(str), W["chrom"].astype(str)))

    def col(self, E, j, mask_target=True):
        x = self.X[E][:, j].copy(); e = self.ens[E][j]
        if mask_target and e in self.mi:
            x[self.mi[e]] = np.nan
        return x


# ---------------------------------------------------------------- 1: ceilings (DEV)
def ceilings():
    from sklearn.isotonic import IsotonicRegression
    t0 = time.time(); os.makedirs(OUT, exist_ok=True); os.makedirs(CACHE, exist_ok=True); Tb = Tables(); z = np.load(cbb.layer("PERTURB10_RUNS")[1]); G = len(Tb.meas)
    out = dict(code=code_sha(), at=cbb.now(), min_ceiling=MIN_CEIL, sets={}); arrays = {}; dev = set(c10.DEVCH)
    for E in SET_OF:
        rse = np.array([rel_se(Tb.X[E][:, j], Tb.S[E][:, j]) for j in range(len(Tb.ens[E]))]); arrays[f"rse_{E}"] = rse
    for E in SCREENS:                                                                       # calibration on DEV units with two runs
        U = json.loads(str(z[f"units_{E}"])); col = z[f"col_{E}"]; A = z[f"dA_{E}"].astype(float); B = z[f"dB_{E}"].astype(float); ei = {e: j for j, e in enumerate(Tb.ens[E])}; pts = []
        for k, u in enumerate(U["units"]):
            tg = U["targets"][k]["ensembl"]
            if u["split"] != "DEV" or len(tg) != 1 or tg[0] not in ei:
                continue
            a = np.full(G, np.nan); b = np.full(G, np.nan); okc = col >= 0; a[col[okc]] = A[k][okc]; b[col[okc]] = B[k][okc]
            if tg[0] in Tb.mi:
                a[Tb.mi[tg[0]]] = b[Tb.mi[tg[0]]] = np.nan
            r = b10.pr(a, b); x = arrays[f"rse_{E}"][ei[tg[0]]]
            if np.isfinite(r) and np.isfinite(x):
                pts.append((x, sb(r)))
        P = np.array(pts); iso = IsotonicRegression(y_min=0, y_max=1, increasing=True, out_of_bounds="clip").fit(P[:, 0], P[:, 1])
        Rp = iso.predict(np.nan_to_num(arrays[f"rse_{E}"], nan=0.0)); arrays[f"rpool_{E}"] = Rp
        from scipy.stats import spearmanr
        out["sets"][E] = dict(calibration_units=len(P), spearman_rse_vs_two_runs=float(spearmanr(P[:, 0], P[:, 1])[0]), median_rpool_two_runs=float(np.median(P[:, 1])))
    # K562 genome-wide: the K562 essential screen as its repeat (DEV switch-offs in both)
    ess = {e: j for j, e in enumerate(Tb.ens["NADIG_K562"])}; pts = []
    for j, e in enumerate(Tb.ens["GW"]):
        if e in ess and Tb.ch.get(e) in dev:
            r = b10.pr(Tb.col("GW", j), Tb.col("NADIG_K562", ess[e])); Re = arrays["rpool_NADIG_K562"][ess[e]]
            if np.isfinite(r) and Re > 0.05:
                pts.append((arrays["rse_GW"][j], float(np.clip(max(r, 0) ** 2 / Re, 0, 1))))
    P = np.array(pts); iso = IsotonicRegression(y_min=0, y_max=1, increasing=True, out_of_bounds="clip").fit(P[:, 0], P[:, 1]); arrays["rpool_GW"] = iso.predict(np.nan_to_num(arrays["rse_GW"], nan=0.0))
    from scipy.stats import spearmanr
    out["sets"]["GW"] = dict(calibration_units=len(P), via="K562 essential screen as the repeat", spearman_rse_vs_cross_screen=float(spearmanr(P[:, 0], P[:, 1])[0]), median_rpool_cross=float(np.median(P[:, 1])))
    for E in SET_OF:
        dv = np.array([Tb.ch.get(e) in dev for e in Tb.ens[E]]); c = np.sqrt(arrays[f"rpool_{E}"][dv])
        out["sets"][E].update(dev_switch_offs=int(dv.sum()), ceiling_pct10_50_90=np.percentile(c, [10, 50, 90]).round(3).tolist(), share_with_signal=float(np.mean(c >= MIN_CEIL)),
                              with_signal=int((c >= MIN_CEIL).sum()))
        print(E, json.dumps(out["sets"][E]), flush=True)
    np.savez(os.path.join(CACHE, "ceilings.npz"), **{k: v.astype(np.float32) for k, v in arrays.items()}, **{f"ens_{E}": Tb.ens[E] for E in SET_OF})
    out["seconds"] = round(time.time() - t0); json.dump(out, open(os.path.join(OUT, "ceilings_dev.json"), "w"), indent=1)


# ---------------------------------------------------------------- 2: re-score what we have (DEV validation rows)
def share_rows(rows, ceil, keys):
    return [dict(r, **{f"s_{k}": (r[f"r_{k}"] / ceil[i] if np.isfinite(r.get(f"r_{k}", np.nan)) and ceil[i] > 0 else np.nan) for k in keys}, ceiling=float(ceil[i])) for i, r in enumerate(rows)]


def rescore():
    t0 = time.time(); C = np.load(os.path.join(CACHE, "ceilings.npz")); D = ai.Data(); M = ai.Brain(D, "main"); M.load(); M.make_pools({"train"}); Tb = Tables(); rng = np.random.default_rng(ai.SEED + 21)
    ceil = {E: dict(zip(C[f"ens_{E}"].astype(str), np.sqrt(C[f"rpool_{E}"]))) for E in SET_OF}; res = {}
    for E in SET_OF:
        va = [r for r in D.rows if r["E"] == E and r["split"] == "val"]; P = M.predict(va); pool = M.pools[E]
        mus, dv, _ = pool.sources(va); kg = np.stack([D.kgw(r) if D.kgw(r) is not None else np.zeros(D.G, np.float32) for r in va])
        lin = _linear(D, M, E)                                                                 # CL10-style learner fitted on the train rows
        pf = [va[(i + 1 + int(rng.integers(len(va) - 1))) % len(va)] for i in range(len(va))]; Pw = M.predict(va, pert_from=pf)
        ess = {e: j for j, e in enumerate(Tb.ens["NADIG_K562"])}; gw = {e: j for j, e in enumerate(Tb.ens["GW"])}; rows = []
        for i, r in enumerate(va):
            y = D.y(r); pb = mus[i] + lin[0] * dv[i, 1] + lin[1] * dv[i, 2] + lin[2] * dv[i, 3] + lin[3] * kg[i]
            o = dict(id=r["id"], r_usual=b10.pr(mus[i], y), r_base=b10.pr(pb, y), r_ai1=b10.pr(P[i], y), r_wrong=b10.pr(Pw[i], y))
            if E == "NADIG_K562" and r["id"] in gw:
                o["r_other_screen"] = b10.pr(Tb.col("GW", gw[r["id"]]), y)
            if E == "GW" and r["id"] in ess:
                o["r_other_screen"] = b10.pr(Tb.col("NADIG_K562", ess[r["id"]]), y)
            z_ = np.abs(y / np.where(np.isfinite(Tb.S[E][:, r["ytab"][1]]), Tb.S[E][:, r["ytab"][1]], np.nan)); resp = np.isfinite(z_) & (z_ >= Z_RESP)
            o["n_responding"] = int(resp.sum())
            if resp.sum() >= 10:
                yr = np.where(resp, y, np.nan); o.update(rr_usual=b10.pr(mus[i], yr), rr_base=b10.pr(pb, yr), rr_ai1=b10.pr(P[i], yr), rr_wrong=b10.pr(Pw[i], yr))
            rows.append(o)
        ce = np.array([ceil[E].get(r["id"], 0.0) for r in va]); res[E] = share_rows(rows, ce, ["usual", "base", "ai1", "wrong", "other_screen"]); print(E, len(rows), f"({time.time() - t0:.0f} s)", flush=True)
    for E in ai.THIRD:                                                                         # two runs per unit: ceiling vs one run = sqrt(r(a, b))
        va = [r for r in D.rows if r["E"] == E and r["split"] == "val"]
        if not va:
            continue
        P = M.predict(va); pf = [va[(i + 1 + int(rng.integers(len(va) - 1))) % len(va)] for i in range(len(va))]; Pw = M.predict(va, pert_from=pf); mus, _, _ = M.pools[E].sources(va); rows, ce = [], []
        U, A, Bv, _, genes = b10.entry_data(E); col = np.load(cbb.layer("PERTURB10_RUNS")[1])[f"col_{E}"]; keepc = col[col >= 0]      # the two runs of each unit
        for i, r in enumerate(va):
            k = r["k"]; tg = set(U["targets"][k]["symbols"]); keep = np.array([g not in tg for g in genes]); ra, rb = A[k][keep], Bv[k][keep]; rab = b10.pr(ra, rb)
            f = lambda v: np.nanmean([b10.pr(v[keepc][keep], ra), b10.pr(v[keepc][keep], rb)])
            rows.append(dict(id=r["id"], r_usual=f(mus[i]), r_ai1=f(P[i]), r_wrong=f(Pw[i]), r_repeat=rab)); ce.append(np.sqrt(max(rab, 0)) if np.isfinite(rab) else 0.0)
        res[E] = share_rows(rows, np.array(ce), ["usual", "ai1", "wrong", "repeat"])
    summ = {}
    for E, rows in res.items():
        sig = [r for r in rows if r["ceiling"] >= MIN_CEIL]; keys = sorted({k[2:] for r in rows for k in r if k.startswith("s_")})
        d = dict(n=len(rows), n_signal=len(sig), old_median_r={k: _med([r.get(f"r_{k}") for r in rows]) for k in keys}, share_signal={k: _med([r.get(f"s_{k}") for r in sig]) for k in keys},
                 r_responding_genes={k: _med([r.get(f"rr_{k}") for r in sig]) for k in ("usual", "base", "ai1", "wrong")})
        cq = np.array([r["ceiling"] for r in rows]); fifth = (np.argsort(np.argsort(cq, kind="stable"), kind="stable") * 5 // max(len(rows), 1)) if len(rows) >= 25 else None   # by rank (many ceilings tie)
        d["share_by_ceiling_fifth"] = {str(q + 1): dict(ceiling=_med(cq[fifth == q].tolist()), **{k: _med([r.get(f"s_{k}") for r, f in zip(rows, fifth) if f == q]) for k in keys}) for q in range(5)} if fifth is not None else {}
        checks = {}
        for good, bad in (("other_screen", "usual"), ("usual", "wrong"), ("ai1", "wrong"), ("ai1", "usual"), ("base", "usual"), ("ai1", "base")):
            dd = np.array([r.get(f"s_{good}", np.nan) - r.get(f"s_{bad}", np.nan) for r in sig], float); dd = dd[np.isfinite(dd)]
            if len(dd) >= 10:
                checks[f"{good} > {bad}"] = dict(n=len(dd), median_gain=float(np.median(dd)), sign_p=b10.sign_p(dd))
        d["checks"] = checks; summ[E] = d
    json.dump(dict(code=code_sha(), at=cbb.now(), note="DEV validation rows only (AI1 never trained on them); ceilings from ceilings_dev.json", min_ceiling=MIN_CEIL, summary=summ),
              open(os.path.join(OUT, "rescore_dev.json"), "w"), indent=1, default=float)
    for E, d in summ.items():
        print(f"\n{E}: {d['n']} rows, {d['n_signal']} with signal")
        print("  old median r      ", {k: _f(v) for k, v in d["old_median_r"].items()})
        print("  share (signal)    ", {k: _f(v) for k, v in d["share_signal"].items()})
        print("  r responding genes", {k: _f(v) for k, v in d["r_responding_genes"].items()})
        for k, v in d["checks"].items():
            print(f"  check {k:22s} gain {v['median_gain']:+.3f}  p {v['sign_p']:.2g}  n {v['n']}")


def _linear(D, M, E):
    pool = M.pools[E]; tr = [r for r in D.rows if r["E"] == E and r["split"] == "train"]; XtX, Xty = np.zeros((4, 4)), np.zeros(4)
    for i in range(0, len(tr), 64):
        rws = tr[i:i + 64]; mus, dv, _ = pool.sources(rws)
        for b, r in enumerate(rws):
            y = D.y(r); ok = np.isfinite(y); k = D.kgw(r); S = np.stack([dv[b, 1], dv[b, 2], dv[b, 3], k if k is not None else np.zeros(D.G)])
            A = S[:, ok].T / np.sqrt(ok.sum()); t = (y - mus[b])[ok] / np.sqrt(ok.sum()); XtX += A.T @ A; Xty += A.T @ t
    return np.linalg.solve(XtX + 1e-6 * np.eye(4) * max(np.trace(XtX), 1e-9) / 4, Xty)


def _med(v):
    v = [x for x in v if x is not None and np.isfinite(x)]; return float(np.median(v)) if v else None


def _f(v):
    return None if v is None else round(v, 3)


if __name__ == "__main__":
    {"ceilings": ceilings, "rescore": rescore}[sys.argv[1]]()

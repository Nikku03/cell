"""CL10 -- the brain learns each new cell type: a small learner per dataset, trained on that cell type's own training half only.

Asked by the user (after BR10 showed K562 knowledge does not carry over): "make the brain learn from each new cell type".

WHAT EACH LEARNER SEES (per dataset = cell type / screen; all from its DEV half; never a test perturbation's own data):
  TRAINING SET  gene switch-offs in K562, HepG2, Jurkat, RPE1: the bank's full screen table of that cell (XCELL_K562ESS, _HEPG2ESS,
                _JURKATESS, _RPE1ESS; DESeq2 log2 fold change per measured gene), switch-offs whose gene is on a DEV chromosome (odd
                autosomes) only, ~1,000 each. Every other dataset: its DEV units from PERTURB10_RUNS (mean of the two runs).
  SOURCES for a perturbation q (each a full gene vector; leave-one-out inside the training set):
    usual        the training set's average response (the starting point)
    context      the average over training perturbations in q's context (cell line / cell type), where there are several
    related      the average over training perturbations related to q, weighted by how many links they share: genes -- the same
                 gene, a shared protein complex (Complex Portal) or a shared pathway of <= 100 genes (Reactome); drugs -- a shared
                 target gene or mechanism (Tahoe / EmeraldBay drug tables, LINCS compound table); cytokines -- the same cytokine or
                 a shared pathway of their genes; patients -- the same treatment or study
    related here the same, only training perturbations in q's own context
    K562 bank    the bank's measured K562 response of q's gene / the drug's targets (as in BR10)
    brain        the locked whole-cell brain's forecast (as in BR10; the fold that never saw the gene's chromosome)
  LEARNING      prediction = usual + sum_j w_j (source_j - usual): one weight per source (missing source -> 0), fitted by least
                squares over the training perturbations and their genes. One weight per source keeps it from memorising
                (50-1,000 training perturbations); the weights say how much the cell type's own data are worth against K562.
SCORE / CLAIMS (as BR10, on the EXAM units of PERTURB10_RUNS; r over the unit's measured genes in the brain's gene list, targets left out):
  CL10-<ENTRY>-MS   the learnt prediction beats the usual response (BR10's: the dataset's DEV units' average): gain rule (one-sided
                    sign test p < 0.05 AND median gain >= +0.01)
  CL10-<ENTRY>-REP  the learnt prediction delivers what a repeat delivers: (r - r_rep + 0.01) > 0, p < 0.05
  Controls (else VOID): runs of a unit agree more with each other than with another unit's (p < 0.05); the learnt prediction made with
  the unit's own perturbation beats the one made with another unit's perturbation in the same context (p < 0.05). Entries with fewer
  than 10 EXAM units: not run. BH over all CL10 claims.
SECOND LOOK: these EXAM units were scored once before (BR10, a different question: K562 knowledge only). Nothing here was chosen on them:
the sources, the weights and the rules are fixed on DEV and written down before the EXAM half is scored.
Run: python3 -I rem/atlas/celltype10.py fit | declare | test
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


b10 = _load("brain10"); fx = b10.fx; cbb, gx, Fact = b10.cbb, b10.gx, b10.Fact
LEDGER = b10.LEDGER; ENTRIES = b10.ENTRIES; META = b10.META
OUT = R("outputs", "celltype10"); FITJ, TESTJ = os.path.join(OUT, "cl10_fit.json"), os.path.join(OUT, "cl10_tests.json"); CACHE = os.path.join(cbb.HOME, "celltype10")
TABLE = {"NADIG_K562": "XCELL_K562ESS", "NADIG_HEPG2": "XCELL_HEPG2ESS", "NADIG_JURKAT": "XCELL_JURKATESS", "NADIG_RPE1": "XCELL_RPE1ESS"}
SOURCES = ["context", "related", "related_here", "k562", "brain"]
DEVCH = [str(c) for c in range(1, 23, 2)]; MAXPATH = 100; MIN_UNITS = 10


def code_sha():
    h = hashlib.sha256()
    for f in ("celltype10.py", "brain10.py", "cellfluid.py", "celllearn.py"):
        h.update(open(os.path.join(HERE, f), "rb").read())
    for f in (b10.BUNDLE, os.path.join(b10.SRC, "manifest.json"), fx.LOCKJ):
        h.update(open(f, "rb").read())
    return h.hexdigest()[:16]


# ---------------------------------------------------------------- links between perturbations
def gene_tokens():
    out = {}
    for n, cap in (("SETS_COMPLEX", 10 ** 9), ("SETS_PATHWAY", MAXPATH)):
        for k, v in json.load(open(cbb.layer(n)[1])).items():
            mem = [m for m in re.findall(r"ENSG\d+", str(v["members"]))]
            if 2 <= len(mem) <= cap:
                for m in mem:
                    out.setdefault(m, set()).add(f"{n[5:8].lower()}:{k}")
    return out


def drug_moa():
    import pandas as pd
    M = {}
    for f, col in (("tahoe_drug.parquet", "moa-fine"), ("emerald_drug.parquet", "moa-fine")):
        d = pd.read_parquet(os.path.join(META, f))
        for n, m in zip(d.drug.str.strip(), d[col]):
            if isinstance(m, str) and m.strip() and m.strip().lower() != "unclear":
                M.setdefault(b10.drug_key(n), m.strip().lower())
    c = pd.read_csv(os.path.join(META, "l1000_compoundinfo_beta.txt"), sep="\t", dtype=str, keep_default_na=False)
    for pid, n, m in zip(c.pert_id, c.cmap_name, c.moa):
        if m.strip():
            M.setdefault(pid, m.strip().lower()); M.setdefault(b10.drug_key(n), m.strip().lower())
    return M


def unit_tokens(E, r, tg_ens, GT, MOA):
    s = r["spec"]; tok = set()
    for e in tg_ens:
        tok |= {f"gene:{e}"} | GT.get(e, set())
    if s["kind"] == "drug":
        for d in s["drugs"]:
            k = b10.drug_key(d["name"]); tok.add(f"drug:{k}"); m = MOA.get(r["pert"].rsplit("@", 1)[0]) if E == "L1000" else MOA.get(k)
            if m:
                tok.add(f"moa:{m}")
    if s["kind"] in ("cytokine",):
        tok.add(f"cyt:{r['pert']}")
    if s["kind"] == "clinical":
        tok |= {f"treat:{s['treatment']}", f"study:{r['ctx'].split('|')[0]}"}
    return tok


# ---------------------------------------------------------------- the training set and the query set of one dataset
def gene_space():
    z = np.load(cbb.layer("PERTURB10_RUNS")[1]); return z["measured"].astype(str)


def entry_sets(E, GT, MOA):
    """training rows (Y over the brain's genes, NaN where not measured; ctx; tokens; k562; brain) and EXAM query units of dataset E."""
    meas = gene_space(); mi = {g: i for i, g in enumerate(meas)}; z = np.load(cbb.layer("PERTURB10_RUNS")[1]); U = json.loads(str(z[f"units_{E}"])); col = z[f"col_{E}"]; G = len(meas)
    def full(v, cols):
        x = np.full(G, np.nan); ok = cols >= 0; x[cols[ok]] = v[ok]; return x
    units = U["units"]; A, Bv = z[f"dA_{E}"].astype(float), z[f"dB_{E}"].astype(float); bank, brain = z[f"bank_{E}"].astype(float), z[f"brain_{E}"].astype(float)
    tg = [t["ensembl"] for t in U["targets"]]; tok = [unit_tokens(E, r, tg[k], GT, MOA) for k, r in enumerate(units)]
    Q = [dict(k=k, ctx=r["ctx"], tok=tok[k], k562=bank[k], brain=brain[k]) for k, r in enumerate(units) if r["split"] == "EXAM"]
    if E in TABLE:
        T = np.load(cbb.layer(TABLE[E])[1]); rows = T["rows"].astype(str); rc = np.array([mi.get(g, -1) for g in rows]); lfc = T["lfc"]; tens = T["cols_ens"].astype(str)
        W = np.load(cbb.layer("GENEWHOLE_K562")[1]); ch = dict(zip(W["gene"].astype(str), W["chrom"].astype(str)))
        K = np.load(cbb.layer("XCELL_K562GW")[1]); kc = {e: j for j, e in enumerate(K["cols_ens"].astype(str))}; brain_one = brain_forecaster()
        Tr = []
        for j, e in enumerate(tens):
            if ch.get(e) not in DEVCH:
                continue
            y = full(lfc[:, j].astype(float), rc); k5 = K["lfc"][:, kc[e]].astype(float) if e in kc else np.full(G, np.nan)
            Tr.append(dict(y=y, ctx=E, tok={f"gene:{e}"} | GT.get(e, set()), k562=k5, brain=brain_one(e)))
        src = f"{TABLE[E]} (switch-offs on DEV chromosomes)"
    else:
        Tr = [dict(y=full((A[k] + Bv[k]) / 2, col), ctx=r["ctx"], tok=tok[k], k562=bank[k], brain=brain[k]) for k, r in enumerate(units) if r["split"] == "DEV"]
        src = "PERTURB10_RUNS DEV units"
    for q in Q:
        q["k562"] = np.where(np.isfinite(q["k562"]), q["k562"], np.nan); q["brain"] = np.where(np.isfinite(q["brain"]), q["brain"], np.nan)
    return Tr, Q, src


def brain_forecaster():
    d = fx.data(); dg = {g: i for i, g in enumerate(d["genes"].astype(str))}; folds = b10.brain_folds(); chrom = d["chrom"].astype(str); G = len(gene_space()); memo = {}
    def one(e):
        if e not in dg:
            return np.full(G, np.nan)
        if e not in memo:
            i = dg[e]; m = folds[chrom[i]]; memo[e] = (m["tide"] + fx.fluid_run(m["blk"], fx.inputs(d, "whole", np.array([i]), m["T"], m["PT"])) @ m["V"])[0]
        return memo[e]
    return one


# ---------------------------------------------------------------- the sources and the learner
_PACK = {}


def sources(Tr, q, exclude=None):
    """the usual response and the deviations of the five sources for query q, from the training rows (row `exclude` left out)."""
    key = id(Tr)
    if _PACK.get("key") != key or _PACK.get("n") != len(Tr):
        Y = np.array([t["y"] for t in Tr]); _PACK.update(key=key, n=len(Tr), M=np.where(np.isfinite(Y), Y, 0.0), C=np.isfinite(Y).astype(float), ctx=np.array([t["ctx"] for t in Tr], dtype=object))
    M, C = _PACK["M"], _PACK["C"]; use = np.ones(len(Tr), bool)
    if exclude is not None:
        use[exclude] = False
    def wmean(w):
        w = w * use
        if w.sum() <= 0:
            return None
        s = w @ M; c = w @ C
        return np.where(c > 0, s / np.maximum(c, 1e-12), np.nan)
    mu = wmean(np.ones(len(Tr))); same = (_PACK["ctx"] == q["ctx"]).astype(float); link = np.array([len(t["tok"] & q["tok"]) for t in Tr], float)
    multi = len(set(_PACK["ctx"])) > 1
    S = dict(context=wmean(same) if multi else None, related=wmean(link) if link.any() else None, related_here=wmean(link * same) if multi and (link * same).any() else None,
             k562=q["k562"] if np.isfinite(q["k562"]).sum() > 10 else None, brain=q["brain"] if np.isfinite(q["brain"]).sum() > 10 else None)
    D = {}
    for k, v in S.items():
        if v is None:
            D[k] = None
        elif k in ("k562", "brain"):
            D[k] = np.where(np.isfinite(v), v - np.nanmean(v), 0.0)                                       # K562 vectors: their own shape, centred
        else:
            D[k] = np.where(np.isfinite(v) & np.isfinite(mu), v - mu, 0.0)
    return mu, D


def fit_weights(Tr, rows=None):
    """least squares over training rows (leave-one-out sources) and genes: one weight per source."""
    rows = range(len(Tr)) if rows is None else rows; XtX = np.zeros((len(SOURCES), len(SOURCES))); Xty = np.zeros(len(SOURCES))
    for i in rows:
        mu, D = sources(Tr, Tr[i], exclude=i); y = Tr[i]["y"]; ok = np.isfinite(y) & np.isfinite(mu)
        if ok.sum() < 10:
            continue
        X = np.stack([(D[s] if D[s] is not None else np.zeros_like(mu))[ok] for s in SOURCES], 1); t = (y - mu)[ok]
        X = X / np.sqrt(ok.sum()); t = t / np.sqrt(ok.sum()); XtX += X.T @ X; Xty += X.T @ t
    return np.linalg.solve(XtX + 1e-6 * np.eye(len(SOURCES)) * max(np.trace(XtX), 1e-9) / len(SOURCES), Xty)


def predict(Tr, w, q):
    mu, D = sources(Tr, q); out = mu.copy()
    for s, wj in zip(SOURCES, w):
        if D[s] is not None:
            out = out + wj * D[s]
    return out


# ---------------------------------------------------------------- 1: fit (DEV only): weights, and a DEV check by halves
def fit():
    t0 = time.time(); os.makedirs(OUT, exist_ok=True); os.makedirs(CACHE, exist_ok=True); GT = gene_tokens(); MOA = drug_moa(); out = dict(code=code_sha(), at=cbb.now(), entries={})
    for E in ENTRIES:
        Tr, Q, src = entry_sets(E, GT, MOA)
        if len(Tr) < 5:
            out["entries"][E] = dict(training=len(Tr), note="too few training perturbations"); continue
        w = fit_weights(Tr); rng = np.random.default_rng(b10.SEED + sum(map(ord, E))); idx = rng.permutation(len(Tr)); h1, h2 = idx[::2], idx[1::2]
        chk = []
        for a_, b_ in ((h1, h2), (h2, h1)):                                                               # DEV check: weights from one half, scored on the other
            sub = [Tr[i] for i in a_]; wa = fit_weights(sub)
            for i in b_:
                p = predict(sub, wa, Tr[i]); mu, _ = sources(sub, Tr[i]); y = Tr[i]["y"]; chk.append((b10.pr(p, y), b10.pr(mu, y)))
        chk = np.array(chk, float); ok = np.isfinite(chk).all(1)
        out["entries"][E] = dict(training=len(Tr), training_source=src, queries=len(Q), weights={s: round(float(x), 4) for s, x in zip(SOURCES, w)},
                                 have={s: int(sum(sources(Tr, q)[1][s] is not None for q in Q)) for s in SOURCES},
                                 dev_check=dict(units=int(ok.sum()), median_r_learnt=float(np.median(chk[ok, 0])) if ok.any() else None, median_r_usual=float(np.median(chk[ok, 1])) if ok.any() else None,
                                                learnt_better_share=float(np.mean(chk[ok, 0] > chk[ok, 1])) if ok.any() else None))
        json.dump(dict(weights=w.tolist()), open(os.path.join(CACHE, f"w_{E}.json"), "w"))
        print(E, json.dumps({k: v for k, v in out["entries"][E].items() if k != "training_source"}), flush=True)
    out["seconds"] = round(time.time() - t0); json.dump(out, open(FITJ, "w"), indent=1)


# ---------------------------------------------------------------- 2: declare; 3: test (EXAM, once more)
TEXT = {"MS": "{E}: THE BRAIN, LEARNING FROM THIS CELL TYPE'S OWN TRAINING DATA, BEATS THE USUAL RESPONSE -- over the EXAM units, r(learnt prediction, run) minus r(usual response, run): gain rule (one-sided sign test p < 0.05 AND median gain >= +0.01).",
        "REP": "{E}: THE BRAIN, LEARNING FROM THIS CELL TYPE'S OWN TRAINING DATA, DELIVERS WHAT A REPEAT DELIVERS -- r(learnt prediction, run) not worse than r(run A, run B) by more than 0.01 (one-sided sign test on (r - r_rep + 0.01) > 0, p < 0.05)."}


def declare():
    F = json.load(open(FITJ)); have = {json.loads(x)["id"] for x in open(LEDGER) if '"op": "declare"' in x}; commit = gx._git("rev-parse", "HEAD").stdout.strip(); new = []
    if F["code"] != code_sha():
        raise SystemExit("the code changed since the fit")
    with open(LEDGER, "a") as f:
        for E in ENTRIES:
            if "weights" not in F["entries"][E] or F["entries"][E]["queries"] < MIN_UNITS:
                continue
            for k in ("MS", "REP"):
                cid = f"CL10-{E}-{k}"
                if cid not in have:
                    f.write(json.dumps(dict(op="declare", id=cid, at=cbb.now(), code_sha=code_sha(), commit=commit, claim=TEXT[k].format(E=E), weights=F["entries"][E]["weights"], training=F["entries"][E]["training_source"],
                                            controls="VOID unless a unit's runs agree more with each other than with another unit's (p < 0.05) and the learnt prediction with the unit's own perturbation beats the one with another unit's perturbation in the same context (p < 0.05); BH over all CL10 claims; counts if PASS and q < 0.10.",
                                            caveat="second look at these EXAM units (scored once in BR10 for K562 knowledge only); sources, weights and rules fixed on DEV"), sort_keys=True) + "\n"); new.append(cid)
    print(len(new), "declared at", commit, "code", code_sha())


def test():
    head = gx._git("show", "HEAD:rem/atlas/cellbrain_ledger.jsonl").stdout; dec = {}
    for x in head.splitlines():
        if x.strip():
            j = json.loads(x)
            if j["op"] == "declare" and j["id"].startswith("CL10-"):
                dec[j["id"]] = j
    if not dec or any(v["code_sha"] != code_sha() for v in dec.values()):
        raise SystemExit("CL10 claims not declared in HEAD, or the code changed since")
    if any(json.loads(x)["op"] == "result" and json.loads(x)["id"].startswith("CL10-") for x in open(LEDGER)):
        raise SystemExit("already tested")
    GT = gene_tokens(); MOA = drug_moa(); res, desc, per = {}, {}, {}
    for E in ENTRIES:
        Tr, Q, _ = entry_sets(E, GT, MOA); w = np.array(json.load(open(os.path.join(CACHE, f"w_{E}.json")))["weights"]) if os.path.exists(os.path.join(CACHE, f"w_{E}.json")) else None
        U, A, Bv, P, genes = b10.entry_data(E); z = np.load(cbb.layer("PERTURB10_RUNS")[1]); col = z[f"col_{E}"]; keepc = col[col >= 0]
        if w is None:
            continue
        pred = {q["k"]: predict(Tr, w, q)[keepc] for q in Q}; rng = np.random.default_rng(b10.SEED + 7 + sum(map(ord, E)))
        L_ = np.full_like(A, np.nan)
        for k, v in pred.items():
            L_[k] = v
        rows = b10.score(E, "EXAM"); byid = {r["id"]: r for r in rows}; units = U["units"]
        for q in Q:
            r = units[q["k"]]; o = byid[r["id"]]; tg = set(U["targets"][q["k"]]["symbols"]); keep = np.array([g not in tg for g in genes]); a, b = A[q["k"]][keep], Bv[q["k"]][keep]; v = L_[q["k"]][keep]
            o["r_learnt"] = np.nanmean([b10.pr(v, a), b10.pr(v, b)])
            alt = [x for x in Q if x["k"] != q["k"] and x["ctx"] == q["ctx"] and x["tok"] != q["tok"]] or [x for x in Q if x["k"] != q["k"] and x["tok"] != q["tok"]]
            if alt:
                x = alt[int(rng.integers(len(alt)))]; wq = dict(q, tok=x["tok"], k562=x["k562"], brain=x["brain"]); vw = predict(Tr, w, wq)[keepc][keep]
                o["r_learnt_wrong"] = np.nanmean([b10.pr(vw, a), b10.pr(vw, b)])
        per[E] = rows
        desc[E] = dict(units=len(rows), **{k: b10.med(rows, k)[0] for k in ("r_rep", "r_usual", "r_learnt", "r_bank", "r_brain")},
                       by_strength={str(bn): {k: b10.med([r for r in rows if r["bin"] == bn], k)[0] for k in ("r_rep", "r_usual", "r_learnt")} for bn in range(1, 6)})
        for k in ("MS", "REP"):
            cid = f"CL10-{E}-{k}"
            if cid in dec:
                c = b10.claim(rows, "learnt", k); res[cid] = c if c is not None else dict(verdict="NOT RUN (fewer than 10 EXAM units)", n=len(rows))
    run = [c for c in res if "sign_p" in res[c]]; ps = np.array([res[c]["sign_p"] for c in run]); o = np.argsort(ps); q = np.empty_like(ps); prev = 1.0
    for rnk, i in reversed(list(enumerate(o, 1))):
        prev = min(prev, ps[i] * len(ps) / rnk); q[i] = prev
    for c, x in zip(run, q):
        res[c]["bh_q"] = float(x); res[c]["counts"] = bool(res[c]["verdict"] == "PASS" and x < 0.10)
    json.dump(dict(code=code_sha(), at=cbb.now(), claims=res, description=desc, per_unit=per), open(TESTJ, "w"), indent=1, default=float); t = cbb.now()
    cbb.bank().add_many([Fact(f"CLAIM-{c}", "celltype10_test", res[c], t[:10], t, "derived", {"name": "celltype10", "code_sha": code_sha()}, inputs=(cbb.layer("PERTURB10_RUNS")[0].ref,)) for c in res])
    with open(LEDGER, "a") as f:
        for c in sorted(res):
            f.write(json.dumps(dict(op="result", id=c, at=t, code_sha=code_sha(), **res[c]), sort_keys=True, default=float) + "\n")
    for c in sorted(res):
        x = res[c]; print(f"{c:24s} {x['verdict']:18s}" + (f" {x['median']:.3f} vs {x['median_comparison']:.3f} (diff {x['median_difference']:+.3f}, n {x['n']}, q {x['bh_q']:.3g})" if "median" in x else f" n {x.get('n')}"))
    for E, v in desc.items():
        print(E, {k: (round(x, 3) if isinstance(x, float) else x) for k, x in v.items() if k != "by_strength"})


if __name__ == "__main__":
    {"fit": fit, "declare": declare, "test": test}[sys.argv[1]]()

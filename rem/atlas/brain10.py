"""BR10 -- the cellbrain and its memory bank on the 10 CellGemma datasets: do they predict a perturbation in another cell type as well as a
repeat of the experiment does?

Asked by the user: "don't run the cellgemma, we just need data of other 10 cell types that i can give to you and we can run it with brain
and memory bank" (chose: all 10 CellGemma datasets). The data came from the user's Colab run of colab/cellbrain_data10.ipynb (code
5e058f131011c27e; 7 parts of the user's Drive, every checksum matched): 13 entries, up to 150 units each (a unit = one perturbation in one
context), each with its change from control measured in two separate runs (A, B) over the cellbrain's 8,248 response genes.
Layer PERTURB10_RUNS (local, _cache/cgx; build step).

THREE PREDICTIONS per unit, all made without the unit's own measurement:
  BRAIN   the locked whole-cell brain (cellfluid.py's 23 leave-one-chromosome-out 'whole' blocks, checked against their locks): the K562
          response to switching off the target gene, from the fold that never saw the gene's chromosome; only for targets among its
          3,740 K562 knockdowns. Drugs: the mean over the drug's target genes. Combinations: the mean over all targets.
  BANK    the memory bank's measured K562 response (XCELL_K562GW, Replogle genome-wide screen, 9,866 knockdowns): the target's own
          K562 knockdown (a separate experiment, in K562 for NADIG_K562 and NORMAN, in another cell type for the rest); drugs: the mean
          over its target genes (targets from the Tahoe and EmeraldBay drug tables and the LINCS compound table, matched by name).
  USUAL   the dataset's average change over its DEV units (the 'usual response').
  Sign: switch-offs +1. Switch-ons (NORMAN) and drugs: the sign that gives the larger DEV median r for BANK (fixed in the trial, then
  declared), the same sign for BRAIN.
SCORE (as the CellGemma test): r = Pearson over the unit's measured genes that the brain predicts, target genes left out;
  r_rep = r(A, B);  r_X = mean of r(X, A), r(X, B).
CLAIMS (EXAM units only: gene targets on even autosomes, drugs and cell types by the declared hash; entries with >= 10 EXAM units that
have the predictor; one-sided sign tests over units; BH over all claims):
  BR10-<ENTRY>-BANK-MS / -BRAIN-MS    the prediction beats the usual response: gain rule (p < 0.05 AND median gain >= +0.01)
  BR10-<ENTRY>-BANK-REP / -BRAIN-REP  the prediction delivers what a repeat delivers: (r_X - r_rep + 0.01) > 0, p < 0.05
  Controls (else VOID): a unit's run A agrees less with another unit's run B than with its own (p < 0.05); the prediction made for the
  unit's own perturbation beats the one made for another unit's perturbation (same context where possible; p < 0.05).
  Cytokines (PARSE, DONG) and patients (TISCH): the brain has no way in yet -- described only (repeat and usual response), no claim.
CAVEATS: the brain and the bank know K562 only; HepG2, Jurkat, RPE1, H1, A549, MCF7, the Tahoe / EmeraldBay lines and the L1000 lines
are new cell types to them. EmeraldBay and Dong repeats are halves of one sample.
Run: python3 -I rem/atlas/brain10.py build | trial | declare | test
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


fx = _load("cellfluid"); cl = fx.cl; nl = fx.nl; cbb, gx, Fact = nl.cbb, nl.gx, nl.Fact
LEDGER = nl.LEDGER
SRC = os.path.join(HERE, "_cache", "cgx"); META = os.path.join(HERE, "_cache", "cg10_meta"); CACHE = os.path.join(cbb.HOME, "brain10"); OUT = R("outputs", "brain10")
BUNDLE = R("colab", "cellgemma", "bundlex.json"); TRIALJ, TESTJ, BUILDJ = (os.path.join(OUT, f) for f in ("br10_trial.json", "br10_tests.json", "br10_build.json"))
ENTRIES = ["NADIG_K562", "NADIG_HEPG2", "NADIG_JURKAT", "NADIG_RPE1", "VCC", "NORMAN", "SCIPLEX", "L1000", "TAHOE", "EMERALDBAY", "PARSE", "TISCH", "DONG"]
GENE = {"NADIG_K562", "NADIG_HEPG2", "NADIG_JURKAT", "NADIG_RPE1", "VCC", "NORMAN"}; DRUG = {"SCIPLEX", "L1000", "TAHOE", "EMERALDBAY"}; NONE = {"PARSE", "TISCH", "DONG"}
SEED = 20261203; MIN_UNITS = 10
LAYERS = ["XCELL_K562GW", "CELLRESP2_K562"] + list(fx.LAYERS)


def drug_key(n):
    return re.sub(r"[^a-z0-9]", "", str(n).lower())


def code_sha():
    h = hashlib.sha256()
    for f in ("brain10.py", "cellfluid.py", "celllearn.py"):
        h.update(open(os.path.join(HERE, f), "rb").read())
    for f in (BUNDLE, os.path.join(SRC, "manifest.json"), fx.LOCKJ):
        h.update(open(f, "rb").read())
    return h.hexdigest()[:16]


# ---------------------------------------------------------------- build: layer, targets, the bank's and the brain's predictions
def targets_tables():
    import pandas as pd
    T = {}
    def add(name, tg):
        tg = [t.strip().upper() for t in re.split(r"[,|;]", str(tg)) if t.strip() and t.strip().lower() not in ("nan", "none", "")]
        if tg:
            for k in {drug_key(name), drug_key(str(name).split("(")[0])}:
                T.setdefault(k, tg)
    d = pd.read_parquet(os.path.join(META, "tahoe_drug.parquet"))
    for n, t in zip(d.drug.str.strip(), d.targets):
        add(n, t)
    e = pd.read_parquet(os.path.join(META, "emerald_drug.parquet"))
    for n, t in zip(e.drug.str.strip(), e.targets):
        add(n, t)
    c = pd.read_csv(os.path.join(META, "l1000_compoundinfo_beta.txt"), sep="\t", dtype=str, keep_default_na=False); byid = {}
    for pid, n, t in zip(c.pert_id, c.cmap_name, c.target):
        if t.strip():
            byid.setdefault(pid, []).append(t.strip().upper()); add(n, t)
    return T, {k: sorted(set(v)) for k, v in byid.items()}


def unit_targets(E, r, T, byid):
    s = r["spec"]
    if s["kind"] in ("knockdown", "activation"):
        return [g.upper() for g in s["genes"]]
    if s["kind"] != "drug":
        return []
    out = []
    for d in s["drugs"]:
        if E == "L1000":
            out += byid.get(r["pert"].rsplit("@", 1)[0], [])
        else:
            n = d["name"]; out += T.get(drug_key(n)) or T.get(drug_key(str(n).split("(")[0])) or []
    return sorted(set(out))


def brain_folds():
    """the 23 locked 'whole' blocks of cellfluid.py (each checked against its lock), by chromosome."""
    L = json.load(open(fx.LOCKJ))["folds"]; M = {}
    for c in fx.ALLCH:
        if hashlib.sha256(open(fx.fold_path(c), "rb").read()).hexdigest()[:16] != L[c]["sha"]:
            raise RuntimeError(f"cellfluid fold {c}: the locked file changed")
        z = np.load(fx.fold_path(c)); m = dict(blk=json.loads(str(z["whole.blk"])), tide=z["whole.tide"], V=z["whole.V"], PT=z["whole.PT"], T=z["T"])
        if fx.sha_blk(m) != L[c]["blocks"]["whole"]:
            raise RuntimeError(f"cellfluid fold {c}: the whole block does not match its lock")
        M[c] = m
    return M


def build():
    t0 = time.time(); os.makedirs(CACHE, exist_ok=True); os.makedirs(OUT, exist_ok=True)
    B = json.load(open(BUNDLE)); al = B["alias"]; hg = cbb.hgnc(); e2s = hg["e2s"]
    Z = np.load(cbb.layer("XCELL_K562GW")[1]); meas = Z["rows"].astype(str); lfc = Z["lfc"]; kcol = {e: j for j, e in enumerate(Z["cols_ens"].astype(str))}
    s2i = {}
    for i, e in enumerate(meas):
        s = str(e2s.get(e, "")).upper()
        if s:
            s2i.setdefault(al.get(s, s), i)
    s2e = {}
    for e, s in e2s.items():
        s2e.setdefault(str(s).upper(), e)
    def ens(sym):
        return s2e.get(sym) or cbb.to_ens(sym) or s2e.get(al.get(sym, sym))
    T, byid = targets_tables(); d = fx.data(); dg = {g: i for i, g in enumerate(d["genes"].astype(str))}; folds = brain_folds(); chrom = d["chrom"].astype(str); memo = {}
    def brain_one(i):
        if i not in memo:
            m = folds[chrom[i]]; memo[i] = (m["tide"] + fx.fluid_run(m["blk"], fx.inputs(d, "whole", np.array([i]), m["T"], m["PT"])) @ m["V"])[0]
        return memo[i]
    lay, info = {}, {}
    for E in ENTRIES:
        U = json.load(open(os.path.join(SRC, f"units_{E}.json"))); z = np.load(os.path.join(SRC, f"units_{E}.npz")); n = len(U["units"]); G = len(meas)
        Pb = np.full((n, G), np.nan, np.float32); Pr = np.full((n, G), np.nan, np.float32); tg_all = []
        for k, r in enumerate(U["units"]):
            tg = unit_targets(E, r, T, byid) if E not in NONE else []; te = [x for x in (ens(t) for t in tg) if x]; tg_all.append(dict(symbols=tg, ensembl=te))
            cols = [kcol[e] for e in te if e in kcol]
            if cols:
                Pb[k] = np.nanmean(lfc[:, cols], 1)
            rows = [dg[e] for e in te if e in dg]
            if rows:
                Pr[k] = np.mean([brain_one(i) for i in rows], 0)
        col = np.array([s2i.get(str(g), -1) for g in z["genes"]])
        lay[f"dA_{E}"] = z["dA"]; lay[f"dB_{E}"] = z["dB"]; lay[f"genes_{E}"] = z["genes"]; lay[f"col_{E}"] = col; lay[f"bank_{E}"] = Pb.astype(np.float16); lay[f"brain_{E}"] = Pr.astype(np.float16)
        for x in ("sep_ess", "sep_gw"):
            if x in z.files:
                lay[f"{x}_{E}"] = z[x]
        lay[f"units_{E}"] = np.array(json.dumps(dict(info=U["info"], units=U["units"], targets=tg_all)))
        info[E] = dict(units=n, genes=int(len(z["genes"])), genes_in_brain_space=int((col >= 0).sum()), with_targets=int(sum(bool(t["symbols"]) for t in tg_all)),
                       bank=int(np.isfinite(Pb[:, 0]).sum()), brain=int(np.isfinite(Pr[:, 0]).sum()), runs=U["info"]["runs"])
        print(E, info[E], flush=True)
    lay["measured"] = meas; path = cbb.save_layer("PERTURB10_RUNS", **lay)
    f = cbb.layer_fact("PERTURB10_RUNS", 1, "perturb10", path, "13 datasets (the 10 CellGemma training sets), up to 150 perturbations each, change measured in two separate runs over the cellbrain's 8,248 response genes; "
                       "plus the memory bank's (K562 measured) and the locked brain's prediction per perturbation", "perturbation x gene, two runs", "log1p-normalised change (counts data) or level-3 / log-normalised change (L1000, TISCH2)",
                       inputs=tuple(cbb.layer(n)[0].ref for n in ("XCELL_K562GW", "CELLRESP2_K562")), tier="reported",
                       extra=dict(source="user's Colab run of colab/cellbrain_data10.ipynb, code 5e058f131011c27e, Drive parts checked by sha256", entries=ENTRIES))
    cbb.bank().add_many([f]); info = dict(built=cbb.now(), layer=os.path.relpath(path, R()), layer_fact=f.ref, entries=info, seconds=round(time.time() - t0))
    json.dump(info, open(BUILDJ, "w"), indent=1); print("layer", info["layer"], f"({info['seconds']} s)")


# ---------------------------------------------------------------- scoring
def pr(a, b):
    ok = np.isfinite(a) & np.isfinite(b)
    if ok.sum() < 10:
        return np.nan
    a, b = a[ok] - a[ok].mean(), b[ok] - b[ok].mean(); d = np.sqrt((a * a).sum() * (b * b).sum()); return float((a * b).sum() / d) if d > 0 else np.nan


def sign_p(diff):
    import math
    d = np.asarray([x for x in diff if np.isfinite(x) and x != 0]); n = len(d); k = int((d > 0).sum())
    return 1.0 if n == 0 else float(sum(math.comb(n, i) for i in range(k, n + 1)) / 2 ** n)


def entry_data(E):
    z = np.load(cbb.layer("PERTURB10_RUNS")[1]); U = json.loads(str(z[f"units_{E}"])); col = z[f"col_{E}"]; keep = col >= 0
    A = z[f"dA_{E}"][:, keep].astype(float); Bv = z[f"dB_{E}"][:, keep].astype(float); c = col[keep]
    P = {"bank": z[f"bank_{E}"][:, c].astype(float), "brain": z[f"brain_{E}"][:, c].astype(float)}; genes = [str(g) for g in z[f"genes_{E}"][keep]]
    return U, A, Bv, P, genes


def score(E, split, signs=None):
    """per unit of `split`: r_rep, r_usual and, where the unit has it, r_bank / r_brain (and for another unit's perturbation: *_wrong), r_mismatch."""
    U, A, Bv, P, genes = entry_data(E); units = U["units"]; rng = np.random.default_rng(SEED + sum(map(ord, E + split)))
    dev = [k for k, r in enumerate(units) if r["split"] == "DEV"]; usual = np.nanmean((A[dev] + Bv[dev]) / 2, 0) if dev else np.zeros(A.shape[1])
    idx = [k for k, r in enumerate(units) if r["split"] == split]; s = signs or {}; rows = []
    for k in idx:
        r = units[k]; tg = set(U["targets"][k]["symbols"]); keep = np.array([g not in tg for g in genes]); a, b = A[k][keep], Bv[k][keep]
        o = dict(id=r["id"], ctx=r["ctx"], bin=r["bin"], strength=r["strength"], r_rep=pr(a, b), r_usual=np.nanmean([pr(usual[keep], a), pr(usual[keep], b)]))
        others = [j for j in idx if j != k]; same = [j for j in others if units[j]["ctx"] == r["ctx"]]
        if others:
            j = (same or others)[int(rng.integers(len(same or others)))]; o["r_mismatch"] = pr(a, Bv[j][keep])
        for name in ("bank", "brain"):
            v = P[name][k]
            if np.isfinite(v).sum() > 10:
                sg = s.get(name, 1.0); o[f"r_{name}"] = np.nanmean([pr(sg * v[keep], a), pr(sg * v[keep], b)])
                alt = [j for j in (same or others) if np.isfinite(P[name][j]).sum() > 10 and set(U["targets"][j]["symbols"]) != tg] or [j for j in others if np.isfinite(P[name][j]).sum() > 10 and set(U["targets"][j]["symbols"]) != tg]
                if alt:
                    j = alt[int(rng.integers(len(alt)))]; o[f"r_{name}_wrong"] = np.nanmean([pr(sg * P[name][j][keep], a), pr(sg * P[name][j][keep], b)])
            if name == "bank":
                o["r_planted"] = np.nanmean([pr(((a + b) / 2), a), pr(((a + b) / 2), b)])                       # pipeline check: the unit's own mean
        rows.append(o)
    return rows


def med(rows, k):
    v = [r[k] for r in rows if k in r and np.isfinite(r[k])]; return (float(np.median(v)), len(v)) if v else (None, 0)


def claim(rows, name, rule):
    R_ = [r for r in rows if f"r_{name}" in r]; real = np.array([r[f"r_{name}"] for r in R_]); comp = np.array([r["r_usual" if rule == "MS" else "r_rep"] for r in R_])
    if len(R_) < MIN_UNITS:
        return None
    d = real - comp; ok = np.isfinite(d); p = sign_p(d[ok]) if rule == "MS" else sign_p(d[ok] + 0.01); passed = bool(p < 0.05 and np.median(d[ok]) >= 0.01) if rule == "MS" else bool(p < 0.05)
    rep = np.array([r.get("r_rep", np.nan) for r in rows]); mm = np.array([r.get("r_mismatch", np.nan) for r in rows]); pn = sign_p((rep - mm)[np.isfinite(rep - mm)])
    w = np.array([r.get(f"r_{name}_wrong", np.nan) for r in R_]); pg = sign_p((real - w)[np.isfinite(real - w)]); c_ok = bool(pn < 0.05 and pg < 0.05)
    return dict(n=int(ok.sum()), median=float(np.nanmedian(real)), median_comparison=float(np.nanmedian(comp)), median_difference=float(np.median(d[ok])), sign_p=p, passed=passed,
                controls=dict(mismatch_below_true_pair_p=pn, right_beats_wrong_p=pg, ok=c_ok), verdict=("PASS" if passed else "FAIL") if c_ok else "VOID (controls)")


# ---------------------------------------------------------------- trial (DEV): coverage, sign choice, controls only
def trial():
    out = dict(code=code_sha(), at=cbb.now(), entries={})
    for E in ENTRIES:
        rows = score(E, "DEV"); signs = {}
        if E in DRUG or E == "NORMAN":
            m, _ = med(rows, "r_bank"); signs = {"bank": -1.0 if (m is not None and m < 0) else 1.0}; signs["brain"] = signs["bank"]; rows = score(E, "DEV", signs)
        rep = np.array([r.get("r_rep", np.nan) for r in rows]); mm = np.array([r.get("r_mismatch", np.nan) for r in rows])
        ctl = dict(units=len(rows), with_bank=med(rows, "r_bank")[1], with_brain=med(rows, "r_brain")[1], mismatch_below_true_pair_p=sign_p((rep - mm)[np.isfinite(rep - mm)]),
                   planted_median_r=med(rows, "r_planted")[0])
        for name in ("bank", "brain"):
            R_ = [r for r in rows if f"r_{name}" in r and f"r_{name}_wrong" in r]
            ctl[f"{name}_right_beats_wrong_p"] = sign_p(np.array([r[f"r_{name}"] - r[f"r_{name}_wrong"] for r in R_])) if R_ else None
        out["entries"][E] = dict(signs=signs or {"bank": 1.0, "brain": 1.0}, controls=ctl, claims_possible=[f"BR10-{E}-{n.upper()}-{k}" for n in ("bank", "brain") for k in ("MS", "REP")
                                                                                                         if E not in NONE and ctl[f"with_{n}"] >= 0])
        print(E, json.dumps(out["entries"][E]["signs"]), json.dumps({k: (round(v, 4) if isinstance(v, float) else v) for k, v in ctl.items()}), flush=True)
    json.dump(out, open(TRIALJ, "w"), indent=1, default=float)


# ---------------------------------------------------------------- declare, test
TEXT = {"MS": "{E}: THE {P} PREDICTION BEATS THE USUAL RESPONSE -- over the EXAM units with a {P} prediction, r({P}, run) minus r(usual response, run): gain rule (one-sided sign test p < 0.05 AND median gain >= +0.01).",
        "REP": "{E}: THE {P} PREDICTION DELIVERS WHAT A REPEAT DELIVERS -- over the EXAM units with a {P} prediction, r({P}, run) not worse than r(run A, run B) by more than 0.01 (one-sided sign test on (r - r_rep + 0.01) > 0, p < 0.05)."}
WHO = {"bank": "MEMORY-BANK (K562 measured)", "brain": "LOCKED BRAIN"}


def _read():
    return [json.loads(x) for x in open(LEDGER)] if os.path.exists(LEDGER) else []


def declare():
    T = json.load(open(TRIALJ)); have = {r["id"] for r in _read() if r["op"] == "declare"}; commit = gx._git("rev-parse", "HEAD").stdout.strip(); new = []
    if T["code"] != code_sha():
        raise SystemExit("the code changed since the trial")
    with open(LEDGER, "a") as f:
        for E in ENTRIES:
            if E in NONE:
                continue
            for name in ("bank", "brain"):
                for k in ("MS", "REP"):
                    cid = f"BR10-{E}-{name.upper()}-{k}"
                    if cid in have:
                        continue
                    f.write(json.dumps(dict(op="declare", id=cid, at=cbb.now(), code_sha=code_sha(), commit=commit, claim=TEXT[k].format(E=E, P=WHO[name]), sign=T["entries"][E]["signs"][name],
                                            controls="VOID unless a unit's run A agrees less with another unit's run B than with its own (p < 0.05) and the prediction for the unit's own perturbation beats one for another unit's (p < 0.05); "
                                                     f"no claim if fewer than {MIN_UNITS} EXAM units have the prediction; BH over all BR10 claims, counts if PASS and q < 0.10.",
                                            caveat="the brain and the bank know K562 only; other cell types are new to them; EmeraldBay and Dong repeats are halves of one sample"), sort_keys=True) + "\n"); new.append(cid)
    print(len(new), "declared at", commit, "code", code_sha())


def test():
    head = gx._git("show", "HEAD:rem/atlas/cellbrain_ledger.jsonl").stdout; dec = {}
    for x in head.splitlines():
        if x.strip():
            j = json.loads(x)
            if j["op"] == "declare" and j["id"].startswith("BR10-"):
                dec[j["id"]] = j
    if not dec or any(v["code_sha"] != code_sha() for v in dec.values()):
        raise SystemExit("BR10 claims not declared in HEAD, or the code changed since")
    if any(r["op"] == "result" and r["id"].startswith("BR10-") for r in _read()):
        raise SystemExit("already tested")
    res, desc, per = {}, {}, {}
    for E in ENTRIES:
        signs = {n: dec[f"BR10-{E}-{n.upper()}-MS"]["sign"] for n in ("bank", "brain")} if E not in NONE else {}
        rows = score(E, "EXAM", signs); per[E] = rows
        desc[E] = dict(units=len(rows), **{k: med(rows, k)[0] for k in ("r_rep", "r_usual", "r_bank", "r_brain", "r_mismatch")}, with_bank=med(rows, "r_bank")[1], with_brain=med(rows, "r_brain")[1],
                       by_strength={str(b): {k: med([r for r in rows if r["bin"] == b], k)[0] for k in ("r_rep", "r_usual", "r_bank", "r_brain")} for b in range(1, 6)})
        if E in NONE:
            continue
        for name in ("bank", "brain"):
            for k in ("MS", "REP"):
                c = claim(rows, name, k); cid = f"BR10-{E}-{name.upper()}-{k}"
                res[cid] = c if c is not None else dict(verdict="NOT RUN (fewer than 10 EXAM units with the prediction)", n=med(rows, f"r_{name}")[1])
    run = [c for c in res if "sign_p" in res[c]]; ps = np.array([res[c]["sign_p"] for c in run]); o = np.argsort(ps); q = np.empty_like(ps); prev = 1.0
    for rnk, i in reversed(list(enumerate(o, 1))):
        prev = min(prev, ps[i] * len(ps) / rnk); q[i] = prev
    for c, x in zip(run, q):
        res[c]["bh_q"] = float(x); res[c]["counts"] = bool(res[c]["verdict"] == "PASS" and x < 0.10)
    json.dump(dict(code=code_sha(), at=cbb.now(), claims=res, description=desc, per_unit=per), open(TESTJ, "w"), indent=1, default=float); t = cbb.now()
    cbb.bank().add_many([Fact(f"CLAIM-{c}", "brain10_test", res[c], t[:10], t, "derived", {"name": "brain10", "code_sha": code_sha()}, inputs=(cbb.layer("PERTURB10_RUNS")[0].ref,)) for c in res])
    with open(LEDGER, "a") as f:
        for c in sorted(res):
            f.write(json.dumps(dict(op="result", id=c, at=t, code_sha=code_sha(), **res[c]), sort_keys=True, default=float) + "\n")
    for c in sorted(res):
        x = res[c]; print(f"{c:30s} {x['verdict']:18s}" + (f" {x['median']:.3f} vs {x['median_comparison']:.3f} (n {x['n']}, q {x['bh_q']:.3g})" if "median" in x else f" n {x.get('n')}"))
    for E, v in desc.items():
        print(E, {k: (round(x, 3) if isinstance(x, float) else x) for k, x in v.items() if k != "by_strength"})


if __name__ == "__main__":
    {"build": build, "trial": trial, "declare": declare, "test": test}[sys.argv[1]]()

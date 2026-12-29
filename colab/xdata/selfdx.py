"""SELFDX -- the AI asks itself why it fails and what would make it better (practice data only; the sealed data stay closed).

Asked by the user: "how about we tell the ai to ask itself why is it failing, or what will be needed to make itself better" ...
"go ahead, build it and give me colab url".

The AI cannot think in words, so it answers by testing itself (plan phase 4 models from the user's Drive, cellbrain_ai/; data from
cellbrain_data/, open files only; colab/xdata/ai1x.py does the data, model and training):
  Q1 WHERE DO I FAIL?          practice switch-offs with signal, by cell type, strength, knockdown, the target's level / essentiality in
                               the cell, how many other cell types measured the same switch-off, and how much the response agrees with
                               the other cell types; and which read-out genes are predicted worst
  Q2 WOULD MORE DATA HELP?     retrain on 25% and 50% of the training data (by gene / drug-line pair) -> learning curve against 100%;
                               a never-seen cell type predicted from 3 vs 5 training cell types (Jurkat)
  Q3 WHAT MISSING INFORMATION  give it, on practice data, what it does not normally have and measure the jump: a few measured switch-offs
     WOULD HELP MOST?          of a never-seen cell type (10 / 50 / 200 / about 1,000), the cell's atlas (right vs wrong vs none), a
                               second screen of the same switch-off in the same cell type (K562: with vs without the other K562 screen)
  Q4 IS MY DESIGN THE LIMIT?   retrain smaller (K 16, 32 / 64 units) and bigger (K 64, 128 / 256 units)
  REPORT                       ranks the fixes by the gain they bring (share of a repeat, the unit of the gate; gate margin 0.05)
Run (Colab, L4):  python3 selfdx.py run --data .../cellbrain_data --models .../cellbrain_ai --out .../cellbrain_ai --bundle ... --mc ...
"""
from __future__ import annotations

import argparse
import gc
import json
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import ai1x as A  # noqa: E402

log = A.log


def load_or_fit(D, X, name, exclude, models_dir, steps, ev):
    import torch
    m = A.Model(D, X, name, exclude); f = os.path.join(models_dir, f"ai1x_{name}.pt")
    if os.path.exists(f):
        try:
            sd = torch.load(f, map_location=X.dev, weights_only=False); m.net.load_state_dict(sd["state"]); m.hist, m.best = sd.get("hist", []), sd.get("best", float("nan"))
            log(f"{name}: loaded from Drive (phase 4)"); return m
        except Exception as e:  # different shapes -> train again
            log(f"{name}: could not load ({str(e)[:120]}); training")
    return m.fit(steps, ev)


def pool(m, extra=None):
    r = m.D.r; p = (r["split"] == 0) & m.use
    if extra is not None:
        p = p | extra
    m.X.set_pool(p)


def by_ds(D, rows):
    """the engine works on rows of ONE dataset at a time: yield (positions, rows) per dataset"""
    rows = np.asarray(rows); ds = D.r["ds"][rows]
    for d in np.unique(ds):
        k = np.nonzero(ds == d)[0]; yield k, rows[k]


def pred(m, rows, zs=False, generic=False, cell_from=None, bs=64):
    t = m.torch; X = m.X; out = np.zeros((len(rows), m.D.G), np.float32); m.net.eval()
    with t.no_grad():
        for k, sub in by_ds(m.D, rows):
            for a in range(0, len(sub), bs):
                b = t.tensor(sub[a:a + bs], device=X.dev); cf = None if cell_from is None else t.full((len(b),), cell_from, device=X.dev, dtype=t.long)
                x = m.inputs(b, zs, None, cf)
                if generic:
                    x["e"] = t.full_like(x["e"], m.generic_e); x["ue"] = [m.generic_e] * len(x["ue"])
                out[k[a:a + bs]] = m.net(x).float().cpu().numpy()
    return out


def src(m, rows, zs=False):
    """sources and flags for rows of any mix of datasets (grouped by dataset)"""
    Sx = np.zeros((len(rows), A.NS, m.D.G), np.float32); F = np.zeros((len(rows), A.NS), np.float32)
    for k, sub in by_ds(m.D, rows):
        Sx[k], F[k] = A.src_np(m, sub, zs)
    return Sx, F


def share(D, P, rows, Y=None, c=None):
    Y = D.Y[rows].astype(np.float32) if Y is None else Y; c = D.r["ceil"][rows] if c is None else c; return A.rowr(P, Y) / c


def drug_units(D):
    r = D.r; ti = D.dsn.index(A.TAHOE); rows = np.nonzero((r["ds"] == ti) & (r["split"] == 2))[0]; units = {}
    for i in rows:
        units.setdefault((r["line"][i], r["drug"][i], float(r["conc"][i])), []).append(i)
    U = [sorted(v, key=lambda i: r["plate"][i])[:2] for v in units.values() if len({r["plate"][i] for i in v}) >= 2]
    if not U:
        return np.zeros(0, int), None, None
    a = np.array([u[0] for u in U]); b = np.array([u[1] for u in U]); yA, yB = D.Y[a].astype(np.float32), D.Y[b].astype(np.float32)
    cu = np.array([A.unit_ceiling(x, y)[0] for x, y in zip(yA, yB)]); Ym = np.where(np.isfinite(yA) & np.isfinite(yB), (yA + yB) / 2, np.nan); k = np.nonzero(cu >= A.MIN_CEIL)[0]
    return a[k], Ym[k], cu[k]


def evaluate(m, sets, rng):
    """AI and hand-built learner on the fixed practice sets, with this model's own training pool"""
    D = m.D; pool(m); W = A.fit_linear(m, rng); out = {}
    for name, (rows, Y, c) in sets.items():
        if len(rows) == 0:
            continue
        S, _ = src(m, rows); lin = np.stack([S[k, 0] + W.get(int(D.r["ds"][i]), np.zeros(A.NS - 1)) @ S[k, 1:] for k, i in enumerate(rows)])
        out[name] = dict(n=int(len(rows)), ai=A.med(share(D, pred(m, rows), rows, Y, c)), learner=A.med(share(D, lin, rows, Y, c)))
    return out


def free(*ms):
    import torch
    for m in ms:
        del m.net
    gc.collect(); torch.cuda.empty_cache() if torch.cuda.is_available() else None


def q1(D, M, rng):
    """where do I fail? practice switch-offs with signal, all six cell types"""
    r = D.r; X = M.X; pool(M); rows = np.nonzero((r["kind"] == 0) & (r["split"] == 2) & (r["ceil"] >= A.MIN_CEIL))[0]
    P = pred(M, rows); Y = D.Y[rows].astype(np.float32); sh = share(D, P, rows, Y); S, _ = src(M, rows)
    agree = A.rowr(S[:, 2], Y - S[:, 0]); inpool = X.inpool.cpu().numpy(); cells_of = {}
    for i in np.nonzero(inpool & (r["kind"] == 0))[0]:
        cells_of.setdefault(r["pert"][i], set()).add(r["cellname"][i])
    nother = np.array([len(cells_of.get(r["pert"][i], set()) - {r["cellname"][i]}) for i in rows])
    cf = r["cfi"][rows]; tg = np.array([D.mi.get(r["tg"][i][0], -1) for i in rows])
    lev = np.array([D.cells[c, g, 0] if g >= 0 and D.cells[c, g, 3] > 0 else np.nan for c, g in zip(cf, tg)])
    dep = np.array([D.cells[c, g, 2] * 2 if g >= 0 and D.cells[c, g, 5] > 0 else np.nan for c, g in zip(cf, tg)])

    def bins(v, edges, labels):
        out = {}
        for lo, hi, lab in zip(edges[:-1], edges[1:], labels):
            k = np.isfinite(v) & (v >= lo) & (v < hi)
            if k.sum() >= 5:
                out[lab] = dict(n=int(k.sum()), ai=A.med(sh[k]), failing=round(float((sh[k] < 0.3).mean()), 3))
        return out
    res = dict(n=int(len(rows)), ai=A.med(sh), failing_share=round(float((sh < 0.3).mean()), 3))
    res["by_cell"] = {c: dict(n=int((r["cellname"][rows] == c).sum()), ai=A.med(sh[r["cellname"][rows] == c])) for c in sorted(set(r["cellname"][rows]))}
    res["by_strength"] = bins(r["ceil"][rows], [0.45, 0.6, 0.75, 0.9, 1.01], ["ceiling 0.45-0.6", "0.6-0.75", "0.75-0.9", "0.9+"])
    res["by_knockdown"] = bins(r["kd"][rows], [0.1, 0.5, 0.75, 0.9, 1.01], ["kd 10-50%", "50-75%", "75-90%", "90%+"])
    res["by_target_level"] = bins(lev, [0, 0.5, 0.8, 0.95, 1.01], ["target low", "mid", "high", "top 5%"])
    res["by_target_essential"] = bins(dep, [-9, -1, -0.5, 9], ["essential (< -1)", "partly (-1..-0.5)", "not essential"])
    res["by_other_cells_measured"] = bins(nother.astype(float), [-0.5, 0.5, 1.5, 2.5, 99], ["0 other cell types", "1", "2", "3+"])
    res["by_agreement_with_other_cells"] = bins(agree, [-1.01, 0.1, 0.3, 0.5, 1.01], ["response unlike other cells (r < 0.1)", "0.1-0.3", "0.3-0.5", "like other cells (> 0.5)"])
    # read-out genes: how well each gene is predicted across the practice switch-offs
    m = np.isfinite(P) & np.isfinite(Y); n = m.sum(0); Pz = np.where(m, P, 0); Yz = np.where(m, Y, 0)
    mp, my = Pz.sum(0) / np.maximum(n, 1), Yz.sum(0) / np.maximum(n, 1); a = np.where(m, P - mp, 0); b = np.where(m, Y - my, 0)
    gr = (a * b).sum(0) / np.sqrt((a * a).sum(0) * (b * b).sum(0) + 1e-12); gv = (b * b).sum(0) / np.maximum(n - 1, 1); ok = n >= 30
    glev = np.nanmean(np.where(D.cells[:, :, 3] > 0, D.cells[:, :, 0], np.nan), 0)
    res["readout_genes_by_level"] = {lab: A.med(gr[ok & (glev >= lo) & (glev < hi)]) for lo, hi, lab in ((0, 0.5, "low"), (0.5, 0.8, "mid"), (0.8, 0.95, "high"), (0.95, 1.01, "top 5%"))}
    top = np.argsort(-np.where(ok, gv, -1))[:500]; worst = top[np.argsort(gr[top])[:15]]
    res["worst_readout_genes"] = [dict(gene=str(D.sym_of.get(D.meas[g], D.meas[g])), r=round(float(gr[g]), 3)) for g in worst]
    return res


def run(a):
    import torch
    t0 = time.time(); dev = "cuda" if torch.cuda.is_available() else "cpu"; trial = a.step == "trial"; os.makedirs(a.out, exist_ok=True); rng = np.random.default_rng(A.SEED + 7)
    steps, ev = (40, 20) if trial else (A.MAX_STEPS, A.EVAL_EVERY)
    D = A.Data(a.data, a.bundle, a.mc, a.work, max_rows=60 if trial else None, depmap=not a.no_depmap); X = A.Engine(D, dev); r = D.r
    B = np.load(a.bundle); D.sym_of = dict(zip(B["measured"].astype(str), B["measured_sym"].astype(str)))
    X.CF = torch.cat([X.CF, torch.zeros_like(X.CF[:1])]); NONE = X.CF.shape[0] - 1                       # an all-unknown atlas
    pk = (r["kind"] == 0) & (r["split"] == 2) & (r["ceil"] >= A.MIN_CEIL); new = np.isin(r["cellname"], ["HCT116", "H1"])
    du = drug_units(D); sets = {"new switch-offs (HCT116, H1)": (np.nonzero(pk & new)[0], None, None), "all practice switch-offs": (np.nonzero(pk)[0], None, None)}
    if len(du[0]):
        sets["drugs"] = du
    R = dict(code=a.code, device=dev, trial=trial)
    # ---- Q1 + Q3 (second screen) with the phase 4 MAIN model
    M = load_or_fit(D, X, "MAIN", None, a.models, steps, ev); R["Q1_where_I_fail"] = q1(D, M, rng); log("Q1", json.dumps(R["Q1_where_I_fail"])[:600])
    R["design"] = {"default (K 32, 64 / 128)": evaluate(M, sets, rng)}; R["data_curve"] = {"100%": R["design"]["default (K 32, 64 / 128)"]}
    k562 = np.nonzero(pk & (r["cellname"] == "K562"))[0]
    if len(k562):
        pool(M); full = A.med(share(D, pred(M, k562), k562)); Qb, Gb = X.Q, X.GWR; X.Q = X.QC
        X.GWR = torch.where(X.cellcode[X.GWR.clamp(min=0)] == X.cellcode[:, None], torch.full_like(X.GWR, -1), X.GWR); hid = A.med(share(D, pred(M, k562), k562)); X.Q, X.GWR = Qb, Gb
        R["second_screen_same_cell"] = dict(n=int(len(k562)), with_other_K562_screen=full, without=hid)
    free(M)
    # ---- Q2: learning curve (fraction of training genes / drug-line pairs)
    for f in (0.25, 0.5):
        m = A.Model(D, X, f"FRAC{int(f * 100)}", None)
        key = np.array([A.H("sdx-frac:" + (r["tg"][i][0] if r["kind"][i] == 0 else r["drug"][i] + "|" + r["line"][i])) % 1000 for i in range(D.N)])
        m.use = key < f * 1000; m.fit(steps, ev); R["data_curve"][f"{int(f * 100)}%"] = evaluate(m, sets, rng); log("curve", f, R["data_curve"][f"{int(f * 100)}%"]); free(m)
    # ---- Q2 (cell types) + Q3 (few measured switch-offs, atlas) with never-seen Jurkat
    NJ = load_or_fit(D, X, "NEW-Jurkat", "Jurkat", a.models, steps, ev)
    jr = np.nonzero((r["cellname"] == "Jurkat") & (r["split"] == 0))[0]; half = np.array([A.H("sdx-shot:" + r["tg"][i][0]) % 2 for i in jr])
    shots_all, evalr = jr[half == 0], jr[(half == 1) & (r["ceil"][jr] >= A.MIN_CEIL)]
    if len(evalr) > 800:
        evalr = np.sort(rng.choice(evalr, 800, replace=False))
    fs = {}
    if len(evalr) >= 5:
        pool(NJ); car = A.carry_np(NJ, evalr); S0, _ = A.src_np(NJ, evalr, zs=True)
        fs["0 (never seen)"] = dict(ai=A.med(share(D, pred(NJ, evalr, zs=True), evalr)), carry_over=A.med(share(D, np.where(np.isfinite(car), car, S0[:, 0]), evalr)))
        wc = D.cfn.index("cell:" + A.NEW["Jurkat"]); R["atlas_value_Jurkat"] = dict(n=int(len(evalr)), right=fs["0 (never seen)"]["ai"], wrong=A.med(share(D, pred(NJ, evalr, zs=True, cell_from=wc), evalr)),
                                                                                    none=A.med(share(D, pred(NJ, evalr, zs=True, cell_from=NONE), evalr)))
        for k in (10, 50, 200, len(shots_all)):
            if k > len(shots_all) or k == 0:
                continue
            sh_k = np.zeros(D.N, bool); sh_k[rng.choice(shots_all, k, replace=False)] = True; pool(NJ, sh_k); S, _ = A.src_np(NJ, evalr)
            fs[str(k) if k < len(shots_all) else f"{k} (about all)"] = dict(ai=A.med(share(D, pred(NJ, evalr, generic=True), evalr)), cell_average_alone=A.med(share(D, S[:, 0], evalr)))
            log("few-shot", k, fs)
        R["few_measured_switch_offs_Jurkat"] = dict(n_eval=int(len(evalr)), by_shots=fs)
    m3 = A.Model(D, X, "NEW-Jurkat-3cells", "Jurkat"); m3.use = ~np.isin(r["cellname"], ["Jurkat", "HCT116", "H1"]); m3.fit(steps, ev)
    if len(evalr) >= 5:
        pool(m3); R["cell_types_curve_Jurkat"] = {"3 training cell types (K562, RPE1, HepG2)": A.med(share(D, pred(m3, evalr, zs=True), evalr)),
                                                  "5 training cell types": fs.get("0 (never seen)", {}).get("ai")}
    free(m3, NJ)
    NH = load_or_fit(D, X, "NEW-HCT116", "HCT116", a.models, steps, ev); hr = np.nonzero((r["cellname"] == "HCT116") & (r["split"] == 0) & (r["ceil"] >= A.MIN_CEIL))[0]
    if len(hr) > 800:
        hr = np.sort(rng.choice(hr, 800, replace=False))
    if len(hr) >= 5:
        pool(NH); wc = D.cfn.index("cell:" + A.NEW["HCT116"]); R["atlas_value_HCT116"] = dict(n=int(len(hr)), right=A.med(share(D, pred(NH, hr, zs=True), hr)),
                                                                                                wrong=A.med(share(D, pred(NH, hr, zs=True, cell_from=wc), hr)), none=A.med(share(D, pred(NH, hr, zs=True, cell_from=NONE), hr)))
    free(NH)
    # ---- Q4: design size
    keep = (A.K, A.HG, A.HP)
    for lab, (k, hg, hp) in (("smaller (K 16, 32 / 64)", (16, 32, 64)), ("bigger (K 64, 128 / 256)", (64, 128, 256))):
        A.K, A.HG, A.HP = k, hg, hp; m = A.Model(D, X, "SIZE-" + lab.split()[0], None); m.fit(steps, ev); R["design"][lab] = evaluate(m, sets, rng); log("design", lab, R["design"][lab]); free(m)
    A.K, A.HG, A.HP = keep
    R["report"] = report(R); R["seconds"] = round(time.time() - t0)
    f = os.path.join(a.out, "selfdx.json" if not trial else "selfdx_trial.json"); json.dump(R, open(f, "w"), indent=1, default=float)
    print("\n" + "\n".join(R["report"])); print("\nsaved:", f); return R


def report(R):
    """the AI's answer, in words, from its own tests"""
    L, fixes = ["WHY I FAIL AND WHAT WOULD MAKE ME BETTER (practice data; share of a repeat; the gate asked for +0.05)"], []
    q = R.get("Q1_where_I_fail", {})
    if q:
        L.append(f"Where I fail: median {q['ai']} of a repeat on {q['n']} practice switch-offs; {round(100 * q['failing_share'])}% below 0.3.")
        for key, lab in (("by_cell", "by cell type"), ("by_agreement_with_other_cells", "by how much the response agrees with other cell types"),
                         ("by_other_cells_measured", "by how many other cell types measured the same switch-off"), ("by_strength", "by strength"),
                         ("by_target_essential", "by how essential the gene is"), ("by_target_level", "by the gene's level")):
            v = q.get(key, {})
            if v:
                L.append(f"  {lab}: " + ", ".join(f"{k} {x['ai']} (n {x['n']})" if "ai" in x else f"{k} {x}" for k, x in v.items()))
        if q.get("worst_readout_genes"):
            L.append("  read-out genes I predict worst: " + ", ".join(g["gene"] for g in q["worst_readout_genes"][:10]))
    dc = R.get("data_curve", {}); key = "new switch-offs (HCT116, H1)"
    try:
        c = [dc[p][key]["ai"] for p in ("25%", "50%", "100%")]; L.append(f"More of the same data: 25% -> {c[0]}, 50% -> {c[1]}, 100% -> {c[2]} (new switch-offs)."); fixes.append(("double the data of the same kind", c[2] - c[1]))
    except (KeyError, TypeError):
        pass
    ct = R.get("cell_types_curve_Jurkat", {})
    if ct and None not in ct.values():
        v = list(ct.values()); L.append(f"More cell types (never-seen Jurkat): 3 cell types -> {v[0]}, 5 -> {v[1]}."); fixes.append(("two more training cell types", v[1] - v[0]))
    fs = R.get("few_measured_switch_offs_Jurkat", {}).get("by_shots", {})
    if fs:
        base = fs.get("0 (never seen)", {}).get("ai"); L.append("A few measured switch-offs in the new cell type: " + ", ".join(f"{k}: {v['ai']}" for k, v in fs.items()))
        for k, v in fs.items():
            if k != "0 (never seen)" and base is not None and v.get("ai") is not None:
                fixes.append((f"measure {k.split()[0]} switch-offs in each new cell type", v["ai"] - base))
    for c in ("Jurkat", "HCT116"):
        av = R.get(f"atlas_value_{c}")
        if av and None not in (av["right"], av["none"]):
            L.append(f"The cell's atlas ({c}): right {av['right']}, wrong {av['wrong']}, none {av['none']}."); fixes.append((f"the atlas we have ({c}, right vs none)", av["right"] - av["none"]))
    ss = R.get("second_screen_same_cell")
    if ss and None not in (ss["with_other_K562_screen"], ss["without"]):
        L.append(f"A second screen of the same switch-off in the same cell type (K562): with {ss['with_other_K562_screen']}, without {ss['without']}.")
        fixes.append(("a second screen in the same cell type", ss["with_other_K562_screen"] - ss["without"]))
    ds = R.get("design", {})
    for lab in ("smaller (K 16, 32 / 64)", "bigger (K 64, 128 / 256)"):
        try:
            d = ds[lab][key]["ai"] - ds["default (K 32, 64 / 128)"][key]["ai"]; L.append(f"Design {lab}: {d:+.3f} on new switch-offs."); fixes.append((f"a {lab.split()[0]} network", d))
        except (KeyError, TypeError):
            pass
    fixes = sorted([(n, round(v, 3)) for n, v in fixes if v is not None and np.isfinite(v)], key=lambda x: -x[1])
    L.append("WHAT WOULD HELP ME MOST (measured gain, best first):")
    L += [f"  {i + 1}. {n}: {v:+.3f}" + ("  <- more than the gate's 0.05" if v >= A.GAIN else "") for i, n_v in enumerate(fixes) for n, v in [n_v]]
    return L


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("step", choices=["run", "trial"]); ap.add_argument("--data", required=True); ap.add_argument("--models", required=True)
    ap.add_argument("--out", required=True); ap.add_argument("--bundle", required=True); ap.add_argument("--mc", required=True); ap.add_argument("--work", default="/content/ai1x_work")
    ap.add_argument("--code", default=""); ap.add_argument("--no-depmap", action="store_true"); run(ap.parse_args())


if __name__ == "__main__":
    main()

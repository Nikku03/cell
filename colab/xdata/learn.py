"""LEARN -- aim, cycle 3: the AI learns from a few measurements of a new cell type instead of only looking them up.

Chosen by the user after KNOW-RESULT-1 ("Learn from measurements"). So far (AIM-RESULT-1) the AI that was given 50 measured switch-offs
of a never-seen cell type only LOOKED THEM UP (they became evidence), and a simple method did as well. Here it STUDIES them.

GIVEN   a cell type the AI never saw (its screen left out of training) and the 50 switch-offs the AI asked for (aim.choose), taken from
        the held-out screen. Scored on the cell type's other switch-offs with a clear signal (up to 800; the 50 and a random 50 excluded).
THREE WAYS TO LEARN FROM THE 50
  correct   the AI predicts each of the 50 from the other 49 (it never trained on them, so these errors are honest), then learns, for
            every read-out gene, how its error depends on the kind of switch-off: a ridge regression from the AI's own summary of the
            switch-off (32 numbers) to the error of each of the 8,248 genes. Its strength is chosen by leave-one-out over the 50; if no
            strength beats "no correction" by 0.002, nothing is corrected.
  study     the AI continues its training with the 50 as a new screen of their own (its screen vector starts as the generic one):
            scope "embedding" (only that screen's 8 numbers move; every batch is the 50) or "all" (every weight moves; half the batches
            are the 50, half the old training data so nothing is forgotten), learning rates {0.02} / {0.0002, 0.0005, 0.001}, 50 to 400 steps
  both      study, then correct -- the honest errors now come from four rounds of studying three quarters of the 50 and predicting
            the fourth quarter
WHICH WAY IS CHOSEN, WITHOUT TOUCHING THE TEST  two other cell types play "never seen" first (RPE1, HepG2: the AI is retrained without
        each). There: the study setting (scope, rate, steps) with the best score, then the best of {correct, study, both}. The choice
        is frozen and applied to HCT116 and Jurkat (phase 4 models, loaded unchanged).
PRACTICE GATE, written first (ledger LEARN-1; share = r / ceiling, ceiling >= 0.45; PASS = median paired gain >= +0.05, one-sided sign
  test p < 0.05):
    L-SHOT  never-seen HCT116 + Jurkat with the AI's 50 measured: the AI that learnt from them vs the best of {the AI that only looks
            them up, the AI with nothing measured, carry-over, the average of the 50, that average + the same switch-off elsewhere,
            hand-built learner with borrowed weights, hand-built learner FITTED on the 50}
  Information: each way of learning, each cell type, 200 measured switch-offs instead of 50, the two try-out cell types.
  Practice data only; the sealed final-test data stay closed.
Run (Colab, L4):  python3 learn.py run --data .../cellbrain_data --models .../cellbrain_ai --out .../cellbrain_ai --bundle ... --mc ...
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import ai1x as A  # noqa: E402
import selfdx as S  # noqa: E402
import aim as AIM  # noqa: E402

log = A.log
DEV = {"RPE1": "K562", "HepG2": "Jurkat"}                    # the try-out cell types (-> the cell whose atlas is not used; kept for symmetry with A.NEW)
NSHOT, NMORE = 50, 200
MARKS = (50, 100, 200, 400)
GRID = [("embedding", 0.02), ("all", 2e-4), ("all", 5e-4), ("all", 1e-3)]
MIX, LAMS, MIN_GAIN, FOLDS = 0.5, (0.01, 0.03, 0.1, 0.3, 1.0, 3.0), 0.002, 4
SIMPLE = ["lookup", "nothing_measured", "carry", "average_of_shots", "average_plus_elsewhere", "learner_borrowed", "learner_fitted"]


def shots_for(D, grid, cell, n):
    """the n switch-offs the AI asks for, a random n, and the rows to score -- as in aim.fewshot (same order of random draws)"""
    r = D.r; rng = np.random.default_rng(A.SEED + 31 + len(cell)); rows = np.nonzero((r["cellname"] == cell) & (r["kind"] == 0) & (r["split"] == 0))[0]; gof = np.array([grid.gi[r["tg"][i][0]] for i in rows])
    cg, cand = AIM.choose(grid, grid.ci[cell], sorted(set(gof.tolist())), n)
    if len(cand) < 3 * n:
        return None
    rg = rng.choice(np.setdiff1d(cand, cg), n, replace=False); ev = rows[(r["ceil"][rows] >= A.MIN_CEIL) & ~np.isin(gof, np.concatenate([cg, rg]))]
    if len(ev) > 800:
        ev = np.sort(rng.choice(ev, 800, replace=False))
    return (rows[np.isin(gof, cg)], ev) if len(ev) >= 5 else None


def pp(m, rows, generic=False):
    """predictions and the AI's own 32-number summary of each switch-off (what its switch-off side passes on), rows of any datasets"""
    t = m.torch; X = m.X; P = np.zeros((len(rows), m.D.G), np.float32); F = np.zeros((len(rows), A.K), np.float32); cap = {}; h = m.net.ph.register_forward_hook(lambda mod, i, o: cap.__setitem__("o", o)); m.net.eval()
    with t.no_grad():
        for k, sub in S.by_ds(m.D, rows):
            for a in range(0, len(sub), 64):
                b = t.tensor(sub[a:a + 64], device=X.dev); x = m.inputs(b, False)
                if generic:
                    x["e"] = t.full_like(x["e"], m.generic_e); x["ue"] = [m.generic_e] * len(x["ue"])
                P[k[a:a + 64]] = m.net(x).float().cpu().numpy(); F[k[a:a + 64]] = cap["o"][:, :A.K].float().cpu().numpy()
    h.remove(); return P, F


def pool_with(m, shots):
    mask = np.zeros(m.D.N, bool); mask[shots] = True; S.pool(m, mask)


def correction(P, F, Y, w):
    """learn from honest errors on the measured switch-offs: error of every read-out gene ~ the switch-off's summary (ridge, strength by
    leave-one-out over the switch-offs). Returns a function (P, F) -> corrected prediction, and what was chosen."""
    mk = np.isfinite(Y); Y0 = np.where(mk, Y, 0.0); wc = w[:, None]; c = float((wc * mk * P * Y0).sum() / max(float((wc * mk * P * P).sum()), 1e-12)); c = c if c > 0 else 1.0
    R_ = np.where(mk, Y0 - c * P, 0.0); mu, sd = F.mean(0), F.std(0) + 1e-6; X = np.concatenate([np.ones((len(F), 1), np.float32), (F - mu) / sd], 1).astype(np.float64); sw = np.sqrt(w)[:, None]; Xt, Rt = X * sw, R_ * sw; n = len(F)
    score = lambda Q: float(np.nansum(w * A.rowr(Q, Y)) / np.sum(w[np.isfinite(A.rowr(Q, Y))])); base = score(c * P); best = (base, None, None)
    for lam in LAMS:
        Gi = np.linalg.inv(Xt.T @ Xt + lam * n * np.eye(X.shape[1])); H = Xt @ Gi @ Xt.T; h = np.clip(np.diag(H), 0, 0.999)[:, None]; fit = H @ Rt; loo = (fit - h * Rt) / (1 - h)       # each switch-off corrected by a fit that never saw it
        s = score(c * P + loo / sw)
        if s > best[0]:
            best = (s, lam, Gi @ Xt.T @ Rt)
    info = dict(scale=round(c, 3), leave_one_out_without=round(base, 4), leave_one_out_with=round(best[0], 4), strength=best[1])
    if best[1] is None or best[0] - base < MIN_GAIN:
        info["used"] = False; return (lambda P_, F_: P_), info
    B = best[2].astype(np.float32); info["used"] = True
    return (lambda P_, F_: c * P_ + np.concatenate([np.ones((len(F_), 1), np.float32), (F_ - mu) / sd], 1).astype(np.float32) @ B), info


def study(m, shots, steps, scope, lr, rng, marks=(), on_mark=None):
    """continue training with the measured switch-offs as a screen of their own (leave-one-out evidence, as in all training)"""
    t = m.torch; D, X = m.D, m.X; r = D.r; net = m.net; d0 = int(r["ds"][shots[0]]); pool_with(m, shots)
    with t.no_grad():
        net.demb.weight[d0] = net.demb.weight[m.generic_e]
    params = [net.demb.weight] if scope == "embedding" else list(net.parameters()); opt = t.optim.AdamW(params, lr=lr, weight_decay=0.0 if scope == "embedding" else 1e-4)
    tr = {d: np.nonzero((r["ds"] == d) & (r["split"] == 0) & m.use & (r["R"] > 0))[0] for d in range(len(D.dsn))}; tr = {d: v for d, v in tr.items() if len(v) >= 8}; dss = list(tr); pd_ = np.array([np.sqrt(len(v)) for v in tr.values()]); pd_ /= pd_.sum()
    for step in range(1, steps + 1):
        net.train()
        if scope == "embedding" or rng.random() < MIX:
            rows = rng.choice(shots, min(A.BATCH, len(shots)), replace=False); zs = False
        else:
            d = dss[rng.choice(len(dss), p=pd_)]; rows = rng.choice(tr[d], min(A.BATCH, len(tr[d])), replace=False); zs = D.dsn[d] != A.TAHOE and rng.random() < A.ZS_SHARE
        b = t.tensor(rows, device=X.dev); yh = net(m.inputs(b, zs)); y = X.Y[b].float(); w = X.R[b].clamp(0.05, 1.0); loss = ((1 - A.pearson(t, yh, y)) * w).sum() / w.sum(); opt.zero_grad(); loss.backward()
        if scope == "embedding":
            g = net.demb.weight.grad; keep = t.zeros_like(g); keep[d0] = g[d0]; net.demb.weight.grad = keep
        t.nn.utils.clip_grad_norm_(params, 1.0); opt.step()
        if step in marks and on_mark:
            on_mark(step)


def snapshot(m):
    return {k: v.detach().clone() for k, v in m.net.state_dict().items()}


class Cell:
    """one never-seen cell type with its measured switch-offs: everything the AI and the simple methods can do with them"""

    def __init__(self, D, X, grid, m, cell, n, rng, wavg):
        self.D, self.X, self.m, self.cell, self.rng = D, X, m, cell, rng; r = D.r; sv = shots_for(D, grid, cell, n); assert sv is not None, f"{cell}: too few candidate switch-offs"
        self.shots, self.ev = sv; self.base = snapshot(m); self.Ys = D.Y[self.shots].astype(np.float32); self.ws = np.clip(r["R"][self.shots], 0.05, 1.0).astype(np.float32); self.sh = {}; self.genes = [str(r["tg"][i][0]) for i in self.shots]
        S.pool(m); car = A.carry_np(m, self.ev); S0, _ = S.src(m, self.ev, zs=True); self.sh["nothing_measured"] = S.share(D, S.pred(m, self.ev, zs=True), self.ev); self.sh["carry"] = S.share(D, np.where(np.isfinite(car), car, S0[:, 0]), self.ev); del S0
        pool_with(m, self.shots); Sx, _ = S.src(m, self.ev); Ss, _ = S.src(m, self.shots); self.sh["average_of_shots"] = S.share(D, Sx[:, 0], self.ev); self.sh["average_plus_elsewhere"] = S.share(D, Sx[:, 0] + Sx[:, 2], self.ev)
        self.sh["learner_borrowed"] = S.share(D, Sx[:, 0] + np.einsum("s,bsg->bg", wavg, Sx[:, 1:]), self.ev); mk = np.isfinite(self.Ys); T = np.where(mk, self.Ys - Ss[:, 0], 0.0); Z = Ss[:, 1:] * mk[:, None, :]
        Am = np.einsum("bsg,btg->st", Z, Z); wf = np.linalg.solve(Am + 1e-3 * np.eye(A.NS - 1) * max(np.trace(Am), 1e-6) / (A.NS - 1), np.einsum("bsg,bg->s", Z, T)); self.sh["learner_fitted"] = S.share(D, Sx[:, 0] + np.einsum("s,bsg->bg", wf, Sx[:, 1:]), self.ev); del Sx, Ss
        self.Pe, self.Fe = pp(m, self.ev, generic=True); self.Ps, self.Fs = pp(m, self.shots, generic=True); self.sh["lookup"] = S.share(D, self.Pe, self.ev)       # look-up: the 50 are evidence only

    def reset(self):
        self.m.net.load_state_dict(self.base); pool_with(self.m, self.shots)

    def correct(self):
        f, info = correction(self.Ps, self.Fs, self.Ys, self.ws); self.sh["correct"] = S.share(self.D, f(self.Pe, self.Fe), self.ev); return info

    def curve(self, scope, lr):
        """study once, score the other switch-offs at each mark"""
        self.reset(); out = {}; study(self.m, self.shots, max(MARKS), scope, lr, np.random.default_rng(A.SEED + 77), MARKS, lambda s_: out.__setitem__(s_, A.med(S.share(self.D, pp(self.m, self.ev)[0], self.ev)))); self.reset(); return out

    def learn(self, scope, lr, steps, both=True):
        """study on all measured switch-offs; and study + correct, with honest errors from FOLDS rounds of studying part and predicting the rest"""
        self.reset(); study(self.m, self.shots, steps, scope, lr, np.random.default_rng(A.SEED + 77)); Pe, _ = pp(self.m, self.ev); self.sh["study"] = S.share(self.D, Pe, self.ev); info = None
        if both:
            order = np.random.default_rng(A.SEED + 78).permutation(len(self.shots)); Po = np.zeros_like(self.Ps)
            for k in range(FOLDS):
                te = order[k::FOLDS]; trn = np.setdiff1d(order, te); self.m.net.load_state_dict(self.base); study(self.m, self.shots[trn], steps, scope, lr, np.random.default_rng(A.SEED + 79 + k)); Po[te] = pp(self.m, self.shots[te])[0]
            f, info = correction(Po, self.Fs, self.Ys, self.ws); self.sh["both"] = S.share(self.D, f(Pe, self.Fe), self.ev)
        self.reset(); return info

    def med(self):
        return {k: A.med(v) for k, v in self.sh.items()}


def run(a):
    import torch
    t0 = time.time(); trial = a.step == "trial"; os.makedirs(a.out, exist_ok=True); rng = np.random.default_rng(A.SEED + 61); dev = "cuda" if torch.cuda.is_available() else "cpu"
    steps, ev_ = (a.steps or 40, (a.steps or 40) // 2) if trial else (A.MAX_STEPS, A.EVAL_EVERY); n1, n2 = (10, 20) if trial else (NSHOT, NMORE); global MARKS
    if trial:
        MARKS = (10, 20)
    D = A.Data(a.data, a.bundle, a.mc, a.work, max_rows=(a.max_rows or 60) if trial else None, depmap=not a.no_depmap); X = A.Engine(D, dev); grid = AIM.Grid(D, a.data, a.bundle)
    kd_screens = [d for d, n in enumerate(D.dsn) if n != A.TAHOE]; R = dict(code=a.code, device=dev, trial=trial, shots=n1, fit={})

    def model(cell, phase4):
        if phase4:
            m = S.load_or_fit(D, X, f"NEW-{cell}", cell, a.models, steps, ev_)
        else:
            m = A.Model(D, X, f"NEW-{cell}", cell).fit(steps, ev_); R["fit"][f"NEW-{cell}"] = dict(best_val=round(m.best, 4), steps=m.hist[-1]["step"] if m.hist else 0)
        S.pool(m); W = A.fit_linear(m, rng, only=kd_screens); return m, (np.mean(list(W.values()), 0) if W else np.zeros(A.NS - 1))
    # ---- which way of learning? decided on two try-out cell types
    dev_cells, curves = {}, {}
    for cell in DEV:
        m, wavg = model(cell, False); C = Cell(D, X, grid, m, cell, n1, rng, wavg); ci = C.correct(); curves[cell] = {f"{sc} {lr}": C.curve(sc, lr) for sc, lr in GRID}; dev_cells[cell] = (C, ci); log(cell, "lookup", A.med(C.sh["lookup"]), "correct", A.med(C.sh["correct"]), json.dumps(curves[cell]))
    mean = lambda f: float(np.mean([f(c) for c in DEV])); sc, lr, T = max(((sc, lr, T) for sc, lr in GRID for T in MARKS), key=lambda x: mean(lambda c: curves[c][f"{x[0]} {x[1]}"][x[2]] or -9))
    R["tryout"] = dict(cells=list(DEV), study_curves=curves, study_setting=dict(scope=sc, rate=lr, steps=T), by_cell={})
    for cell, (C, ci) in dev_cells.items():
        bi = C.learn(sc, lr, T); R["tryout"]["by_cell"][cell] = dict(n=int(len(C.ev)), share=C.med(), correction=ci, correction_after_study=bi); S.free(C.m)
    ways = {w: round(mean(lambda c: R["tryout"]["by_cell"][c]["share"][w]), 4) for w in ("correct", "study", "both")}; way = max(ways, key=ways.get); R["tryout"].update(ways=ways, lookup=round(mean(lambda c: R["tryout"]["by_cell"][c]["share"]["lookup"]), 4), chosen=way)
    log("try-out", json.dumps(dict(setting=R["tryout"]["study_setting"], ways=ways, lookup=R["tryout"]["lookup"], chosen=way))); del dev_cells
    # ---- the test: HCT116 and Jurkat, phase 4 models
    R["screens"], R["gates"], R["asked"], parts, more = {}, {}, {}, [], []
    for cell in A.NEW:
        m, wavg = model(cell, True); C = Cell(D, X, grid, m, cell, n1, rng, wavg); ci = C.correct(); bi = C.learn(sc, lr, T); d = dict(C.sh, ai=C.sh[way]); parts.append((C.ev, d)); R["asked"][cell] = C.genes
        R["screens"][f"never-seen {cell}, the AI's {n1} measured"] = dict(n=int(len(C.ev)), share={k: A.med(v) for k, v in d.items()}, correction=ci, correction_after_study=bi); R["gates"][f"info-L-SHOT-{cell}"] = A.gate([(C.ev, d)], SIMPLE, [])
        try:                                                              # information: more measurements
            C2 = Cell(D, X, grid, m, cell, n2, rng, wavg); C2.correct(); C2.learn(sc, lr, T, both=way == "both"); d2 = dict(C2.sh, ai=C2.sh[way]); more.append((C2.ev, d2))
            R["screens"][f"never-seen {cell}, the AI's {n2} measured"] = dict(n=int(len(C2.ev)), share={k: A.med(v) for k, v in d2.items()})
        except AssertionError as e:
            log(str(e))
        S.free(m)
    R["gates"]["L-SHOT"] = A.gate(parts, SIMPLE, [])
    for w in ("correct", "study", "both"):
        R["gates"][f"info-{w}-vs-lookup"] = A.gate([(e, dict(d, ai=d[w])) for e, d in parts], ["lookup"], [])
    if more:
        R["gates"][f"info-L-SHOT-{n2}-measured"] = A.gate(more, SIMPLE, [])
    R["seconds"] = round(time.time() - t0); R["report"] = report(R); f = os.path.join(a.out, "learn.json" if not trial else "learn_trial.json"); json.dump(R, open(f, "w"), indent=1, default=float)
    lf = os.path.join(a.out, "aim_logbook.json"); book = json.load(open(lf)) if os.path.exists(lf) else []
    book.append(dict(cycle=len(book) + 1, at=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), code=a.code, trial=trial, what="learning from a few measurements", tryout=R["tryout"], gates={k: g.get("verdict") for k, g in R["gates"].items() if k == "L-SHOT"},
                     screens=R["screens"])); json.dump(book, open(lf, "w"), indent=1, default=float)
    print("\n" + "\n".join(R["report"])); print("\nsaved:", f, "| logbook:", lf); return R


def report(R):
    js = lambda d: ", ".join(f"{k} {v}" for k, v in (d or {}).items()); tr = R["tryout"]; st = tr["study_setting"]
    L = [f"CYCLE: the AI learns from {R['shots']} measured switch-offs of a cell type it never saw (practice data only; 1.0 = as good as a repeat)",
         f"TRY-OUT on {' and '.join(tr['cells'])} (which way of learning?): only looking the measurements up {tr['lookup']}; correct {tr['ways']['correct']}; study {tr['ways']['study']}; both {tr['ways']['both']}  ->  chosen: {tr['chosen']}",
         f"  study setting chosen there: {st['scope']} weights, rate {st['rate']}, {st['steps']} steps; curves (steps: score): " + "; ".join(f"{c}: " + ", ".join(f"[{k}] {js(v)}" for k, v in cv.items()) for c, cv in tr["study_curves"].items())]
    for c, v in tr["by_cell"].items():
        L.append(f"  try-out {c} ({v['n']}): " + js(v["share"]))
    for name, x in R["screens"].items():
        L.append(f"  {name} ({x['n']}): " + js(x["share"]) + (f"  [correction: {json.dumps(x['correction'])}; after study: {json.dumps(x['correction_after_study'])}]" if x.get("correction") else ""))
    for k, g in R["gates"].items():
        if k == "L-SHOT":
            L.append(f"L-SHOT: {g.get('verdict')} -- the AI that learnt ({tr['chosen']}) {g.get('share', {}).get('ai')}, best other ({g.get('best_baseline')}) {g.get('share', {}).get(g.get('best_baseline'))}, paired gain {g.get('median_gain')} (p {g.get('sign_p')})")
        elif g.get("n"):
            L.append(f"  {k}: vs {g.get('best_baseline')}: paired gain {g.get('median_gain')} (p {g.get('sign_p')})")
    return L


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("step", choices=["run", "trial"]); ap.add_argument("--data", required=True); ap.add_argument("--models", required=True); ap.add_argument("--out", required=True)
    ap.add_argument("--bundle", required=True); ap.add_argument("--mc", required=True); ap.add_argument("--work", default="/content/ai1x_work"); ap.add_argument("--code", default=""); ap.add_argument("--no-depmap", action="store_true")
    ap.add_argument("--steps", type=int); ap.add_argument("--max-rows", type=int); run(ap.parse_args())                                                             # the last two: trials only


if __name__ == "__main__":
    main()

"""KIN1 -- the cell computed from biology, chemistry and physics: every gene's molecules made and destroyed at measured speeds, one Markov
step at a time, each step's result (t+1) the starting state of the next.

Asked by the user: "all genes in initial stage and then using science and biology and physics to do the calculations of speed and
reaction or from literature and then using the markov chain on each step considering t+1 as new initial stage and doing the process all
over again" ... "build it and give me colab url".

NOTHING IS FITTED TO THE SWITCH-OFF DATA. Every number comes from the literature or from physics:
  state           per gene: mRNA copies m and protein copies p, in each simulated cell
  start (t = 0)   the cell's own normal state: m* = RNA level x 200,000 mRNAs per cell / 10^6 (K562 / HepG2 / Jurkat: DepMap 24Q4 TPM;
                  RPE1: Human Protein Atlas nTPM); p* = the balance of making and losing protein
  mRNA lost       ln2 / mRNA half-life (Agarwal & Kelley 2022: 54 human datasets combined, median 8.9 h) + dilution by division
  protein lost    ln2 / protein half-life (Mathieson et al. 2018, human primary cells, median 73 h) + dilution by division
  division        ln2 / doubling time (about 24 h for K562, Jurkat and RPE1, 48 h for HepG2)
  protein made    40 proteins per mRNA per hour (order of the median measured by Schwanhausser et al. 2011; it only sets copy numbers)
  mRNA made       set so the normal state is in balance, times the effect of the gene's transcription factors (CollecTRI, signed):
                  each factor binds its site like a simple chemical equilibrium, occupancy = P / (P + K) with K = its normal level
                  (half-bound at rest); an activator scales transcription by occupancy / normal occupancy, a repressor by
                  (1 - occupancy) / (1 - normal occupancy); several factors act independently (their effects multiply)
  the switch-off  CRISPRi cuts the gene's transcription to 10% from t = 0
THE MARKOV CHAIN: steps of 30 minutes for 7 days (the time from switch-off to read-out in these screens). In each step, for every gene in
every simulated cell, the numbers of mRNAs made, mRNAs lost, proteins made and proteins lost are drawn at random (Poisson, at the rates
above, evaluated at the current state); the result is the new state and the starting point of the next step. Made-per-step equals
lost-per-step in the normal state, so an unperturbed cell stays where it is. Predicted change = log2((m at day 7 + 1) / (m* + 1)).
The measured changes are averages over hundreds of cells, so the claims use the chain's exact average path (the same steps with the
expected numbers instead of random draws, each step starting from the last); the random chain itself, averaged over 32 simulated cells,
is reported alongside (r_kin_random32).
TEST SETS as MC1 / MC2: K562 genome-wide fresh switch-offs (third look) and the four screens' fresh switch-offs (sixth look).
CLAIMS (gain rule: one-sided sign test p < 0.05 AND median gain >= +0.01; BH over the 14; counts if PASS and q < 0.10)
  KIN1-ADD-<SET>  (5)  base (CL10-style learner, as MC1) + the simulation beats base          r against the measured change
  KIN1-TF-<SET>   (5)  switch-offs of transcription factors with >= 5 signed targets measured: the simulation on the real network beats
                       the same simulation on a scrambled network (genes relabelled at random)  r against measured minus usual
  KIN1-CELL-<CELL> (4) the simulation started from the cell's own state beats the same started from a wrong cell's state (K562 <- HepG2,
                       HepG2 <- Jurkat, Jurkat <- RPE1, RPE1 <- HepG2)                          r against measured minus usual
  Control for every claim (else VOID): the simulation of the right switch-off beats the simulation of another switch-off of the same
  set (one-sided sign test p < 0.05).
Run (Colab): python3 kin1.py run --work /content/work --out <results.json>   |   practice check on DEV: python3 kin1.py dev --tables ... --collectri ... --limit 64
"""
from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import os
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
_s = importlib.util.spec_from_file_location("mc1", os.path.join(HERE, "mc1.py")); mc1 = importlib.util.module_from_spec(_s); _s.loader.exec_module(mc1)
log, pr, sign_p, SETS, SCREENS, CELL = mc1.log, mc1.pr, mc1.sign_p, mc1.SETS, mc1.SCREENS, mc1.CELL
WRONG = {"K562": "HepG2", "HepG2": "Jurkat", "Jurkat": "RPE1", "RPE1": "HepG2"}
MRNA_PER_CELL, K_TL, KD_LEFT, DAYS, DT_H, CELLS, BATCH, SEED = 200_000, 40.0, 0.10, 7, 0.5, 32, 16, 20261205
DOUBLING_H = {"K562": 24.0, "HepG2": 48.0, "Jurkat": 24.0, "RPE1": 24.0}
MIN_TF_TARGETS = 5


def code_sha():
    h = hashlib.sha256()
    for f in ("kin1.py", "mc1.py", "mc_bundle.npz", "kin_bundle.npz"):
        h.update(open(os.path.join(HERE, f), "rb").read())
    return h.hexdigest()[:16]


class Cell:
    """the genes, links and rates; per cell type its normal state."""
    def __init__(self, D, dev, scramble=None):
        import torch
        self.torch, self.D, self.dev = torch, D, dev; K = np.load(os.path.join(HERE, "kin_bundle.npz"))
        signed = [(a, b, s) for a, b, s in D.tf if s != 0]
        genes = set(D.meas) | {a for a, _, _ in signed} | {b for _, b, _ in signed} | {r["e"] for r in D.rows}
        self.genes = sorted(genes); self.idx = {g: i for i, g in enumerate(self.genes)}; self.G = len(self.genes); self.mix = torch.tensor([self.idx[g] for g in D.meas], device=dev)
        net = sorted({a for a, _, _ in signed} | {b for _, b, _ in signed}); lab = {g: g for g in net}
        if scramble is not None:
            perm = np.random.default_rng(scramble).permutation(len(net)); lab = {g: net[perm[i]] for i, g in enumerate(net)}
        E = np.array([(self.idx[lab[a]], self.idx[lab[b]], s) for a, b, s in signed], np.int64).reshape(-1, 3)
        self.src, self.dst, self.sgn = (torch.tensor(E[:, k], device=dev) for k in range(3))
        hm = dict(zip(K["mrna_gene"].astype(str), K["mrna_hl_h"].astype(float))); hp = dict(zip(K["prot_gene"].astype(str), K["prot_hl_h"].astype(float)))
        mm, mp = float(np.median(list(hm.values()))), float(np.median(list(hp.values())))
        self.hl_m = np.array([hm.get(g, mm) for g in self.genes]); self.hl_p = np.array([hp.get(g, mp) for g in self.genes])
        self.cov = dict(mrna=float(np.mean([g in hm for g in self.genes])), protein=float(np.mean([g in hp for g in self.genes])), links=int(len(E)), genes=self.G)
        self.state = {}
        for c in ("K562", "HepG2", "Jurkat", "RPE1"):
            raw = np.array([D.rna[c].get(g, np.nan) for g in self.genes], float)
            tpm = (np.exp(raw) - 1) if c == "RPE1" else (2 ** raw - 1)                     # HPA log1p(nTPM); DepMap log2(TPM + 1)
            tpm = np.where(np.isfinite(tpm), np.maximum(tpm, 0), 1.0); m0 = np.maximum(tpm * MRNA_PER_CELL / 1e6, 0.05)
            mu = np.log(2) / DOUBLING_H[c]; dm = 1 - np.exp(-(np.log(2) / self.hl_m + mu) * DT_H); dp = 1 - np.exp(-(np.log(2) / self.hl_p + mu) * DT_H)   # share lost per step
            p0 = K_TL * DT_H * m0 / dp; t = lambda v: torch.tensor(v, dtype=torch.float32, device=dev)                               # made per step = lost per step at rest
            self.state[c] = dict(m0=t(m0), p0=t(p0), tx=t(m0 * dm), dm=t(dm), dp=t(dp))

    def run(self, genes, cell, stochastic=True, seed=0):
        """simulate switching off each of `genes` (list of Ensembl ids) in `cell`; returns predicted log2 change on the measured genes (B x G)."""
        torch = self.torch; S = self.state[cell]; B = len(genes); C = CELLS if stochastic else 1; R = B * C
        gen = torch.Generator(device=self.dev).manual_seed(SEED + seed)
        m = S["m0"][:, None].repeat(1, R); p = S["p0"][:, None].repeat(1, R); p0 = S["p0"][:, None]
        kd = torch.ones_like(m); cols = torch.arange(R, device=self.dev); kd[torch.tensor([self.idx[g] for g in genes], device=self.dev).repeat_interleave(C), cols] = KD_LEFT
        th0 = 0.5                                                                                   # K = normal level -> half-bound at rest
        for _ in range(int(DAYS * 24 / DT_H)):
            th = p[self.src] / (p[self.src] + p0[self.src])
            lr = torch.where(self.sgn[:, None] > 0, torch.log(th / th0), torch.log((1 - th) / (1 - th0)))
            f = torch.exp(torch.zeros_like(m).index_add(0, self.dst, lr).clamp(-10, 10)); tx = S["tx"][:, None] * f * kd
            lm, lp = m * S["dm"][:, None], p * S["dp"][:, None]; mk = K_TL * m * DT_H
            if stochastic:
                m = (m + torch.poisson(tx, generator=gen) - torch.minimum(torch.poisson(lm, generator=gen), m)).clamp(min=0)
                p = (p + torch.poisson(mk, generator=gen) - torch.minimum(torch.poisson(lp, generator=gen), p)).clamp(min=0)
            else:
                m = (m + tx - lm).clamp(min=0); p = (p + mk - lp).clamp(min=0)
        mean = m.view(self.G, B, C).mean(2); out = torch.log2((mean + 1) / (S["m0"][:, None] + 1))
        return out[self.mix].T.cpu().numpy()

    def predict(self, rows, cell=None, pert=None, stochastic=True):
        out = []
        for i in range(0, len(rows), BATCH):
            ch = rows[i:i + BATCH]; pg = [r["e"] for r in (pert[i:i + BATCH] if pert else ch)]
            out.append(self.run(pg, cell or CELL[ch[0]["T"]], stochastic, seed=i))
        return np.concatenate(out) if out else np.zeros((0, self.D.G), np.float32)


def tf_rows(D, rows):
    meas = set(D.meas); n = {}
    for a, b, s in D.tf:
        if s != 0 and b in meas:
            n[a] = n.get(a, 0) + 1
    return [r for r in rows if n.get(r["e"], 0) >= MIN_TF_TARGETS]


def gain(rows, a, b, ca, cb, cname):
    x = np.array([r.get(a, np.nan) for r in rows], float); y = np.array([r.get(b, np.nan) for r in rows], float); d = x - y; ok = np.isfinite(d)
    if ok.sum() < 10:
        return dict(n=int(ok.sum()), verdict="NOT RUN (fewer than 10 rows)")
    p = sign_p(d[ok]); passed = bool(p < 0.05 and np.median(d[ok]) >= 0.01); dc = np.array([r.get(ca, np.nan) - r.get(cb, np.nan) for r in rows], float); pc = sign_p(dc[np.isfinite(dc)])
    return dict(n=int(ok.sum()), median=float(np.median(x[ok])), median_comparison=float(np.median(y[ok])), median_difference=float(np.median(d[ok])), sign_p=p, passed=passed,
                controls={f"{cname}_p": pc, "ok": bool(pc < 0.05)}, verdict=("PASS" if passed else "FAIL") if pc < 0.05 else "VOID (controls)")


def usual(D):
    tr = [r for r in D.rows if r["split"] == "train"]; return {T: np.nanmean(np.stack([D.Y[T][:, r["j"]] for r in tr if r["T"] == T], 1), 1) for T in SETS}


def evaluate(D, real, scr, split, limit=None):
    U = usual(D); out, w = {}, {}; rng = np.random.default_rng(SEED + 3)
    for T in SETS:
        dv = [r for r in D.rows if r["T"] == T and r["split"] in ("train", "val")]; va = [r for r in D.rows if r["T"] == T and r["split"] == "val"][:limit]
        te = va if split == "val" else [r for r in D.rows if r["T"] == T and r["split"] == "exam"][:limit]; t0 = time.time()
        E_ = dict(stochastic=False)                                                                  # the chain's exact average path (what a pseudobulk measures)
        bs = mc1.Base(D, T, dv); fv = bs.sources(va); kv = real.predict(va, **E_); ft = fv if split == "val" else bs.sources(te); kt = kv if split == "val" else real.predict(te, **E_)
        pf = [te[(i + 1 + int(rng.integers(len(te) - 1))) % len(te)] for i in range(len(te))]; kw = real.predict(te, pert=pf, **E_); km = real.predict(te, stochastic=True)
        tfs = {r["e"] for r in tf_rows(D, te)}; tr_ = [r for r in te if r["e"] in tfs]; ks = dict(zip([r["e"] for r in tr_], scr.predict(tr_, **E_))) if tr_ else {}
        kc = real.predict(te, cell=WRONG[CELL[T]], **E_) if T in SCREENS else None
        has_k = [i for i in (0, 1) if any(np.abs(f[1][i]).sum() > 0 for f in fv)]
        wb = mc1.ls(va, [(mu, [S[i] for i in has_k]) for mu, S in fv], D); wa = mc1.ls(va, [(mu, [S[i] for i in has_k] + [mc1.zs(k)]) for (mu, S), k in zip(fv, kv)], D)
        w[T] = dict(base=np.round(wb, 4).tolist(), base_kin=np.round(wa, 4).tolist(), sources=[["related", "k562"][i] for i in has_k] + ["kin"])
        rows = []
        for i, r in enumerate(te):
            y = D.y(r); dy = y - U[T]; mu, S = ft[i]; Sb = [S[k] for k in has_k]; pb = mu + sum(a * s for a, s in zip(wb, Sb)); pa = mu + sum(a * s for a, s in zip(wa, Sb + [mc1.zs(kt[i])]))
            o = dict(id=r["e"], tf=r["e"] in tfs, r_usual=pr(mu, y), r_base=pr(pb, y), r_add=pr(pa, y), r_kin=pr(kt[i], dy), r_kin_wrong_gene=pr(kw[i], dy), r_kin_random32=pr(km[i], dy))
            if r["e"] in ks:
                o["r_kin_scrambled"] = pr(ks[r["e"]], dy)
            if kc is not None:
                o["r_kin_wrong_cell"] = pr(kc[i], dy)
            rows.append(o)
        out[T] = rows; log(f"{split} {T}: n {len(rows)} (TF {len(tr_)}) " + " ".join(f"{k}:{np.nanmedian([x.get(k, np.nan) for x in rows]):.3f}" for k in sorted({k for x in rows for k in x if k.startswith('r_')})) + f" ({time.time() - t0:.0f} s)")
    return out, w


def summary(res):
    s = {}
    for T, rows in res.items():
        keys = sorted({k for x in rows for k in x if k.startswith("r_")}); tf = [x for x in rows if x["tf"]]
        s[T] = dict(n=len(rows), n_tf=len(tf), **{k: float(np.nanmedian([x.get(k, np.nan) for x in rows])) for k in keys}, **{f"tf_{k}": float(np.nanmedian([x.get(k, np.nan) for x in tf])) for k in keys if tf})
    return s


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("step", choices=["run", "dev"]); ap.add_argument("--work", default="/content/work"); ap.add_argument("--out", default=None)
    ap.add_argument("--tables", default=None); ap.add_argument("--collectri", default=None); ap.add_argument("--limit", type=int, default=None); a = ap.parse_args()
    import torch
    t0 = time.time(); dev = torch.device("cuda" if torch.cuda.is_available() else "cpu"); log("KIN1 code", code_sha(), "device", dev, torch.cuda.get_device_name(0) if dev.type == "cuda" else "")
    D = mc1.Data(a.tables, a.collectri, a.work); real, scr = Cell(D, dev), Cell(D, dev, scramble=SEED + 99); log("model", json.dumps(real.cov))
    counts = {T: {s: sum(r["T"] == T and r["split"] == s for r in D.rows) for s in ("train", "val", "exam")} for T in SETS}; log("rows", json.dumps(counts))
    devres, _ = evaluate(D, real, scr, "val", a.limit)
    out = dict(code=code_sha(), step=a.step, device=str(dev), rows=counts, model=real.cov, constants=dict(MRNA_PER_CELL=MRNA_PER_CELL, K_TL=K_TL, KD_LEFT=KD_LEFT, DAYS=DAYS, DT_H=DT_H,
               CELLS=CELLS, DOUBLING_H=DOUBLING_H), dev=summary(devres), dev_note="DEV validation rows: base / base + simulation weights were fitted on these same rows (in-sample)")
    if a.step == "run":
        res, w = evaluate(D, real, scr, "exam", a.limit); claims = {}
        for T in SETS:
            claims[f"KIN1-ADD-{T}"] = gain(res[T], "r_add", "r_base", "r_kin", "r_kin_wrong_gene", "right_beats_wrong_switch_off")
            claims[f"KIN1-TF-{T}"] = gain([x for x in res[T] if x["tf"]], "r_kin", "r_kin_scrambled", "r_kin", "r_kin_wrong_gene", "right_beats_wrong_switch_off")
        for T in SCREENS:
            claims[f"KIN1-CELL-{CELL[T]}"] = gain(res[T], "r_kin", "r_kin_wrong_cell", "r_kin", "r_kin_wrong_gene", "right_beats_wrong_switch_off")
        run = [c for c in sorted(claims) if "sign_p" in claims[c]]; ps = np.array([claims[c]["sign_p"] for c in run]); o = np.argsort(ps); qv = np.empty_like(ps); prev = 1.0
        for rnk, i in reversed(list(enumerate(o, 1))):
            prev = min(prev, ps[i] * len(ps) / rnk); qv[i] = prev
        for c, x in zip(run, qv):
            claims[c]["bh_q"] = float(x); claims[c]["counts"] = bool(claims[c]["verdict"] == "PASS" and x < 0.10)
        out.update(claims=claims, description=summary(res), weights=w)
        for c in sorted(claims):
            x = claims[c]; log(f"{c:18s} {x['verdict']:16s}" + (f" {x['median']:.3f} vs {x['median_comparison']:.3f} (diff {x['median_difference']:+.4f}, n {x['n']}, q {x['bh_q']:.3g})" if "median" in x else f" n {x['n']}"))
    out["seconds"] = round(time.time() - t0); path = a.out or os.path.join(a.work, f"kin1_{a.step}.json"); os.makedirs(os.path.dirname(path), exist_ok=True)
    json.dump(out, open(path, "w"), indent=1, default=float); log("wrote", path, f"({out['seconds']} s)")


if __name__ == "__main__":
    main()

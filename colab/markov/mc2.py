"""MC2 -- the whole cell as coupled Markov chains: every gene its own chain, every step starting from where the whole cell got to.

Asked by the user (after MC1): "but what if we run markov chain on each gene and with every step the initial position changes" ...
"go ahead, build it and give me colab url".

THE MODEL. Every gene g has a chance p_g of being on. One step = every gene is re-drawn with probability lam (else it keeps its
state); a re-drawn gene is on with probability sigmoid(z_g), where z_g depends on the current state of the genes that control it.
Tracking each gene's chance exactly (mean field) gives
      p_g(t+1) = (1 - lam) p_g(t) + lam sigmoid(z_g(t))
      z_g(t)   = logit(p*_g) + sum_links w (d_r(t)) + mu_own sum_r M_own[g, r] d_r(t) + mu_gw sum_r M_gw[g, r] d_r(t)
      d_r(t)   = (p_r(t) - p*_r) / p*_r      (how far controller r has moved from its normal state; -1 = fully off; capped at +5)
p* = the cell's normal state = its own RNA levels (rank 0.02-0.98; K562 / HepG2 / Jurkat from DepMap, RPE1 from the HPA). Because
z starts at logit(p*), the normal state is a resting point of the chain in every cell type. A switch-off holds gene e at kappa x p*_e
and the cell runs 8 steps, each starting from where the last one ended. Predicted change = logit(p(8)) - logit(p*) on the measured
genes. The same rules give different answers in different cells because each cell starts from its own state (who is on, how far a
controller can still move).
THE RULES (learnt from the practice half, DEV): known links as in MC1 (CollecTRI TF -> target with signs, HPA partners, complexes,
pathways; a weight per link and per link type) and measured influences: M_gw = the K562 genome-wide responses of the DEV training
switch-offs, M_own = the screen's own DEV training responses (main model only; a row never uses its own measurement).
MODELS: MAIN (all five screens) and NEW-<CELL> for HepG2, Jurkat, RPE1 (that cell's screen left out entirely; measured influences from
K562 genome-wide only). MC1 is retrained in the same run for the comparison.
TEST SETS as MC1: K562 genome-wide fresh switch-offs (second look, after MC1) and the four screens' fresh switch-offs (fifth look).
CLAIMS (gain rule: one-sided sign test p < 0.05 AND median gain >= +0.01; BH over the 13; counts if PASS and q < 0.10)
  MC2-ADD-<SET>   (5)  base (CL10-style learner, as MC1) + MC2 beats base                         r against the measured change
  MC2-VSMC1-<SET> (5)  MC2 alone beats MC1 alone                                                  r against measured minus usual
  MC2-NEW-<CELL>  (3)  the model that never saw the cell, started from that cell's own state, beats the same model started from a
                       wrong cell's state (HepG2 <- Jurkat, Jurkat <- RPE1, RPE1 <- HepG2)        r against the measured change
  Control for every claim (else VOID): the model with the right switch-off beats itself given another switch-off of the same set
  (one-sided sign test p < 0.05).
Run (Colab): python3 mc2.py run --work /content/work --out <results.json>   |   practice check on DEV: python3 mc2.py dev --tables ... --collectri ...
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
log, pr, sign_p, SETS, SCREENS, CELL, DIRECT, BIP, TYPES = mc1.log, mc1.pr, mc1.sign_p, mc1.SETS, mc1.SCREENS, mc1.CELL, mc1.DIRECT, mc1.BIP, mc1.TYPES
NEW = ["HEPG2ESS", "JURKATESS", "RPE1ESS"]; WRONG = {"HepG2": "Jurkat", "Jurkat": "RPE1", "RPE1": "HepG2"}
T_STEPS, BATCH, LR, MAX_EPOCHS, PATIENCE, L2_RHO, SEED = 8, 256, 0.01, 60, 5, 1e-3, 20261204
BETA0 = [0.5, -0.5, 0.1, 0.1, 0.1, 0.1]


def code_sha():
    h = hashlib.sha256()
    for f in ("mc2.py", "mc1.py", "mc_bundle.npz"):
        h.update(open(os.path.join(HERE, f), "rb").read())
    return h.hexdigest()[:16]


def pstar(Gr, D, cell):
    return np.clip(Gr.act(D, cell), 0.02, 0.98).astype(np.float32)


def dyn_module(Gr, dev, blocks):
    import torch
    import torch.nn as nn

    class Dyn(nn.Module):
        def __init__(self):
            super().__init__(); self.N = Gr.N; self.beta = nn.Parameter(torch.tensor(BETA0)); self.mu = nn.Parameter(torch.full((len(blocks),), 0.1)); self.bi = {b: i for i, b in enumerate(blocks)}
            self.lam_logit = nn.Parameter(torch.tensor(0.0)); self.kap_logit = nn.Parameter(torch.tensor(-1.5)); self.rho = nn.ParameterDict()
            for t in DIRECT:
                E = Gr.direct[t]; deg = np.bincount(E[:, 0], minlength=Gr.N) if len(E) else np.zeros(Gr.N)
                self.register_buffer(f"src_{t}", torch.tensor(E[:, 0])); self.register_buffer(f"dst_{t}", torch.tensor(E[:, 1]))
                self.register_buffer(f"w0_{t}", torch.tensor(1.0 / np.maximum(deg[E[:, 0]], 1), dtype=torch.float32)); self.rho[t] = nn.Parameter(torch.zeros(len(E)))
            for k in BIP:
                g, s = Gr.bip[k]; ns = int(s.max()) + 1 if len(s) else 1; sz = np.bincount(s, minlength=ns)
                self.register_buffer(f"g_{k}", torch.tensor(g)); self.register_buffer(f"s_{k}", torch.tensor(s)); setattr(self, f"ns_{k}", ns)
                self.register_buffer(f"sz_{k}", torch.tensor(1.0 / np.maximum(sz[s], 1), dtype=torch.float32)); self.rho[k] = nn.Parameter(torch.zeros(len(g)))

        def links(self, Dv):
            out = torch.zeros_like(Dv)
            for i, t in enumerate(DIRECT):
                src, dst = getattr(self, f"src_{t}"), getattr(self, f"dst_{t}")
                if len(src):
                    out = out.index_add(0, dst, self.beta[i] * (getattr(self, f"w0_{t}") * torch.exp(self.rho[t]))[:, None] * Dv[src])
            for i, k in enumerate(BIP, len(DIRECT)):
                gi, si = getattr(self, f"g_{k}"), getattr(self, f"s_{k}")
                if len(gi):
                    w = torch.exp(self.rho[k]); S = torch.zeros(getattr(self, f"ns_{k}"), Dv.shape[1], device=Dv.device).index_add(0, si, (getattr(self, f"sz_{k}") * w)[:, None] * Dv[gi])
                    out = out.index_add(0, gi, self.beta[i] * w[:, None] * S[si])
            return out

        def forward(self, start, ps, mix, Ms):
            """start (B,), ps (N,) the cell's normal state, Ms: list of (block name, nodes (n,), R (n, G), keep (n, B) or None)."""
            B = len(start); ar = torch.arange(B, device=ps.device); lam = torch.sigmoid(self.lam_logit); kap = torch.sigmoid(self.kap_logit)
            ls_ = torch.log(ps / (1 - ps)); P = ps[:, None].repeat(1, B); hold = kap * ps[start]; P = P.index_put((start, ar), hold)
            for _ in range(T_STEPS):
                Dv = ((P - ps[:, None]) / ps[:, None]).clamp(-1.0, 5.0); Z = ls_[:, None] + self.links(Dv)
                for name, nodes, R, keep in Ms:
                    d = Dv[nodes] if keep is None else Dv[nodes] * keep; Z = Z.index_add(0, mix, self.mu[self.bi[name]] * (R.T @ d))
                P = (1 - lam) * P + lam * torch.sigmoid(Z); P = P.index_put((start, ar), hold)
            Pm = P[mix].clamp(1e-6, 1 - 1e-6); return (torch.log(Pm / (1 - Pm)) - ls_[mix][:, None]).T

        def params(self):
            return dict(beta=dict(zip(TYPES, [round(float(x), 4) for x in self.beta])), mu=dict(zip(blocks, [round(float(x), 4) for x in self.mu])),
                        lam=round(float(torch.sigmoid(self.lam_logit)), 4), kappa=round(float(torch.sigmoid(self.kap_logit)), 4),
                        links_moved={t: round(float((self.rho[t].abs() > 0.1).float().mean()), 4) if len(self.rho[t]) else None for t in TYPES})
    return Dyn().to(dev)


class Runner2:
    """one MC2 model: which screens it learns from, its measured-influence blocks, fitting and prediction."""
    def __init__(self, D, Gr, dev, exclude=None, label="main"):
        import torch
        self.torch, self.D, self.Gr, self.dev, self.exclude, self.label = torch, D, Gr, dev, exclude, label; torch.manual_seed(SEED + (0 if exclude is None else sum(map(ord, exclude))))
        self.sets = [T for T in SETS if T != exclude]; tr = [r for r in D.rows if r["split"] == "train"]
        self.usual = {T: np.nanmean(np.stack([D.Y[T][:, r["j"]] for r in tr if r["T"] == T], 1), 1) for T in SETS}
        self.ps = {c: torch.tensor(pstar(Gr, D, c), device=dev) for c in ("K562", "HepG2", "Jurkat", "RPE1")}; self.mix = torch.tensor(Gr.meas_idx, device=dev)
        self.B = {}
        for T in (["K562GW"] + ([] if exclude else SCREENS)):
            rs = [r for r in tr if r["T"] == T]; Y = np.stack([D.Y[T][:, r["j"]] - self.usual[T] for r in rs])
            pos = {}
            for k, r in enumerate(rs):
                pos.setdefault(r["e"], []).append(k)
            self.B[T] = (torch.tensor([Gr.idx[r["e"]] for r in rs], device=dev), torch.tensor(np.nan_to_num(Y), dtype=torch.float32, device=dev), pos)
        self.blocks = ["gw"] + ([] if exclude else ["own"]); self.model = dyn_module(Gr, dev, self.blocks)

    def ms(self, rws, T):
        """the measured-influence blocks for rows of set T, each row's own measurement masked."""
        torch = self.torch; out = []
        for name, src in (("gw", "K562GW"), ("own", T)):
            if name not in self.blocks or (name == "own" and T == "K562GW") or src not in self.B:
                continue
            nodes, R, pos = self.B[src]; keep = None; hits = [(k, b) for b, r in enumerate(rws) for k in pos.get(r["e"], [])]
            if hits:
                keep = torch.ones(len(nodes), len(rws), device=self.dev); keep[[k for k, _ in hits], [b for _, b in hits]] = 0.0
            out.append((name, nodes, R, keep))
        return out

    def run(self, rws, T, cell, pert=None):
        st = self.torch.tensor([self.Gr.idx[r["e"]] for r in (pert or rws)], device=self.dev); return self.model(st, self.ps[cell], self.mix, self.ms(rws, T))

    def predict(self, rows, cell=None, pert=None):
        torch = self.torch; out = []; self.model.eval()
        with torch.no_grad():
            for i in range(0, len(rows), 256):
                ch = rows[i:i + 256]; T = ch[0]["T"]; out.append(self.run(ch, T, cell or CELL[T], pert[i:i + 256] if pert else None).float().cpu().numpy())
        return np.concatenate(out) if out else np.zeros((0, self.D.G), np.float32)

    def fit(self):
        torch, D = self.torch, self.D; rng = np.random.default_rng(SEED); tr = {T: [r for r in D.rows if r["T"] == T and r["split"] == "train"] for T in self.sets}
        va = {T: [r for r in D.rows if r["T"] == T and r["split"] == "val"] for T in self.sets}; pT = np.sqrt([len(tr[T]) for T in self.sets]); pT /= pT.sum(); nb = max(1, sum(len(v) for v in tr.values()) // BATCH)
        opt = torch.optim.Adam(self.model.parameters(), lr=LR); best, state, bad, hist = -1e9, None, 0, []; t0 = time.time()
        for ep in range(1, MAX_EPOCHS + 1):
            self.model.train()
            for _ in range(nb):
                T = self.sets[int(rng.choice(len(self.sets), p=pT))]; pick = rng.choice(len(tr[T]), size=min(BATCH, len(tr[T])), replace=False); rws = [tr[T][i] for i in pick]
                Y = np.stack([D.y(r) - self.usual[T] for r in rws]); M = np.isfinite(Y); P = self.run(rws, T, CELL[T])
                r_ = mc1.pearson_rows(torch, P, torch.tensor(np.nan_to_num(Y), device=self.dev), torch.tensor(M.astype(np.float32), device=self.dev)); ok = torch.isfinite(r_)
                loss = (1 - r_[ok]).mean() + L2_RHO * sum((p ** 2).mean() for p in self.model.rho.values()); opt.zero_grad(); loss.backward(); opt.step()
            med = {}
            for T in self.sets:
                Pv = self.predict(va[T]); med[T] = float(np.nanmedian([pr(Pv[i], D.y(r) - self.usual[T]) for i, r in enumerate(va[T])]))
            s = float(np.mean(list(med.values()))); hist.append(dict(epoch=ep, val=round(s, 4), secs=round(time.time() - t0)))
            log(f"MC2 {self.label} epoch {ep}: val {s:.4f} " + " ".join(f"{k}:{v:.3f}" for k, v in med.items()))
            if s > best + 1e-4:
                best, bad, state = s, 0, {k: v.detach().clone() for k, v in self.model.state_dict().items()}
            else:
                bad += 1
                if bad >= PATIENCE:
                    break
        self.model.load_state_dict(state); return dict(best_val=best, epochs=ep, history=hist, params=self.model.params())


def gain(rows, a, b, ca, cb, cname):
    x = np.array([r.get(a, np.nan) for r in rows], float); y = np.array([r.get(b, np.nan) for r in rows], float); d = x - y; ok = np.isfinite(d); p = sign_p(d[ok]); passed = bool(p < 0.05 and np.median(d[ok]) >= 0.01)
    dc = np.array([r.get(ca, np.nan) - r.get(cb, np.nan) for r in rows], float); pc = sign_p(dc[np.isfinite(dc)])
    return dict(n=int(ok.sum()), median=float(np.median(x[ok])), median_comparison=float(np.median(y[ok])), median_difference=float(np.median(d[ok])), sign_p=p, passed=passed,
                controls={f"{cname}_p": pc, "ok": bool(pc < 0.05)}, verdict=("PASS" if passed else "FAIL") if pc < 0.05 else "VOID (controls)")


def evaluate(D, main, m1, news, split):
    """per set: rows of `split` scored by usual, base, base + MC2, MC2, MC2 with another switch-off, MC1; new-cell models on their cell."""
    out, w = {}, {}; rng = np.random.default_rng(SEED + 7)
    for T in SETS:
        dv = [r for r in D.rows if r["T"] == T and r["split"] in ("train", "val")]; va = [r for r in D.rows if r["T"] == T and r["split"] == "val"]
        te = va if split == "val" else [r for r in D.rows if r["T"] == T and r["split"] == "exam"]
        bs = mc1.Base(D, T, dv); fv = bs.sources(va); cv = main.predict(va); ft = fv if split == "val" else bs.sources(te); ct = cv if split == "val" else main.predict(te)
        pf = [te[(i + 1 + int(rng.integers(len(te) - 1))) % len(te)] for i in range(len(te))]; cw = main.predict(te, pert=pf); c1 = m1.predict(te)
        has_k = [i for i in (0, 1) if any(np.abs(f[1][i]).sum() > 0 for f in fv)]
        wb = mc1.ls(va, [(mu, [S[i] for i in has_k]) for mu, S in fv], D); wa = mc1.ls(va, [(mu, [S[i] for i in has_k] + [mc1.zs(c)]) for (mu, S), c in zip(fv, cv)], D)
        w[T] = dict(base=np.round(wb, 4).tolist(), base_mc2=np.round(wa, 4).tolist(), sources=[["related", "k562"][i] for i in has_k] + ["mc2"])
        rows = []
        for i, r in enumerate(te):
            y = D.y(r); u = main.usual[T]; mu, S = ft[i]; Sb = [S[k] for k in has_k]; pb = mu + sum(a * s for a, s in zip(wb, Sb)); pa = mu + sum(a * s for a, s in zip(wa, Sb + [mc1.zs(ct[i])]))
            pw = mu + sum(a * s for a, s in zip(wa, Sb + [mc1.zs(cw[i])]))
            rows.append(dict(id=r["e"], r_usual=pr(mu, y), r_base=pr(pb, y), r_add=pr(pa, y), r_add_wrong=pr(pw, y), r_mc2=pr(ct[i], y - u), r_mc2_wrong=pr(cw[i], y - u), r_mc1=pr(c1[i], y - u)))
        if T in news:
            nm = news[T]; cell = CELL[T]; Pn = nm.predict(te, cell=cell); Pw = nm.predict(te, cell=WRONG[cell]); Pp = nm.predict(te, cell=cell, pert=pf)
            others = [S for S in SCREENS if S != T]
            for i, r in enumerate(te):
                y = D.y(r); vs = [D.Y[S][:, D.ens[S].tolist().index(r["e"])] for S in others if r["e"] in set(D.ens[S])]
                rows[i].update(r_new=pr(Pn[i], y), r_new_wrong_start=pr(Pw[i], y), r_new_wrong_pert=pr(Pp[i], y), r_carry=pr(np.nanmean(np.stack(vs), 0), y) if vs else np.nan)
        out[T] = rows; log(f"{split} {T}: n {len(rows)} " + " ".join(f"{k}:{np.nanmedian([x[k] for x in rows]):.3f}" for k in rows[0] if k.startswith("r_")))
    return out, w


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("step", choices=["run", "dev"]); ap.add_argument("--work", default="/content/work"); ap.add_argument("--out", default=None)
    ap.add_argument("--tables", default=None); ap.add_argument("--collectri", default=None); ap.add_argument("--max-epochs", type=int, default=None); a = ap.parse_args()
    global MAX_EPOCHS
    if a.max_epochs:
        MAX_EPOCHS = a.max_epochs; mc1.MAX_EPOCHS = a.max_epochs
    import torch
    t0 = time.time(); dev = torch.device("cuda" if torch.cuda.is_available() else "cpu"); log("MC2 code", code_sha(), "device", dev, torch.cuda.get_device_name(0) if dev.type == "cuda" else "")
    D = mc1.Data(a.tables, a.collectri, a.work); Gr = mc1.Graph(D); counts = {T: {s: sum(r["T"] == T and r["split"] == s for r in D.rows) for s in ("train", "val", "exam")} for T in SETS}
    log("rows", json.dumps(counts)); log(f"network: {Gr.N} genes")
    m1 = mc1.Runner(D, Gr, None, dev); f1 = m1.fit("MC1 (for the comparison)")
    main_ = Runner2(D, Gr, dev); fm = main_.fit(); news, fn = {}, {}
    for T in NEW:
        news[T] = Runner2(D, Gr, dev, exclude=T, label=f"new {CELL[T]}"); fn[T] = news[T].fit()
    devres, _ = evaluate(D, main_, m1, news, "val")
    out = dict(code=code_sha(), step=a.step, device=str(dev), rows=counts, fit=dict(mc1=f1, main=fm, new=fn), dev={T: {k: float(np.nanmedian([x[k] for x in rows])) for k in rows[0] if k.startswith("r_")} for T, rows in devres.items()},
               dev_note="DEV validation rows: base / base + MC2 weights were fitted on these same rows (in-sample)")
    if a.step == "run":
        res, w = evaluate(D, main_, m1, news, "exam"); claims = {}
        for T in SETS:
            claims[f"MC2-ADD-{T}"] = gain(res[T], "r_add", "r_base", "r_add", "r_add_wrong", "right_beats_wrong_switch_off")
            claims[f"MC2-VSMC1-{T}"] = gain(res[T], "r_mc2", "r_mc1", "r_mc2", "r_mc2_wrong", "right_beats_wrong_switch_off")
        for T in NEW:
            claims[f"MC2-NEW-{CELL[T]}"] = gain(res[T], "r_new", "r_new_wrong_start", "r_new", "r_new_wrong_pert", "right_beats_wrong_switch_off")
        ids = sorted(claims); ps = np.array([claims[c]["sign_p"] for c in ids]); o = np.argsort(ps); qv = np.empty_like(ps); prev = 1.0
        for rnk, i in reversed(list(enumerate(o, 1))):
            prev = min(prev, ps[i] * len(ps) / rnk); qv[i] = prev
        for c, x in zip(ids, qv):
            claims[c]["bh_q"] = float(x); claims[c]["counts"] = bool(claims[c]["verdict"] == "PASS" and x < 0.10)
        out.update(claims=claims, description={T: dict(n=len(rows), **{k: float(np.nanmedian([x[k] for x in rows])) for k in rows[0] if k.startswith("r_")}) for T, rows in res.items()}, weights=w)
        for c in ids:
            x = claims[c]; log(f"{c:18s} {x['verdict']:16s} {x['median']:.3f} vs {x['median_comparison']:.3f} (diff {x['median_difference']:+.4f}, n {x['n']}, q {x['bh_q']:.3g})")
    out["seconds"] = round(time.time() - t0); path = a.out or os.path.join(a.work, f"mc2_{a.step}.json"); os.makedirs(os.path.dirname(path), exist_ok=True)
    json.dump(out, open(path, "w"), indent=1, default=float); log("wrote", path, f"({out['seconds']} s)")


if __name__ == "__main__":
    main()

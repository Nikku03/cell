"""AI2 -- the brain's neurons inside the AI model.

Asked by the user (after AI1): "take the neurons from brain and give them to ai model and test".

THE BRAIN'S NEURONS. The brain's whole-cell response block (cellfluid.py, locked; one block per chromosome, each trained without that
chromosome's switch-offs) is plain weights + 16 neurons of He et al. 2024 (Nat Comput Sci 4:584, doi 10.1038/s43588-024-00674-9; the
'hh2' version: voltage + three gates, each neuron its own time step, on while v > 2, input held 15 steps) x 3 copies. It covers the
3,740 K562 switch-offs that have whole-cell inputs.
THREE ARMS, each the AI1 MAIN model (brainai.py: same data, same DEV-only training, same batches, same early stopping) plus:
  T  TRANSPLANT  the brain's LEARNT neurons, frozen: for a switched-off gene (a drug: its targets) the firing of the 48 learnt neurons
                 and the brain's forecast over the 8,248 genes (64 main patterns) enter the perturbation side, and the forecast is a 7th
                 gated source. The block used for a gene is the one that never saw the gene's chromosome.
  N  NEURONS     16 neurons of the brain's kind (hh2, the same equations and starting numbers; every number fluid while learning: input
                 weights, gate rates, time steps) inside the AI's perturbation side, added to its hidden layer.
  A  ORDINARY    the same with 16 ordinary units (tanh) -- the control for N (same size, same schedule).
TEST SETS (r over measured genes, target left out), only switch-offs whose gene the brain covers:
  GW      K562 genome-wide switch-offs on EXAM chromosomes (never scored by any AI / CL model; the brain's own folds were scored on them
          in cellfluid's 23-fold test)
  K562 / HEPG2 / JURKAT / RPE1   the fresh switch-offs (third look: CL11, AI1)
CLAIMS (gain rule: one-sided sign test p < 0.05 AND median gain >= +0.01; BH over all AI2 claims; counts if PASS and q < 0.10)
  AI2-T-<SET>  the AI with the brain's learnt neurons beats AI1.   Control (else VOID): fed the right gene's neurons it beats itself fed
               another gene's neurons (p < 0.05).
  AI2-N-<SET>  the AI with the brain's kind of neurons beats AI1.  Control (else VOID): it beats arm A, the same AI with ordinary units
               (p < 0.05) -- the gain must come from the neuron type, not from a bigger or retrained model.
Description only: arm A vs AI1; the brain alone; the CellGemma datasets (fifth look).
Run: python3 -I rem/atlas/brainai2.py fit | trial | declare | test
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


ai = _load("brainai"); c10, c11, b10 = ai.c10, ai.c11, ai.b10; fx = b10.fx; nc = fx.nc if hasattr(fx, "nc") else _load("neurocell"); cbb, gx, Fact = ai.cbb, ai.gx, ai.Fact
LEDGER = ai.LEDGER; OUT = R("outputs", "brainai2"); CACHE = os.path.join(cbb.HOME, "brainai2")
FITJ, TRIALJ, TESTJ = (os.path.join(OUT, f) for f in ("ai2_fit.json", "ai2_trial.json", "ai2_tests.json"))
ARMS = ["T", "N", "A"]; SETS = ["GW"] + ai.SCREENS; NB = 48; HN = 16


def code_sha():
    h = hashlib.sha256()
    for f in ("brainai2.py", "brainai.py", "neurocell.py", "cellfluid.py"):
        h.update(open(os.path.join(HERE, f), "rb").read())
    h.update(ai.code_sha().encode()); h.update(open(fx.LOCKJ, "rb").read()); return h.hexdigest()[:16]


# ---------------------------------------------------------------- the brain's learnt neurons, per gene
def shares_np(m, Z):
    """firing share of each of the member's neurons (numpy twin of neurocell's hh2 layer): Z (N, F) standardised -> (N, H)."""
    f = np.float32; W, b = np.asarray(m["fc_w"], f), np.asarray(m["fc_b"], f); cur = Z.astype(f) @ W.T + b; H = len(b); c = {k: f(v) for k, v in nc.HHS[m["kind"]].items()}
    dt = np.asarray(m["dts"], f); a_n, b_n, a_m, b_m, a_h, b_h = np.asarray(m["rates"], f); v = np.zeros((len(Z), H), f); n = v.copy(); g = v.copy(); h = v.copy(); out = v.copy()
    for _ in range(m["K"]):
        i_na = c["g_Na"] * h * g ** 3 * (v - c["V_Na"]); i_k = c["g_K"] * n ** 4 * (v - c["V_K"]); i_l = c["g_L"] * (v - c["V_L"])
        v, n, g, h = (v + (cur - i_na - i_k - i_l) * dt, n + (a_n * (1 - n) - b_n * n) * dt, g + (a_m * (1 - g) - b_m * g) * dt, h + (a_h * (1 - h) - b_h * h) * dt)
        if m.get("fluid"):
            v = np.clip(v, -f(nc.V_CLIP), f(nc.V_CLIP))
        out += (v - c["thresh"] > 0)
    return out / m["K"]


class BrainNeurons:
    """for every gene the brain covers: its forecast over the 8,248 genes and the firing of the 48 learnt neurons (3 copies x 16), from the
    locked block of the fold that never saw the gene's chromosome."""
    def __init__(self, meas):
        t0 = time.time(); d = fx.data(); assert list(d["measured"].astype(str)) == list(meas), "brain gene order differs"; folds = b10.brain_folds(); genes = d["genes"].astype(str); ch = d["chrom"].astype(str)
        self.gi = {g: i for i, g in enumerate(genes)}; G = len(meas); self.F = np.zeros((len(genes), G), np.float32); self.S = np.zeros((len(genes), NB), np.float32)
        for c, m in folds.items():
            rows = np.nonzero(ch == c)[0]
            if not len(rows):
                continue
            X = fx.inputs(d, "whole", rows, m["T"], m["PT"]); blk = m["blk"]; X = np.where(np.isfinite(X), X, np.asarray(blk["fill"], float))
            Z = ((X - np.asarray(blk["x_mean"])) / np.asarray(blk["x_sd"])).astype(np.float32)
            self.F[rows] = (m["tide"] + fx.fluid_run(blk, fx.inputs(d, "whole", rows, m["T"], m["PT"])) @ m["V"]).astype(np.float32)
            self.S[rows] = np.concatenate([shares_np(mm, Z) for mm in blk["members"]], 1)
        self.secs = round(time.time() - t0)

    def of(self, tg):
        ix = [self.gi[e] for e in tg if e in self.gi]
        if not ix:
            return None, None
        f = self.F[ix].mean(0); return (f - f.mean()).astype(np.float32), self.S[ix].mean(0)


# ---------------------------------------------------------------- the AI with the brain's neurons
def make_net(arm, D):
    torch, nn, Net = ai.torch_mods(); spike = nc._spike_fn(); C = nc.HH2_C; PIN = 32 + 2 * (ai.NPC + 1) + ai.NF + 4 + 8

    class Units(nn.Module):
        def __init__(self, F, kind, seed):
            super().__init__(); gen = torch.Generator().manual_seed(seed); self.kind = kind; self.norm = nn.LayerNorm(F); self.fc = nn.Linear(F, HN)
            nn.init.xavier_uniform_(self.fc.weight, gain=1); nn.init.constant_(self.fc.bias, 0)
            if kind == "hh2":
                self.dts = nn.Parameter(C["dt"] * torch.rand(HN, generator=gen)); self.rates = nn.Parameter(C["rate_scale"] * torch.rand(6, HN, generator=gen))

        def clamp(self):
            if self.kind == "hh2":
                with torch.no_grad():
                    self.rates.clamp_(*nc.BOUNDS["rates"]); self.dts.clamp_(*nc.BOUNDS["dts"])

        def forward(self, x):
            cur = self.fc(self.norm(x))
            if self.kind == "tanh":
                return torch.tanh(cur)
            N = x.shape[0]; v = torch.zeros(N, HN); n = torch.zeros(N, HN); m = torch.zeros(N, HN); h = torch.zeros(N, HN); acc = 0; a_n, b_n, a_m, b_m, a_h, b_h = self.rates; dt = self.dts
            for _ in range(nc.K_STATIC):
                i_na = C["g_Na"] * h * m ** 3 * (v - C["V_Na"]); i_k = C["g_K"] * n ** 4 * (v - C["V_K"]); i_l = C["g_L"] * (v - C["V_L"])
                v, n, m, h = (v + (cur - i_na - i_k - i_l) * dt, n + (a_n * (1 - n) - b_n * n) * dt, m + (a_m * (1 - m) - b_m * m) * dt, h + (a_h * (1 - h) - b_h * h) * dt)
                v = v.clamp(-nc.V_CLIP, nc.V_CLIP); acc = acc + spike(v - C["thresh"], C["lens"])
            return acc / nc.K_STATIC

    class Net2(Net):
        def __init__(self):
            super().__init__(D.G, len(D.vocab), len(ai.DATASETS), D.PC, D.GL); self.arm = arm; ns = ai.NS + (1 if arm == "T" else 0); extra = (ai.NPC + 1 + NB) if arm == "T" else 0
            self.p = nn.Sequential(nn.Linear(PIN + extra, ai.HP), nn.GELU(), nn.Dropout(0.1), nn.Linear(ai.HP, ai.HP), nn.GELU()); self.ph = nn.Linear(ai.HP, ai.K + ns); self.gh = nn.Linear(ai.HG, ai.K + 1 + ns)
            with torch.no_grad():
                for mm in (self.gh, self.ph):
                    mm.weight.mul_(0.1); mm.bias.zero_()
                self.gh.bias[ai.K + 1] = 1.0; self.gh.bias[ai.K + 2:ai.K + 1 + ns] = 0.3
            if arm in ("N", "A"):
                self.units = Units(PIN, "hh2" if arm == "N" else "tanh", ai.SEED + 5); self.uout = nn.Linear(HN, ai.HP)
                with torch.no_grad():
                    self.uout.weight.mul_(0.1); self.uout.bias.zero_()

        def clamp(self):
            if hasattr(self, "units"):
                self.units.clamp()

        def forward(self, b):
            pin = torch.cat([self.tok(b["tok"], b["off"]), b["kgw"] @ self.PC, b["hk"][:, None], b["oth"] @ self.PC, b["ho"][:, None], b["tgt"], b["fl"], self.eemb(b["e"])], 1)
            x = torch.cat([pin, b["bf"] @ self.PC, b["hb"][:, None], b["bs"]], 1) if self.arm == "T" else pin; hdn = self.p(x)
            if hasattr(self, "units"):
                hdn = hdn + self.uout(self.units(pin))
            ph = self.ph(hdn); phi, alpha = ph[:, :ai.K], ph[:, ai.K:]
            gs = torch.stack([self.gene_side(b["Fx"][u], int(b["ue"][u])) for u in range(len(b["Fx"]))])[b["gi"]]
            psi, base, a = gs[..., :ai.K], gs[..., ai.K], gs[..., ai.K + 1:]
            return base + (b["src"] * (a.transpose(1, 2) + alpha[:, :, None])).sum(1) + (psi * phi[:, None, :]).sum(2)
    return Net2()


class Brain2(ai.Brain):
    def __init__(self, D, arm, BN):
        super().__init__(D, f"ai2_{arm}"); self.arm, self.BN = arm, BN; self.torch.manual_seed(ai.SEED + 11); self.net = make_net(arm, D)

    def batch(self, rws, zero_shot=False, atlas_ctx=None, pert_from=None, brain_from=None):
        b = super().batch(rws, zero_shot=zero_shot, atlas_ctx=atlas_ctx, pert_from=pert_from)
        if self.arm == "T":
            torch = self.torch; B = len(rws); G = self.D.G; bf = np.zeros((B, G), np.float32); bs = np.zeros((B, NB), np.float32); hb = np.zeros(B, np.float32)
            for i, p in enumerate(brain_from or pert_from or rws):
                f, s = self.BN.of(p["tg"])
                if f is not None:
                    bf[i], bs[i], hb[i] = f, s, 1.0
            b.update(bf=torch.tensor(bf), bs=torch.tensor(bs), hb=torch.tensor(hb), src=torch.cat([b["src"], torch.tensor(bf)[:, None, :]], 1))
        return b

    def predict(self, rws, **kw):
        torch = self.torch; self.net.eval(); out = []
        with torch.no_grad():
            for i in range(0, len(rws), 64):
                kw2 = {k: (v[i:i + 64] if k in ("pert_from", "brain_from") and v is not None else v) for k, v in kw.items()}
                out.append(self.net(self.batch(rws[i:i + 64], **kw2)).numpy())
        return np.concatenate(out) if out else np.zeros((0, self.D.G), np.float32)

    def fit(self, log):
        """as brainai.Brain.fit (same batches, schedule and early stopping), with the neurons' inner numbers kept inside their bounds."""
        torch = self.torch; D = self.D; rng = np.random.default_rng(ai.SEED); self.make_pools({"train"})
        tr = {E: [r for r in D.rows if r["E"] == E and r["split"] == "train"] for E in self.sets}; va = {E: [r for r in D.rows if r["E"] == E and r["split"] == "val"] for E in self.sets}
        sets = [E for E in self.sets if len(tr[E]) >= 5]; pE = np.sqrt([len(tr[E]) for E in sets]); pE /= pE.sum()
        opt = torch.optim.Adam(self.net.parameters(), lr=ai.LR, weight_decay=1e-5); best, best_state, bad, hist = -1e9, None, 0, []; t0 = time.time()
        for step in range(1, ai.MAX_STEPS + 1):
            self.net.train(); E = sets[int(rng.choice(len(sets), p=pE))]; pick = rng.choice(len(tr[E]), size=min(ai.BATCH, len(tr[E])), replace=False); rws = [tr[E][i] for i in pick]
            zs = E in ai.ZS and rng.random() < ai.ZS_SHARE; b = self.batch(rws, zero_shot=zs); y = np.stack([D.y(r) for r in rws]); m = np.isfinite(y)
            r = ai.pearson_t(torch, self.net(b), torch.tensor(np.nan_to_num(y)), torch.tensor(m.astype(np.float32))); loss = (1 - r).mean()
            opt.zero_grad(); loss.backward(); opt.step(); self.net.clamp()
            if step % ai.EVAL_EVERY == 0:
                med = {E2: float(np.nanmedian(self.score(va[E2]))) for E2 in sets if va[E2]}; s = float(np.mean(list(med.values())))
                hist.append(dict(step=step, val=round(s, 4), loss=round(loss.item(), 4), secs=round(time.time() - t0)))
                log(f"{self.name} step {step} val {s:.4f} " + " ".join(f"{k}:{v:.3f}" for k, v in med.items()) + f" ({time.time() - t0:.0f} s)")
                if s > best + 1e-4:
                    best, best_state, bad = s, {k: v.clone() for k, v in self.net.state_dict().items()}, 0
                else:
                    bad += 1
                    if bad >= ai.PATIENCE:
                        break
        self.net.load_state_dict(best_state); return dict(best_val=best, steps=step, history=hist)

    def save(self):
        os.makedirs(CACHE, exist_ok=True); f = os.path.join(CACHE, f"{self.name}.pt"); self.torch.save(self.net.state_dict(), f); return hashlib.sha256(open(f, "rb").read()).hexdigest()[:16]

    def load(self):
        self.net.load_state_dict(self.torch.load(os.path.join(CACHE, f"{self.name}.pt"))); self.net.eval()


def covered(D, BN, rws):
    return [r for r in rws if any(e in BN.gi for e in r["tg"])]


def ai1(D):
    M = ai.Brain(D, "main"); M.load(); return M


def gw_exam(D):
    """K562 genome-wide switch-offs on EXAM chromosomes (never a training or validation row)."""
    W = np.load(cbb.layer("GENEWHOLE_K562")[1]); ch = dict(zip(W["gene"].astype(str), W["chrom"].astype(str))); out = []
    for e, j in D.tab["GW"][1].items():
        if ch.get(e) in ai.EXAMCH:
            tok = frozenset(t for t in ({f"gene:{e}"} | D.GT.get(e, set())) if t in D.ti)     # links never seen in training can match no training row
            out.append(dict(E="GW", ctx="K562", id=e, tg=[e], tok=tok, ytab=("GW", j), split="exam", kgw=None, _i=-1))
    return out


def test_rows(D, BN):
    return {E: covered(D, BN, gw_exam(D) if E == "GW" else ai.exam_rows(D, E)) for E in SETS}


# ---------------------------------------------------------------- 1: fit (DEV)
def fit():
    t0 = time.time(); os.makedirs(OUT, exist_ok=True); D = ai.Data(); BN = BrainNeurons(D.meas); log = lambda s: print(s, flush=True); A1 = ai1(D); A1.make_pools({"train"})
    out = dict(code=code_sha(), at=cbb.now(), brain_genes=len(BN.gi), brain_seconds=BN.secs, models={})
    va = {E: [r for r in D.rows if r["E"] == E and r["split"] == "val"] for E in ai.DATASETS}; base = {E: A1.score(va[E]) for E in ai.DATASETS}
    for arm in ARMS:
        Bm = Brain2(D, arm, BN); info = Bm.fit(log); info["weights_sha"] = Bm.save(); dev = {}
        for E in ai.DATASETS:
            s = Bm.score(va[E]); cov = np.array([any(e in BN.gi for e in r["tg"]) for r in va[E]]); ok = np.isfinite(s) & np.isfinite(base[E])
            dev[E] = dict(n=int(ok.sum()), ai2=float(np.median(s[ok])), ai1=float(np.median(base[E][ok])), better_share=float(np.mean(s[ok] > base[E][ok])),
                          brain_covered=dict(n=int((ok & cov).sum()), ai2=float(np.median(s[ok & cov])) if (ok & cov).any() else None, ai1=float(np.median(base[E][ok & cov])) if (ok & cov).any() else None))
            log(f"  DEV {arm} {E}: {json.dumps(dev[E])}")
        if arm == "T":
            for E in ai.SCREENS + ["GW"]:
                rw = [r for r in va[E] if any(e in BN.gi for e in r["tg"])]; rng = np.random.default_rng(ai.SEED + 3); bf = [rw[(i + 1 + int(rng.integers(len(rw) - 1))) % len(rw)] for i in range(len(rw))]
                a, w = Bm.score(rw), Bm.score(rw, brain_from=bf); bo = np.array([b10.pr(BN.of(r["tg"])[0], D.y(r)) for r in rw]); ok = np.isfinite(a) & np.isfinite(w)
                dev[E]["wrong_gene_neurons"] = float(np.median(w[ok])); dev[E]["right_beats_wrong_share"] = float(np.mean(a[ok] > w[ok])); dev[E]["brain_alone"] = float(np.nanmedian(bo))
                log(f"  DEV T {E} controls: right {np.median(a[ok]):.3f} wrong-gene neurons {np.median(w[ok]):.3f} brain alone {np.nanmedian(bo):.3f}")
        info["dev_val"] = dev; out["models"][arm] = info; json.dump(out, open(FITJ, "w"), indent=1, default=float)
    out["seconds"] = round(time.time() - t0); json.dump(out, open(FITJ, "w"), indent=1, default=float)


# ---------------------------------------------------------------- scoring on the test rows
def load_all():
    D = ai.Data(); BN = BrainNeurons(D.meas); Ms = {arm: Brain2(D, arm, BN) for arm in ARMS}
    for m in Ms.values():
        m.load(); m.make_pools({"train", "val"})
    A1 = ai1(D); A1.make_pools({"train", "val"}); return D, BN, Ms, A1


def scores(D, BN, Ms, A1, rng):
    res = {}
    for E, rws in test_rows(D, BN).items():
        bf = [rws[(i + 1 + int(rng.integers(len(rws) - 1))) % len(rws)] for i in range(len(rws))]
        P = {k: m.predict(rws) for k, m in Ms.items()}; P["T_wrong"] = Ms["T"].predict(rws, brain_from=bf); P["ai1"] = A1.predict(rws)
        res[E] = [dict(id=r["id"], **{f"r_{k}": b10.pr(v[i], D.y(r)) for k, v in P.items()}, r_brain=b10.pr(BN.of(r["tg"])[0], D.y(r))) for i, r in enumerate(rws)]
    for E in ai.THIRD:                                                                                              # description only (fifth look)
        rws = ai.exam_rows(D, E); P = {k: m.predict(rws) for k, m in Ms.items()}; P["ai1"] = A1.predict(rws)
        res[E] = [dict(id=r["id"], **{f"r_{k}": ai.third_r(D, r, v[i]) for k, v in P.items()}) for i, r in enumerate(rws)]
    return res


def ctl_p(rows, a, b):
    x = np.array([r[a] - r[b] for r in rows], float); x = x[np.isfinite(x)]; return dict(n=len(x), p=b10.sign_p(x))


# ---------------------------------------------------------------- 2: trial (EXAM, controls only)
def trial():
    F = json.load(open(FITJ))
    if F["code"] != code_sha():
        raise SystemExit("the code changed since the fit")
    D, BN, Ms, A1 = load_all(); res = scores(D, BN, Ms, A1, np.random.default_rng(ai.SEED + 9)); out = dict(code=code_sha(), at=cbb.now(), note="controls only", controls={})
    for E in SETS:
        out["controls"][f"{E} T: right vs wrong gene's neurons"] = ctl_p(res[E], "r_T", "r_T_wrong"); out["controls"][f"{E} N: brain's neurons vs ordinary units"] = ctl_p(res[E], "r_N", "r_A")
    for k, v in out["controls"].items():
        print(f"{k:48s} n {v['n']:5d}  p {v['p']:.3g}  {'ok' if v['p'] < 0.05 else 'FAILS'}")
    json.dump(out, open(TRIALJ, "w"), indent=1, default=float)


# ---------------------------------------------------------------- 3: declare; 4: test (once)
TEXT = {"T": "{E}: THE AI MODEL WITH THE BRAIN'S LEARNT NEURONS (frozen, from the fold that never saw the gene's chromosome) BEATS THE AI MODEL AS IT IS (AI1 MAIN) -- r(AI2-T) minus r(AI1) over the test switch-offs the brain covers: gain rule (one-sided sign test p < 0.05 AND median gain >= +0.01).",
        "N": "{E}: THE AI MODEL WITH 16 NEURONS OF THE BRAIN'S KIND (hh2, He et al. 2024; fluid while learning) BEATS THE AI MODEL AS IT IS (AI1 MAIN) -- r(AI2-N) minus r(AI1): gain rule."}
CTL = {"T": "VOID unless the AI fed the right gene's brain neurons beats itself fed another test switch-off's brain neurons (one-sided sign test p < 0.05); BH over all AI2 claims; counts if PASS and q < 0.10.",
       "N": "VOID unless AI2-N beats arm A, the same AI with 16 ordinary (tanh) units trained the same way (one-sided sign test p < 0.05); BH over all AI2 claims; counts if PASS and q < 0.10."}
LOOK = {"GW": "first look for the AI models (the brain's own folds were scored on these switch-offs in cellfluid's 23-fold test)", **{E: "third look (CL11, AI1)" for E in ai.SCREENS}}


def declare():
    F = json.load(open(FITJ)); have = {json.loads(x)["id"] for x in open(LEDGER) if '"op": "declare"' in x}; commit = gx._git("rev-parse", "HEAD").stdout.strip(); new = []
    if F["code"] != code_sha():
        raise SystemExit("the code changed since the fit")
    with open(LEDGER, "a") as f:
        for arm in ("T", "N"):
            for E in SETS:
                cid = f"AI2-{arm}-{E}"
                if cid not in have:
                    f.write(json.dumps(dict(op="declare", id=cid, at=cbb.now(), code_sha=code_sha(), commit=commit, claim=TEXT[arm].format(E=E), controls=CTL[arm], caveat=LOOK[E],
                                            model_weights_sha={a: F["models"][a]["weights_sha"] for a in ARMS}), sort_keys=True) + "\n"); new.append(cid)
    print(len(new), "declared at", commit, "code", code_sha())


def test():
    head = gx._git("show", "HEAD:rem/atlas/cellbrain_ledger.jsonl").stdout; dec = {}
    for x in head.splitlines():
        if x.strip():
            j = json.loads(x)
            if j["op"] == "declare" and j["id"].startswith("AI2-"):
                dec[j["id"]] = j
    if not dec or any(v["code_sha"] != code_sha() for v in dec.values()):
        raise SystemExit("AI2 claims not declared in HEAD, or the code changed since")
    if any(json.loads(x)["op"] == "result" and json.loads(x)["id"].startswith("AI2-") for x in open(LEDGER)):
        raise SystemExit("already tested")
    F = json.load(open(FITJ))
    for a in ARMS:
        if hashlib.sha256(open(os.path.join(CACHE, f"ai2_{a}.pt"), "rb").read()).hexdigest()[:16] != F["models"][a]["weights_sha"]:
            raise SystemExit(f"weights of arm {a} changed since the fit")
    D, BN, Ms, A1 = load_all(); res = scores(D, BN, Ms, A1, np.random.default_rng(ai.SEED + 9)); claims, desc = {}, {}
    for E in SETS:
        claims[f"AI2-T-{E}"] = ai.gain(res[E], "r_T", "r_ai1", "r_T", "r_T_wrong", "right_beats_wrong_gene_neurons")
        claims[f"AI2-N-{E}"] = ai.gain(res[E], "r_N", "r_ai1", "r_N", "r_A", "brain_neurons_beat_ordinary_units")
    for E, rows in res.items():
        desc[E] = dict(n=len(rows), **{k: b10.med(rows, k)[0] for k in ("r_ai1", "r_T", "r_N", "r_A", "r_T_wrong", "r_brain") if b10.med(rows, k)[0] is not None})
        print(E, json.dumps({k: (round(v, 3) if isinstance(v, float) else v) for k, v in desc[E].items()}), flush=True)
    ids = sorted(c for c in claims if c in dec); ps = np.array([claims[c]["sign_p"] for c in ids]); o = np.argsort(ps); qv = np.empty_like(ps); prev = 1.0
    for rnk, i in reversed(list(enumerate(o, 1))):
        prev = min(prev, ps[i] * len(ps) / rnk); qv[i] = prev
    for c, x in zip(ids, qv):
        claims[c]["bh_q"] = float(x); claims[c]["counts"] = bool(claims[c]["verdict"] == "PASS" and x < 0.10)
    claims = {c: claims[c] for c in ids}
    json.dump(dict(code=code_sha(), at=cbb.now(), claims=claims, description=desc), open(TESTJ, "w"), indent=1, default=float); t = cbb.now()
    cbb.bank().add_many([Fact(f"CLAIM-{c}", "brainai2_test", claims[c], t[:10], t, "derived", {"name": "brainai2", "code_sha": code_sha()}, inputs=(cbb.layer("PERTURB10_RUNS")[0].ref, cbb.layer("XCELL_K562GW")[0].ref)) for c in claims])
    with open(LEDGER, "a") as f:
        for c in ids:
            f.write(json.dumps(dict(op="result", id=c, at=t, code_sha=code_sha(), **claims[c]), sort_keys=True, default=float) + "\n")
    for c in ids:
        x = claims[c]; print(f"{c:18s} {x['verdict']:16s} {x['median']:.3f} vs {x['median_comparison']:.3f} (diff {x['median_difference']:+.4f}, n {x['n']}, q {x['bh_q']:.3g})")


def smoke():
    ai.MAX_STEPS, ai.EVAL_EVERY = 20, 10; D = ai.Data(); BN = BrainNeurons(D.meas); print("brain neurons", len(BN.gi), "genes,", BN.secs, "s", flush=True)
    rws = covered(D, BN, [r for r in D.rows if r["E"] == "NADIG_K562" and r["split"] == "val"])[:200]; print("brain alone on K562 val", np.nanmedian([b10.pr(BN.of(r["tg"])[0], D.y(r)) for r in rws]))
    print("test rows", {E: len(v) for E, v in test_rows(D, BN).items()})
    for arm in ARMS:
        t0 = time.time(); Bm = Brain2(D, arm, BN); Bm.fit(lambda s: print(s, flush=True)); print(arm, "20 steps", round(time.time() - t0), "s", flush=True)


if __name__ == "__main__":
    {"fit": fit, "trial": trial, "declare": declare, "test": test, "smoke": smoke}[sys.argv[1]]()

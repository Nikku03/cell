"""MC1 -- the cell as a Markov chain: compute how a switched-off gene's signal spreads through known biology.

Asked by the user: "what if instead of heavy compute and doing physics every time, we just ran markov chain?" ... "go ahead, build the
markov chain and for test we can use l4 gpu from colab".

THE CHAIN. States are (gene, sign). Switching gene e off puts a walker on (e, -). Each step the walker moves along one known link
of the gene it is on, chosen with the link's transition probability, and keeps or flips its sign:
  tf_act   transcription factor -> target, activating (CollecTRI)          tf_rep   ... repressing (flips the sign)
  tf_unk   ... sign unknown                                                ppi      protein partners (Human Protein Atlas consensus)
  complex  gene -> protein complex -> gene (Complex Portal)                pathway  gene -> pathway of 2-100 genes -> gene (Reactome)
Transition probabilities start as 1 / (number of links of that kind) and each link type has a weight beta (its sign says whether the
walker's sign flips); the walker continues with probability gamma per step (else it stops), for 6 steps. A gene's predicted change =
the expected signed number of visits, computed exactly (the matrix form of running the chain infinitely often; no sampling noise).
MEASURED END POINTS: whenever the walker reaches a gene whose switch-off was measured in the same screen's training half, that
switch-off's measured response (minus the usual response) is added, weighted by the walker's visits at that step (eta_k); a row never
reaches its own measurement. Prediction = alpha x (knowledge-only visits) + the measured end points.
DESIGN HISTORY (DEV only, before any claim): the first version had no measured end points; on the DEV validation chromosomes its
prediction did not track the measured change at all (median r -0.001 to 0.002, same as the scrambled network), and even the plain
CollecTRI targets of strongly switched-off transcription factors moved only slightly (median -0.025 log2 vs other genes, 71% of 143
factors in the right direction). The knowledge-only part is kept and reported as r_chain_knowledge_only.
CELL TYPE: a gene that is off in the cell (low RNA) cannot pass the walker on or change: every gene has an open gate
sigmoid(a (RNA rank - t)), K562 / HepG2 / Jurkat RNA from DepMap 24Q4, RPE1 from the Human Protein Atlas.
LEARNT FROM DATA (DEV only): beta, gamma, the gate (a, t) and one weight per link (exp(rho), rho starts at 0 and is pulled back to 0),
trained to match the measured change minus the screen's usual response (1 - Pearson r) on switch-offs whose gene is on an odd
chromosome (DEV) except chromosomes 3, 11, 19 (validation, early stopping), in the K562 genome-wide screen and the four essential-gene
screens (K562, HepG2, Jurkat, RPE1; Nadig et al. 2025, figshare 29498366, CC BY 4.0).
CONTROL CHAIN: the same chain trained the same way on a scrambled network (every network gene relabelled at random: same shape,
wrong genes).
BASELINE (the brain's hand-built learner without the brain forecast, as CL10): usual response + related switch-offs (shared complex /
pathway / gene; leave-one-out) + the K562 genome-wide response of the same gene (screens only); BASE+CHAIN adds the chain. Weights by
least squares on the DEV validation switch-offs (which the chain never trained on).
TEST SETS (r over the 8,248 measured genes, target gene left out)
  K562GW    K562 genome-wide switch-offs on EXAM chromosomes (even autosomes) outside the brain's 3,740 genes: never scored in any test
  K562ESS / HEPG2ESS / JURKATESS / RPE1ESS   EXAM-chromosome switch-offs not exported (the CL11 fresh sets; fourth look)
CLAIMS (gain rule: one-sided sign test p < 0.05 AND median gain >= +0.01; BH over the 9; counts if PASS and q < 0.10)
  MC1-ADD-<SET>   (5)  BASE+CHAIN beats BASE
  MC1-CELL-<CELL> (4)  the chain with the cell's own gates beats the chain with a wrong cell's gates (K562 <- HepG2, HepG2 <- Jurkat,
                       Jurkat <- RPE1, RPE1 <- HepG2)
  Control for every claim (else VOID): the chain on the real network beats the chain on the scrambled network (sign test p < 0.05).
Run (Colab): python3 mc1.py run --work /content/work --out <results.json>
Practice check on DEV only (no EXAM row is scored): python3 mc1.py dev --tables <dir of the bank's xcell_*.npz> --collectri <tsv>
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import time
import urllib.request

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__)); BUNDLE = os.path.join(HERE, "mc_bundle.npz")
FS = "https://ndownloader.figshare.com/files/{}"
FILES = {"K562GW": (56075999, "70f1419a906719fb32442b3bf1449083"), "K562ESS": (56049056, "72b8deccb64c0f62f7becbd630d02382"),
         "HEPG2ESS": (56049065, "aa56f1ecf3d48d1121895d1eaa0796ee"), "JURKATESS": (56049071, "844e78051b1721bc27dcb6b6f9f84136"),
         "RPE1ESS": (56049083, "83215c46746e34b2319bb316fe51c6db")}
COLLECTRI_URL = "https://omnipathdb.org/interactions?datasets=collectri&genesymbols=yes&fields=sources,references,curation_effort&license=academic"
SETS = ["K562GW", "K562ESS", "HEPG2ESS", "JURKATESS", "RPE1ESS"]; SCREENS = SETS[1:]
CELL = {"K562GW": "K562", "K562ESS": "K562", "HEPG2ESS": "HepG2", "JURKATESS": "Jurkat", "RPE1ESS": "RPE1"}
WRONG = {"K562": "HepG2", "HepG2": "Jurkat", "Jurkat": "RPE1", "RPE1": "HepG2"}
DEVCH = {str(c) for c in range(1, 23, 2)}; EXAMCH = {str(c) for c in range(2, 23, 2)}; VALCH = {"3", "11", "19"}
TYPES = ["tf_act", "tf_rep", "tf_unk", "ppi", "complex", "pathway"]; DIRECT = TYPES[:4]; BIP = TYPES[4:]
BETA0 = [0.5, -0.5, 0.25, 0.25, 0.25, 0.25]
K_STEPS, BATCH, LR, MAX_EPOCHS, PATIENCE, L2_RHO, SEED = 6, 256, 0.01, 60, 5, 1e-3, 20261203


def code_sha():
    h = hashlib.sha256()
    for f in (os.path.abspath(__file__), BUNDLE):
        h.update(open(f, "rb").read())
    return h.hexdigest()[:16]


def log(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


# ---------------------------------------------------------------- downloads (progress bar with speed and time left)
def _md5(p):
    h = hashlib.md5()
    with open(p, "rb") as fh:
        for b in iter(lambda: fh.read(1 << 22), b""):
            h.update(b)
    return h.hexdigest()


def fetch(url, path, md5=None, label="", tries=5):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    if os.path.exists(path) and (md5 is None or _md5(path) == md5):
        log(f"{label}: already here"); return path
    for k in range(tries):
        try:
            h = hashlib.md5(); t0 = time.time(); done = 0; last = 0
            with urllib.request.urlopen(urllib.request.Request(url, headers={"User-Agent": "cell-research/1.0"}), timeout=900) as r, open(path + ".part", "wb") as fh:
                total = int(r.headers.get("Content-Length") or 0)
                for b in iter(lambda: r.read(1 << 22), b""):
                    fh.write(b); h.update(b); done += len(b)
                    if time.time() - last > 5:
                        last = time.time(); sp = done / max(last - t0, 1e-6); fr = done / total if total else 0
                        bar = "#" * int(30 * fr) + "." * (30 - int(30 * fr)); left = (total - done) / sp if total else 0
                        print(f"\r  {label} [{bar}] {done / 1e6:7.0f}/{total / 1e6:.0f} MB  {sp / 1e6:5.1f} MB/s  {left / 60:4.1f} min left", end="", flush=True)
            print()
            if md5 and h.hexdigest() != md5:
                raise IOError(f"md5 mismatch for {label}")
            os.replace(path + ".part", path); log(f"{label}: {done / 1e6:.0f} MB in {time.time() - t0:.0f} s"); return path
        except Exception as e:
            log(f"{label}: try {k + 1} failed ({e})")
            if k == tries - 1:
                raise
            time.sleep(5 * 2 ** k)


# ---------------------------------------------------------------- data
class Data:
    def __init__(self, tables=None, collectri=None, work="/content/work"):
        B = np.load(BUNDLE); self.B = B; self.meas = B["measured"].astype(str); G = len(self.meas); self.G = G; mi = {g: i for i, g in enumerate(self.meas)}; self.mi = mi
        self.Y, self.ens = {}, {}
        for T in SETS:
            if tables:
                z = np.load(os.path.join(tables, f"xcell_{T.lower()}.npz")); rows, cols, lfc = z["rows"].astype(str), z["cols"].astype(str), np.asarray(z["lfc"], np.float32)
            else:
                import pandas as pd
                p = fetch(FS.format(FILES[T][0]), os.path.join(work, f"{T}_Log2FoldChange.csv.gz"), FILES[T][1], T); log(f"{T}: reading")
                df = pd.read_csv(p, index_col=0, compression="gzip"); rows = np.array([str(x).split(".")[0] for x in df.index]); cols = np.array([str(x) for x in df.columns])
                lfc = df.to_numpy(dtype=np.float32); del df
            if list(cols) != list(B[f"cols_{T}"].astype(str)):
                raise SystemExit(f"{T}: the table's columns differ from the bundle's")
            rc = np.array([mi.get(r, -1) for r in rows]); ok = rc >= 0; Y = np.full((G, lfc.shape[1]), np.nan, np.float32); Y[rc[ok]] = lfc[ok]
            self.Y[T] = Y; self.ens[T] = B[f"colsens_{T}"].astype(str); log(f"{T}: {Y.shape[1]} switch-offs, {int(ok.sum())} of {G} measured genes")
        ch = dict(zip(B["chrom_gene"].astype(str), B["chrom"].astype(str))); brain = set(B["brain_genes"].astype(str)); self.rows = []
        for T in SETS:
            used = set(B[f"exported_{T}"].astype(str)) if T in SCREENS else brain
            for j, e in enumerate(self.ens[T]):
                c = ch.get(e)
                if not e or c is None:
                    continue
                split = ("val" if c in VALCH else "train") if c in DEVCH else ("exam" if (c in EXAMCH and e not in used) else None)
                if split:
                    self.rows.append(dict(T=T, j=j, e=e, split=split))
        self.gwi = {e: j for j, e in enumerate(self.ens["K562GW"]) if e}
        H = {**dict(zip(B["hgnc_ali_k"].astype(str), B["hgnc_ali_v"].astype(str))), **dict(zip(B["hgnc_sym_k"].astype(str), B["hgnc_sym_v"].astype(str)))}
        path = collectri or fetch(COLLECTRI_URL, os.path.join(work, "collectri.tsv"), None, "CollecTRI")
        import pandas as pd
        ct = pd.read_csv(path, sep="\t", dtype=str); a = np.array([H.get(x, "") for x in ct.source_genesymbol]); b = np.array([H.get(x, "") for x in ct.target_genesymbol])
        sign = np.where(ct.consensus_stimulation == "True", 1, np.where(ct.consensus_inhibition == "True", -1, 0)); keep = (a != "") & (b != "") & (a != b)
        self.tf = sorted({(x, y, int(s)) for x, y, s in zip(a[keep], b[keep], sign[keep])}); log(f"CollecTRI: {len(self.tf)} links ({len(ct)} rows)")
        self.sets = {k: (B[f"{k}_gene"].astype(str), B[f"{k}_set"].astype(int)) for k in BIP}; self.ppi = list(zip(B["ppi_a"].astype(str), B["ppi_b"].astype(str)))
        self.rna = {c: dict(zip(B[f"rna_{c}_gene"].astype(str), B[f"rna_{c}"].astype(float))) for c in ("K562", "HepG2", "Jurkat", "RPE1")}
        self.tok = {}
        for k in BIP:
            for g, s in zip(*self.sets[k]):
                self.tok.setdefault(g, set()).add(f"{k}:{s}")

    def y(self, r):
        v = self.Y[r["T"]][:, r["j"]].copy()
        if r["e"] in self.mi:
            v[self.mi[r["e"]]] = np.nan
        return v

    def k562(self, r):
        if r["T"] == "K562GW" or r["e"] not in self.gwi:
            return None
        v = self.Y["K562GW"][:, self.gwi[r["e"]]]; return np.where(np.isfinite(v), v - np.nanmean(v), 0.0).astype(np.float32)


# ---------------------------------------------------------------- the network
class Graph:
    def __init__(self, D, scramble=None):
        genes = set(D.meas) | {e for T in SETS for e in D.ens[T] if e} | {x for x, _, _ in D.tf} | {y for _, y, _ in D.tf} | {g for p in D.ppi for g in p} | {g for k in BIP for g in D.sets[k][0]}
        self.nodes = sorted(genes); idx = {g: i for i, g in enumerate(self.nodes)}; self.N = len(self.nodes); self.idx = idx
        net = sorted({x for x, _, _ in D.tf} | {y for _, y, _ in D.tf} | {g for p in D.ppi for g in p} | {g for k in BIP for g in D.sets[k][0]})
        lab = {g: g for g in net}
        if scramble is not None:
            perm = np.random.default_rng(scramble).permutation(len(net)); lab = {g: net[perm[i]] for i, g in enumerate(net)}
        L = lambda g: idx[lab[g]]
        self.direct = {}
        for t, s in (("tf_act", 1), ("tf_rep", -1), ("tf_unk", 0)):
            e = [(L(x), L(y)) for x, y, sg in D.tf if sg == s]; self.direct[t] = np.array(e, np.int64).reshape(-1, 2)
        pp = {(L(a), L(b)) for a, b in D.ppi if a != b} | {(L(b), L(a)) for a, b in D.ppi if a != b}; self.direct["ppi"] = np.array(sorted(pp), np.int64).reshape(-1, 2)
        self.bip = {k: (np.array([L(g) for g in D.sets[k][0]], np.int64), D.sets[k][1].astype(np.int64)) for k in BIP}
        self.meas_idx = np.array([idx[g] for g in D.meas], np.int64)

    def act(self, D, cell):
        """RNA rank of every node in the cell (0..1; 0.5 where unknown)."""
        v = np.array([D.rna[cell].get(g, np.nan) for g in self.nodes], float); ok = np.isfinite(v); out = np.full(self.N, 0.5, np.float32)
        out[ok] = (np.argsort(np.argsort(v[ok])) / max(ok.sum() - 1, 1)).astype(np.float32); return out


def chain_module(Gr, dev):
    import torch
    import torch.nn as nn

    class Chain(nn.Module):
        def __init__(self):
            super().__init__(); self.beta = nn.Parameter(torch.tensor(BETA0)); self.eta = nn.Parameter(-torch.ones(K_STEPS)); self.alpha = nn.Parameter(torch.tensor(1.0)); self.g_logit = nn.Parameter(torch.tensor(1.0)); self.gate_a = nn.Parameter(torch.tensor(8.0)); self.gate_t = nn.Parameter(torch.tensor(0.25))
            self.rho = nn.ParameterDict(); self.N = Gr.N
            for t in DIRECT:
                E = Gr.direct[t]; deg = np.bincount(E[:, 0], minlength=Gr.N) if len(E) else np.zeros(Gr.N)
                self.register_buffer(f"src_{t}", torch.tensor(E[:, 0])); self.register_buffer(f"dst_{t}", torch.tensor(E[:, 1]))
                self.register_buffer(f"w0_{t}", torch.tensor(1.0 / np.maximum(deg[E[:, 0]], 1), dtype=torch.float32)); self.rho[t] = nn.Parameter(torch.zeros(len(E)))
            for k in BIP:
                g, s = Gr.bip[k]; ns = int(s.max()) + 1 if len(s) else 1; ng = np.bincount(g, minlength=Gr.N); sz = np.bincount(s, minlength=ns)
                self.register_buffer(f"g_{k}", torch.tensor(g)); self.register_buffer(f"s_{k}", torch.tensor(s)); setattr(self, f"ns_{k}", ns)
                self.register_buffer(f"wgs_{k}", torch.tensor(1.0 / np.maximum(ng[g], 1), dtype=torch.float32)); self.register_buffer(f"wsg_{k}", torch.tensor(1.0 / np.maximum(sz[s] - 1, 1), dtype=torch.float32))
                self.rho[k] = nn.Parameter(torch.zeros(len(g)))

        def gate(self, act):
            return torch.sigmoid(self.gate_a * (act - self.gate_t))

        def step(self, X, g):
            Xg = X * g[:, None]; out = torch.zeros_like(X)
            for i, t in enumerate(DIRECT):
                src, dst = getattr(self, f"src_{t}"), getattr(self, f"dst_{t}")
                if len(src):
                    w = (getattr(self, f"w0_{t}") * torch.exp(self.rho[t]))[:, None]; out = out.index_add(0, dst, self.beta[i] * w * Xg[src])
            for i, k in enumerate(BIP, len(DIRECT)):
                gi, si = getattr(self, f"g_{k}"), getattr(self, f"s_{k}")
                if len(gi):
                    w = torch.exp(self.rho[k]); S = torch.zeros(getattr(self, f"ns_{k}"), X.shape[1], device=X.device).index_add(0, si, (getattr(self, f"wgs_{k}") * w)[:, None] * Xg[gi])
                    out = out.index_add(0, gi, self.beta[i] * (getattr(self, f"wsg_{k}") * w)[:, None] * S[si])
            return torch.sigmoid(self.g_logit) * out * g[:, None]

        def forward(self, start, act, mix, R=None, nodes=None, keep=None):
            """B switch-offs -> B x G predicted change. Knowledge part: alpha x the expected signed visits on the measured genes. Measured part
            (R given): every training switch-off the walker reaches at step k emits its measured response (minus usual), eta_k x visits x R
            (keep zeroes a row's own training switch-off, so no row sees its own answer)."""
            B = len(start); X = torch.zeros(self.N, B, device=act.device); X[start, torch.arange(B, device=act.device)] = -1.0; g = self.gate(act); acc = torch.zeros_like(X); em = None
            for k in range(K_STEPS):
                X = self.step(X, g); acc = acc + X
                if R is not None:
                    E = X[nodes] if keep is None else X[nodes] * keep; t = self.eta[k] * (E.T @ R); em = t if em is None else em + t
            out = self.alpha * acc[mix].T
            return out if em is None else out + em

        def params(self):
            return dict(beta=dict(zip(TYPES, [round(float(x), 4) for x in self.beta])), eta=[round(float(x), 4) for x in self.eta], alpha=round(float(self.alpha), 4), gamma=round(float(torch.sigmoid(self.g_logit)), 4), gate_a=round(float(self.gate_a), 3),
                        gate_t=round(float(self.gate_t), 3), links_moved={t: round(float((self.rho[t].abs() > 0.1).float().mean()), 4) if len(self.rho[t]) else None for t in TYPES})
    return Chain().to(dev)


def pearson_rows(torch, P, Y, M):
    n = M.sum(1).clamp(min=2); a = (P - (P * M).sum(1, keepdim=True) / n[:, None]) * M; b = (Y - (Y * M).sum(1, keepdim=True) / n[:, None]) * M
    return (a * b).sum(1) / torch.sqrt((a * a).sum(1) * (b * b).sum(1) + 1e-12)


def pr(a, b):
    ok = np.isfinite(a) & np.isfinite(b)
    if ok.sum() < 10:
        return np.nan
    a, b = a[ok] - a[ok].mean(), b[ok] - b[ok].mean(); d = np.sqrt((a * a).sum() * (b * b).sum()); return float((a * b).sum() / d) if d > 0 else np.nan


class Runner:
    def __init__(self, D, Gr, scramble, dev):
        import torch
        self.torch, self.D, self.Gr, self.dev = torch, D, Gr, dev; torch.manual_seed(SEED + (0 if scramble is None else 1)); self.model = chain_module(Gr, dev)
        self.acts = {c: torch.tensor(Gr.act(D, c), device=dev) for c in ("K562", "HepG2", "Jurkat", "RPE1")}; self.mix = torch.tensor(Gr.meas_idx, device=dev)
        tr = [r for r in D.rows if r["split"] == "train"]; self.usual = {T: np.nanmean(np.stack([D.Y[T][:, r["j"]] for r in tr if r["T"] == T], 1), 1) for T in SETS}
        self.R, self.nodes, self.pos = {}, {}, {}                                                       # the measured end points: each set's training switch-offs
        for T in SETS:
            rs = [r for r in tr if r["T"] == T]; Y = np.stack([D.Y[T][:, r["j"]] - self.usual[T] for r in rs]); self.R[T] = torch.tensor(np.nan_to_num(Y), dtype=torch.float32, device=dev)
            self.nodes[T] = torch.tensor([Gr.idx[r["e"]] for r in rs], device=dev); self.pos[T] = {}
            for k, r in enumerate(rs):
                self.pos[T].setdefault(r["e"], []).append(k)

    def run(self, rws, T, cell, emit=True):
        torch = self.torch; st = torch.tensor([self.Gr.idx[r["e"]] for r in rws], device=self.dev)
        if not emit:
            return self.model(st, self.acts[cell], self.mix)
        keep = None; hits = [(k, b) for b, r in enumerate(rws) for k in self.pos[T].get(r["e"], [])]
        if hits:
            keep = torch.ones(len(self.nodes[T]), len(rws), device=self.dev); keep[[k for k, _ in hits], [b for _, b in hits]] = 0.0
        return self.model(st, self.acts[cell], self.mix, self.R[T], self.nodes[T], keep)

    def predict(self, rows, cell=None, emit=True):
        torch = self.torch; out = []; self.model.eval()
        with torch.no_grad():
            for i in range(0, len(rows), 512):
                ch = rows[i:i + 512]; T = ch[0]["T"]; out.append(self.run(ch, T, cell or CELL[T], emit).float().cpu().numpy())
        return np.concatenate(out) if out else np.zeros((0, self.D.G), np.float32)

    def score(self, rows, cell=None):
        P = self.predict(rows, cell); return np.array([pr(P[i], self.D.y(r) - self.usual[r["T"]]) for i, r in enumerate(rows)])

    def fit(self, label):
        torch, D = self.torch, self.D; rng = np.random.default_rng(SEED); tr = {T: [r for r in D.rows if r["T"] == T and r["split"] == "train"] for T in SETS}
        va = {T: [r for r in D.rows if r["T"] == T and r["split"] == "val"] for T in SETS}; pT = np.sqrt([len(tr[T]) for T in SETS]); pT /= pT.sum(); nb = max(1, sum(len(v) for v in tr.values()) // BATCH)
        opt = torch.optim.Adam(self.model.parameters(), lr=LR); best, state, bad, hist = -1e9, None, 0, []; t0 = time.time()
        for ep in range(1, MAX_EPOCHS + 1):
            self.model.train()
            for _ in range(nb):
                T = SETS[int(rng.choice(len(SETS), p=pT))]; pick = rng.choice(len(tr[T]), size=min(BATCH, len(tr[T])), replace=False); rws = [tr[T][i] for i in pick]
                Y = np.stack([D.y(r) - self.usual[T] for r in rws]); M = np.isfinite(Y); st = torch.tensor([self.Gr.idx[r["e"]] for r in rws], device=self.dev)
                P = self.run(rws, T, CELL[T]); r_ = pearson_rows(torch, P, torch.tensor(np.nan_to_num(Y), device=self.dev), torch.tensor(M.astype(np.float32), device=self.dev))
                ok = torch.isfinite(r_); loss = (1 - r_[ok]).mean() + L2_RHO * sum((p ** 2).mean() for p in self.model.rho.values())
                opt.zero_grad(); loss.backward(); opt.step()
            med = {T: float(np.nanmedian(self.score(va[T]))) for T in SETS}; s = float(np.mean(list(med.values()))); hist.append(dict(epoch=ep, val=round(s, 4), secs=round(time.time() - t0)))
            log(f"{label} epoch {ep}: val {s:.4f} " + " ".join(f"{k}:{v:.3f}" for k, v in med.items()))
            if s > best + 1e-4:
                best, bad, state = s, 0, {k: v.detach().clone() for k, v in self.model.state_dict().items()}
            else:
                bad += 1
                if bad >= PATIENCE:
                    break
        self.model.load_state_dict(state); return dict(best_val=best, epochs=ep, history=hist, params=self.model.params())


# ---------------------------------------------------------------- baseline (CL10-style learner without the brain forecast) and base + chain
class Base:
    def __init__(self, D, T, pool_rows):
        from scipy import sparse
        self.D, self.T = D, T; self.rows = pool_rows; Y = np.stack([D.y(r) for r in pool_rows]); self.M = np.nan_to_num(Y).astype(np.float32); self.C = np.isfinite(Y).astype(np.float32)
        self.S, self.Cs = self.M.sum(0), self.C.sum(0); self.pos = {(r["T"], r["j"]): k for k, r in enumerate(pool_rows)}; toks = sorted({t for r in pool_rows for t in self.toks(r)} | {"_"}); self.ti = {t: i for i, t in enumerate(toks)}
        self.Tm = sparse.csr_matrix((np.ones(sum(len(self.toks(r)) for r in pool_rows)), ([k for k, r in enumerate(pool_rows) for _ in self.toks(r)], [self.ti[t] for r in pool_rows for t in self.toks(r)])), shape=(len(pool_rows), len(toks)))

    def toks(self, r):
        return {f"gene:{r['e']}"} | self.D.tok.get(r["e"], set())

    def sources(self, rows):
        """for each row: the usual response (leave-one-out) and the deviations [related, K562 memory]; batched."""
        out = []
        for i in range(0, len(rows), 256):
            ch = rows[i:i + 256]; Q = np.zeros((len(ch), len(self.ti)), np.float32)
            for b, r in enumerate(ch):
                Q[b, [self.ti[t] for t in self.toks(r) if t in self.ti]] = 1
            L = np.asarray((self.Tm @ Q.T).T, np.float32); me = [self.pos.get((r["T"], r["j"]), -1) for r in ch]
            for b, k in enumerate(me):
                if k >= 0:
                    L[b, k] = 0
            num, den = L @ self.M, L @ self.C
            for b, r in enumerate(ch):
                k = me[b]; s, c = (self.S - self.M[k], self.Cs - self.C[k]) if k >= 0 else (self.S, self.Cs); mu = np.where(c > 0, s / np.maximum(c, 1e-9), np.nan)
                rel = np.where(den[b] > 0, num[b] / np.maximum(den[b], 1e-9), np.nan) if L[b].sum() > 0 else None
                dv = np.where(np.isfinite(rel) & np.isfinite(mu), rel - mu, 0.0) if rel is not None else np.zeros(len(mu))
                k5 = self.D.k562(r); out.append((np.nan_to_num(mu), [dv, k5 if k5 is not None else np.zeros(len(mu))]))
        return out


def zs(v):
    v = np.where(np.isfinite(v), v, 0.0); s = v.std(); return (v - v.mean()) / s if s > 0 else np.zeros_like(v)


def ls(rows, feats, D):
    k = len(feats[0][1]); XtX, Xty = np.zeros((k, k)), np.zeros(k)
    for r, (mu, S) in zip(rows, feats):
        y = D.y(r); ok = np.isfinite(y)
        if ok.sum() < 10:
            continue
        A = np.stack([s[ok] for s in S], 1) / np.sqrt(ok.sum()); t = (y - mu)[ok] / np.sqrt(ok.sum()); XtX += A.T @ A; Xty += A.T @ t
    return np.linalg.solve(XtX + 1e-6 * np.eye(k) * max(np.trace(XtX), 1e-9) / k, Xty)


def sign_p(d):
    import math
    d = np.asarray([x for x in d if np.isfinite(x) and x != 0]); n = len(d); k = int((d > 0).sum())
    return 1.0 if n == 0 else float(sum(math.comb(n, i) for i in range(k, n + 1)) / 2 ** n)


def gain(rows, a, b, ca, cb):
    x = np.array([r[a] for r in rows], float); y = np.array([r[b] for r in rows], float); d = x - y; ok = np.isfinite(d); p = sign_p(d[ok]); passed = bool(p < 0.05 and np.median(d[ok]) >= 0.01)
    dc = np.array([r[ca] - r[cb] for r in rows], float); pc = sign_p(dc[np.isfinite(dc)])
    return dict(n=int(ok.sum()), median=float(np.median(x[ok])), median_comparison=float(np.median(y[ok])), median_difference=float(np.median(d[ok])), sign_p=p, passed=passed,
                controls=dict(real_network_beats_scrambled_p=pc, ok=bool(pc < 0.05)), verdict=("PASS" if passed else "FAIL") if pc < 0.05 else "VOID (controls)")


def evaluate(D, real, scr, split):
    """per set: rows of `split` scored by usual, base, base+chain, chain, scrambled chain, wrong-cell chain (screens)."""
    out, w = {}, {}
    for T in SETS:
        dv = [r for r in D.rows if r["T"] == T and r["split"] in ("train", "val")]; va = [r for r in D.rows if r["T"] == T and r["split"] == "val"]
        te = va if split == "val" else [r for r in D.rows if r["T"] == T and r["split"] == "exam"]
        bs = Base(D, T, dv); fv = bs.sources(va); cv = real.predict(va); ft = fv if split == "val" else bs.sources(te)
        ct = cv if split == "val" else real.predict(te); cs = scr.predict(te); ck = real.predict(te, emit=False); cw = real.predict(te, cell=WRONG[CELL[T]]) if T in SCREENS else None
        has_k = [i for i in (0, 1) if any(np.abs(f[1][i]).sum() > 0 for f in fv)]
        wb = ls(va, [(mu, [S[i] for i in has_k]) for mu, S in fv], D); wa = ls(va, [(mu, [S[i] for i in has_k] + [zs(c)]) for (mu, S), c in zip(fv, cv)], D)
        w[T] = dict(base=dict(zip([["related", "k562"][i] for i in has_k], np.round(wb, 4).tolist())), base_chain=dict(zip([["related", "k562"][i] for i in has_k] + ["chain"], np.round(wa, 4).tolist())))
        rows = []
        for i, r in enumerate(te):
            y = D.y(r); mu, S = ft[i]; Sb = [S[k] for k in has_k]; pb = mu + sum(a * s for a, s in zip(wb, Sb)); pa = mu + sum(a * s for a, s in zip(wa, Sb + [zs(ct[i])]))
            o = dict(id=r["e"], r_usual=pr(mu, y), r_base=pr(pb, y), r_add=pr(pa, y), r_chain=pr(ct[i], y - real.usual[T]), r_chain_scrambled=pr(cs[i], y - scr.usual[T]),
                     r_chain_knowledge_only=pr(ck[i], y - real.usual[T]))
            if cw is not None:
                o["r_chain_wrong_cell"] = pr(cw[i], y - real.usual[T])
            rows.append(o)
        out[T] = rows; log(f"{split} {T}: n {len(rows)} " + " ".join(f"{k}:{np.nanmedian([x[k] for x in rows]):.3f}" for k in rows[0] if k.startswith("r_")))
    return out, w


def summary(res):
    return {T: dict(n=len(rows), **{k: float(np.nanmedian([x[k] for x in rows])) for k in rows[0] if k.startswith("r_")}) for T, rows in res.items()}


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("step", choices=["run", "dev"]); ap.add_argument("--work", default="/content/work"); ap.add_argument("--out", default=None)
    ap.add_argument("--tables", default=None); ap.add_argument("--collectri", default=None); ap.add_argument("--max-epochs", type=int, default=None); a = ap.parse_args()
    global MAX_EPOCHS
    if a.max_epochs:
        MAX_EPOCHS = a.max_epochs
    import torch
    t0 = time.time(); dev = torch.device("cuda" if torch.cuda.is_available() else "cpu"); log("code", code_sha(), "device", dev, torch.cuda.get_device_name(0) if dev.type == "cuda" else "")
    D = Data(a.tables, a.collectri, a.work); counts = {T: {s: sum(r["T"] == T and r["split"] == s for r in D.rows) for s in ("train", "val", "exam")} for T in SETS}; log("rows", json.dumps(counts))
    Gr, Gs = Graph(D), Graph(D, scramble=SEED + 99); log(f"network: {Gr.N} genes; links " + ", ".join(f"{t} {len(Gr.direct[t])}" for t in DIRECT) + ", " + ", ".join(f"{k} {len(Gr.bip[k][0])} memberships" for k in BIP))
    real, scr = Runner(D, Gr, None, dev), Runner(D, Gs, 1, dev); fr = real.fit("real network"); fs = scr.fit("scrambled network")
    devres, wdev = evaluate(D, real, scr, "val"); out = dict(code=code_sha(), step=a.step, device=str(dev), rows=counts, network=dict(genes=Gr.N, **{t: int(len(Gr.direct[t])) for t in DIRECT}, **{k: int(len(Gr.bip[k][0])) for k in BIP}),
                                                             fit=dict(real=fr, scrambled=fs), dev=summary(devres), dev_note="DEV validation rows: base and base+chain weights were fitted on these same rows (in-sample)")
    if a.step == "run":
        res, w = evaluate(D, real, scr, "exam"); claims = {}
        for T in SETS:
            claims[f"MC1-ADD-{T}"] = gain(res[T], "r_add", "r_base", "r_chain", "r_chain_scrambled")
        for T in SCREENS:
            claims[f"MC1-CELL-{CELL[T]}"] = gain(res[T], "r_chain", "r_chain_wrong_cell", "r_chain", "r_chain_scrambled")
        ids = sorted(claims); ps = np.array([claims[c]["sign_p"] for c in ids]); o = np.argsort(ps); qv = np.empty_like(ps); prev = 1.0
        for rnk, i in reversed(list(enumerate(o, 1))):
            prev = min(prev, ps[i] * len(ps) / rnk); qv[i] = prev
        for c, x in zip(ids, qv):
            claims[c]["bh_q"] = float(x); claims[c]["counts"] = bool(claims[c]["verdict"] == "PASS" and x < 0.10)
        out.update(claims=claims, description=summary(res), weights=w)
        for c in ids:
            x = claims[c]; log(f"{c:18s} {x['verdict']:16s} {x['median']:.3f} vs {x['median_comparison']:.3f} (diff {x['median_difference']:+.4f}, n {x['n']}, q {x['bh_q']:.3g})")
    out["seconds"] = round(time.time() - t0); path = a.out or os.path.join(a.work, f"mc1_{a.step}.json"); os.makedirs(os.path.dirname(path), exist_ok=True)
    json.dump(out, open(path, "w"), indent=1, default=float); log("wrote", path, f"({out['seconds']} s)")


if __name__ == "__main__":
    main()

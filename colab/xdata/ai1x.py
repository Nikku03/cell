"""AI1X -- plan phase 4: the AI1 design retrained on the data at full size, then the practice gate. Runs in Colab on a GPU.

Asked by the user: "follow the plan and build it" ... "go ahead, build phase 4 and give me colab url" (rem/atlas/PLAN_SIGNAL.md).

DATA (the user's Drive, written by colab/xdata/pull.py; OPEN files only -- this script refuses any path with '__sealed' in it)
  knockdowns  8 open screens in 6 cell types (K562 x2, RPE1, Jurkat, HepG2, HCT116, H1 x2): valid switch-offs only (target expressed in
              control cells >= 0.08 and knocked down >= 10%); response over the brain's 8,248 genes, target gene left out
  drugs       Tahoe-100M open units with >= 20 treated cells (cell line x drug x dose x plate)
  cell        per gene, for every cell type and line: the screen's own control level (screens), DepMap 24Q4 RNA level and CRISPR
              dependency (downloaded here, figshare 27993248, CC BY 4.0) -- each with a 'known' flag
  links       Complex Portal complexes and Reactome pathways (colab/markov/mc_bundle.npz); drug targets, mechanism, SMILES (Tahoe metadata)
SPLITS (fixed in the code before the run; ledger P4-GATE)
  knockdowns  practice = target on chromosome 3, 11 or 19 in HCT116 and H1 (the cell types with sealed switch-offs), on chromosome 5, 13
              or 21 in K562, RPE1, Jurkat, HepG2 -- so a practice switch-off's response in the OTHER cell types is in training, as it will
              be in the final test; validation (early stopping) = chromosome 7 or 17 everywhere; training = the rest
  drugs       by (drug, cell line) pair, all doses and plates together: sha256('cellbrain-p4:' + drug key + '|' + line) mod 8 = 0 practice,
              1 validation, else training
MODEL (AI1's design; additions: drug targets / mechanism / SMILES pieces as perturbation tokens, DepMap atlas for every line)
  prediction[g] = base(g, cell) + sum_s source_s[g] * (gate_s(g, cell) + gate_s(perturbation)) + <perturbation vector, gene vector>
  sources (from training rows only; the row's own (drug, line) pair or own switch-off never counts):
    usual          the dataset's average response
    context        the same cell line's average response (drugs)
    elsewhere      the same switch-off in the other screens / the same drug and dose in the other lines (centred per dataset)
    related        perturbations sharing a complex, pathway, drug target or mechanism, same dataset
    related here   the same, same cell line (drugs)
    K562 target    the K562 genome-wide response of the switched-off gene / of the drug's targets
  gene side and perturbation side: 2-layer networks (64 / 128 units); loss 1 - Pearson r per row, weighted by the row's reliability
  (ceiling squared); a quarter of knockdown batches hide the dataset's own data (no usual / related, generic dataset vector, nothing
  from the same cell type) so the network learns to predict a cell type it has never seen from its atlas.
MODELS  MAIN (all open training rows); NEW-HCT116 and NEW-JURKAT (that cell type left out entirely: practice for the new-cell-type test)
PRACTICE GATE (written down before the run; decides which final-test families get their one look; share = r / ceiling, ceiling >= 0.45)
  G-PERT  new switch-offs in known cells: practice switch-offs of HCT116 and H1 (the cell types with sealed switch-offs); MAIN vs the best
          of {usual response, hand-built learner}; control: the right switch-off beats another practice switch-off of the same screen
  G-CELL  new cell types: NEW-HCT116 on HCT116 and NEW-JURKAT on Jurkat (switch-offs on training chromosomes, pooled); vs the best of
          {carry-over (the switch-off's average in the other cell types), generic knockdown response, nearest cell type's response};
          controls: the right cell's atlas beats a wrong one (HCT116 <- K562's, Jurkat <- RPE1's), each
  G-DRUG  new drug x line pairs: practice pairs measured on two plates (y = mean of the plates, ceiling from the two plates); MAIN vs the
          best of {usual, cell line's average, the same drug in other lines, hand-built learner}; control: right drug beats another
          practice drug in the same line
  each: PASS if median gain (share) >= +0.05, one-sided sign test p < 0.05, and the controls p < 0.05. 'Best' = highest median share on
  the family's rows. Also reported: share by screen for all six cell types, the old median r.
Run (Colab):  python3 ai1x.py run --data /content/drive/MyDrive/cellbrain_data --out /content/drive/MyDrive/cellbrain_ai --bundle ... --mc ...
              python3 ai1x.py trial ...   (tiny steps; checks the code paths)
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import sys
import time
import urllib.request

import numpy as np

PRACTICE_NEW, PRACTICE_OLD, VAL_CH = {"3", "11", "19"}, {"5", "13", "21"}, {"7", "17"}
OLD_CELLS = {"K562", "RPE1", "Jurkat", "HepG2"}
SCREENS = [("Replogle-GW-k562", "K562"), ("Replogle-E-k562", "K562"), ("Replogle-E-rpe1", "RPE1"), ("Nadig-JURKAT", "Jurkat"), ("Nadig-HEPG2", "HepG2"),
           ("Huang-HCT116", "HCT116"), ("Pan-GW-hESC", "H1"), ("VCC", "H1")]
GW = "Replogle-GW-k562"; TAHOE = "TAHOE"
NEW = {"HCT116": "K562", "Jurkat": "RPE1"}                    # left-out cell type -> the wrong cell whose atlas is the control
DEPMAP_NAMES = {"K562": ["K562"], "HepG2": ["HEPG2"], "Jurkat": ["JURKAT", "JURKATCLONEE61"], "HCT116": ["HCT116"], "RPE1": ["HTERTRPE1", "RPE1"],
                "HEK293T": ["HEK293T", "HEKTE", "HEK293"]}
DEPMAP = {"expr": "https://ndownloader.figshare.com/files/51065489", "dep": "https://ndownloader.figshare.com/files/51064667", "model": "https://ndownloader.figshare.com/files/51065297"}
MIN_CEIL, GAIN = 0.45, 0.05
LIT_CEIL = 0.42   # a literature experiment weighs as ceiling 0.42: what an independent repeat of the same gene reaches (r 0.18 across experiments on a trial),
                  # not its own within-experiment ceiling (about 0.97), which includes that experiment's batch
NPC, NGL, K, HG, HP, NS, NF = 64, 32, 32, 64, 128, 6, 6
KD = 0            # width of the knowledge vector of the switched-off gene (know.py sets it; 0 = none, the model as it always was)
SRC_NAMES = ["usual", "context", "elsewhere", "related", "related_here", "k562_target"]
MAX_STEPS, EVAL_EVERY, PATIENCE, BATCH, LR, ZS_SHARE, SEED = 12000, 500, 6, 48, 2e-3, 0.25, 20261205


def log(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


def H(s):
    return int(hashlib.sha256(s.encode()).hexdigest(), 16)


def drug_key(name):
    return re.sub(r"[^a-z0-9]", "", str(name).lower())


def objarr(L):
    a = np.empty(len(L), dtype=object)
    for i, x in enumerate(L):
        a[i] = x
    return a


def opn(path):
    assert "__sealed" not in os.path.basename(path), f"refusing to open sealed data before the claims are declared: {path}"
    return np.load(path, allow_pickle=False)


def fetch(url, path):
    if not os.path.exists(path):
        log("download", os.path.basename(path)); tmp = path + ".part"
        with urllib.request.urlopen(url, timeout=600) as r, open(tmp, "wb") as f:
            while True:
                b = r.read(8 << 20)
                if not b:
                    break
                f.write(b)
        os.replace(tmp, path)
    return path


# ---------------------------------------------------------------- data
class Data:
    def __init__(self, data, bundle, mc, work, max_rows=None, depmap=True, lit=None):
        t0 = time.time(); B = np.load(bundle); self.meas = B["measured"].astype(str); G = len(self.meas); self.G = G; self.mi = {e: i for i, e in enumerate(self.meas)}
        self.sym = dict(zip(B["hgnc_sym_k"].astype(str), B["hgnc_sym_v"].astype(str))); self.ali = dict(zip(B["hgnc_ali_k"].astype(str), B["hgnc_ali_v"].astype(str)))
        ens = lambda s: self.sym.get(s) or self.sym.get(str(s).upper()) or self.ali.get(s) or self.ali.get(str(s).upper()) or ""
        Z = np.load(mc); sets = {}
        for key in ("complex", "pathway"):
            for g, s in zip(Z[f"{key}_gene"].astype(str), Z[f"{key}_set"]):
                sets.setdefault(g, []).append(f"{key[:3]}:{int(s)}")
        self.sets = sets
        rows = dict(ds=[], cf=[], ctx=[], kind=[], split=[], R=[], ceil=[], pert=[], grp=[], cellname=[], tg=[], kd=[], dose=[], ltok=[], itok=[], line=[], drug=[], conc=[], plate=[], chrom=[], fam=[])
        self.extras = {} if lit is None else ({"LIT": lit} if "E" in lit else dict(lit))      # lit: one literature dict, or {name: dict} for several obtained datasets
        Ys = []; self.dsn = [d for d, _ in SCREENS] + [TAHOE] + list(self.extras); self.cellof = dict(SCREENS); self.lit_cell = {}
        for ds, cell in SCREENS:
            f = os.path.join(data, "screens", f"{ds}.npz")
            if not os.path.exists(f):
                log("missing", f); continue
            z = opn(f); tgt = z["target"].astype(str); ok = (tgt != "") & (z["tgt_ctrl"] >= 0.08) & (z["kd_frac"] >= 0.10)
            ix = np.nonzero(ok)[0][:max_rows]; E = np.asarray(z["E"][ix], np.float16); ch = z["chrom"].astype(str)[ix]; ce = z["ceiling"][ix]
            for k, i in enumerate(ix):
                e = tgt[i]; gi = self.mi.get(e, -1)
                if gi >= 0:
                    E[k, gi] = np.nan
                c = ch[k]; sp = 2 if c in (PRACTICE_OLD if cell in OLD_CELLS else PRACTICE_NEW) else 1 if c in VAL_CH else 0
                lt = sets.get(e, []); rows["ds"].append(self.dsn.index(ds)); rows["cf"].append("cell:" + cell); rows["ctx"].append(""); rows["kind"].append(0); rows["split"].append(sp)
                cc = float(ce[k]) if np.isfinite(ce[k]) else 0.0; rows["R"].append(cc * cc); rows["ceil"].append(cc); rows["pert"].append("ko:" + e); rows["grp"].append(f"ko:{e}|{ds}")
                rows["cellname"].append(cell); rows["tg"].append([e]); rows["kd"].append(float(z["kd_frac"][i])); rows["dose"].append(0.0); rows["ltok"].append(lt); rows["itok"].append(lt + ["gene:" + e])
                rows["line"].append(""); rows["drug"].append(""); rows["conc"].append(0.0); rows["plate"].append(""); rows["chrom"].append(c); rows["fam"].append(cell)
            Ys.append(E); log(f"{ds}: {len(ix)} valid switch-offs")
        self.ctrl = {}
        for ds, cell in SCREENS:
            f = os.path.join(data, "screens", f"{ds}__ctrl.npz")
            if os.path.exists(f) and cell not in self.ctrl:
                self.ctrl[cell] = opn(f)["ctrl"].astype(np.float32)
        td = os.path.join(data, "tahoe"); M = opn(os.path.join(td, "meta.npz")); dk = M["drug_key"].astype(str)
        dmeta = {k: dict(targets=[ens(t) for t in json.loads(tj)], moa=m, smi=s) for k, tj, m, s in zip(dk, M["targets"].astype(str), M["moa_fine"].astype(str), M["smiles"].astype(str))}
        self.line_depmap = {}
        cz = opn(os.path.join(td, "ceilings.npz")); cmap = {(f, int(r)): float(c) for f, r, c in zip(cz["part_file"].astype(str), cz["row"], cz["ceiling"])}
        parts = sorted(f for f in os.listdir(td) if re.match(r"part_\d+\.npz$", f))
        for f in parts:
            z = opn(os.path.join(td, f)); ok = np.nonzero(z["n_trt"] >= 20)[0][:None if max_rows is None else 10 * max_rows]; L = np.asarray(z["lfc"][ok], np.float16)
            for k, i in enumerate(ok):
                line, drug, conc = str(z["line"][i]), str(z["drug"][i]), float(z["conc"][i]); key = drug_key(drug); m = dmeta.get(key, dict(targets=[], moa="", smi=""))
                self.line_depmap[line] = str(z["depmap"][i]); h = H(f"cellbrain-p4:{key}|{line}") % 8; sp = 2 if h == 0 else 1 if h == 1 else 0
                tg = [t for t in m["targets"] if t]; lt = [f"drug:{key}", f"moa:{m['moa']}"] + [f"tgt:{t}" for t in tg] + [s for t in tg for s in self.sets.get(t, [])]
                smi = m["smi"]; st = sorted({f"smi:{H(smi[j:j + 3]) % 4096}" for j in range(max(0, len(smi) - 2))}) if smi and smi != "nan" else []
                cc = cmap.get((f, int(i)), np.nan); cc = float(cc) if np.isfinite(cc) else 0.0
                rows["ds"].append(self.dsn.index(TAHOE)); rows["cf"].append("line:" + line); rows["ctx"].append(line); rows["kind"].append(1); rows["split"].append(sp); rows["R"].append(cc * cc)
                rows["ceil"].append(cc); rows["pert"].append(f"drug:{key}@{conc:g}"); rows["grp"].append(f"pair:{key}|{line}"); rows["cellname"].append(line); rows["tg"].append(tg); rows["kd"].append(0.0)
                rows["dose"].append(float(np.log10(max(conc, 1e-3)) / 2)); rows["ltok"].append(lt); rows["itok"].append(lt + st); rows["line"].append(line); rows["drug"].append(key)
                rows["conc"].append(conc); rows["plate"].append(str(z["plate"][i])); rows["chrom"].append(""); rows["fam"].append("")
            Ys.append(L)
        log(f"Tahoe: {sum(r == self.dsn.index(TAHOE) for r in rows['ds'])} units with >= 20 cells")
        for xname, xd in self.extras.items():                                # what the eyes obtained (weblearn.py / aim.py): one more dataset each
            if not len(xd["E"]):
                continue
            chromd = dict(zip(B["chrom_gene"].astype(str), B["chrom"].astype(str))); nl = len(xd["E"]) if max_rows is None else min(len(xd["E"]), 10 * max_rows)
            sd_s = np.median([np.nanstd(y.astype(np.float32)) for Y_ in Ys[:len(SCREENS)] for y in Y_[::25]]); E = np.asarray(xd["E"][:nl], np.float32)
            sd_l = np.median(np.nanstd(E, 1)); sc_ = float(sd_s / max(sd_l, 1e-9)); self.lit_scale = sc_; E = (E * sc_).astype(np.float16)
            for k in range(nl):
                e = str(xd["gene"][k]); key = f"{xname}{int(xd['ctx'][k])}"; c = chromd.get(e, ""); cell = str(xd["cell"][k]); fam = str(xd["fam"][k]); lt = sets.get(e, [])
                if key not in self.ctrl:
                    self.ctrl[key] = np.asarray(xd["C"][int(xd["ctx"][k])], np.float32); self.lit_cell[key] = cell
                cc = LIT_CEIL if xname == "LIT" else float(xd["ceil"][k]); rows["ds"].append(self.dsn.index(xname)); rows["cf"].append("lit:" + key); rows["ctx"].append(""); rows["kind"].append(0)
                rows["split"].append(1 if c in VAL_CH else 0); rows["R"].append(cc * cc); rows["ceil"].append(cc); rows["pert"].append("ko:" + e); rows["grp"].append(f"ko:{e}|{key}")
                rows["cellname"].append(xname.lower() + ":" + (fam or cell)); rows["tg"].append([e]); rows["kd"].append(float(xd["kd"][k])); rows["dose"].append(0.0); rows["ltok"].append(lt)
                rows["itok"].append(lt + ["gene:" + e]); rows["line"].append(""); rows["drug"].append(""); rows["conc"].append(0.0); rows["plate"].append(""); rows["chrom"].append(c); rows["fam"].append(fam)
            Ys.append(E); log(f"{xname}: {nl} experiments obtained by the eyes, scaled by {sc_:.3f}")
        self.Y = np.concatenate(Ys); self.N = len(self.Y); self.r = {k: (objarr(v) if k in ("tg", "ltok", "itok") else np.array(v)) for k, v in rows.items()}
        r = self.r; r["R"] = r["R"].astype(np.float32); r["ceil"] = r["ceil"].astype(np.float32)
        self.cfn = sorted(set(r["cf"])); r["cfi"] = np.array([self.cfn.index(c) for c in r["cf"]])
        self.ctxn = sorted(set(c for c in r["ctx"] if c)); r["ctxi"] = np.array([self.ctxn.index(c) if c else -1 for c in r["ctx"]])
        self.pertn = sorted(set(r["pert"])); r["perti"] = self._ids(r["pert"], self.pertn)
        grp = {}; [grp.setdefault(g, []).append(i) for i, g in enumerate(r["grp"])]; self.partners = [grp[g] for g in r["grp"]]
        sp = {}; [sp.setdefault((p, c), []).append(i) for i, (p, c) in enumerate(zip(r["pert"], r["cellname"]))]; self.same_cell = [sp[(p, c)] for p, c in zip(r["pert"], r["cellname"])]
        samep = {}; [samep.setdefault((p, g), []).append(i) for i, (p, g) in enumerate(zip(r["pert"], r["grp"]))]; self.same_pert_own = [samep[(p, g)] for p, g in zip(r["pert"], r["grp"])]
        gwi = self.dsn.index(GW); gw = {r["tg"][i][0]: i for i in range(self.N) if r["ds"][i] == gwi}; self.gw_rows = [[gw[t] for t in r["tg"][i] if t in gw and gw[t] != i] for i in range(self.N)]
        self.extra_ds = [self.dsn.index(x) for x in self.extras]; nolit = ~np.isin(r["ds"], self.extra_ds)               # vocabularies: the tokens of the data without literature first (same order as before), new ones after

        def vocab(key):
            base, full = {}, {}
            for i in range(self.N):
                if r["split"][i] == 0:
                    for t in r[key][i]:
                        full[t] = full.get(t, 0) + 1
                        if nolit[i]:
                            base[t] = base.get(t, 0) + 1
            first = sorted(t for t, n in base.items() if n >= 2); more = sorted(t for t, n in full.items() if n >= 2 and base.get(t, 0) < 2)
            return {t: k for k, t in enumerate(first + more)}, len(first)
        self.lvocab, self.lv_base = vocab("ltok"); self.ivocab, self.iv_base = vocab("itok")
        self.depmap = depmap; self.cells = self._cellfeats(work); self.secs = round(time.time() - t0)
        log(f"data: {self.N} rows, {len(self.lvocab)} link tokens, {len(self.ivocab)} input tokens, {len(self.cfn)} cells / lines, {self.secs}s")

    @staticmethod
    def _ids(vals, names):
        m = {n: i for i, n in enumerate(names)}; return np.array([m[v] for v in vals])

    def _cellfeats(self, work):
        """per cell / line and gene: control level rank, DepMap RNA rank, DepMap dependency (each + known flag) -> [ncf x G x 6]"""
        import pandas as pd
        os.makedirs(work, exist_ok=True); G = self.G; X = np.zeros((len(self.cfn), G, NF), np.float32)
        if not self.depmap:
            for k, c in enumerate(self.cfn):
                name = c.split(":", 1)[1]
                if name in self.ctrl:
                    v = self.ctrl[name]; ok = np.isfinite(v); X[k, ok, 0] = (np.argsort(np.argsort(v[ok])) + 0.5) / max(ok.sum(), 1); X[k, ok, 3] = 1.0
            self.cell_known = {c: [float(X[k, :, 3 + j].mean()) for j in range(3)] for k, c in enumerate(self.cfn)}; return X
        mod = pd.read_csv(fetch(DEPMAP["model"], os.path.join(work, "Model.csv")), dtype=str); strip = lambda s: re.sub(r"[^A-Z0-9]", "", str(s).upper())
        byname = {}
        for a, n in zip(mod.ModelID, mod.StrippedCellLineName.fillna("")):
            byname.setdefault(strip(n), a)
        want = {}
        for c in self.cfn:
            kind, name = c.split(":", 1)
            if kind == "lit":                                                    # a literature experiment: its cell line by name, where DepMap has it
                cand = [strip(self.lit_cell.get(name, ""))] + [strip(x) for x in re.split(r"[\s(),/]+", self.lit_cell.get(name, ""))]
                want[c] = next((byname[n] for n in cand if len(n) >= 4 and n in byname), None)
            elif kind == "line":
                want[c] = self.line_depmap.get(name)
            else:
                want[c] = next((byname[n] for n in DEPMAP_NAMES.get(name, []) if n in byname), None)
        ids = {v for v in want.values() if v}; log("DepMap models:", {c: v for c, v in want.items() if c.startswith("cell:")})

        def table(url, fn):
            T = pd.read_csv(fetch(url, os.path.join(work, fn)), index_col=0); T = T[~T.index.duplicated()]; T = T.loc[[i for i in T.index if i in ids]]
            col = np.full(len(T.columns), -1)
            for j, c in enumerate(T.columns):
                s = str(c).split(" (")[0]; e = self.sym.get(s) or self.ali.get(s); col[j] = self.mi.get(e, -1) if e else -1
            out = {}
            for a, v in zip(T.index, T.values.astype(np.float32)):
                x = np.full(G, np.nan, np.float32); ok = col >= 0; x[col[ok]] = v[ok]; out[a] = x
            return out
        ex = table(DEPMAP["expr"], "expr.csv"); dp = table(DEPMAP["dep"], "dep.csv")

        def rank(v):
            o = np.full(G, np.nan, np.float32); ok = np.isfinite(v)
            if ok.sum() > 10:
                o[ok] = (np.argsort(np.argsort(v[ok])) + 0.5) / ok.sum()
            return o
        for k, c in enumerate(self.cfn):
            name = c.split(":", 1)[1]; vs = [rank(self.ctrl[name]) if name in self.ctrl else None, rank(ex[want[c]]) if want[c] in ex else None,
                                             np.clip(dp[want[c]], -2, 1) / 2 if want[c] in dp else None]
            for j, v in enumerate(vs):
                if v is not None:
                    ok = np.isfinite(v); X[k, ok, j] = v[ok]; X[k, ok, 3 + j] = 1.0
        self.cell_known = {c: [float(X[k, :, 3 + j].mean()) for j in range(3)] for k, c in enumerate(self.cfn)}
        return X


# ---------------------------------------------------------------- GPU side: sources from a pool of training rows
class Engine:
    def __init__(self, D, dev):
        import torch
        self.t, self.D, self.dev = torch, D, dev; t = torch; N, G = D.N, D.G
        self.Y = t.tensor(D.Y, dtype=t.float16, device=dev); self.M = t.isfinite(self.Y).to(t.float16); self.Y0 = t.nan_to_num(self.Y, nan=0.0)
        r = D.r; T = lambda a, dt=t.long: t.tensor(np.asarray(a), dtype=dt, device=dev)
        self.ds, self.cfi, self.ctxi, self.perti, self.kind = T(r["ds"]), T(r["cfi"]), T(r["ctxi"]), T(r["perti"]), T(r["kind"])
        self.split = T(r["split"]); self.R = T(r["R"], t.float32); self.kd = T(r["kd"], t.float32); self.dose = T(r["dose"], t.float32)
        self.cellname = r["cellname"]; self.cellcode = T(self._codes(r["cellname"]))
        V = len(D.lvocab); self.TL = t.zeros((N, max(V, 1)), dtype=t.float16, device=dev)
        ri = [i for i in range(N) for x in r["ltok"][i] if x in D.lvocab]; ci = [D.lvocab[x] for i in range(N) for x in r["ltok"][i] if x in D.lvocab]
        if ri:
            self.TL[T(ri), T(ci)] = 1.0
        self.pad = lambda L, m: T([(l + [-1] * m)[:m] for l in L])
        self.P = self.pad(D.partners, max(1, max(len(p) for p in D.partners))); self.Q = self.pad(D.same_pert_own, max(1, max(len(p) for p in D.same_pert_own)))
        self.QC = self.pad(D.same_cell, max(1, max(len(p) for p in D.same_cell))); self.GWR = self.pad(D.gw_rows, max(1, max(len(p) for p in D.gw_rows)))
        tgf = [[D.mi[e] for e in tg if e in D.mi] for tg in r["tg"]]; self.TG = self.pad(tgf, max(1, max(len(x) for x in tgf)))
        self.CF = t.tensor(D.cells, dtype=t.float32, device=dev); self.nds = len(D.dsn)
        self.gwi = D.dsn.index(GW); self.trust = t.ones(N, device=dev)       # how much a row counts as evidence about the same switch-off in OTHER datasets (aim.py sets it for obtained data)

    def _codes(self, names):
        if not hasattr(self, "_cn"):
            self._cn = {}
        return np.array([self._cn.setdefault(n, len(self._cn)) for n in names])

    def set_pool(self, inpool):
        """precompute group sums over the pool (bool numpy N)"""
        t = self.t; dev = self.dev; G = self.D.G; self.inpool = t.tensor(inpool, device=dev); pf = self.inpool.to(t.float32)
        Sds = t.zeros((self.nds, G), device=dev); Cds = t.zeros((self.nds, G), device=dev)
        for a in range(0, self.D.N, 4096):
            sl = slice(a, a + 4096); w = pf[sl][:, None]
            Sds.index_add_(0, self.ds[sl], self.Y0[sl].float() * w); Cds.index_add_(0, self.ds[sl], self.M[sl].float() * w)
        self.Sds, self.Cds = Sds, Cds; self.usual = t.where(Cds > 0, Sds / Cds.clamp(min=1), t.zeros_like(Sds))
        self.Yc0 = t.empty_like(self.Y0)
        for a in range(0, self.D.N, 4096):
            sl = slice(a, a + 4096); self.Yc0[sl] = ((self.Y0[sl].float() - self.usual[self.ds[sl]]) * self.M[sl].float()).half()
        nctx = max(1, len(self.D.ctxn)); npert = len(self.D.pertn)
        self.Sctx = t.zeros((nctx, G), device=dev); self.Cctx = t.zeros((nctx, G), device=dev); self.Sp = t.zeros((npert, G), device=dev); self.Cp = t.zeros((npert, G), device=dev)
        self.SpA = t.zeros((npert, G), device=dev)
        for a in range(0, self.D.N, 4096):
            sl = slice(a, a + 4096); w = pf[sl][:, None]; c = self.ctxi[sl]; okc = c >= 0
            yc, m = self.Yc0[sl].float() * w, self.M[sl].float() * w
            if okc.any():
                self.Sctx.index_add_(0, c[okc], yc[okc]); self.Cctx.index_add_(0, c[okc], m[okc])
            wt = w * self.trust[sl][:, None]
            self.Sp.index_add_(0, self.perti[sl], self.Yc0[sl].float() * wt); self.Cp.index_add_(0, self.perti[sl], self.M[sl].float() * wt); self.SpA.index_add_(0, self.perti[sl], self.Y0[sl].float() * wt)
        self.TLp = self.TL * self.inpool[:, None].to(t.float16)
        kd_ds = [d for d in range(self.nds) if self.D.dsn[d] != TAHOE and d not in self.D.extra_ds and self.Cds[d].sum() > 0]
        self.generic = {}
        for code in set(self.cellcode.tolist()):
            use = [d for d in kd_ds if self.D.cellof.get(self.D.dsn[d]) != self._name(code)]
            self.generic[code] = t.stack([self.usual[d] for d in use]).mean(0) if use else t.zeros(G, device=dev)

    def _name(self, code):
        inv = {v: k for k, v in self._cn.items()}; return inv[code]

    def _gsum(self, X, idx, trust=False):
        """sum over padded index lists (B x m, -1 pad) of rows of X that are in the pool (trust: weighted as evidence for other datasets)"""
        t = self.t; iz = idx.clamp(min=0); ok = (idx >= 0) & self.inpool[iz]; w = ok.to(t.float32)
        if trust:
            w = w * self.trust[iz]
        return (X[iz].float() * w[:, :, None]).sum(1)

    def sources(self, b, zs=False):
        """b: LongTensor rows of ONE dataset -> src [B x NS x G], flags [B x NS]"""
        t = self.t; B = len(b); G = self.D.G; d = int(self.ds[b[0]]); src = t.zeros((B, NS, G), device=self.dev); fl = t.zeros((B, NS), device=self.dev)
        P = self.P[b]; own_y, own_m, own_c = self._gsum(self.Y0, P), self._gsum(self.M, P), self._gsum(self.Yc0, P)

        def mean(S, C):                                                # counts are whole numbers for our own data; obtained data count by their trust (< 1), shrunk toward 0
            return t.where(C > 0.02, S / C.clamp(min=1), t.zeros_like(S)), (C > 0.02).any(1).float()

        def wmean(S, C):
            return t.where(C > 1e-4, S / C.clamp(min=1e-4), t.zeros_like(S)), (C > 1e-4).any(1).float()
        if zs:
            src[:, 0] = t.stack([self.generic[int(c)] for c in self.cellcode[b]]); fl[:, 0] = 1.0
            Q = self.QC[b]
        else:
            src[:, 0], fl[:, 0] = mean(self.Sds[d][None] - own_y, self.Cds[d][None] - own_m)
            c = self.ctxi[b]
            if bool((c >= 0).all()):
                src[:, 1], fl[:, 1] = mean(self.Sctx[c] - own_c, self.Cctx[c] - own_m)
            Q = self.Q[b]
        p = self.perti[b]; src[:, 2], fl[:, 2] = mean(self.Sp[p] - self._gsum(self.Yc0, Q, True), self.Cp[p] - self._gsum(self.M, Q, True))
        if not zs:
            lm = getattr(self, "lmax", None); link = (self.TL[b] @ self.TLp.T) if lm is None else (self.TL[b][:, :lm] @ self.TLp[:, :lm].T); link = link * (self.ds == d)[None, :].to(link.dtype)
            pz = P.clamp(min=0); link.scatter_(1, pz, t.where(P >= 0, t.zeros_like(pz, dtype=link.dtype), link.gather(1, pz)))
            if bool((self.ctxi[b] >= 0).all()):
                lh = link * (self.ctxi[None, :] == self.ctxi[b][:, None]).to(link.dtype); lh = lh / lh.sum(1, keepdim=True).clamp(min=1)
                src[:, 4], fl[:, 4] = wmean((lh @ self.Yc0).float(), (lh @ self.M).float())
            link = link / link.sum(1, keepdim=True).clamp(min=1); src[:, 3], fl[:, 3] = wmean((link @ self.Yc0).float(), (link @ self.M).float())
        g = self.GWR[b]
        if zs:
            g = t.where(self.cellcode[g.clamp(min=0)] == self.cellcode[b][:, None], t.full_like(g, -1), g)
        src[:, 5], fl[:, 5] = mean(self._gsum(self.Yc0, g), self._gsum(self.M, g))
        return src, fl

    def carry(self, b):
        """absolute: the switch-off's average measured response in the other cell types (pool rows)"""
        t = self.t; p = self.perti[b]; Q = self.QC[b]; S = self.SpA[p] - self._gsum(self.Y0, Q, True); C = self.Cp[p] - self._gsum(self.M, Q, True)
        return t.where(C > 0.5, S / C.clamp(min=1), t.full_like(S, float("nan")))


def torch_net():
    import torch
    import torch.nn as nn

    class Net(nn.Module):
        def __init__(self, G, V, nds, PC, GL):
            super().__init__()
            self.register_buffer("PC", torch.tensor(PC)); self.register_buffer("GL", torch.tensor(GL))
            self.gemb = nn.Embedding(G, 16); self.demb = nn.Embedding(nds + 1, 8); self.tok = nn.EmbeddingBag(max(V, 1), 32, mode="mean")
            self.g = nn.Sequential(nn.Linear(16 + NGL + NF + 8, HG), nn.GELU(), nn.Linear(HG, HG), nn.GELU()); self.gh = nn.Linear(HG, K + 1 + NS)
            self.p = nn.Sequential(nn.Linear(32 + 2 * (NPC + 1) + NF + NS + 3 + 8 + KD, HP), nn.GELU(), nn.Dropout(0.1), nn.Linear(HP, HP), nn.GELU()); self.ph = nn.Linear(HP, K + NS)
            with torch.no_grad():
                for m in (self.gh, self.ph):
                    m.weight.mul_(0.1); m.bias.zero_()
                self.gh.bias[K + 1] = 1.0; self.gh.bias[K + 2:K + 1 + NS] = 0.3
                nn.init.normal_(self.gemb.weight, std=0.1); nn.init.normal_(self.tok.weight, std=0.1)

        def gene_side(self, Fx, e):
            G = Fx.shape[0]; return self.gh(self.g(torch.cat([self.gemb.weight, self.GL, Fx, self.demb.weight[e].expand(G, -1)], 1)))

        def forward(self, x):
            s3, s6 = x["src"][:, 2], x["src"][:, 5]
            pin = torch.cat([self.tok(x["tok"], x["off"]), s3 @ self.PC, x["fl"][:, 2:3], s6 @ self.PC, x["fl"][:, 5:6], x["tgtf"], x["fl"], x["kd"][:, None], x["dose"][:, None],
                             x["kind"][:, None], self.demb(x["e"])] + ([x["kv"]] if "kv" in x else []), 1)
            ph = self.ph(self.p(pin)); phi, alpha = ph[:, :K], ph[:, K:]
            gs = torch.stack([self.gene_side(F, int(e)) for F, e in zip(x["uF"], x["ue"])])[x["gi"]]
            psi, base, a = gs[..., :K], gs[..., K], gs[..., K + 1:]
            return base + (x["src"] * (a.transpose(1, 2) + alpha[:, :, None])).sum(1) + (psi * phi[:, None, :]).sum(2)
    return torch, nn, Net


def pearson(t, yh, y):
    m = t.isfinite(y).float(); y = t.nan_to_num(y); n = m.sum(1).clamp(min=2)
    a = (yh - (yh * m).sum(1, keepdim=True) / n[:, None]) * m; c = (y - (y * m).sum(1, keepdim=True) / n[:, None]) * m
    return (a * c).sum(1) / t.sqrt((a * a).sum(1) * (c * c).sum(1) + 1e-8)


_SVD = {}


class Model:
    def __init__(self, D, X, name, exclude=None):
        self.torch, nn, Net = torch_net(); t = self.torch; self.D, self.X, self.name, self.exclude = D, X, name, exclude
        t.manual_seed(SEED + (0 if exclude is None else sum(map(ord, exclude)))); r = D.r
        self.use = np.array([c != exclude for c in r["cellname"]]) if exclude else np.ones(D.N, bool)
        gw = np.nonzero((r["ds"] == D.dsn.index(GW)) & (r["split"] == 0) & self.use)[0]; key = hashlib.md5(gw.tobytes()).hexdigest()
        if key not in _SVD:
            Yg = t.nan_to_num(t.tensor(D.Y[gw], device=X.dev).float()).T; Yg = Yg - Yg.mean(1, keepdim=True); U_, S_, _ = t.linalg.svd(Yg, full_matrices=False)
            _SVD[key] = (U_[:, :max(NPC, NGL)].cpu().numpy(), S_[:max(NPC, NGL)].cpu().numpy())
        U_, S_ = _SVD[key]
        self.PC = np.zeros((D.G, NPC), np.float32); self.PC[:, :min(NPC, U_.shape[1])] = U_[:, :NPC]; gl = np.zeros((D.G, NGL), np.float32); k = min(NGL, U_.shape[1])
        gl[:, :k] = U_[:, :k] * S_[:k]; self.GL = ((gl - gl.mean(0)) / (gl.std(0) + 1e-9)).astype(np.float32)
        self.net = Net(D.G, len(D.ivocab), len(D.dsn), self.PC, self.GL).to(X.dev); self.generic_e = len(D.dsn)

    def inputs(self, b, zs=False, pert_from=None, cell_from=None):
        t = self.torch; X, D = self.X, self.D; bp = b if pert_from is None else pert_from
        src, fl = X.sources(bp, zs)
        if pert_from is not None:
            s_i, f_i = X.sources(b, zs); src[:, :2] = s_i[:, :2]; fl[:, :2] = f_i[:, :2]
        cf = X.cfi[b] if cell_from is None else cell_from
        uc, gi = t.unique(cf, return_inverse=True); e = self.generic_e if zs else int(X.ds[b[0]])
        TG = X.TG[bp]; okg = (TG >= 0).float(); Fb = X.CF[cf]
        tgtf = (Fb[t.arange(len(b), device=X.dev)[:, None], TG.clamp(min=0)] * okg[:, :, None]).sum(1) / okg.sum(1, keepdim=True).clamp(min=1)
        vm = getattr(self, "vmax", None) or len(D.ivocab) + 1; skip = getattr(self, "tok_skip", ())
        toks = [[D.ivocab[x] for x in D.r["itok"][int(i)] if x in D.ivocab and D.ivocab[x] < vm and D.ivocab[x] not in skip] for i in bp.tolist()]
        flat = [x for tk in toks for x in tk]; off = np.cumsum([0] + [len(tk) for tk in toks[:-1]])
        if not flat:
            flat = [0]
        x = dict(src=src, fl=fl, tgtf=tgtf, kd=X.kd[bp], dose=X.dose[bp], kind=X.kind[bp].float(), e=t.full((len(b),), e, device=X.dev, dtype=t.long),
                 tok=t.tensor(flat, device=X.dev), off=t.tensor(off, device=X.dev), uF=X.CF[uc], ue=[e] * len(uc), gi=gi)
        if KD:
            x["kv"] = X.kvec(bp)
        return x

    def predict(self, rows, zs=False, pert_from=None, cell_from=None, bs=64):
        t = self.torch; self.net.eval(); out = []
        with t.no_grad():
            for a in range(0, len(rows), bs):
                b = t.tensor(rows[a:a + bs], device=self.X.dev); pf = None if pert_from is None else t.tensor(pert_from[a:a + bs], device=self.X.dev)
                cf = None if cell_from is None else t.full((len(b),), cell_from, device=self.X.dev, dtype=t.long)
                out.append(self.net(self.inputs(b, zs, pf, cf)).float().cpu().numpy())
        return np.concatenate(out) if out else np.zeros((0, self.D.G), np.float32)

    def fit(self, steps=MAX_STEPS, eval_every=EVAL_EVERY):
        t = self.torch; D, X = self.D, self.X; r = D.r; rng = np.random.default_rng(SEED + len(self.name))
        X.set_pool((r["split"] == 0) & self.use); opt = t.optim.AdamW(self.net.parameters(), lr=LR, weight_decay=1e-4)
        tr = {d: np.nonzero((r["ds"] == d) & (r["split"] == 0) & self.use & (r["R"] > 0))[0] for d in range(len(D.dsn))}; tr = {d: v for d, v in tr.items() if len(v) >= 8}
        pd_ = np.array([np.sqrt(len(v)) for v in tr.values()]); pd_ /= pd_.sum(); dss = list(tr)
        va = np.nonzero((r["split"] == 1) & self.use & (r["ceil"] >= MIN_CEIL) & ~np.isin(r["ds"], D.extra_ds))[0]      # the stop rule looks at our own data only
        if len(va) > 3000:
            va = np.sort(rng.choice(va, 3000, replace=False))
        best, bad, hist, t0 = -9.0, 0, [], time.time(); state = None
        for step in range(1, steps + 1):
            self.net.train(); d = dss[rng.choice(len(dss), p=pd_)]; rows = rng.choice(tr[d], min(BATCH, len(tr[d])), replace=False)
            zs = D.dsn[d] != TAHOE and rng.random() < ZS_SHARE; b = t.tensor(rows, device=X.dev)
            yh = self.net(self.inputs(b, zs)); y = X.Y[b].float(); w = X.R[b].clamp(0.05, 1.0)
            loss = ((1 - pearson(t, yh, y)) * w).sum() / w.sum(); opt.zero_grad(); loss.backward(); t.nn.utils.clip_grad_norm_(self.net.parameters(), 1.0); opt.step()
            if step % eval_every == 0 or step == steps:
                sc = self.score_rows(va); v = float(np.mean([np.nanmedian(sc[r["ds"][va] == d]) for d in np.unique(r["ds"][va])])) if len(va) else -loss.item()
                hist.append(dict(step=step, loss=round(loss.item(), 4), val=round(v, 4))); log(f"{self.name} step {step} loss {loss.item():.4f} val share {v:.4f} ({time.time() - t0:.0f}s)")
                if v > best + 1e-4:
                    best, bad = v, 0; state = {k: x.detach().clone() for k, x in self.net.state_dict().items()}
                else:
                    bad += 1
                    if bad >= PATIENCE:
                        break
        if state is not None:
            self.net.load_state_dict(state)
        self.hist, self.best = hist, best; return self

    def score_rows(self, rows, **kw):
        if len(rows) == 0:
            return np.zeros(0)
        out = np.full(len(rows), np.nan); r = self.D.r
        for d in np.unique(r["ds"][rows]):
            k = np.nonzero(r["ds"][rows] == d)[0]; P = self.predict(rows[k], **kw); out[k] = rowr(P, self.D.Y[rows[k]].astype(np.float32)) / r["ceil"][rows[k]]
        return out


def rowr(P, Y):
    out = np.full(len(P), np.nan)
    for i in range(len(P)):
        m = np.isfinite(P[i]) & np.isfinite(Y[i])
        if m.sum() >= 20 and P[i][m].std() > 0 and Y[i][m].std() > 0:
            out[i] = np.corrcoef(P[i][m], Y[i][m])[0, 1]
    return out


def sign_p(diff):
    from scipy.stats import binomtest
    d = np.asarray(diff, float); d = d[np.isfinite(d) & (d != 0)]
    return float(binomtest(int((d > 0).sum()), len(d), 0.5, alternative="greater").pvalue) if len(d) else 1.0


def med(x):
    x = np.asarray(x, float); x = x[np.isfinite(x)]; return round(float(np.median(x)), 4) if len(x) else None


# ---------------------------------------------------------------- baselines
def src_np(model, rows, zs=False, bs=64):
    t = model.torch; X = model.X; S, F = [], []
    with t.no_grad():
        for a in range(0, len(rows), bs):
            b = t.tensor(rows[a:a + bs], device=X.dev); s, f = X.sources(b, zs); S.append(s.cpu().numpy()); F.append(f.cpu().numpy())
    return (np.concatenate(S), np.concatenate(F)) if S else (np.zeros((0, NS, model.D.G), np.float32), np.zeros((0, NS), np.float32))


def fit_linear(model, rng, n=1500, only=None):
    """the hand-built learner: per dataset, y - usual ~ sum_s w_s source_s (least squares over training rows and genes)"""
    D = model.D; r = D.r; W = {}
    for d in (range(len(D.dsn)) if only is None else only):
        rows = np.nonzero((r["ds"] == d) & (r["split"] == 0) & model.use)[0]
        if len(rows) < 8:
            continue
        rows = np.sort(rng.choice(rows, min(n, len(rows)), replace=False)); A = np.zeros((NS - 1, NS - 1)); bvec = np.zeros(NS - 1)
        for a in range(0, len(rows), 256):
            S, _ = src_np(model, rows[a:a + 256]); Y = D.Y[rows[a:a + 256]].astype(np.float32); m = np.isfinite(Y); T = np.where(m, Y - S[:, 0], 0.0)
            Z = S[:, 1:] * m[:, None, :]; A += np.einsum("bsg,btg->st", Z, Z); bvec += np.einsum("bsg,bg->s", Z, T)
        W[d] = np.linalg.solve(A + 1e-3 * np.eye(NS - 1) * max(np.trace(A), 1e-6) / (NS - 1), bvec)
    return W


def unit_ceiling(Ya, Yb):
    m = np.isfinite(Ya) & np.isfinite(Yb)
    if m.sum() < 50:
        return np.nan, np.nan
    r = np.corrcoef(Ya[m], Yb[m])[0, 1]; R = 2 * r / (1 + r) if r > -1 else np.nan; return float(np.sqrt(max(R, 0.0))), r


# ---------------------------------------------------------------- practice
def practice(D, X, models, out, rng):
    r = D.r; M = models["MAIN"]; res = dict(screens={}, gates={})
    X.set_pool((r["split"] == 0) & M.use); W = fit_linear(M, rng); res["linear_weights"] = {D.dsn[d]: [round(float(x), 3) for x in w] for d, w in W.items()}

    def lin(S, d):
        return S[:, 0] + np.einsum("s,bsg->bg", W.get(d, np.zeros(NS - 1)), S[:, 1:])
    # --- knockdowns, known cells
    pert_rows = {}
    for d, ds in enumerate(D.dsn):
        if ds == TAHOE:
            continue
        rows = np.nonzero((r["ds"] == d) & (r["split"] == 2) & (r["ceil"] >= MIN_CEIL))[0]
        if len(rows) < 5:
            continue
        S, _ = src_np(M, rows); Y = D.Y[rows].astype(np.float32); c = r["ceil"][rows]; perm = np.roll(rows, 1)
        sh = dict(ai=M.score_rows(rows), wrong=rowr(M.predict(rows, pert_from=perm), Y) / c, usual=rowr(S[:, 0], Y) / c, learner=rowr(lin(S, d), Y) / c)
        pert_rows[ds] = (rows, sh); res["screens"][ds] = dict(cell=D.cellof[ds], n=int(len(rows)), share={k: med(v) for k, v in sh.items()},
                                                              old_median_r={k: med(v * c) for k, v in sh.items()})
        log(ds, res["screens"][ds])
    res["gates"]["G-PERT"] = gate([pert_rows[k] for k in pert_rows if D.cellof[k] in ("HCT116", "H1")], ["usual", "learner"], ["wrong"])
    for cell in sorted({D.cellof[k] for k in pert_rows}):
        res["gates"][f"info-PERT-{cell}"] = gate([pert_rows[k] for k in pert_rows if D.cellof[k] == cell], ["usual", "learner"], ["wrong"])
    # --- new cell types (left-out models, zero-shot)
    cell_rows = []
    for cell, wrong in NEW.items():
        m = models.get(f"NEW-{cell}")
        if m is None:
            continue
        X.set_pool((r["split"] == 0) & m.use)
        rows = np.nonzero((r["cellname"] == cell) & (r["kind"] == 0) & (r["split"] == 0) & (r["ceil"] >= MIN_CEIL))[0]
        if len(rows) > 1500:
            rows = np.sort(rng.choice(rows, 1500, replace=False))
        if len(rows) < 5:
            continue
        Y = D.Y[rows].astype(np.float32); c = r["ceil"][rows]; S, _ = src_np(m, rows, zs=True); car = carry_np(m, rows)
        near = nearest_np(D, X, rows, cell, car); wc = D.cfn.index("cell:" + wrong)
        sh = dict(ai=m.score_rows(rows, zs=True), wrong=rowr(m.predict(rows, zs=True, cell_from=wc), Y) / c, carry=rowr(np.where(np.isfinite(car), car, S[:, 0]), Y) / c,
                  generic=rowr(S[:, 0], Y) / c, nearest=rowr(near, Y) / c)
        cell_rows.append((rows, sh)); res["screens"][f"NEW-{cell}"] = dict(n=int(len(rows)), share={k: med(v) for k, v in sh.items()}); log(f"NEW-{cell}", res["screens"][f"NEW-{cell}"])
        res["gates"][f"info-CELL-{cell}"] = gate([(rows, sh)], ["carry", "generic", "nearest"], ["wrong"])
    g = gate(cell_rows, ["carry", "generic", "nearest"], [])
    g["controls"] = {k.split("-")[-1]: res["gates"][k]["controls"] for k in res["gates"] if k.startswith("info-CELL-")}
    g["verdict"] = "PASS" if g.get("verdict") == "PASS" and len(g["controls"]) == len(NEW) and all(v["wrong"]["pass"] for v in g["controls"].values()) else "FAIL"
    res["gates"]["G-CELL"] = g
    # --- drugs: practice pairs measured on two plates
    X.set_pool((r["split"] == 0) & M.use); ti = D.dsn.index(TAHOE); rows = np.nonzero((r["ds"] == ti) & (r["split"] == 2))[0]; units = {}
    for i in rows:
        units.setdefault((r["line"][i], r["drug"][i], float(r["conc"][i])), []).append(i)
    U = [(k, sorted(v, key=lambda i: r["plate"][i])[:2]) for k, v in units.items() if len({r["plate"][i] for i in v}) >= 2]
    first = np.array([v[0] for _, v in U], int); yA = D.Y[first].astype(np.float32) if len(U) else np.zeros((0, D.G), np.float32)
    yB = D.Y[np.array([v[1] for _, v in U], int)].astype(np.float32) if len(U) else yA; cu = np.array([unit_ceiling(a, b)[0] for a, b in zip(yA, yB)]) if len(U) else np.zeros(0)
    Ym = np.where(np.isfinite(yA) & np.isfinite(yB), (yA + yB) / 2, np.nan); keep = np.nonzero(cu >= MIN_CEIL)[0]
    res["drug_units"] = dict(practice_pairs_two_plates=int(len(U)), with_signal=int(len(keep)), median_ceiling=med(cu))
    if len(keep) >= 5:
        rows, Y, c = first[keep], Ym[keep], cu[keep]; S, _ = src_np(M, rows)
        lines = r["line"][rows]; perm = rows.copy()
        for ln in np.unique(lines):
            k = np.nonzero(lines == ln)[0]; perm[k] = np.roll(rows[k], 1)
        P = M.predict(rows); sh = dict(ai=rowr(P, Y) / c, wrong=rowr(M.predict(rows, pert_from=perm), Y) / c, usual=rowr(S[:, 0], Y) / c, line=rowr(S[:, 0] + S[:, 1], Y) / c,
                                       same_drug=rowr(S[:, 0] + S[:, 2], Y) / c, learner=rowr(lin(S, ti), Y) / c)
        same = perm == rows; sh["wrong"][same] = np.nan
        res["screens"][TAHOE] = dict(n=int(len(rows)), share={k: med(v) for k, v in sh.items()}, old_median_r={k: med(v * c) for k, v in sh.items()}); log(TAHOE, res["screens"][TAHOE])
        res["gates"]["G-DRUG"] = gate([(rows, sh)], ["usual", "line", "same_drug", "learner"], ["wrong"])
    else:
        res["gates"]["G-DRUG"] = dict(verdict="NOT RUN (fewer than 5 practice drug units with signal)")
    return res


def carry_np(m, rows, bs=64):
    t = m.torch; out = []
    with t.no_grad():
        for a in range(0, len(rows), bs):
            out.append(m.X.carry(t.tensor(rows[a:a + bs], device=m.X.dev)).cpu().numpy())
    return np.concatenate(out)


def nearest_np(D, X, rows, cell, carry):
    """the same switch-off in the single most similar other cell type (by the atlas: RNA level ranks), else carry-over"""
    r = D.r; inpool = X.inpool.cpu().numpy(); me = D.cells[D.cfn.index("cell:" + cell)]; sims = {}
    for c in sorted({x for x in r["cellname"][r["kind"] == 0] if x != cell and "cell:" + x in D.cfn}):
        o = D.cells[D.cfn.index("cell:" + c)]; ok = (me[:, 4] > 0) & (o[:, 4] > 0)
        if ok.sum() < 100:
            ok = (me[:, 3] > 0) & (o[:, 3] > 0); j = 0
        else:
            j = 1
        sims[c] = np.corrcoef(me[ok, j], o[ok, j])[0, 1] if ok.sum() > 100 else -1
    order = sorted(sims, key=lambda c: -sims[c]); idx = {}
    for i in np.nonzero(inpool & (r["kind"] == 0))[0]:
        idx.setdefault((r["pert"][i], r["cellname"][i]), i)
    out = carry.copy()
    for k, i in enumerate(rows):
        for c in order:
            j = idx.get((r["pert"][i], c))
            if j is not None:
                out[k] = D.Y[j].astype(np.float32); break
    return out


def gate(parts, baselines, controls):
    if not parts:
        return dict(verdict="NOT RUN (no rows)")
    sh = {k: np.concatenate([p[1][k] for p in parts]) for k in parts[0][1]}; n = int(np.isfinite(sh["ai"]).sum())
    if n < 5:
        return dict(verdict="NOT RUN (fewer than 5 rows)", n=n)
    best = max(baselines, key=lambda b: med(sh[b]) if med(sh[b]) is not None else -9); diff = sh["ai"] - sh[best]
    g = dict(n=n, best_baseline=best, share={k: med(v) for k, v in sh.items()}, median_gain=med(diff), sign_p=sign_p(diff))
    g["controls"] = {c: dict(median_gain=med(sh["ai"] - sh[c]), sign_p=sign_p(sh["ai"] - sh[c]), pass_=None) for c in controls}
    for c in controls:
        g["controls"][c]["pass"] = g["controls"][c].pop("pass_") or g["controls"][c]["sign_p"] < 0.05
    ok = g["median_gain"] is not None and g["median_gain"] >= GAIN and g["sign_p"] < 0.05 and all(v["pass"] for v in g["controls"].values())
    g["verdict"] = "PASS" if ok else "FAIL"; return g


# ---------------------------------------------------------------- run
def run(a, trial=False):
    import torch
    dev = "cuda" if torch.cuda.is_available() else "cpu"; t0 = time.time(); os.makedirs(a.out, exist_ok=True); log("device", dev, torch.cuda.get_device_name(0) if dev == "cuda" else "")
    D = Data(a.data, a.bundle, a.mc, a.work, max_rows=60 if trial else None, depmap=not a.no_depmap); X = Engine(D, dev); rng = np.random.default_rng(SEED)
    steps, ev = (40, 20) if trial else (MAX_STEPS, EVAL_EVERY); models = {}
    for name, excl in [("MAIN", None)] + [(f"NEW-{c}", c) for c in NEW]:
        m = Model(D, X, name, excl).fit(steps, ev); models[name] = m
        torch.save(dict(state=m.net.state_dict(), hist=m.hist, best=m.best, exclude=excl, code=a.code), os.path.join(a.out, f"ai1x_{name}.pt"))
    res = practice(D, X, models, a.out, rng)
    res.update(code=a.code, device=dev, seconds=round(time.time() - t0), trial=trial, rows=int(D.N), split_counts={k: int((D.r["split"] == v).sum()) for k, v in (("train", 0), ("val", 1), ("practice", 2))},
               fit={k: dict(best_val=round(m.best, 4), steps=m.hist[-1]["step"] if m.hist else 0) for k, m in models.items()}, cell_atlas_known=D.cell_known)
    f = os.path.join(a.out, "ai1x_practice.json" if not trial else "ai1x_trial.json"); json.dump(res, open(f, "w"), indent=1, default=float)
    print("\nPRACTICE GATE (share of a repeat; PASS = AI beats the best baseline by >= 0.05 with sign p < 0.05 and the controls pass)")
    for k, g in res["gates"].items():
        if k.startswith("G-"):
            print(f"  {k:7s} {g.get('verdict')}: n {g.get('n')}, AI {g.get('share', {}).get('ai')}, best baseline {g.get('best_baseline')} "
                  f"{g.get('share', {}).get(g.get('best_baseline'))}, gain {g.get('median_gain')} (p {g.get('sign_p')})")
    print("saved:", f); return res


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("step", choices=["run", "trial"]); ap.add_argument("--data", required=True); ap.add_argument("--out", required=True)
    ap.add_argument("--bundle", required=True); ap.add_argument("--mc", required=True); ap.add_argument("--work", default="/content/ai1x_work"); ap.add_argument("--code", default=""); ap.add_argument("--no-depmap", action="store_true")
    a = ap.parse_args(); run(a, trial=a.step == "trial")


if __name__ == "__main__":
    main()

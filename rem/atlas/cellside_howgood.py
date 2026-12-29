"""How good is the side-data brain, in plain terms (a description of the 23 locked folds of cellside.py, not a claim).
For every side answer: of the switch-offs the frozen brain puts in its top 10% (on chromosomes it never saw), how many are really in the measured top 10%
(chance = 10%), and the same for the bottom 10%; with chromosome data only vs all data. For the response with readouts: the share of clear process moves
(a change beyond 2 sd of that process across switch-offs, as cellfluid_howgood.py) called in the right direction, without and with the readouts.
Run: python3 -I rem/atlas/cellside_howgood.py  -> outputs/cellside/how_good.json"""
import hashlib
import importlib.util
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__)); sys.argv = [sys.argv[0]]
s_ = importlib.util.spec_from_file_location("cellside", os.path.join(HERE, "cellside.py")); cs = importlib.util.module_from_spec(s_); s_.loader.exec_module(cs)


def side_preds():
    s = cs.sdata(); L = json.load(open(cs.LOCKJ))["folds"]; P = {k: np.full(s["Y"].shape, np.nan) for k in ("chrom", "whole")}
    for c in cs.ALLCH:
        f = cs.fold_path("side", c); assert hashlib.sha256(open(f, "rb").read()).hexdigest()[:16] == L[f"side_{c}"]["sha"]
        z = np.load(f); T = z["T"]; E = np.nonzero(s["chrom"] == c)[0]
        for k in P:
            m = dict(blk=json.loads(str(z[k + ".blk"])), T=T, YT=z[k + ".YT"]); assert cs.s_sha(m) == L[f"side_{c}"]["blocks"][k]; P[k][E] = cs.s_pred(s, m, k, E)
    return s, P


def hits(p, y, q=0.1):
    m = np.isfinite(y) & np.isfinite(p); p, y = p[m], y[m]; n = int(round(q * len(y))); top_p, top_y = np.argsort(-p)[:n], set(np.argsort(-y)[:n]); bot_p, bot_y = np.argsort(p)[:n], set(np.argsort(y)[:n])
    return float(np.mean([i in top_y for i in top_p])), float(np.mean([i in bot_y for i in bot_p]))


def cells_moves():
    d = cs.rdata(); L = json.load(open(cs.LOCKJ))["folds"]; out = {k: [] for k in ("whole", "readout")}; meas = []
    for c in cs.ALLCH:
        z = np.load(cs.fold_path("cells", c)); T = z["T"]; E = np.nonzero(d["chrom"] == c)[0]
        M = dict(readout=dict(blk=json.loads(str(z["readout.blk"])), tide=z["real.tide"], V=z["real.V"], PT=z["real.PT"], T=T)); assert cs.r_sha(M["readout"]) == L[f"cells_{c}"]["blocks"]["readout"]
        M["whole"] = cs._whole_locked(c, T)
        Mk = d["mask"][E].copy(); own = d["own"][E]; Mk[np.arange(len(E))[own >= 0], own[own >= 0]] = False; S = d["S"]
        meas.append(np.asarray((S @ np.where(Mk, d["R"][E], 0).T).T))
        for k in out:
            out[k].append(np.asarray((S @ np.where(Mk, cs.r_pred(d, M[k], k, E), 0).T).T))
    Y = np.concatenate(meas); mu = Y.mean(0, keepdims=True); clear = np.abs(Y - mu) > 2 * (Y.std(0, keepdims=True) + 1e-12)     # the rule of cellfluid_howgood.py: beyond 2 sd of that process across switch-offs
    P = {k: np.concatenate(v) for k, v in out.items()}; r = lambda a, b: np.corrcoef(a, b)[0, 1] if a.std() > 0 and b.std() > 0 else np.nan
    return dict(rule="a clear move: a process changes by more than 2 sd of that process across all switch-offs; direction judged against the process's average change (as cellfluid_howgood.py)",
                clear_moves=int(clear.sum()), switch_offs=int(len(Y)), direction_right={k: float(np.mean(np.sign(P[k] - mu)[clear] == np.sign(Y - mu)[clear])) for k in P},
                process_tracked_median_r={k: float(np.nanmedian([r(P[k][:, j], Y[:, j]) for j in range(Y.shape[1])])) for k in P})


def main():
    s, P = side_preds(); out = dict(what="description of the 23 locked folds of cellside.py (not a claim): every switch-off predicted by a frozen brain that never saw its chromosome", side={})
    sym = {}
    z = np.load(cs.cbb.layer("PERTURBSIDE_K562")[1]); sym = dict(zip(z["gene"].astype(str), z["symbol"].astype(str)))
    for j, a in enumerate(cs.NAMES):
        y = s["Y"][:, j]; row = dict(asked=cs.WORDS[a])
        for k in ("chrom", "whole"):
            t, b = hits(P[k][:, j], y); row[k] = dict(top10_right=t, bottom10_right=b)
        o = np.argsort(-np.nan_to_num(P["whole"][:, j], nan=-9))[:8]; row["brain_top8"] = [[sym.get(str(s["genes"][i]), str(s["genes"][i])), round(float(np.nanmean(y <= y[i])), 2)] for i in o]
        row["tested"] = a != "cells_captured"; out["side"][a] = row
    out["response_with_readouts"] = cells_moves()
    json.dump(out, open(os.path.join(cs.OUT, "how_good.json"), "w"), indent=1); print(json.dumps(out, indent=1)[:4000])


if __name__ == "__main__":
    main()

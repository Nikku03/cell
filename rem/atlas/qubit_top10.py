"""Top-10 guesses of the qubit brain (a description of the 23 locked folds of qubitbrain.py, not a claim).

Asked by the user: "out of sure and not sure, make it take top 10 guesses, and see out of 10 how much it gets right and how often".
For every switched-off gene (3,740; each predicted by the frozen fold that never saw its chromosome) the brain guesses, for each of the
cell's 998 processes, whether the process moves UP or DOWN compared with its usual change after a switch-off (the training switch-offs'
average). Its sureness about one guess = predicted move / its spread for that process (the qubit spreads of the 50 patterns carried to the
process). Per switched-off gene:
  surest 10        the 10 guesses it is surest about: how many of the 10 came true
  least sure 10    the 10 guesses it is least sure about
  random 10        10 of its guesses at random (what an average guess gets)
  current brain    the current brain's 10 biggest predicted moves (it has no spread; the frozen cellfluid folds)
and how often each score (0-10 right) happens over the 3,740 genes, overall and split into the genes the brain is surer about (the surer
half by its gene-level sureness, as in NRN-QB-CELL-C) and the less sure half. A coin flip gets 5 of 10.
Run: python3 -I rem/atlas/qubit_top10.py  -> outputs/qubitbrain/qb_top10.json"""
import importlib.util
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__)); sys.argv = [sys.argv[0]]
s_ = importlib.util.spec_from_file_location("qubitbrain", os.path.join(HERE, "qubitbrain.py")); qb = importlib.util.module_from_spec(s_); s_.loader.exec_module(qb)
fx, cl = qb.fx, qb.cl


def fold(D, c, rng):
    M = qb.load_fold("CELL", c); E = np.nonzero(D["chrom"] == c)[0]; m = M["q"]; cur = qb.current_locked("CELL", c, m["T"])
    pred, mu, var = qb.c_qpred(D, m, E); pc = fx.pred_arm(D, cur, "whole", E); S = D["S"]
    Mk = D["mask"][E].copy(); own = D["own"][E]; Mk[np.arange(len(E))[own >= 0], own[own >= 0]] = False
    proc = lambda G: np.asarray((S @ np.where(Mk, G, 0).T).T)
    pq, pcur, pm, pt = proc(pred), proc(pc), proc(D["R"][E]), proc(np.broadcast_to(m["tide"], pred.shape))
    SV = np.asarray(S @ np.asarray(m["V"], float).T); sd = np.sqrt(var @ (SV ** 2).T)                 # spread of each process guess
    up_q, up_c, up_m = np.sign(pq - pt), np.sign(pcur - pt), np.sign(pm - pt); z = np.abs(pq - pt) / sd; big_c = np.abs(pcur - pt)
    out = {k: [] for k in ("surest", "least_sure", "random", "current")}
    for i in range(len(E)):
        ok = up_m[i] != 0; idx = np.nonzero(ok)[0]
        right = lambda sel, up: int(np.sum(up[i, sel] == up_m[i, sel]))
        out["surest"].append(right(idx[np.argsort(-z[i, idx])[:10]], up_q)); out["least_sure"].append(right(idx[np.argsort(z[i, idx])[:10]], up_q))
        out["random"].append(right(rng.choice(idx, 10, replace=False), up_q)); out["current"].append(right(idx[np.argsort(-big_c[i, idx])[:10]], up_c))
    sure_gene = qb.c_sure(mu, var, json.load(open(qb.FITJ))["tasks"]["CELL"]["sureness"])
    return c, dict({k: v for k, v in out.items()}, gene_sure=sure_gene.tolist())


def summary(x):
    x = np.asarray(x); h = np.bincount(x, minlength=11)
    return dict(average_right=round(float(x.mean()), 2), share_10_of_10=round(float(np.mean(x == 10)), 3), share_9_or_more=round(float(np.mean(x >= 9)), 3), share_8_or_more=round(float(np.mean(x >= 8)), 3),
                share_5_or_less=round(float(np.mean(x <= 5)), 3), how_often={str(k): int(h[k]) for k in range(11)})


def main():
    D = fx.data(); rng = np.random.default_rng(20261221); parts = dict(fold(D, c, rng) for c in qb.ALLCH)
    allv = {k: np.concatenate([parts[c][k] for c in qb.ALLCH]) for k in ("surest", "least_sure", "random", "current")}
    gs = {c: np.asarray(parts[c]["gene_sure"]) for c in qb.ALLCH}; surer = np.concatenate([gs[c] >= np.median(gs[c]) for c in qb.ALLCH])   # surer half of each chromosome's genes
    out = dict(what="description of the 23 locked folds of qubitbrain.py (not a claim): per switched-off gene, how many of 10 guesses about which processes move up or down (against their usual change) came true",
               genes=int(len(allv["surest"])), coin_flip=5.0, overall={k: summary(v) for k, v in allv.items()},
               surer_genes={k: summary(v[surer]) for k, v in allv.items()}, less_sure_genes={k: summary(v[~surer]) for k, v in allv.items()})
    json.dump(out, open(os.path.join(qb.OUT, "qb_top10.json"), "w"), indent=1); print(json.dumps({k: out[k] for k in ("genes", "overall")}, indent=1))
    for g in ("surer_genes", "less_sure_genes"):
        print(g, {k: (v["average_right"], v["share_9_or_more"]) for k, v in out[g].items()})


if __name__ == "__main__":
    main()

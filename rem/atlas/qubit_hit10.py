"""Top-10 hits (a description of the 23 locked folds of qubitbrain.py, not a claim).

Asked by the user: "if we ask it to pick top 10 each time, how many times it has right answer in top 10."
The question, for every switched-off gene (3,740; each predicted by the frozen fold that never saw its chromosome): WHICH OF THE CELL'S
998 PROCESSES MOVES THE MOST (up or down, against its usual change after a switch-off)? The right answer = the process that moved most in
the measurement. The brain names 10; a hit = the right answer is among them. Pickers:
  qubit, biggest       the qubit brain's 10 biggest predicted moves
  qubit, surest        the qubit brain's 10 surest moves (predicted move / its spread)
  current brain        the current brain's 10 biggest predicted moves (the frozen cellfluid folds)
  same 10 every time   the 10 processes that most often moved most among the training switch-offs of the fold (no knowledge of the gene)
  random               10 of 998 at random: about 1%
Also: hits in the top 1, and the split into genes the brain is surer about / less sure about (as NRN-QB-CELL-C).
Run: python3 -I rem/atlas/qubit_hit10.py  -> outputs/qubitbrain/qb_hit10.json"""
import importlib.util
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__)); sys.argv = [sys.argv[0]]
s_ = importlib.util.spec_from_file_location("qubitbrain", os.path.join(HERE, "qubitbrain.py")); qb = importlib.util.module_from_spec(s_); s_.loader.exec_module(qb)
fx = qb.fx


def proc(D, rows, G):
    Mk = D["mask"][rows].copy(); own = D["own"][rows]; Mk[np.arange(len(rows))[own >= 0], own[own >= 0]] = False
    return np.asarray((D["S"] @ np.where(Mk, G, 0).T).T)


def fold(D, c):
    M = qb.load_fold("CELL", c); E = np.nonzero(D["chrom"] == c)[0]; m = M["q"]; T = m["T"]; tide = np.asarray(m["tide"], float); cur = qb.current_locked("CELL", c, T)
    pred, mu, var = qb.c_qpred(D, m, E); pc = fx.pred_arm(D, cur, "whole", E)
    pq, pcur, pm, pt = proc(D, E, pred), proc(D, E, pc), proc(D, E, D["R"][E]), proc(D, E, np.broadcast_to(tide, pred.shape))
    SV = np.asarray(D["S"] @ np.asarray(m["V"], float).T); sd = np.sqrt(var @ (SV ** 2).T)
    truth = np.argmax(np.abs(pm - pt), 1)
    trn = np.argmax(np.abs(proc(D, T, D["R"][T]) - proc(D, T, np.broadcast_to(tide, (len(T), len(tide))))), 1); same10 = np.argsort(-np.bincount(trn, minlength=pm.shape[1]), kind="stable")[:10]
    picks = dict(qubit_biggest=np.abs(pq - pt), qubit_surest=np.abs(pq - pt) / sd, current_brain=np.abs(pcur - pt))
    out = {k: dict(top10=[int(truth[i] in np.argsort(-s[i])[:10]) for i in range(len(E))], top1=[int(truth[i] == np.argmax(s[i])) for i in range(len(E))]) for k, s in picks.items()}
    out["same_10_every_time"] = dict(top10=[int(t in same10) for t in truth], top1=[int(t == same10[0]) for t in truth])
    return c, dict(out, gene_sure=qb.c_sure(mu, var, json.load(open(qb.FITJ))["tasks"]["CELL"]["sureness"]).tolist(), truth=truth.tolist())


def main():
    D = fx.data(); n_proc = D["S"].shape[0]; parts = dict(fold(D, c) for c in qb.ALLCH); keys = ("qubit_biggest", "qubit_surest", "current_brain", "same_10_every_time")
    gs = {c: np.asarray(parts[c]["gene_sure"]) for c in qb.ALLCH}; surer = np.concatenate([gs[c] >= np.median(gs[c]) for c in qb.ALLCH])
    hits = {k: {t: np.concatenate([parts[c][k][t] for c in qb.ALLCH]) for t in ("top10", "top1")} for k in keys}; n = len(surer)
    S = lambda sel: {k: dict(hits_in_top10=int(hits[k]["top10"][sel].sum()), share_top10=round(float(hits[k]["top10"][sel].mean()), 3), hits_in_top1=int(hits[k]["top1"][sel].sum()), share_top1=round(float(hits[k]["top1"][sel].mean()), 3)) for k in keys}
    truth = np.concatenate([parts[c]["truth"] for c in qb.ALLCH]); u, cnt = np.unique(truth, return_counts=True)
    out = dict(what="description of the 23 locked folds of qubitbrain.py (not a claim): for each switched-off gene, is the process that really moved most among the 10 the brain names?",
               genes=int(n), processes=int(n_proc), random_top10=round(10 / n_proc, 4), random_top1=round(1 / n_proc, 4), all_genes=S(np.ones(n, bool)), surer_genes=S(surer), less_sure_genes=S(~surer),
               right_answers=dict(different_processes=int(len(u)), most_common_share=round(float(cnt.max() / n), 3)))
    json.dump(out, open(os.path.join(qb.OUT, "qb_hit10.json"), "w"), indent=1); print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()

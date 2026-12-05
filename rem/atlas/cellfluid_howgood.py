"""How good is the fluid whole-cell brain? Descriptive look at the 23 locked folds (no new claim)."""
import sys, os, json, importlib.util, numpy as np, scipy.sparse as sp
HERE = "/home/user/cell/rem/atlas"; sys.argv = ["x"]
s = importlib.util.spec_from_file_location("cf", os.path.join(HERE, "cellfluid.py")); cf = importlib.util.module_from_spec(s); s.loader.exec_module(cf)
cl, cbb = cf.cl, cf.cbb
d = cf.data(); S = d["S"]; meas = d["measured"]; genes = d["genes"]; n = len(genes)
pw_names = json.load(open(cbb.layer("SETS_PATHWAY")[1])); mi = {g: i for i, g in enumerate(meas)}
pnames = [v["name"] for k, v in pw_names.items() if 15 <= len({mi[x] for x in v["members"] if x in mi}) <= 300]
PW, PC, PT_ = np.zeros((n, S.shape[0])), np.zeros((n, S.shape[0])), np.zeros((n, S.shape[0])); PM = np.zeros((n, S.shape[0])); RG = np.zeros(n); RC = np.zeros(n); RT = np.zeros(n)
def proc(Y, M):
    num = np.asarray((S @ np.where(M, Y, 0).T).T); den = np.asarray((S @ M.T.astype(float)).T); return num / np.maximum(den, 1e-9) * (den > 0)
for c in cf.ALLCH:
    z = np.load(cf.fold_path(c)); T, perm = z["T"], z["perm"]; E = np.nonzero(d["chrom"] == c)[0]
    M = {k: dict(blk=json.loads(str(z[k + ".blk"])), tide=z[k + ".tide"], V=z[k + ".V"], PT=z[k + ".PT"], T=T) for k in ("chrom", "whole")}
    Mask = d["mask"][E].copy(); own = d["own"][E]; Mask[np.arange(len(E))[own >= 0], own[own >= 0]] = False
    for k, arr in (("whole", PW), ("chrom", PC)):
        arr[E] = proc(cf.pred_arm(d, M[k], k, E), Mask)
    PT_[E] = proc(np.broadcast_to(M["chrom"]["tide"], (len(E), len(meas))), Mask); PM[E] = proc(d["R"][E], Mask)
def rrow(a, b):
    a = a - a.mean(1, keepdims=True); b = b - b.mean(1, keepdims=True); return (a * b).sum(1) / np.sqrt((a * a).sum(1) * (b * b).sum(1) + 1e-12)
out = {}
rw, rc, rt = rrow(PW, PM), rrow(PC, PM), rrow(PT_, PM)
out["process_r_median"] = dict(average=float(np.median(rt)), chromosome=float(np.median(rc)), whole=float(np.median(rw)))
out["share_switchoffs_r_over"] = {str(t): float((rw > t).mean()) for t in (0.3, 0.5, 0.7)}
# ceiling: the same switch-off measured in the K562 essential screen
z = np.load(cbb.layer("XCELL_K562ESS")[1]); ce = z["cols_ens"].astype(str); er = {g: i for i, g in enumerate(z["rows"].astype(str))}; ci = {g: i for i, g in enumerate(ce)}
common = np.array([er.get(g, -1) for g in meas]); okm = common >= 0; E2 = np.lfc = z["lfc"]
both = np.array([i for i in range(n) if genes[i] in ci]); Y2 = np.zeros((len(both), len(meas)), np.float32); M2 = np.zeros((len(both), len(meas)), bool)
for j, i in enumerate(both):
    v = z["lfc"][:, ci[genes[i]]].astype(np.float32); Y2[j, okm] = np.nan_to_num(v[common[okm]]); M2[j, okm] = np.isfinite(v[common[okm]])
M1 = d["mask"][both] & M2; own = d["own"][both]; M1[np.arange(len(both))[own >= 0], own[own >= 0]] = False
P1, P2 = proc(d["R"][both], M1), proc(Y2, M1)
rep = rrow(P2, P1); out["repeat_experiment"] = dict(switchoffs=int(len(both)), process_r_median=float(np.median(rep)), brain_on_same=float(np.median(rw[both])), average_on_same=float(np.median(rt[both])))
# direction of clear moves: process change beyond 2 sd of that process across all switch-offs
sd = PM.std(0, keepdims=True) + 1e-12; clear = np.abs(PM - PM.mean(0, keepdims=True)) > 2 * sd
dirs = lambda P: float((np.sign(P - PM.mean(0, keepdims=True))[clear] == np.sign(PM - PM.mean(0, keepdims=True))[clear]).mean())
out["clear_moves"] = dict(count=int(clear.sum()), per_switchoff_median=float(np.median(clear.sum(1))), direction_right=dict(average=dirs(PT_), chromosome=dirs(PC), whole=dirs(PW)))
# same for the repeat experiment on its switch-offs
cl2 = clear[both]; dev = lambda P: np.sign(P - PM.mean(0, keepdims=True)[0])
out["clear_moves"]["repeat_experiment_direction_right"] = float((dev(P2)[cl2] == dev(P1)[cl2]).mean()); out["clear_moves"]["whole_on_same"] = float((dev(PW[both])[cl2] == dev(P1)[cl2]).mean())
# processes: tracked across switch-offs
pr = np.array([np.corrcoef(PW[:, j], PM[:, j])[0, 1] if PM[:, j].std() > 0 else 0 for j in range(PM.shape[1])])
o = np.argsort(pr); out["processes_tracked"] = dict(median_r=float(np.median(pr)), share_over_0_5=float((pr > 0.5).mean()), best=[(pnames[j], round(float(pr[j]), 2)) for j in o[::-1][:8]], worst=[(pnames[j], round(float(pr[j]), 2)) for j in o[:5]])
# strong vs weak switch-offs
hits = np.abs(d["R"]).sum(1); t = np.quantile(hits, [1 / 3, 2 / 3]); grp = np.digitize(hits, t)
out["by_strength"] = {name: dict(whole=float(np.median(rw[grp == k])), average=float(np.median(rt[grp == k]))) for k, name in enumerate(("weakest third", "middle third", "strongest third"))}
print(json.dumps(out, indent=1))
json.dump(out, open("/home/user/cell/outputs/cellfluid/how_good.json", "w"), indent=1)
pc_ = np.array([np.corrcoef(PC[:, j], PM[:, j])[0, 1] if PM[:, j].std() > 0 and PC[:, j].std() > 0 else 0 for j in range(PM.shape[1])])
out["processes_tracked"]["chromosome_only_median_r"] = float(np.median(pc_)); out["processes_tracked"]["chromosome_only_share_over_0_5"] = float((pc_ > 0.5).mean())
strong = clear.sum(1) > 0; out["clear_moves"]["switchoffs_with_any"] = int(strong.sum()); out["clear_moves"]["median_per_switchoff_among_those"] = float(np.median(clear.sum(1)[strong]))
json.dump(out, open("/home/user/cell/outputs/cellfluid/how_good.json", "w"), indent=1); print(json.dumps({k: out[k] for k in ("processes_tracked", "clear_moves")}, indent=1)[:900])

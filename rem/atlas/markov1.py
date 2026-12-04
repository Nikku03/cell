"""MC1 bookkeeping on this computer: the Colab notebook, the declared claims, and recording the results that come back.

The test itself runs in Colab on an L4 GPU (colab/markov/mc1.py; see its docstring for the chain, the test sets and the claims).
  notebook <commit>   write colab/cellbrain_markov.ipynb pinned to that commit and to the code sha of mc1.py + bundle
  declare             write the 9 MC1 claims to the ledger (code sha, commit) before the notebook runs
  record <json>       check the results' code sha against the declarations, write results to the ledger and outputs/markov/
  notebook2 / declare2 / record2   the same for MC2 (colab/markov/mc2.py, colab/cellbrain_markov2.ipynb)
  notebook3 / declare3 / record3   the same for KIN1 (colab/markov/kin1.py, colab/cellbrain_kinetics.ipynb)
Run: python3 -I rem/atlas/markov1.py notebook <commit> | declare | record <path>
"""
from __future__ import annotations

import datetime
import hashlib
import importlib.util
import json
import os
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
R = lambda *p: os.path.normpath(os.path.join(HERE, "..", "..", *p))
MC = R("colab", "markov", "mc1.py"); NB = R("colab", "cellbrain_markov.ipynb"); LEDGER = os.path.join(HERE, "cellbrain_ledger.jsonl"); OUT = R("outputs", "markov")
BRANCH = "claude/vectorize-gex-propensity-zp09w8"; REPO = "Nikku03/cell"


def mc():
    s = importlib.util.spec_from_file_location("mc1", MC); m = importlib.util.module_from_spec(s); s.loader.exec_module(m); return m


def now():
    return datetime.datetime.now(datetime.timezone.utc).isoformat(timespec="seconds")


def git(*a):
    return subprocess.run(["git", *a], cwd=R(), capture_output=True, text=True).stdout.strip()


def cell(kind, src):
    c = dict(cell_type=kind, metadata={}, source=src)
    if kind == "code":
        c.update(execution_count=None, outputs=[])
    return c


def notebook(commit):
    code = mc().code_sha()
    if git("show", f"{commit}:colab/markov/mc1.py") != open(MC).read().rstrip("\n"):
        raise SystemExit("mc1.py at that commit differs from the working copy")
    raw = f"https://raw.githubusercontent.com/{REPO}/{commit}/colab/markov"
    cells = [
        cell("markdown", "# The cell as a Markov chain (MC1)\n\n"
             "A switched-off gene's signal spreads through known biology -- transcription factors and their targets (CollecTRI), protein partners, "
             "protein complexes, pathways -- as a Markov chain; each gene can pass the signal on only if it is on in that cell type. "
             "The chain's numbers are learnt from the practice half (DEV) of five CRISPRi screens and then tested once on switch-offs it never saw. "
             "The claims were written down before this notebook was made (ledger: MC1-*).\n\n"
             "**How to run:** Runtime -> Change runtime type -> **L4 GPU**, then Runtime -> **Run all**. It downloads about 1.4 GB "
             "(Nadig et al. 2025, figshare 29498366, CC BY 4.0) and CollecTRI (OmniPath, academic licence), trains two chains and tests them: about 30-60 minutes. "
             "The results (a small JSON file) are saved to your Google Drive in `cellbrain_markov/`. When it says **tell Claude it is ready**, tell Claude."),
        cell("code", "import torch\nprint('torch', torch.__version__)\nprint('GPU:', torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'NONE -- Runtime > Change runtime type > L4 GPU (it will still run on CPU, much slower)')"),
        cell("code", f"COMMIT = '{commit}'\nCODE = '{code}'\n"
             f"!mkdir -p /content/mc && curl -fsSL -o /content/mc/mc1.py {raw}/mc1.py && curl -fsSL -o /content/mc/mc_bundle.npz {raw}/mc_bundle.npz\n"
             "import hashlib\nh = hashlib.sha256()\nfor f in ('/content/mc/mc1.py', '/content/mc/mc_bundle.npz'):\n    h.update(open(f, 'rb').read())\n"
             "assert h.hexdigest()[:16] == CODE, 'the code is not the declared code'\nprint('code', CODE, 'at commit', COMMIT, '-- matches the declaration')"),
        cell("code", "from google.colab import drive\ndrive.mount('/content/drive')"),
        cell("code", "!python3 /content/mc/mc1.py run --work /content/work --out /content/drive/MyDrive/cellbrain_markov/mc1_results.json"),
        cell("code", "import json\nr = json.load(open('/content/drive/MyDrive/cellbrain_markov/mc1_results.json'))\nprint('code', r['code'], 'device', r['device'], 'seconds', r['seconds'])\n"
             "for c, x in r['claims'].items():\n    print(f\"{c:18s} {x['verdict']:16s} {x['median']:.3f} vs {x['median_comparison']:.3f}  q {x['bh_q']:.3g}\")\n"
             "print('\\nsaved to Google Drive: cellbrain_markov/mc1_results.json -- tell Claude it is ready')")]
    nb = dict(cells=cells, metadata=dict(accelerator="GPU", colab=dict(gpuType="L4", provenance=[]), kernelspec=dict(display_name="Python 3", name="python3"), language_info=dict(name="python")),
              nbformat=4, nbformat_minor=0)
    json.dump(nb, open(NB, "w"), indent=1); print("wrote", NB, "commit", commit, "code", code)
    print(f"https://colab.research.google.com/github/{REPO}/blob/{BRANCH}/colab/cellbrain_markov.ipynb")


SETS = ["K562GW", "K562ESS", "HEPG2ESS", "JURKATESS", "RPE1ESS"]; CELLS = {"K562ESS": "K562", "HEPG2ESS": "HepG2", "JURKATESS": "Jurkat", "RPE1ESS": "RPE1"}
LOOK = {"K562GW": "fresh: K562 genome-wide EXAM switch-offs outside the brain's 3,740 genes, never scored in any test", **{s: "fourth look (CL11, AI1, AI2)" for s in CELLS}}
TEXT = {"ADD": "{T}: THE MARKOV CHAIN ADDS TO THE BRAIN'S HAND-BUILT LEARNER -- r(base + chain, measured) minus r(base, measured) (base = usual + related switch-offs + K562 memory, weights on DEV validation rows): gain rule (one-sided sign test p < 0.05 AND median gain >= +0.01).",
        "CELL": "{C}: THE CHAIN WITH THIS CELL'S OWN OPEN GENES BEATS THE CHAIN WITH A WRONG CELL'S -- r(chain, measured minus usual) with the right vs the wrong cell's gates (K562 <- HepG2, HepG2 <- Jurkat, Jurkat <- RPE1, RPE1 <- HepG2): gain rule."}
CTL = "VOID unless the chain on the real network beats the same chain trained on a scrambled network (genes relabelled at random) on these rows (one-sided sign test p < 0.05); BH over the 9 MC1 claims; counts if PASS and q < 0.10."


def ids():
    return [(f"MC1-ADD-{T}", "ADD", T) for T in SETS] + [(f"MC1-CELL-{C}", "CELL", T) for T, C in CELLS.items()]


def declare():
    code = mc().code_sha(); commit = git("rev-parse", "HEAD"); have = {json.loads(x)["id"] for x in open(LEDGER) if '"op": "declare"' in x}; dev = os.path.join(OUT, "mc1_dev.json"); new = []
    dv = json.load(open(dev)) if os.path.exists(dev) else None
    if dv and dv["code"] != code:
        raise SystemExit("the DEV practice check ran on other code")
    with open(LEDGER, "a") as f:
        for cid, kind, T in ids():
            if cid not in have:
                f.write(json.dumps(dict(op="declare", id=cid, at=now(), code_sha=code, commit=commit, claim=TEXT[kind].format(T=T, C=CELLS.get(T, "")), controls=CTL, caveat=LOOK[T],
                                        runs_on="Colab L4 GPU (colab/cellbrain_markov.ipynb); data downloaded there from figshare 29498366 and OmniPath"), sort_keys=True) + "\n"); new.append(cid)
    print(len(new), "declared at", commit, "code", code)


def record(path):
    res = json.load(open(path)); dec = {}
    for x in open(LEDGER):
        j = json.loads(x)
        if j["op"] == "declare" and j["id"].startswith("MC1-"):
            dec[j["id"]] = j
    if any(v["code_sha"] != res["code"] for v in dec.values()):
        raise SystemExit("the results come from other code than the declared one")
    if any(json.loads(x)["op"] == "result" and json.loads(x)["id"].startswith("MC1-") for x in open(LEDGER)):
        raise SystemExit("already recorded")
    os.makedirs(OUT, exist_ok=True); json.dump(res, open(os.path.join(OUT, "mc1_results.json"), "w"), indent=1); t = now()
    with open(LEDGER, "a") as f:
        for cid in sorted(dec):
            f.write(json.dumps(dict(op="result", id=cid, at=t, code_sha=res["code"], device=res.get("device"), **res["claims"][cid]), sort_keys=True, default=float) + "\n")
    for cid in sorted(dec):
        x = res["claims"][cid]; print(f"{cid:18s} {x['verdict']:16s} {x['median']:.3f} vs {x['median_comparison']:.3f} (diff {x['median_difference']:+.4f}, n {x['n']}, q {x['bh_q']:.3g})")


# ---------------------------------------------------------------- MC2: the whole cell as coupled Markov chains (colab/markov/mc2.py)
MC2 = R("colab", "markov", "mc2.py"); NB2 = R("colab", "cellbrain_markov2.ipynb")


def mc2_code():
    h = hashlib.sha256()
    for f in ("mc2.py", "mc1.py", "mc_bundle.npz"):
        h.update(open(R("colab", "markov", f), "rb").read())
    return h.hexdigest()[:16]


def notebook2(commit):
    code = mc2_code()
    for f in ("mc2.py", "mc1.py"):
        if git("show", f"{commit}:colab/markov/{f}") != open(R("colab", "markov", f)).read().rstrip("\n"):
            raise SystemExit(f"{f} at that commit differs from the working copy")
    raw = f"https://raw.githubusercontent.com/{REPO}/{commit}/colab/markov"
    cells = [
        cell("markdown", "# The whole cell as coupled Markov chains (MC2)\n\n"
             "Every gene has its own chain (on / off); each step every gene is re-drawn from the current state of the genes that control it, so each "
             "step starts from where the whole cell got to. A cell starts from its own normal state (its RNA levels); a switched-off gene is held off "
             "and the cell runs until it settles. The rules are learnt from the practice half; three extra models never see HepG2, Jurkat or RPE1. "
             "The claims were written down before this notebook was made (ledger: MC2-*).\n\n"
             "**How to run:** Runtime -> Change runtime type -> **L4 GPU**, then Runtime -> **Run all**. It downloads about 1.4 GB (Nadig et al. 2025, "
             "figshare 29498366, CC BY 4.0) and CollecTRI (OmniPath, academic licence), trains MC1 (for the comparison), the main MC2 model and three "
             "new-cell models, and tests them once: about 20-60 minutes. The results (a small JSON file) go to your Google Drive in `cellbrain_markov/`. "
             "When it says **tell Claude it is ready**, tell Claude."),
        cell("code", "import torch\nprint('torch', torch.__version__)\nprint('GPU:', torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'NONE -- Runtime > Change runtime type > L4 GPU')"),
        cell("code", f"COMMIT = '{commit}'\nCODE = '{code}'\n!mkdir -p /content/mc2\n"
             + "".join(f"!curl -fsSL -o /content/mc2/{f} {raw}/{f}\n" for f in ("mc2.py", "mc1.py", "mc_bundle.npz"))
             + "import hashlib\nh = hashlib.sha256()\nfor f in ('mc2.py', 'mc1.py', 'mc_bundle.npz'):\n    h.update(open('/content/mc2/' + f, 'rb').read())\n"
             "assert h.hexdigest()[:16] == CODE, 'the code is not the declared code'\nprint('code', CODE, 'at commit', COMMIT, '-- matches the declaration')"),
        cell("code", "from google.colab import drive\ndrive.mount('/content/drive')"),
        cell("code", "!python3 /content/mc2/mc2.py run --work /content/work --out /content/drive/MyDrive/cellbrain_markov/mc2_results.json"),
        cell("code", "import json\nr = json.load(open('/content/drive/MyDrive/cellbrain_markov/mc2_results.json'))\nprint('code', r['code'], 'device', r['device'], 'seconds', r['seconds'])\n"
             "for c, x in r['claims'].items():\n    print(f\"{c:20s} {x['verdict']:16s} {x['median']:.3f} vs {x['median_comparison']:.3f}  q {x['bh_q']:.3g}\")\n"
             "print('\\nsaved to Google Drive: cellbrain_markov/mc2_results.json -- tell Claude it is ready')")]
    nb = dict(cells=cells, metadata=dict(accelerator="GPU", colab=dict(gpuType="L4", provenance=[]), kernelspec=dict(display_name="Python 3", name="python3"), language_info=dict(name="python")),
              nbformat=4, nbformat_minor=0)
    json.dump(nb, open(NB2, "w"), indent=1); print("wrote", NB2, "commit", commit, "code", code)
    print(f"https://colab.research.google.com/github/{REPO}/blob/{BRANCH}/colab/cellbrain_markov2.ipynb")


TEXT2 = {"ADD": "{T}: THE WHOLE-CELL MARKOV CHAINS (MC2) ADD TO THE BRAIN'S HAND-BUILT LEARNER -- r(base + MC2, measured) minus r(base, measured): gain rule (one-sided sign test p < 0.05 AND median gain >= +0.01).",
         "VSMC1": "{T}: THE WHOLE-CELL MARKOV CHAINS (MC2) BEAT THE SINGLE-WALKER CHAIN (MC1, retrained in the same run) -- r(MC2) minus r(MC1), both against the measured change minus usual: gain rule.",
         "NEW": "{C} (never seen by its model): STARTED FROM THIS CELL'S OWN STATE, THE MODEL PREDICTS ITS SWITCH-OFFS BETTER THAN STARTED FROM A WRONG CELL'S STATE (HepG2 <- Jurkat, Jurkat <- RPE1, RPE1 <- HepG2) -- r(right start, measured) minus r(wrong start, measured): gain rule."}
CTL2 = "VOID unless the model with the right switch-off beats itself given another switch-off of the same set (one-sided sign test p < 0.05); BH over the 13 MC2 claims; counts if PASS and q < 0.10."
LOOK2 = {"K562GW": "second look (MC1) at the K562 genome-wide fresh switch-offs", **{s: "fifth look (CL11, AI1, AI2, MC1)" for s in CELLS}}


def ids2():
    return [(f"MC2-ADD-{T}", "ADD", T) for T in SETS] + [(f"MC2-VSMC1-{T}", "VSMC1", T) for T in SETS] + [(f"MC2-NEW-{C}", "NEW", T) for T, C in CELLS.items() if C != "K562"]


def declare2():
    code = mc2_code(); commit = git("rev-parse", "HEAD"); have = {json.loads(x)["id"] for x in open(LEDGER) if '"op": "declare"' in x}; new = []
    dv = os.path.join(OUT, "mc2_dev.json")
    if os.path.exists(dv) and json.load(open(dv))["code"] != code:
        raise SystemExit("the DEV practice check ran on other code")
    with open(LEDGER, "a") as f:
        for cid, kind, T in ids2():
            if cid not in have:
                f.write(json.dumps(dict(op="declare", id=cid, at=now(), code_sha=code, commit=commit, claim=TEXT2[kind].format(T=T, C=CELLS.get(T, "")), controls=CTL2, caveat=LOOK2[T],
                                        runs_on="Colab L4 GPU (colab/cellbrain_markov2.ipynb); data downloaded there from figshare 29498366 and OmniPath"), sort_keys=True) + "\n"); new.append(cid)
    print(len(new), "declared at", commit, "code", code)


def record2(path):
    res = json.load(open(path)); dec = {}
    for x in open(LEDGER):
        j = json.loads(x)
        if j["op"] == "declare" and j["id"].startswith("MC2-"):
            dec[j["id"]] = j
    if any(v["code_sha"] != res["code"] for v in dec.values()):
        raise SystemExit("the results come from other code than the declared one")
    if any(json.loads(x)["op"] == "result" and json.loads(x)["id"].startswith("MC2-") for x in open(LEDGER)):
        raise SystemExit("already recorded")
    os.makedirs(OUT, exist_ok=True); json.dump(res, open(os.path.join(OUT, "mc2_results.json"), "w"), indent=1); t = now()
    with open(LEDGER, "a") as f:
        for cid in sorted(dec):
            f.write(json.dumps(dict(op="result", id=cid, at=t, code_sha=res["code"], device=res.get("device"), **res["claims"][cid]), sort_keys=True, default=float) + "\n")
    for cid in sorted(dec):
        x = res["claims"][cid]; print(f"{cid:20s} {x['verdict']:16s} {x['median']:.3f} vs {x['median_comparison']:.3f} (diff {x['median_difference']:+.4f}, n {x['n']}, q {x['bh_q']:.3g})")


# ---------------------------------------------------------------- KIN1: the cell computed from literature speeds (colab/markov/kin1.py)
NB3 = R("colab", "cellbrain_kinetics.ipynb"); KFILES = ("kin1.py", "mc1.py", "mc_bundle.npz", "kin_bundle.npz")


def kin_code():
    h = hashlib.sha256()
    for f in KFILES:
        h.update(open(R("colab", "markov", f), "rb").read())
    return h.hexdigest()[:16]


def notebook3(commit):
    code = kin_code()
    for f in ("kin1.py", "mc1.py"):
        if git("show", f"{commit}:colab/markov/{f}") != open(R("colab", "markov", f)).read().rstrip("\n"):
            raise SystemExit(f"{f} at that commit differs from the working copy")
    raw = f"https://raw.githubusercontent.com/{REPO}/{commit}/colab/markov"
    cells = [
        cell("markdown", "# The cell computed from biology, chemistry and physics (KIN1)\n\n"
             "Every gene starts in the cell's real state (its mRNA and protein copies). Each 30-minute step, mRNAs and proteins are made and "
             "lost at speeds taken from the literature (measured mRNA and protein half-lives, cell division), transcription factors bind "
             "their sites as a chemical equilibrium, and the switched-off gene's transcription is cut to 10%. The result of each step (t+1) "
             "is the starting state of the next; this runs for 7 days, the time from switch-off to read-out in these screens. Nothing is "
             "fitted to the switch-off data. The claims were written down before this notebook was made (ledger: KIN1-*).\n\n"
             "**How to run:** Runtime -> Change runtime type -> **L4 GPU**, then Runtime -> **Run all**. It downloads about 1.4 GB (Nadig et al. "
             "2025, figshare 29498366, CC BY 4.0) and CollecTRI (OmniPath, academic licence) and simulates every test switch-off: about "
             "30-90 minutes. The results (a small JSON file) go to your Google Drive in `cellbrain_markov/`. When it says **tell Claude it "
             "is ready**, tell Claude."),
        cell("code", "import torch\nprint('torch', torch.__version__)\nprint('GPU:', torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'NONE -- Runtime > Change runtime type > L4 GPU')"),
        cell("code", f"COMMIT = '{commit}'\nCODE = '{code}'\n!mkdir -p /content/kin\n"
             + "".join(f"!curl -fsSL -o /content/kin/{f} {raw}/{f}\n" for f in KFILES)
             + "import hashlib\nh = hashlib.sha256()\nfor f in " + repr(KFILES) + ":\n    h.update(open('/content/kin/' + f, 'rb').read())\n"
             "assert h.hexdigest()[:16] == CODE, 'the code is not the declared code'\nprint('code', CODE, 'at commit', COMMIT, '-- matches the declaration')"),
        cell("code", "from google.colab import drive\ndrive.mount('/content/drive')"),
        cell("code", "!python3 /content/kin/kin1.py run --work /content/work --out /content/drive/MyDrive/cellbrain_markov/kin1_results.json"),
        cell("code", "import json\nr = json.load(open('/content/drive/MyDrive/cellbrain_markov/kin1_results.json'))\nprint('code', r['code'], 'device', r['device'], 'seconds', r['seconds'])\n"
             "for c, x in r['claims'].items():\n    print(f\"{c:18s} {x['verdict']:16s} \" + (f\"{x['median']:.3f} vs {x['median_comparison']:.3f}  q {x['bh_q']:.3g}\" if 'median' in x else ''))\n"
             "print('\\nsaved to Google Drive: cellbrain_markov/kin1_results.json -- tell Claude it is ready')")]
    nb = dict(cells=cells, metadata=dict(accelerator="GPU", colab=dict(gpuType="L4", provenance=[]), kernelspec=dict(display_name="Python 3", name="python3"), language_info=dict(name="python")),
              nbformat=4, nbformat_minor=0)
    json.dump(nb, open(NB3, "w"), indent=1); print("wrote", NB3, "commit", commit, "code", code)
    print(f"https://colab.research.google.com/github/{REPO}/blob/{BRANCH}/colab/cellbrain_kinetics.ipynb")


TEXT3 = {"ADD": "{T}: THE CELL COMPUTED FROM LITERATURE SPEEDS (KIN1, nothing fitted to the switch-offs) ADDS TO THE BRAIN'S HAND-BUILT LEARNER -- r(base + simulation, measured) minus r(base, measured): gain rule (one-sided sign test p < 0.05 AND median gain >= +0.01).",
         "TF": "{T}, switch-offs of transcription factors with >= 5 signed targets measured: THE SIMULATION ON THE REAL NETWORK BEATS THE SAME SIMULATION ON A SCRAMBLED NETWORK -- r(real) minus r(scrambled), both against measured minus usual: gain rule.",
         "CELL": "{C}: THE SIMULATION STARTED FROM THIS CELL'S OWN STATE BEATS THE SAME STARTED FROM A WRONG CELL'S STATE (K562 <- HepG2, HepG2 <- Jurkat, Jurkat <- RPE1, RPE1 <- HepG2) -- r(right start) minus r(wrong start), against measured minus usual: gain rule."}
CTL3 = "VOID unless the simulation of the right switch-off beats the simulation of another switch-off of the same set (one-sided sign test p < 0.05); BH over the 14 KIN1 claims; counts if PASS and q < 0.10."
LOOK3 = {"K562GW": "third look (MC1, MC2) at the K562 genome-wide fresh switch-offs", **{s: "sixth look (CL11, AI1, AI2, MC1, MC2)" for s in CELLS}}


def ids3():
    return [(f"KIN1-ADD-{T}", "ADD", T) for T in SETS] + [(f"KIN1-TF-{T}", "TF", T) for T in SETS] + [(f"KIN1-CELL-{C}", "CELL", T) for T, C in CELLS.items()]


def declare3():
    code = kin_code(); commit = git("rev-parse", "HEAD"); have = {json.loads(x)["id"] for x in open(LEDGER) if '"op": "declare"' in x}; new = []
    dv = os.path.join(OUT, "kin1_dev.json")
    if os.path.exists(dv) and json.load(open(dv))["code"] != code:
        raise SystemExit("the DEV practice check ran on other code")
    with open(LEDGER, "a") as f:
        for cid, kind, T in ids3():
            if cid not in have:
                f.write(json.dumps(dict(op="declare", id=cid, at=now(), code_sha=code, commit=commit, claim=TEXT3[kind].format(T=T, C=CELLS.get(T, "")), controls=CTL3, caveat=LOOK3[T],
                                        runs_on="Colab L4 GPU (colab/cellbrain_kinetics.ipynb); data downloaded there from figshare 29498366 and OmniPath"), sort_keys=True) + "\n"); new.append(cid)
    print(len(new), "declared at", commit, "code", code)


def record3(path):
    res = json.load(open(path)); dec = {}
    for x in open(LEDGER):
        j = json.loads(x)
        if j["op"] == "declare" and j["id"].startswith("KIN1-"):
            dec[j["id"]] = j
    if any(v["code_sha"] != res["code"] for v in dec.values()):
        raise SystemExit("the results come from other code than the declared one")
    if any(json.loads(x)["op"] == "result" and json.loads(x)["id"].startswith("KIN1-") for x in open(LEDGER)):
        raise SystemExit("already recorded")
    os.makedirs(OUT, exist_ok=True); json.dump(res, open(os.path.join(OUT, "kin1_results.json"), "w"), indent=1); t = now()
    with open(LEDGER, "a") as f:
        for cid in sorted(dec):
            f.write(json.dumps(dict(op="result", id=cid, at=t, code_sha=res["code"], device=res.get("device"), **res["claims"][cid]), sort_keys=True, default=float) + "\n")
    for cid in sorted(dec):
        x = res["claims"][cid]; print(f"{cid:18s} {x['verdict']:16s}" + (f" {x['median']:.3f} vs {x['median_comparison']:.3f} (diff {x['median_difference']:+.4f}, n {x['n']}, q {x['bh_q']:.3g})" if "median" in x else ""))


if __name__ == "__main__":
    a = sys.argv[1:]
    {"notebook": lambda: notebook(a[1]), "declare": declare, "record": lambda: record(a[1]),
     "notebook2": lambda: notebook2(a[1]), "declare2": declare2, "record2": lambda: record2(a[1]),
     "notebook3": lambda: notebook3(a[1]), "declare3": declare3, "record3": lambda: record3(a[1])}[a[0]]()

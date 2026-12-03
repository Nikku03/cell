"""MC1 bookkeeping on this computer: the Colab notebook, the declared claims, and recording the results that come back.

The test itself runs in Colab on an L4 GPU (colab/markov/mc1.py; see its docstring for the chain, the test sets and the claims).
  notebook <commit>   write colab/cellbrain_markov.ipynb pinned to that commit and to the code sha of mc1.py + bundle
  declare             write the 9 MC1 claims to the ledger (code sha, commit) before the notebook runs
  record <json>       check the results' code sha against the declarations, write results to the ledger and outputs/markov/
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


if __name__ == "__main__":
    a = sys.argv[1:]
    {"notebook": lambda: notebook(a[1]), "declare": declare, "record": lambda: record(a[1])}[a[0]]()

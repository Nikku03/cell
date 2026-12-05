"""XDATA -- bookkeeping for the plan's phase 2 data notebook (colab/cellbrain_data.ipynb; worker colab/xdata/pull.py).

  python3 -I rem/atlas/xdata.py seal       append the sealing rules (ledger SEAL-1) with the code hash; run after the code is committed
  python3 -I rem/atlas/xdata.py notebook   write colab/cellbrain_data.ipynb pinned to the committed code
  python3 -I rem/atlas/xdata.py record <data_card.json>   copy the card (counts and ceilings only) to outputs/xdata/ and print it
"""
from __future__ import annotations

import datetime
import hashlib
import json
import os
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
R = lambda *p: os.path.normpath(os.path.join(HERE, "..", "..", *p))
FILES = ("pull.py", "remote.py", "xdata_bundle.npz")
LEDGER = R("rem", "atlas", "cellbrain_ledger.jsonl")
REPO = "Nikku03/cell"


def code_sha():
    h = hashlib.sha256()
    for f in FILES:
        h.update(open(R("colab", "xdata", f), "rb").read())
    return h.hexdigest()[:16]


def head():
    return subprocess.check_output(["git", "-C", R(), "rev-parse", "HEAD"], text=True).strip()


def committed():
    st = subprocess.check_output(["git", "-C", R(), "status", "--porcelain", "--", "colab/xdata"], text=True).strip()
    assert not st, "commit colab/xdata first:\n" + st


SEAL = ("Sealing rules for the fresh final test (plan phases 3-5), written down before any of the new data were read (colab/xdata/pull.py "
        "applies them while pulling and writes sealed units to separate files that no training or practice step opens before the claims "
        "are declared). (1) New cell types: two whole cell types never used before -- iPSC (Feng-gwsf, Feng-gwsnf, Feng-ts, "
        "Nourreddine-GW-ipsc) and, of the two Huang X-Atlas cell types, the one with the smaller sha256('cellbrain-seal1:' + name) = HEK293T "
        "(HCT116 stays open). H1 is not new (VCC was used); K562, RPE1, Jurkat and HepG2 are not new. (2) New switch-offs: in the open "
        "screens of cell types not used before (Huang-HCT116, Pan-GW-hESC, VCC), switch-offs whose target gene lies on an even autosome; "
        "VCC targets exported before (BR10 / CL10) stay open. The four old cell types are open throughout: their even chromosomes, the old "
        "test set looked at five times, become practice data. (3) Drugs: Tahoe-100M units whose drug is in the old EXAM half "
        "(sha256('drug:' + drug key) even, the CellGemma rule) and whose cell line has sha256('cellbrain-seal1:line:' + Cellosaurus id) "
        "even, except the (drug, line) pairs of the 150 units exported before. The control (unperturbed) profile of a sealed cell type may be "
        "used as an input. Data card: counts only for sealed parts.")


def seal():
    committed(); sha = code_sha()
    e = dict(at=datetime.datetime.now(datetime.timezone.utc).isoformat(timespec="seconds"), id="SEAL-1", op="note", note=SEAL, code_sha=sha, commit=head(),
             runs_on="Colab (colab/cellbrain_data.ipynb); data stay on the user's Google Drive (cellbrain_data/)")
    open(LEDGER, "a").write(json.dumps(e, sort_keys=True) + "\n"); print("SEAL-1", sha, e["commit"])


def notebook():
    committed(); sha, c = code_sha(), head(); raw = f"https://raw.githubusercontent.com/{REPO}/{c}/colab/xdata/"
    md = lambda s: dict(cell_type="markdown", metadata={}, source=s)
    code = lambda s: dict(cell_type="code", metadata={}, execution_count=None, outputs=[], source=s)
    out = "/content/drive/MyDrive/cellbrain_data"
    cells = [
        md("# Cellbrain data at full size (plan phase 2)\n\n"
           "This notebook collects the perturbation data the plan needs and keeps it on your Google Drive (`cellbrain_data/`, about 4 GB):\n\n"
           "* **12 CRISPRi screens in 8 cell types** (K562 x2, RPE1, Jurkat, HepG2, HCT116, HEK293T, iPSC x4, H1 x2), processed with one pipeline "
           "(figshare 34002315, CC BY-NC-SA 4.0, non-commercial). Only the needed tables are read from inside the archives (about 30 GB of reads).\n"
           "* **Tahoe-100M drug responses** for 50 cancer cell lines x 379 drugs x 3 doses (Hugging Face tahoebio/Tahoe-100M, CC0): 1,026 files, 89 GB, "
           "read one by one and reduced to the brain's 8,248 genes.\n\n"
           "The parts kept for the final test are **sealed** while pulling (separate files; rules in the ledger, SEAL-1). No model is trained here.\n\n"
           "**How to run:** any runtime works (no GPU needed); a high-RAM runtime is safer. Runtime -> **Run all**. It takes about 2-3 hours. "
           "If it stops, just **Run all** again: finished parts are skipped. At the end it prints the data card; when it says "
           "**tell Claude it is ready**, tell Claude."),
        code(f"COMMIT = '{c}'\nCODE = '{sha}'\n!mkdir -p /content/xdata\n" +
             "".join(f"!curl -fsSL -o /content/xdata/{f} {raw}{f}\n" for f in FILES) +
             "import hashlib\nh = hashlib.sha256()\nfor f in " + repr(FILES) + ":\n    h.update(open('/content/xdata/' + f, 'rb').read())\n"
             "assert h.hexdigest()[:16] == CODE, 'the code is not the declared code'\nprint('code', CODE, 'at commit', COMMIT, '-- matches the declaration (SEAL-1)')"),
        code("from google.colab import drive\ndrive.mount('/content/drive')\n!df -h /content | tail -1\n!free -g | head -2"),
        md("**Step 1 -- the 12 screens** (about 30-60 minutes)."),
        code(f"!python3 /content/xdata/pull.py screens --bundle /content/xdata/xdata_bundle.npz --out {out}"),
        md("**Step 2 -- Tahoe-100M drug responses** (about 1.5-2 hours; progress shows minutes left)."),
        code(f"!python3 /content/xdata/pull.py tahoe --bundle /content/xdata/xdata_bundle.npz --out {out} --work /content/tahoe_tmp"),
        md("**Step 3 -- the data card** (counts and ceilings; sealed parts: counts only)."),
        code(f"!python3 /content/xdata/pull.py card --bundle /content/xdata/xdata_bundle.npz --out {out}\n"
             "print('\\nsaved to Google Drive: cellbrain_data/data_card.json -- tell Claude it is ready')"),
    ]
    nb = dict(nbformat=4, nbformat_minor=5, metadata=dict(colab=dict(provenance=[]), kernelspec=dict(name="python3", display_name="Python 3"), language_info=dict(name="python")), cells=cells)
    f = R("colab", "cellbrain_data.ipynb"); json.dump(nb, open(f, "w"), indent=1); print(f, "code", sha, "commit", c)
    print(f"https://colab.research.google.com/github/{REPO}/blob/claude/vectorize-gex-propensity-zp09w8/colab/cellbrain_data.ipynb")


def record(card):
    C = json.load(open(card)); os.makedirs(R("outputs", "xdata"), exist_ok=True); json.dump(C, open(R("outputs", "xdata", "data_card.json"), "w"), indent=1)
    for ds, v in C["screens"].items():
        print(ds, v if not isinstance(v, dict) else (v["cell"], v["perturbations"], v["open"], v["sealed"]))
    print(json.dumps(C.get("by_cell_type"), indent=1)); print(json.dumps(C.get("tahoe"), indent=1)[:3000])


if __name__ == "__main__":
    {"seal": seal, "notebook": notebook, "record": lambda: record(sys.argv[2])}[sys.argv[1]]()

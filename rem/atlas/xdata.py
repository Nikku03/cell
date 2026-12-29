"""XDATA -- bookkeeping for the plan's phase 2 data notebook (colab/cellbrain_data.ipynb; worker colab/xdata/pull.py).

  python3 -I rem/atlas/xdata.py seal       append the sealing rules (ledger SEAL-1) with the code hash; run after the code is committed
  python3 -I rem/atlas/xdata.py notebook   write colab/cellbrain_data.ipynb pinned to the committed code
  python3 -I rem/atlas/xdata.py record <data_card.json>   copy the card (counts and ceilings only) to outputs/xdata/ and print it
  python3 -I rem/atlas/xdata.py gate4 | notebook4 | record4 <ai1x_practice.json>   phase 4: declare the practice gate, notebook, record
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




# ---------------------------------------------------------------- phase 4: train + practice gate (colab/xdata/ai1x.py, colab/cellbrain_ai.ipynb)
FILES4 = (("colab/xdata", "ai1x.py"), ("colab/xdata", "xdata_bundle.npz"), ("colab/markov", "mc_bundle.npz"))


def code_sha4():
    h = hashlib.sha256()
    for d, f in FILES4:
        h.update(open(R(d, f), "rb").read())
    return h.hexdigest()[:16]


GATE = ("Plan phase 4 practice gate, written down before the run (colab/xdata/ai1x.py). The AI1 design retrained on the open data of phase 2 "
        "(8 screens in 6 cell types, valid switch-offs; Tahoe units with >= 20 cells), sources from training rows only, loss 1 - Pearson r "
        "weighted by reliability, a quarter of knockdown batches zero-shot; DepMap 24Q4 RNA level and dependency plus each screen's control "
        "level as the atlas; drug targets, mechanism and SMILES pieces as tokens. Splits: practice = switch-offs on chromosomes 3/11/19 in "
        "HCT116 and H1, 5/13/21 in K562, RPE1, Jurkat, HepG2; validation (early stopping) = chromosomes 7/17; drugs by (drug, line) pair, "
        "sha256('cellbrain-p4:' + drug key + '|' + line) mod 8 = 0 practice, 1 validation. Models: MAIN, NEW-HCT116, NEW-JURKAT (cell type "
        "left out entirely). Gate (share = r / ceiling, rows with ceiling >= 0.45; PASS = median gain >= +0.05 over the best baseline, "
        "one-sided sign test p < 0.05, and the controls p < 0.05): G-PERT (decides the sealed new-switch-off test) -- practice switch-offs "
        "of HCT116 and H1, MAIN vs the best of usual response / hand-built learner (per-dataset least-squares weights on the same sources); "
        "control: another practice switch-off of the same screen. G-CELL (decides the sealed new-cell-type test) -- NEW-HCT116 on HCT116 and "
        "NEW-JURKAT on Jurkat (training-chromosome switch-offs, pooled) vs the best of carry-over / generic knockdown response / nearest "
        "cell type's response; controls: the right cell's atlas beats K562's (HCT116) and RPE1's (Jurkat), each. G-DRUG (decides the "
        "sealed drug test) -- practice (drug, line, dose) units measured on two plates, y = mean, ceiling from the two plates; MAIN vs the "
        "best of usual / line's average / same drug in other lines / hand-built learner; control: another practice drug in the same line. "
        "A family that fails gets no final-test look; diagnosis then on practice data only.")


def gate4():
    committed4(); sha = code_sha4()
    e = dict(at=datetime.datetime.now(datetime.timezone.utc).isoformat(timespec="seconds"), id="P4-GATE-1", op="note", note=GATE, code_sha=sha, commit=head(),
             runs_on="Colab L4 GPU (colab/cellbrain_ai.ipynb); data from the user's Drive (cellbrain_data/, open files only)")
    open(LEDGER, "a").write(json.dumps(e, sort_keys=True) + "\n"); print("P4-GATE-1", sha, e["commit"])


def committed4():
    st = subprocess.check_output(["git", "-C", R(), "status", "--porcelain", "--", "colab/xdata", "colab/markov"], text=True).strip()
    assert not st, "commit first:\n" + st


def notebook4():
    committed4(); sha, c = code_sha4(), head(); raw = f"https://raw.githubusercontent.com/{REPO}/{c}/"
    md = lambda s: dict(cell_type="markdown", metadata={}, source=s)
    code = lambda s: dict(cell_type="code", metadata={}, execution_count=None, outputs=[], source=s)
    data, out = "/content/drive/MyDrive/cellbrain_data", "/content/drive/MyDrive/cellbrain_ai"
    cells = [
        md("# Cellbrain AI on the full data -- training and practice check (plan phase 4)\n\n"
           "The same AI design as before (AI1), now trained on the data collected in phase 2 (on your Drive in `cellbrain_data/`): about 20,000 "
           "valid switch-offs in 6 cell types and about 50,000 drug units. Three models are trained: the main one, and two that never see one cell "
           "type (HCT116, Jurkat) to practise predicting a new cell type.\n\n"
           "Then the **practice check**: on data held out from training, the AI must beat the best simple method by at least 0.05 of what a repeat "
           "of the experiment reaches, and the controls must pass. The rules were written down before this run (ledger P4-GATE-1). The sealed "
           "final-test data are **not** opened here.\n\n"
           "**How to run:** Runtime -> Change runtime type -> **L4 GPU**, then Runtime -> **Run all**. About 1 hour. Results go to your Drive in "
           "`cellbrain_ai/` (the models and a small `ai1x_practice.json`). When it says **tell Claude it is ready**, tell Claude."),
        code("import torch\nprint('torch', torch.__version__)\nprint('GPU:', torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'NONE -- Runtime > Change runtime type > L4 GPU')"),
        code(f"COMMIT = '{c}'\nCODE = '{sha}'\n!mkdir -p /content/ai\n" + "".join(f"!curl -fsSL -o /content/ai/{f} {raw}{d}/{f}\n" for d, f in FILES4) +
             "import hashlib\nh = hashlib.sha256()\nfor f in " + repr(tuple(f for _, f in FILES4)) + ":\n    h.update(open('/content/ai/' + f, 'rb').read())\n"
             "assert h.hexdigest()[:16] == CODE, 'the code is not the declared code'\nprint('code', CODE, 'at commit', COMMIT, '-- matches the declaration (P4-GATE-1)')"),
        code("import os\nif not os.path.isdir('/content/drive/MyDrive'):\n    from google.colab import drive; drive.mount('/content/drive')\n"
             f"assert os.path.exists('{data}/data_card.json'), 'phase 2 data not found on Drive (cellbrain_data/)'\n!nvidia-smi --query-gpu=name,memory.total --format=csv\n!free -g | head -2"),
        code(f"!python3 /content/ai/ai1x.py run --data {data} --out {out} --bundle /content/ai/xdata_bundle.npz --mc /content/ai/mc_bundle.npz --work /content/ai1x_work --code {sha}"),
        code(f"import json, os\nf = '{out}/ai1x_practice.json'\nassert os.path.exists(f), 'practice results not written -- paste the error to Claude'\n"
             "r = json.load(open(f))\nfor k, g in r['gates'].items():\n    if k.startswith('G-'):\n        print(k, g.get('verdict'), {x: g.get(x) for x in ('n', 'best_baseline', 'median_gain', 'sign_p')})\n"
             "print('\\nsaved to Google Drive: cellbrain_ai/ai1x_practice.json -- tell Claude it is ready')"),
    ]
    nb = dict(nbformat=4, nbformat_minor=5, metadata=dict(colab=dict(provenance=[], gpuType="L4"), accelerator="GPU", kernelspec=dict(name="python3", display_name="Python 3"),
                                                          language_info=dict(name="python")), cells=cells)
    f = R("colab", "cellbrain_ai.ipynb"); json.dump(nb, open(f, "w"), indent=1); print(f, "code", sha, "commit", c)
    print(f"https://colab.research.google.com/github/{REPO}/blob/claude/vectorize-gex-propensity-zp09w8/colab/cellbrain_ai.ipynb")


def record4(path):
    r = json.load(open(path)); os.makedirs(R("outputs", "xdata"), exist_ok=True); json.dump(r, open(R("outputs", "xdata", "ai1x_practice.json"), "w"), indent=1)
    for k, v in r.get("screens", {}).items():
        print(k, v)
    for k, g in r["gates"].items():
        print(k, g.get("verdict"), {x: g.get(x) for x in ("n", "best_baseline", "share", "median_gain", "sign_p", "controls")})



# ---------------------------------------------------------------- self-diagnosis (colab/xdata/selfdx.py, colab/cellbrain_selfdx.ipynb)
FILES_SDX = (("colab/xdata", "ai1x.py"), ("colab/xdata", "selfdx.py"), ("colab/xdata", "xdata_bundle.npz"), ("colab/markov", "mc_bundle.npz"))


def code_sha_sdx():
    h = hashlib.sha256()
    for d, f in FILES_SDX:
        h.update(open(R(d, f), "rb").read())
    return h.hexdigest()[:16]


SDX = ("Self-diagnosis run planned (asked by the user: 'tell the ai to ask itself why is it failing, or what will be needed to make itself better'). "
       "Practice data only; the sealed final-test data stay closed (the code refuses '__sealed' files). The phase 4 models answer by testing "
       "themselves: Q1 where they fail (practice switch-offs by cell type, strength, knockdown, target level / essentiality, number of other cell "
       "types measuring the switch-off, agreement with other cell types; worst read-out genes); Q2 whether more data helps (retrain on 25% and "
       "50% of training genes / drug-line pairs; never-seen Jurkat from 3 vs 5 training cell types); Q3 what missing information helps most "
       "(10 / 50 / 200 / about 1,000 measured switch-offs of a never-seen cell type; right vs wrong vs no atlas; a second K562 screen of the "
       "same switch-off); Q4 whether the design is the limit (smaller and bigger networks). A report ranks the fixes by measured gain in "
       "share of a repeat. Diagnosis only: no claims, no gate.")


def sdx_note():
    committed4(); sha = code_sha_sdx()
    e = dict(at=datetime.datetime.now(datetime.timezone.utc).isoformat(timespec="seconds"), id="SELFDX-1", op="note", note=SDX, code_sha=sha, commit=head(),
             runs_on="Colab L4 GPU (colab/cellbrain_selfdx.ipynb)")
    open(LEDGER, "a").write(json.dumps(e, sort_keys=True) + "\n"); print("SELFDX-1", sha, e["commit"])


def notebook_sdx():
    committed4(); sha, c = code_sha_sdx(), head(); raw = f"https://raw.githubusercontent.com/{REPO}/{c}/"
    md = lambda s: dict(cell_type="markdown", metadata={}, source=s)
    code = lambda s: dict(cell_type="code", metadata={}, execution_count=None, outputs=[], source=s)
    data, ai = "/content/drive/MyDrive/cellbrain_data", "/content/drive/MyDrive/cellbrain_ai"
    cells = [
        md("# The AI asks itself: why do I fail, and what would make me better?\n\n"
           "The AI cannot think in words, so it answers by **testing itself** on practice data (the locked final test stays closed):\n\n"
           "1. **Where do I fail?** -- which switch-offs, cell types and genes it gets most wrong, and what they have in common.\n"
           "2. **Would more data help?** -- it retrains on 25% and 50% of the data and compares with 100%; and learns a new cell type from 3 instead of 5 cell types.\n"
           "3. **What missing information would help most?** -- it is given, on practice data, what it normally lacks: a few measured switch-offs of a "
           "new cell type (10 / 50 / 200 / about 1,000), the cell's description (right / wrong / none), a second screen of the same switch-off.\n"
           "4. **Is my design the limit?** -- a smaller and a bigger version of itself.\n\n"
           "At the end it prints its answer: what would help it most, best first.\n\n"
           "**How to run:** Runtime -> Change runtime type -> **L4 GPU**, then **Run all**. About 45-60 minutes. It uses the models from the last run "
           "(`cellbrain_ai/` on your Drive). When it says **tell Claude it is ready**, tell Claude."),
        code("import torch\nprint('GPU:', torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'NONE -- Runtime > Change runtime type > L4 GPU')"),
        code(f"COMMIT = '{c}'\nCODE = '{sha}'\n!mkdir -p /content/ai\n" + "".join(f"!curl -fsSL -o /content/ai/{f} {raw}{d}/{f}\n" for d, f in FILES_SDX) +
             "import hashlib\nh = hashlib.sha256()\nfor f in " + repr(tuple(f for _, f in FILES_SDX)) + ":\n    h.update(open('/content/ai/' + f, 'rb').read())\n"
             "assert h.hexdigest()[:16] == CODE, 'the code is not the declared code'\nprint('code', CODE, 'at commit', COMMIT, '-- matches (SELFDX-1)')"),
        code("import os\nif not os.path.isdir('/content/drive/MyDrive'):\n    from google.colab import drive; drive.mount('/content/drive')\n"
             f"assert os.path.exists('{ai}/ai1x_MAIN.pt'), 'phase 4 models not found on Drive (cellbrain_ai/)'"),
        code(f"!python3 /content/ai/selfdx.py run --data {data} --models {ai} --out {ai} --bundle /content/ai/xdata_bundle.npz --mc /content/ai/mc_bundle.npz --work /content/ai1x_work --code {sha}"),
        code(f"import os\nassert os.path.exists('{ai}/selfdx.json'), 'not written -- paste the error to Claude'\nprint('saved to Google Drive: cellbrain_ai/selfdx.json -- tell Claude it is ready')"),
    ]
    nb = dict(nbformat=4, nbformat_minor=5, metadata=dict(colab=dict(provenance=[], gpuType="L4"), accelerator="GPU", kernelspec=dict(name="python3", display_name="Python 3"),
                                                          language_info=dict(name="python")), cells=cells)
    f = R("colab", "cellbrain_selfdx.ipynb"); json.dump(nb, open(f, "w"), indent=1); print(f, "code", sha, "commit", c)
    print(f"https://colab.research.google.com/github/{REPO}/blob/claude/vectorize-gex-propensity-zp09w8/colab/cellbrain_selfdx.ipynb")


def record_sdx(path):
    r = json.load(open(path)); os.makedirs(R("outputs", "xdata"), exist_ok=True); json.dump(r, open(R("outputs", "xdata", "selfdx.json"), "w"), indent=1)
    print("\n".join(r.get("report", [])))


# ---------------------------------------------------------------- eyes (colab/xdata/eyes.py, colab/cellbrain_eyes.ipynb)
FILES_EYES = (("colab/xdata", "ai1x.py"), ("colab/xdata", "selfdx.py"), ("colab/xdata", "eyes.py"), ("colab/xdata", "xdata_bundle.npz"), ("colab/markov", "mc_bundle.npz"))


def code_sha_eyes():
    h = hashlib.sha256()
    for d, f in FILES_EYES:
        h.update(open(R(d, f), "rb").read())
    return h.hexdigest()[:16]


EYES = ("Eyes test planned (asked by the user: 'i want to give ai the eyes'). For switch-offs in the two practice cell types the AI never saw "
        "(Jurkat, HCT116; up to 40 each, chosen by sha256('eyes1:' + gene) order among training-chromosome switch-offs with signal), Claude "
        "(claude-opus-5-5, Claude API, server-side web search and web fetch) reads the literature and public data for measured effects of that "
        "switch-off, in that cell type or others; a second call turns the answer into genes up / down with sources. The practice and sealed "
        "screens are blocked (figshare, Hugging Face, the screens' DOIs / pages on the search tool) and any evidence citing them is dropped. "
        "Evidence -> a vector over the 8,248 read-out genes (+1 / -1; 0.5 weight outside the cell type). Measured on practice: coverage; "
        "direction agreement with the lab on clearly changed genes (sign test vs 0.5); AI (phase 4 never-seen model) vs AI + eyes "
        "(prediction + w x sd x evidence, w chosen on the other practice cell type), share of a repeat, paired sign test; the gate margin "
        "+0.05 for comparison. Practice only; no claims; the sealed data stay closed. Budget cap set in the notebook (default $40).")


def eyes_note():
    committed4(); sha = code_sha_eyes()
    e = dict(at=datetime.datetime.now(datetime.timezone.utc).isoformat(timespec="seconds"), id="EYES-1", op="note", note=EYES, code_sha=sha, commit=head(),
             runs_on="Colab (colab/cellbrain_eyes.ipynb) with the user's Anthropic API key")
    open(LEDGER, "a").write(json.dumps(e, sort_keys=True) + "\n"); print("EYES-1", sha, e["commit"])


def notebook_eyes():
    committed4(); sha, c = code_sha_eyes(), head(); raw = f"https://raw.githubusercontent.com/{REPO}/{c}/"
    md = lambda s: dict(cell_type="markdown", metadata={}, source=s)
    code = lambda s: dict(cell_type="code", metadata={}, execution_count=None, outputs=[], source=s)
    data, ai = "/content/drive/MyDrive/cellbrain_data", "/content/drive/MyDrive/cellbrain_ai"
    cells = [
        md("# Give the AI eyes\n\n"
           "For a gene switch-off in a cell type the AI has never seen, **Claude reads the literature and public data** (web search + web fetch) and "
           "reports which genes went up or down in published experiments. That evidence is handed to the AI, and we measure on practice data whether "
           "it helps.\n\n"
           "* Practice cell types only: Jurkat and HCT116 (their own screens are blocked from the search, so the eyes cannot copy the answer). The locked final test stays closed.\n"
           "* It measures: how often the eyes find something, whether what they read matches the lab, and whether the AI gets better with it.\n\n"
           "**Before you run (one time):** this uses the Claude API and costs money. Get an API key in the Claude Console "
           "(console.anthropic.com -> API keys). In Colab, click the **key icon** on the left (Secrets), add a secret named `ANTHROPIC_API_KEY` with "
           "your key, and switch on notebook access. Never paste the key into a cell.\n\n"
           "**Cost:** about $0.2-0.5 per switch-off looked up. The defaults (40 per cell type, budget $40) stop new lookups when $40 is spent. "
           "Answers are saved on your Drive, so running again never pays twice.\n\n"
           "**How to run:** Runtime -> Change runtime type -> **L4 GPU**, then **Run all** (about 30-60 minutes). When it says **tell Claude it is ready**, tell Claude."),
        code("PER_CELL = 40      # switch-offs looked up per cell type\nBUDGET_USD = 40    # stop new lookups after this much is spent"),
        code("!pip install -q -U anthropic\nimport os\nfrom google.colab import userdata\n"
             "try:\n    os.environ['ANTHROPIC_API_KEY'] = userdata.get('ANTHROPIC_API_KEY')\n"
             "except Exception as e:\n    raise SystemExit('Add your key: key icon on the left -> Secrets -> ANTHROPIC_API_KEY, and allow notebook access. (' + str(e) + ')')\n"
             "import anthropic\nprint('anthropic', anthropic.__version__, '- key found')"),
        code(f"COMMIT = '{c}'\nCODE = '{sha}'\n!mkdir -p /content/ai\n" + "".join(f"!curl -fsSL -o /content/ai/{f} {raw}{d}/{f}\n" for d, f in FILES_EYES) +
             "import hashlib\nh = hashlib.sha256()\nfor f in " + repr(tuple(f for _, f in FILES_EYES)) + ":\n    h.update(open('/content/ai/' + f, 'rb').read())\n"
             "assert h.hexdigest()[:16] == CODE, 'the code is not the declared code'\nprint('code', CODE, 'at commit', COMMIT, '-- matches (EYES-1)')"),
        code("if not os.path.isdir('/content/drive/MyDrive'):\n    from google.colab import drive; drive.mount('/content/drive')\n"
             f"assert os.path.exists('{ai}/ai1x_NEW-Jurkat.pt'), 'phase 4 models not found on Drive (cellbrain_ai/)'"),
        code(f"!python3 /content/ai/eyes.py run --data {data} --models {ai} --out {ai} --bundle /content/ai/xdata_bundle.npz --mc /content/ai/mc_bundle.npz "
             f"--work /content/ai1x_work --code {sha} --per-cell $PER_CELL --budget $BUDGET_USD"),
        code(f"assert os.path.exists('{ai}/eyes.json'), 'not written -- paste the error to Claude'\nprint('saved to Google Drive: cellbrain_ai/eyes.json -- tell Claude it is ready')"),
    ]
    nb = dict(nbformat=4, nbformat_minor=5, metadata=dict(colab=dict(provenance=[], gpuType="L4"), accelerator="GPU", kernelspec=dict(name="python3", display_name="Python 3"),
                                                          language_info=dict(name="python")), cells=cells)
    f = R("colab", "cellbrain_eyes.ipynb"); json.dump(nb, open(f, "w"), indent=1); print(f, "code", sha, "commit", c)
    print(f"https://colab.research.google.com/github/{REPO}/blob/claude/vectorize-gex-propensity-zp09w8/colab/cellbrain_eyes.ipynb")


def record_eyes(path):
    r = json.load(open(path)); os.makedirs(R("outputs", "xdata"), exist_ok=True); json.dump(r, open(R("outputs", "xdata", "eyes.json"), "w"), indent=1)
    print("\n".join(r.get("report", [])))


# ---------------------------------------------------------------- the AI's own eyes (colab/xdata/webeyes.py, colab/cellbrain_webeyes.ipynb)
FILES_WEB = (("colab/xdata", "ai1x.py"), ("colab/xdata", "selfdx.py"), ("colab/xdata", "webeyes.py"), ("colab/xdata", "xdata_bundle.npz"), ("colab/markov", "mc_bundle.npz"))


def code_sha_web():
    h = hashlib.sha256()
    for d, f in FILES_WEB:
        h.update(open(R(d, f), "rb").read())
    return h.hexdigest()[:16]


WEB_NOTES = [
    ("EYES-1-WITHDRAWN", "EYES-1 (Claude reading the literature through the Claude API) was not run: the user chose the AI's own capability instead "
                         "('no i dont wanna use claude, i want its own capability'). colab/xdata/eyes.py and colab/cellbrain_eyes.ipynb stay in the repository unused."),
    ("SELFDX-FIX-1", "Error found in the self-diagnosis (SELFDX-RESULT-1, code 7722948c4489f9cc): selfdx.pred and the source helper were called on rows of several "
                     "datasets at once, but the engine takes the dataset from the first row of a batch, so rows after a dataset boundary inside a batch got another "
                     "screen's usual response and dataset vector. Affected: Q1 'where I fail' (about a fifth of its rows; e.g. HepG2 reported 0.60, phase 4 measured "
                     "0.80; Jurkat 0.68 vs 0.76), and the absolute values of Q2 (data curve) and Q4 (design size), whose comparisons carry the same error on both "
                     "sides. Not affected (single-dataset rows): the few measured switch-offs of a new cell type (+0.04 to +0.12), the atlas tests, the cell-type "
                     "curve. Fixed: rows are grouped by dataset (selfdx.by_ds); the corrected Q1 table is recomputed in the WEBEYES run."),
    ("EYES-2", "The AI's own eyes (colab/xdata/webeyes.py), asked by the user. A search-and-read module inside the model, no language model: it downloads open "
               "libraries of published switch-off experiments (Enrichr: PerturbAtlas, RummaGEO gene perturbations, CREEDS, TF perturbations, TF loss of function, "
               "LINCS L1000 CRISPR knockout consensus), looks every experiment up at NCBI GEO (E-utilities) to learn its cell type, and reads each as a +1 / -1 "
               "vector over the 8,248 genes (human, single gene, loss of function). Never read: PerturbSeq_ReplogleK562 / RPE1 and sci-Plex libraries, studies "
               "whose GEO record names a Perturb-seq / CROP-seq / single-cell or genome-wide CRISPR screen, the screens' accessions. First look (2026-12-05, "
               "from this machine): 11,346 experiments for 6,370 genes -- 5,158 L1000 consensus, 6,188 published; by cell type HEK293 205, HCT116 108, hESC 70, "
               "HepG2 57, K562 45, Jurkat 18, RPE1 6, iPSC 6, other 4,160, unknown 1,497. Four new sources with learnt gates (this gene in this cell type; "
               "this gene elsewhere; this cell type's other published switch-offs, one vote per study; related genes), open also when the cell type is unseen. "
               "Models with eyes: MAIN, NEW-HCT116, NEW-JURKAT; references: the phase 4 models without eyes on the same practice rows. GATES (share = r / "
               "ceiling, ceiling >= 0.45; PASS = median paired gain >= +0.05, one-sided sign test p < 0.05, controls p < 0.05): E-CELL -- never-seen HCT116 + "
               "Jurkat pooled, AI with eyes vs the best of {AI without eyes, carry-over, generic, nearest cell type}; controls: eyes open beats eyes closed, the "
               "right cell type's published behaviour beats HEK293's. E-PERT -- practice switch-offs of HCT116 + H1, AI with eyes vs the best of {AI without eyes, "
               "hand-built learner with the same eyes, usual}; control: the right switch-off beats another. Practice data only; the sealed data stay closed; a "
               "pass makes that family eligible for a separately declared final test with eyes."),
]


READ_NOTE = ("Reading neurons added to the AI's eyes (colab/xdata/webeyes.py), asked by the user ('can you add neurons and weights so that it can "
             "understand?' ... 'you can do the neural weight editing directly, so why not we do that'). Weights cannot be hand-written into understanding; "
             "what is done directly is a transplant: the 110 million trained weights of an open PubMed text encoder (NeuML/pubmedbert-base-embeddings, "
             "Apache-2.0) are copied into the model unchanged and never trained here. They read the GEO description of every published experiment and a "
             "one-line description of each of our cell types (written in the code: CELL_TEXT) and judge how alike the cells are; weight = z - 1 floored at 0 "
             "(z = likeness standardized over experiments), one vote per study. Two new sources with learnt gates: the published behaviour of cells judged "
             "alike (other genes); the same gene's published switch-offs weighted by cell likeness. First look from this machine: 1,949 study descriptions "
             "read; for Jurkat the most alike are other T-cell leukemia lines (TAL1-driven T-ALL, Molt-4, ALL-SIL), for HCT116 other colorectal lines "
             "(HT29, Caco2), for iPSC pluripotent-stem-cell studies. Models: READ-MAIN, READ-NEW-HCT116, READ-NEW-JURKAT (12 sources), in the same run "
             "as the eyes-only models (10 sources) and against the phase 4 models (6 sources). GATES (same rule as EYES-2: share of a repeat, ceiling >= "
             "0.45, median paired gain >= +0.05, sign p < 0.05, controls p < 0.05): R-CELL -- never-seen HCT116 + Jurkat, AI with eyes + reading vs the best "
             "of {AI without eyes, carry-over, generic, nearest}; controls: reading on beats reading off, the right descriptions beat shuffled descriptions. "
             "R-PERT -- practice switch-offs of HCT116 + H1 vs the best of {AI without eyes, hand-built learner with the same inputs, usual}; control: wrong "
             "switch-off. Reported as information: the gain of reading over the eyes alone. The EYES-2 gates are evaluated in this same run with this code "
             "(the eyes' logic is unchanged from code 33cad1ea01ed7b66; the file was extended). Practice data only; sealed data closed.")


def read_note():
    committed4(); sha = code_sha_web()
    e = dict(at=datetime.datetime.now(datetime.timezone.utc).isoformat(timespec="seconds"), id="READ-1", op="note", note=READ_NOTE, code_sha=sha, commit=head(),
             runs_on="Colab L4 GPU (colab/cellbrain_webeyes.ipynb); no API key, no cost")
    open(LEDGER, "a").write(json.dumps(e, sort_keys=True) + "\n"); print("READ-1", sha, head())


def web_note():
    committed4(); sha = code_sha_web()
    for cid, note in WEB_NOTES:
        e = dict(at=datetime.datetime.now(datetime.timezone.utc).isoformat(timespec="seconds"), id=cid, op="note", note=note)
        if cid == "EYES-2":
            e.update(code_sha=sha, commit=head(), runs_on="Colab L4 GPU (colab/cellbrain_webeyes.ipynb); no API key, no cost")
        open(LEDGER, "a").write(json.dumps(e, sort_keys=True) + "\n")
    print("EYES-2", sha, head())


def notebook_web():
    committed4(); sha, c = code_sha_web(), head(); raw = f"https://raw.githubusercontent.com/{REPO}/{c}/"
    md = lambda s: dict(cell_type="markdown", metadata={}, source=s)
    code = lambda s: dict(cell_type="code", metadata={}, execution_count=None, outputs=[], source=s)
    data, ai = "/content/drive/MyDrive/cellbrain_data", "/content/drive/MyDrive/cellbrain_ai"
    cells = [
        md("# The AI with its own eyes and reading neurons\n\n"
           "No Claude, no chat model, no key, no cost. The AI gets a **search-and-read module of its own**:\n\n"
           "1. **It searches** open libraries of published gene switch-off experiments (about 6,000 experiments from the literature, plus a large knockout atlas).\n"
           "2. **It looks each experiment up** at the public NCBI GEO database to find out which cell type it was done in.\n"
           "3. **It reads** each experiment as numbers: which genes went up, which went down.\n"
           "4. **It learns for itself how far to trust what it sees** -- the evidence enters the network as new inputs with learnt weights.\n"
           "5. **Reading neurons:** 110 million weights that already learnt to read science text (an open PubMed-trained model) are copied into the AI as "
           "they are. They read each experiment's description and judge which experiments were done in cells like the one in question.\n\n"
           "The run trains the AI three ways and compares them: without eyes (from before), with eyes, with eyes + reading neurons.\n\n"
           "The screens the AI is graded on are never read. The test is on practice data only (new switch-offs in HCT116 and stem cells; the never-seen "
           "cell types HCT116 and Jurkat); the locked final test stays closed. The rules for passing were written down first (ledger EYES-2, READ-1).\n\n"
           "**How to run:** Runtime -> Change runtime type -> **L4 GPU**, then **Run all**. About 1 hour (the first 5-10 minutes are the eyes searching the web). "
           "When it says **tell Claude it is ready**, tell Claude."),
        code("import torch\nprint('GPU:', torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'NONE -- Runtime > Change runtime type > L4 GPU')"),
        code(f"COMMIT = '{c}'\nCODE = '{sha}'\n!mkdir -p /content/ai\n" + "".join(f"!curl -fsSL -o /content/ai/{f} {raw}{d}/{f}\n" for d, f in FILES_WEB) +
             "import hashlib\nh = hashlib.sha256()\nfor f in " + repr(tuple(f for _, f in FILES_WEB)) + ":\n    h.update(open('/content/ai/' + f, 'rb').read())\n"
             "assert h.hexdigest()[:16] == CODE, 'the code is not the declared code'\nprint('code', CODE, 'at commit', COMMIT, '-- matches (EYES-2, READ-1)')"),
        code("import os\nif not os.path.isdir('/content/drive/MyDrive'):\n    from google.colab import drive; drive.mount('/content/drive')\n"
             f"assert os.path.exists('{ai}/ai1x_MAIN.pt'), 'phase 4 models not found on Drive (cellbrain_ai/)'"),
        code(f"!python3 /content/ai/webeyes.py run --data {data} --models {ai} --out {ai} --bundle /content/ai/xdata_bundle.npz --mc /content/ai/mc_bundle.npz --work /content/ai1x_work --code {sha}"),
        code(f"assert os.path.exists('{ai}/webeyes.json'), 'not written -- paste the error to Claude'\nprint('saved to Google Drive: cellbrain_ai/webeyes.json -- tell Claude it is ready')"),
    ]
    nb = dict(nbformat=4, nbformat_minor=5, metadata=dict(colab=dict(provenance=[], gpuType="L4"), accelerator="GPU", kernelspec=dict(name="python3", display_name="Python 3"),
                                                          language_info=dict(name="python")), cells=cells)
    f = R("colab", "cellbrain_webeyes.ipynb"); json.dump(nb, open(f, "w"), indent=1); print(f, "code", sha, "commit", c)
    print(f"https://colab.research.google.com/github/{REPO}/blob/claude/vectorize-gex-propensity-zp09w8/colab/cellbrain_webeyes.ipynb")


def record_web(path):
    r = json.load(open(path)); os.makedirs(R("outputs", "xdata"), exist_ok=True); json.dump(r, open(R("outputs", "xdata", "webeyes.json"), "w"), indent=1)
    print("\n".join(r.get("report", [])))


# ---------------------------------------------------------------- the eyes identify and learn (colab/xdata/weblearn.py, colab/cellbrain_weblearn.ipynb)
FILES_LIT = (("colab/xdata", "ai1x.py"), ("colab/xdata", "selfdx.py"), ("colab/xdata", "weblearn.py"), ("colab/xdata", "remote.py"), ("colab/xdata", "xdata_bundle.npz"),
             ("colab/markov", "mc_bundle.npz"))


def code_sha_lit():
    h = hashlib.sha256()
    for d, f in FILES_LIT:
        h.update(open(R(d, f), "rb").read())
    return h.hexdigest()[:16]


LIT_NOTE = ("The eyes identify what we have and learn what we don't (colab/xdata/weblearn.py), asked by the user ('the eyes are for identifying what we already have and "
            "learning what we don't' ... 'go ahead, build it'). FIND: PerturbAtlas (public API): 8,453 curated human switch-off experiments in about 1,900 named cells / "
            "tissues, with the switched-off and control samples of each. FETCH: every sample's full gene counts from ARCHS4 (human_matrix_v11.h5, 441,356 GEO samples), "
            "matched by SRA experiment id; 2,515 single-gene knockdowns / knockouts have all their samples there. CHECK: the switched-off gene must be measured and go down "
            ">= 10%; >= 2 + 2 samples; no single-cell samples; blocked accessions of the graded screens. Found on a 700-experiment trial here: experiments sharing one "
            "control set resemble each other whatever the gene (r 0.41 vs 0.04 for unrelated experiments), so where >= 3 different genes share a control set the others' "
            "common part is removed (after that: different genes, same controls -0.09; the same gene in independent experiments 0.18 -- real gene-specific signal). "
            "Reliability within an experiment (odd vs even samples) stays about 0.97 because it includes that experiment's own batch; therefore literature rows are "
            "weighted as ceiling 0.42 (= sqrt of 0.18, what an independent repeat reaches), kept if their own ceiling >= 0.3. READ: effect = mean log1p(counts per 10,000) "
            "switched-off minus control over the 8,248 genes, scaled to the screens' typical size; the control samples' levels are that experiment's cell atlas (plus DepMap "
            "where the cell line is named). IDENTIFY: per experiment, whether our open screens hold the same gene in the same cell type; on the overlaps, agreement of the "
            "literature with our screen of the same cell type vs other cell types. LEARN: a new training dataset 'LIT' for the AI1 design (vocabularies extended after the "
            "old ones, so the phase 4 models load unchanged as the reference: reproduced exactly on the trial). Models: LIT-MAIN, LIT-NEW-HCT116, LIT-NEW-JURKAT (screen of "
            "that cell left out, literature of that cell kind kept) and the same two without their own cell kind's literature. GATES (share = r / ceiling, ceiling >= 0.45; "
            "PASS = median paired gain >= +0.05, sign p < 0.05, controls p < 0.05): L-CELL -- never-seen HCT116 + Jurkat vs the best of {AI without literature (phase 4), "
            "carry-over, carry-over with literature, generic, nearest}; control: right vs wrong atlas. L-PERT -- practice switch-offs of HCT116 + H1 vs the best of {AI "
            "without literature, hand-built learner with literature, usual}; control: wrong switch-off. Practice data only; sealed data closed. Literature experiments in "
            "HEK293 / iPSC cells are literature, not the sealed screens, and may be learnt from.")


def lit_note():
    committed4(); sha = code_sha_lit()
    e = dict(at=datetime.datetime.now(datetime.timezone.utc).isoformat(timespec="seconds"), id="LIT-1", op="note", note=LIT_NOTE, code_sha=sha, commit=head(),
             runs_on="Colab L4 GPU (colab/cellbrain_weblearn.ipynb); no API key, no cost")
    open(LEDGER, "a").write(json.dumps(e, sort_keys=True) + "\n"); print("LIT-1", sha, head())


def notebook_lit():
    committed4(); sha, c = code_sha_lit(), head(); raw = f"https://raw.githubusercontent.com/{REPO}/{c}/"
    md = lambda s: dict(cell_type="markdown", metadata={}, source=s)
    code = lambda s: dict(cell_type="code", metadata={}, execution_count=None, outputs=[], source=s)
    data, ai = "/content/drive/MyDrive/cellbrain_data", "/content/drive/MyDrive/cellbrain_ai"
    cells = [
        md("# The eyes: identify what we have, learn what we don't\n\n"
           "The AI's eyes now work like a student in a library (no Claude, no chat model, no key, no cost):\n\n"
           "1. **Find** -- a public atlas lists 8,453 published human gene switch-off experiments, in about 1,900 kinds of cells.\n"
           "2. **Fetch** -- the *full* data of each experiment (all genes, not short lists) from a public archive of 441,356 samples.\n"
           "3. **Check** -- each experiment must prove itself: the switched-off gene must really go down. Lab-batch effects shared between experiments are removed.\n"
           "4. **Identify** -- for each experiment: do we already have this gene in this cell type? Where we do, does the literature agree with our own data?\n"
           "5. **Learn** -- the experiments become new study material: thousands of switch-offs in hundreds of cell types (the AI knew six).\n"
           "6. **Test** -- on practice data only: does the AI that studied the literature beat the AI that did not? The rules were written first (ledger LIT-1); the locked final test stays closed.\n\n"
           "**How to run:** Runtime -> Change runtime type -> **L4 GPU**, then **Run all**. About 1 to 1.5 hours (the first 20-30 minutes are the eyes fetching data; "
           "progress and minutes left are shown). If it stops with *PerturbAtlas is not answering*, wait a few minutes and **Run all** again -- everything already "
           "fetched is kept on your Drive. When it says **tell Claude it is ready**, tell Claude."),
        code("import torch\nprint('GPU:', torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'NONE -- Runtime > Change runtime type > L4 GPU')"),
        code(f"COMMIT = '{c}'\nCODE = '{sha}'\n!mkdir -p /content/ai\n" + "".join(f"!curl -fsSL -o /content/ai/{f} {raw}{d}/{f}\n" for d, f in FILES_LIT) +
             "import hashlib\nh = hashlib.sha256()\nfor f in " + repr(tuple(f for _, f in FILES_LIT)) + ":\n    h.update(open('/content/ai/' + f, 'rb').read())\n"
             "assert h.hexdigest()[:16] == CODE, 'the code is not the declared code'\nprint('code', CODE, 'at commit', COMMIT, '-- matches (LIT-1)')"),
        code("import os\nif not os.path.isdir('/content/drive/MyDrive'):\n    from google.colab import drive; drive.mount('/content/drive')\n"
             f"assert os.path.exists('{ai}/ai1x_MAIN.pt'), 'phase 4 models not found on Drive (cellbrain_ai/)'"),
        code(f"!python3 /content/ai/weblearn.py run --data {data} --models {ai} --out {ai} --bundle /content/ai/xdata_bundle.npz --mc /content/ai/mc_bundle.npz --work /content/ai1x_work --code {sha}"),
        code(f"assert os.path.exists('{ai}/weblearn.json'), 'not written -- paste the last lines above to Claude'\nprint('saved to Google Drive: cellbrain_ai/weblearn.json -- tell Claude it is ready')"),
    ]
    nb = dict(nbformat=4, nbformat_minor=5, metadata=dict(colab=dict(provenance=[], gpuType="L4"), accelerator="GPU", kernelspec=dict(name="python3", display_name="Python 3"),
                                                          language_info=dict(name="python")), cells=cells)
    f = R("colab", "cellbrain_weblearn.ipynb"); json.dump(nb, open(f, "w"), indent=1); print(f, "code", sha, "commit", c)
    print(f"https://colab.research.google.com/github/{REPO}/blob/claude/vectorize-gex-propensity-zp09w8/colab/cellbrain_weblearn.ipynb")


def record_lit(path):
    r = json.load(open(path)); os.makedirs(R("outputs", "xdata"), exist_ok=True); json.dump(r, open(R("outputs", "xdata", "weblearn.json"), "w"), indent=1)
    print("\n".join(r.get("report", [])))


# ---------------------------------------------------------------- the AI works toward an aim (colab/xdata/aim.py, colab/cellbrain_aim.ipynb)
FILES_AIM = (("colab/xdata", "ai1x.py"), ("colab/xdata", "selfdx.py"), ("colab/xdata", "weblearn.py"), ("colab/xdata", "aim.py"), ("colab/xdata", "remote.py"),
             ("colab/xdata", "xdata_bundle.npz"), ("colab/markov", "mc_bundle.npz"))


def code_sha_aim():
    h = hashlib.sha256()
    for d, f in FILES_AIM:
        h.update(open(R(d, f), "rb").read())
    return h.hexdigest()[:16]


AIM_NOTE = ("The AI is given an aim and works toward it in cycles (colab/xdata/aim.py), asked by the user ('give it aim, like listing all unknowns and searching and then "
            "working on obtaining those from the literature plus any additional data and also connecting the dots and other things'). AIM: predict what any gene "
            "switch-off does in any cell type as well as a repeat of the experiment would. ONE CYCLE: (1) WHERE AM I: the phase 4 AI, loaded unchanged and seeing nothing "
            "new, on practice data. (2) LIST UNKNOWNS: every gene x every cell type is one question, each either measured with a clear signal (ceiling >= 0.45), measured "
            "but too weak, tried but the switch-off failed / gene not active, kept for the final test (sealed cell types HEK293T and iPSC; even autosomes of HCT116 and "
            "H1 -- sealed files are never opened, the rule alone tells which), or never measured; for each unknown the AI's expected quality from a model of its own "
            "practice scores (gradient boosting on: number of other cell types with a clear signal, their mean ceiling, their agreement, strength, number of complexes / "
            "pathways, cell seen or not, the gene's level / RNA rank / dependency in the cell), reported with its rank correlation on held-out genes. (3) SEARCH: per "
            "unknown, is the gene published in the same cell type, another cell, or in a screen of our kind. (4) OBTAIN: the literature experiments of LIT-1 (lit.npz on "
            "Drive) + five single-cell CRISPR screens in cell kinds we do not hold, from scPerturb v1.4 (Zenodo 13350497, CC BY 4.0): Papalexi 2021 (THP-1), Tian 2021 and "
            "2019 (iPSC-derived neurons, CRISPRi), Shifrut 2018 (primary T cells, resting / stimulated), Frangieh 2021 (melanoma cells, control / IFN-gamma / co-culture). "
            "Per switch-off and condition: mean log1p(counts per 10,000) over its cells (>= 500 counts, >= 200 genes, one guide) minus that condition's control cells; "
            "ceiling from two random halves of the cells; kept if each half has >= 10 cells and ceiling >= 0.3 (CRISPRi sets also: gene down >= 10%; knockout sets: "
            "knockdown input fixed at 0.9). Checked here on all five (644 switch-offs kept, 277 genes, 8 cell states, median ceiling 0.46; JAK1 / IFNGR1 knockout in "
            "IFN-gamma-treated melanoma lowers STAT1, ICAM1, PSME2 as it should). A source that cannot be fetched is skipped, reported and tried again next run. Not used: "
            "sets in the sealed cell types, in cell types we hold, mouse, over-expression, enhancer screens, drugs, several genes per cell. (5) CONNECT THE DOTS: (a) "
            "TRUST -- per obtained dataset, on training rows only, the median correlation of a switch-off's response (minus its dataset's usual) with the same "
            "switch-off's average in our screens elsewhere, divided by the same for our screens among themselves; an obtained row counts in the 'same switch-off "
            "elsewhere' evidence and in carry-over by trust = ratio^2 (at most 1; below 0.02: not at all); it is still learnt from (loss weight ceiling^2; literature "
            "ceiling 0.42 as in LIT-1). Each obtained screen is its own training dataset; the zero-shot 'generic' response and the early-stop rule use our own screens "
            "only. Without obtained data the trainer gives the same numbers as before (trial: identical to the committed code). (b) LEARN: AIM-MAIN, AIM-NEW-HCT116, "
            "AIM-NEW-Jurkat (AI1 design, screen of that cell left out). (c) every unknown's expected quality again: connected >= 0.6, partly 0.3-0.6, still unknown. "
            "(6) WHAT TO MEASURE: for a cell type with nothing measured, 50 switch-offs chosen from the other cell types alone: genes with a clear signal in >= 2 "
            "of them, k-means (50 groups, 32 principal components of their mean response elsewhere, each cell's usual response removed), the gene nearest each centre. "
            "GATES (share = r / ceiling, ceiling >= 0.45; PASS = median paired gain >= +0.05, one-sided sign test p < 0.05, controls p < 0.05): A-PERT -- practice "
            "switch-offs of HCT116 + H1: new AI vs the best of {phase 4 AI, hand-built learner, usual}; control: wrong switch-off. A-CELL -- never-seen HCT116 + Jurkat, "
            "nothing measured: new AI vs the best of {phase 4 AI, carry-over, generic, nearest}; control: wrong atlas in each cell type. A-SHOT -- never-seen HCT116 + "
            "Jurkat with the AI's 50 chosen switch-offs measured (rows of the held-out screen added to the pool; generic dataset vector): new AI vs the best of {new AI "
            "with nothing measured, phase 4 AI with nothing measured, carry-over with and without the obtained data, the average of the 50, that average + the same "
            "switch-off elsewhere, hand-built learner (weights averaged over the training screens) given the 50}; scored on up to 800 other switch-offs of that cell type "
            "with ceiling >= 0.45 (the 50 and a random 50 excluded). Information only: the AI's 50 vs a random 50 of the same candidates; the phase 4 AI given the 50; "
            "per-cell results. Every cycle is appended to aim_logbook.json on Drive. Practice data only; the sealed final-test data stay closed.")


def aim_note():
    committed4(); sha = code_sha_aim()
    e = dict(at=datetime.datetime.now(datetime.timezone.utc).isoformat(timespec="seconds"), id="AIM-1", op="note", note=AIM_NOTE, code_sha=sha, commit=head(),
             runs_on="Colab L4 GPU (colab/cellbrain_aim.ipynb); no API key, no cost")
    open(LEDGER, "a").write(json.dumps(e, sort_keys=True) + "\n"); print("AIM-1", sha, head())


def notebook_aim():
    committed4(); sha, c = code_sha_aim(), head(); raw = f"https://raw.githubusercontent.com/{REPO}/{c}/"
    md = lambda s: dict(cell_type="markdown", metadata={}, source=s)
    code = lambda s: dict(cell_type="code", metadata={}, execution_count=None, outputs=[], source=s)
    data, ai = "/content/drive/MyDrive/cellbrain_data", "/content/drive/MyDrive/cellbrain_ai"
    cells = [
        md("# The AI gets an aim\n\n"
           "**The aim:** predict what switching off any gene does in any cell type, as well as repeating the experiment would.\n\n"
           "One run is one working cycle (no Claude, no chat model, no key, no cost):\n\n"
           "1. **Where am I?** -- the AI as it is today, scored on practice data.\n"
           "2. **List the unknowns** -- every gene in every cell type is one question: measured, too weak to tell, tried but failed, locked for the final test, or never measured. "
           "For each unknown the AI also says how well it thinks it could predict it.\n"
           "3. **Search** -- for each unknown: is it published anywhere, or measured in an experiment like ours?\n"
           "4. **Obtain** -- the published experiments it found last time, plus five more experiments of our own kind in new kinds of cells "
           "(immune cells, neurons, T cells, skin-cancer cells), fetched from a public collection.\n"
           "5. **Connect the dots** -- it first checks how far each new source agrees with what it already knows, and trusts it that much. Then it studies everything and looks at every unknown again.\n"
           "6. **What to measure next** -- for a cell type nobody has measured, the 50 switch-offs it most wants measured first -- and a test of how much those 50 help.\n"
           "7. **Progress** -- three practice tests with rules written down first (ledger AIM-1). The locked final test stays closed.\n\n"
           "Each cycle is added to a logbook on your Drive (`cellbrain_ai/aim_logbook.json`), and the full list of unknowns is saved as a table (`cellbrain_ai/aim_unknowns.csv`).\n\n"
           "**How to run:** Runtime -> Change runtime type -> **L4 GPU**, then **Run all**. About 1 to 1.5 hours. "
           "If it stops, **Run all** again -- everything already fetched is kept on your Drive. When it says **tell Claude it is ready**, tell Claude."),
        code("import torch\nprint('GPU:', torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'NONE -- Runtime > Change runtime type > L4 GPU')"),
        code(f"COMMIT = '{c}'\nCODE = '{sha}'\n!mkdir -p /content/ai\n" + "".join(f"!curl -fsSL -o /content/ai/{f} {raw}{d}/{f}\n" for d, f in FILES_AIM) +
             "import hashlib\nh = hashlib.sha256()\nfor f in " + repr(tuple(f for _, f in FILES_AIM)) + ":\n    h.update(open('/content/ai/' + f, 'rb').read())\n"
             "assert h.hexdigest()[:16] == CODE, 'the code is not the declared code'\nprint('code', CODE, 'at commit', COMMIT, '-- matches (AIM-1)')"),
        code("import os\nif not os.path.isdir('/content/drive/MyDrive'):\n    from google.colab import drive; drive.mount('/content/drive')\n"
             f"assert os.path.exists('{ai}/ai1x_MAIN.pt'), 'phase 4 models not found on Drive (cellbrain_ai/)'\n"
             f"print('published experiments from last time on Drive:', os.path.exists('{ai}/lit_cache/lit.npz'), '(if False they are fetched again: 20-30 minutes more)')"),
        code(f"!python3 /content/ai/aim.py run --data {data} --models {ai} --out {ai} --bundle /content/ai/xdata_bundle.npz --mc /content/ai/mc_bundle.npz --work /content/ai1x_work --code {sha}"),
        code(f"assert os.path.exists('{ai}/aim.json'), 'not written -- paste the last lines above to Claude'\nprint('saved to Google Drive: cellbrain_ai/aim.json -- tell Claude it is ready')"),
    ]
    nb = dict(nbformat=4, nbformat_minor=5, metadata=dict(colab=dict(provenance=[], gpuType="L4"), accelerator="GPU", kernelspec=dict(name="python3", display_name="Python 3"),
                                                          language_info=dict(name="python")), cells=cells)
    f = R("colab", "cellbrain_aim.ipynb"); json.dump(nb, open(f, "w"), indent=1); print(f, "code", sha, "commit", c)
    print(f"https://colab.research.google.com/github/{REPO}/blob/claude/vectorize-gex-propensity-zp09w8/colab/cellbrain_aim.ipynb")


def record_aim(path):
    r = json.load(open(path)); os.makedirs(R("outputs", "xdata"), exist_ok=True); json.dump(r, open(R("outputs", "xdata", "aim.json"), "w"), indent=1)
    print("\n".join(r.get("report", [])))


# ---------------------------------------------------------------- aim, cycle 2: knowledge about the genes' proteins (colab/xdata/know.py, colab/cellbrain_know.ipynb)
FILES_KNOW = (("colab/xdata", "ai1x.py"), ("colab/xdata", "selfdx.py"), ("colab/xdata", "know.py"), ("colab/xdata", "xdata_bundle.npz"), ("colab/markov", "mc_bundle.npz"))


def code_sha_know():
    h = hashlib.sha256()
    for d, f in FILES_KNOW:
        h.update(open(R(d, f), "rb").read())
    return h.hexdigest()[:16]


KNOW_NOTE = ("Aim, cycle 2: the AI obtains knowledge about the genes themselves (colab/xdata/know.py), asked by the user ('what about the alpha genome database, and other "
             "types of data bases that can tell the features of proteins and also potentially their function'). OBTAINED (public, no key): UniProt per-protein ProtT5 "
             "embeddings of the human proteome (sequence); UniProtKB/Swiss-Prot reviewed human entries: keywords, GO terms, InterPro domains, families, subcellular location "
             "(annotation; tf-idf of terms in 3 to 20% of proteins); the curated Function paragraph read by PubMedBERT (text); STRING v12 links with combined score >= 400 "
             "(partners; spectral coordinates of the normalised network); DepMap 24Q4 CRISPR gene effect and RNA across cell lines (dependency, expression; z-scored per gene); "
             "each kind reduced to 64 numbers per gene (PCA / SVD, unit length); plus AlphaMissense mean pathogenicity (CC BY-NC-SA: stays on Colab / Drive), length, amount of "
             "annotation. Built and checked here: 20,080 human proteins; every kind separates genes of one CORUM complex from random pairs (AUC partners 0.99, annotation 0.97, "
             "text 0.95 on a 1,500-protein subset, sequence 0.86, expression 0.76, dependency 0.64); 9,813 of the 9,861 genome-wide K562 targets covered. Not used: AlphaGenome "
             "(a DNA-sequence model of gene regulation, weights behind accepted terms and a token; it does not describe proteins) and the AlphaFold structure files (5 GB; fold "
             "family is carried by the sequence embedding). USE: per kind, each switched-off gene's 20 most alike switched-off genes (cosine). TRUST per kind, on training rows "
             "with ceiling >= 0.45 (at most 300 per screen), the K-GENE test genes left out of rows and pool: median correlation of a switch-off's response (minus the screen's "
             "usual) with the similarity-weighted average response of its look-alikes in the same screen by that kind alone; trust = (agreement / best kind's agreement)^2, "
             "below 0.02 -> 0; look-alike weights summed over kinds by trust, the 30 heaviest kept. Two new sources for the AI1 design (8 instead of 6): similar_here (the "
             "look-alikes' responses in the same screen) and similar_k562 (their responses in the genome-wide K562 screen; for a never-seen cell type only rows of other cell "
             "types), weighted averages shrunk toward 0 when the weights sum to less than 1; and 105 direct inputs on the switch-off side (16 numbers per kind, known flags, the "
             "3 numbers). With 6 sources and no inputs the trainer gives the same numbers as before (trial). MODELS: NEWGENE-0 (6 sources), NEWGENE-S (8 sources, no inputs), "
             "NEWGENE-K (8 sources + inputs) -- all three trained with every knockdown row of genes on chromosomes 3, 11, 19 removed from every screen and their gene tokens "
             "dropped; MAIN-K, NEW-HCT116-K, NEW-Jurkat-K (8 sources + inputs). Phase 4 models are the reference, loaded unchanged. Positive control on synthetic screens "
             "(knowledge = the hidden gene coefficients + one junk kind): trust 1.0 / 0.0 and the AI with knowledge predicts never-measured genes, without it does not. GATES "
             "(share = r / ceiling, ceiling >= 0.45; PASS = median paired gain >= +0.05, one-sided sign test p < 0.05, controls p < 0.05): K-GENE -- a gene nobody has measured "
             "(practice rows of HCT116 + H1, chromosomes 3, 11, 19; nothing of the gene in training or evidence anywhere): NEWGENE-K vs the best of {NEWGENE-0, hand-built "
             "learner without knowledge, hand-built learner with the two knowledge sources, usual}; the learners are fitted with 'same switch-off elsewhere' and 'the gene in "
             "K562' set to nothing, as they must predict; control: the knowledge of a wrong gene (look-alikes and inputs of a permuted gene). K-PERT -- the same rows with "
             "everything known (genes measured in other cell types): MAIN-K vs the best of {phase 4 AI, hand-built learner without and with the knowledge sources, usual}; "
             "control: wrong switch-off. K-CELL -- never-seen HCT116 + Jurkat, nothing measured: NEW-<cell>-K vs the best of {phase 4 AI, carry-over, generic, nearest}; control: "
             "wrong atlas in each cell type. Information only: the worth of the knowledge for a brand-new gene (the better of {NEWGENE-K, learner with knowledge} vs the best "
             "without), HCT116 and H1 separately, the four older cell types (their rows on chromosomes 3, 11, 19, up to 2,000), NEWGENE-S, the learner with one kind of knowledge "
             "at a time, right vs wrong knowledge in K-PERT and K-CELL. The cycle is appended to aim_logbook.json. Practice data only; the sealed final-test data stay closed.")


def know_note():
    committed4(); sha = code_sha_know()
    e = dict(at=datetime.datetime.now(datetime.timezone.utc).isoformat(timespec="seconds"), id="KNOW-1", op="note", note=KNOW_NOTE, code_sha=sha, commit=head(),
             runs_on="Colab L4 GPU (colab/cellbrain_know.ipynb); no API key, no cost")
    open(LEDGER, "a").write(json.dumps(e, sort_keys=True) + "\n"); print("KNOW-1", sha, head())


def notebook_know():
    committed4(); sha, c = code_sha_know(), head(); raw = f"https://raw.githubusercontent.com/{REPO}/{c}/"
    md = lambda s: dict(cell_type="markdown", metadata={}, source=s)
    code = lambda s: dict(cell_type="code", metadata={}, execution_count=None, outputs=[], source=s)
    data, ai = "/content/drive/MyDrive/cellbrain_data", "/content/drive/MyDrive/cellbrain_ai"
    cells = [
        md("# The AI learns what each gene's protein is and does\n\n"
           "Cycle 2 of the aim. So far the AI only knew genes by what happened when they were switched off. Now it also gets what the big protein databases know about each of "
           "about 20,000 human proteins (no Claude, no chat model, no key, no cost):\n\n"
           "- **what it is made of** -- a protein-language model's description of each protein's sequence (UniProt)\n"
           "- **what is recorded about it** -- function terms, building blocks (domains), family, where it sits in the cell (UniProt)\n"
           "- **what curators wrote it does** -- read by the AI's reading neurons\n"
           "- **who it works with** -- the protein partner network (STRING)\n"
           "- **how cells depend on it** -- which genes about 1,100 cell lines need together, and switch on together (DepMap)\n"
           "- **how fragile it is** -- AlphaMissense, from the AlphaFold team\n\n"
           "With this the AI finds each gene's look-alikes and asks: *what happened when the look-alikes were switched off?* It first checks, on its own training data, how well "
           "each kind of knowledge really tells which genes behave alike, and trusts each kind that much.\n\n"
           "**The new test:** a gene **nobody has ever measured** -- every trace of it is removed -- predicted from knowledge alone. Plus the two earlier tests. "
           "Rules written first (ledger KNOW-1); the locked final test stays closed.\n\n"
           "**How to run:** Runtime -> Change runtime type -> **L4 GPU**, then **Run all**. About 1 hour. If it stops, **Run all** again -- what was fetched is kept on your "
           "Drive. When it says **tell Claude it is ready**, tell Claude."),
        code("import torch\nprint('GPU:', torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'NONE -- Runtime > Change runtime type > L4 GPU')"),
        code(f"COMMIT = '{c}'\nCODE = '{sha}'\n!mkdir -p /content/ai\n" + "".join(f"!curl -fsSL -o /content/ai/{f} {raw}{d}/{f}\n" for d, f in FILES_KNOW) +
             "import hashlib\nh = hashlib.sha256()\nfor f in " + repr(tuple(f for _, f in FILES_KNOW)) + ":\n    h.update(open('/content/ai/' + f, 'rb').read())\n"
             "assert h.hexdigest()[:16] == CODE, 'the code is not the declared code'\nprint('code', CODE, 'at commit', COMMIT, '-- matches (KNOW-1)')"),
        code("import os\nif not os.path.isdir('/content/drive/MyDrive'):\n    from google.colab import drive; drive.mount('/content/drive')\n"
             f"assert os.path.exists('{ai}/ai1x_MAIN.pt'), 'phase 4 models not found on Drive (cellbrain_ai/)'"),
        code(f"!python3 /content/ai/know.py run --data {data} --models {ai} --out {ai} --bundle /content/ai/xdata_bundle.npz --mc /content/ai/mc_bundle.npz --work /content/ai1x_work --code {sha}"),
        code(f"assert os.path.exists('{ai}/know.json'), 'not written -- paste the last lines above to Claude'\nprint('saved to Google Drive: cellbrain_ai/know.json -- tell Claude it is ready')"),
    ]
    nb = dict(nbformat=4, nbformat_minor=5, metadata=dict(colab=dict(provenance=[], gpuType="L4"), accelerator="GPU", kernelspec=dict(name="python3", display_name="Python 3"),
                                                          language_info=dict(name="python")), cells=cells)
    f = R("colab", "cellbrain_know.ipynb"); json.dump(nb, open(f, "w"), indent=1); print(f, "code", sha, "commit", c)
    print(f"https://colab.research.google.com/github/{REPO}/blob/claude/vectorize-gex-propensity-zp09w8/colab/cellbrain_know.ipynb")


def record_know(path):
    r = json.load(open(path)); os.makedirs(R("outputs", "xdata"), exist_ok=True); json.dump(r, open(R("outputs", "xdata", "know.json"), "w"), indent=1)
    print("\n".join(r.get("report", [])))


# ---------------------------------------------------------------- aim, cycle 3: learning from a few measurements (colab/xdata/learn.py, colab/cellbrain_learn.ipynb)
FILES_LEARN = (("colab/xdata", "ai1x.py"), ("colab/xdata", "selfdx.py"), ("colab/xdata", "weblearn.py"), ("colab/xdata", "aim.py"), ("colab/xdata", "remote.py"), ("colab/xdata", "learn.py"),
               ("colab/xdata", "xdata_bundle.npz"), ("colab/markov", "mc_bundle.npz"))


def code_sha_learn():
    h = hashlib.sha256()
    for d, f in FILES_LEARN:
        h.update(open(R(d, f), "rb").read())
    return h.hexdigest()[:16]


LEARN_NOTE = ("Aim, cycle 3: the AI learns from a few measurements of a never-seen cell type instead of only looking them up (colab/xdata/learn.py), chosen by the user after "
              "KNOW-RESULT-1 ('Learn from measurements'). SETTING as A-SHOT of AIM-1: the cell type's screen is left out of training; the AI's 50 switch-offs (aim.choose: "
              "k-means on the responses in the other cell types, same seeds) are taken from the held-out screen and added to the evidence pool; scored on the cell type's "
              "other switch-offs with ceiling >= 0.45 (up to 800; the 50 and a random 50 excluded). LOOK-UP (as before): prediction with the 50 in the pool and the generic "
              "screen vector. THREE WAYS TO LEARN: (1) CORRECT -- the look-up predictions of the 50 themselves (each from the other 49; never trained on) give honest errors; "
              "one global scale for the prediction, then a ridge regression from the AI's 32-number summary of the switch-off (output of its switch-off side, taken from the "
              "unchanged model; plus a constant) to the error of every read-out gene, weighted by ceiling^2; strength from {0.01, 0.03, 0.1, 0.3, 1, 3} x n by closed-form "
              "leave-one-out over the 50 (mean correlation per switch-off); used only if it beats no correction by >= 0.002. (2) STUDY -- training continues with the 50 as "
              "their own screen (screen vector initialised from the generic one; leave-one-out evidence as in all training): scope 'embedding' (only that vector moves, rate "
              "0.02, every batch the 50) or 'all' (all weights, rates 0.0002 / 0.0005 / 0.001, half the batches the 50, half the old training data), 50 / 100 / 200 / 400 "
              "steps. (3) BOTH -- study, then correct, with the errors from 4 rounds of studying three quarters of the 50 and predicting the fourth. CHOICE WITHOUT THE TEST "
              "ROWS: two try-out cell types, RPE1 and HepG2 (models NEW-RPE1, NEW-HepG2 trained here as the phase 4 NEW models, that cell's screen left out): the study "
              "setting (scope, rate, steps) with the highest mean over the two of the median share; then the way among {correct, study, both} with the highest such mean. The "
              "choice is frozen and applied to HCT116 and Jurkat with the phase 4 models loaded unchanged. GATE (share = r / ceiling; PASS = median paired gain >= +0.05 and "
              "one-sided sign test p < 0.05): L-SHOT -- HCT116 + Jurkat, the AI that learnt (the chosen way) vs the best of {look-up, the AI with nothing measured, carry-over, "
              "the average of the 50, that average + the same switch-off elsewhere, hand-built learner with weights borrowed from the training screens, hand-built learner "
              "with weights FITTED on the 50 by least squares}. Information only: each way vs look-up, each cell type, 200 measured switch-offs instead of 50 (own selection "
              "and scoring rows), the try-out cell types. Check: look-up should reproduce AIM-RESULT-1 (phase 4 AI given the 50: HCT116 0.437, Jurkat 0.654). Verified on "
              "synthetic screens end to end. The cycle is appended to aim_logbook.json. Practice data only; the sealed final-test data stay closed.")


def learn_note():
    committed4(); sha = code_sha_learn()
    e = dict(at=datetime.datetime.now(datetime.timezone.utc).isoformat(timespec="seconds"), id="LEARN-1", op="note", note=LEARN_NOTE, code_sha=sha, commit=head(),
             runs_on="Colab L4 GPU (colab/cellbrain_learn.ipynb); no API key, no cost")
    open(LEDGER, "a").write(json.dumps(e, sort_keys=True) + "\n"); print("LEARN-1", sha, head())


def notebook_learn():
    committed4(); sha, c = code_sha_learn(), head(); raw = f"https://raw.githubusercontent.com/{REPO}/{c}/"
    md = lambda s: dict(cell_type="markdown", metadata={}, source=s)
    code = lambda s: dict(cell_type="code", metadata={}, execution_count=None, outputs=[], source=s)
    data, ai = "/content/drive/MyDrive/cellbrain_data", "/content/drive/MyDrive/cellbrain_ai"
    cells = [
        md("# The AI learns from a few measurements\n\n"
           "Cycle 3 of the aim. Nothing from outside moved the score; measuring did. But so far the AI only *looked up* the 50 measured switch-offs of a new cell type. "
           "Now it **studies** them (no Claude, no chat model, no key, no cost):\n\n"
           "- **Correct** -- it predicts each of the 50 from the other 49, sees where it was wrong, and learns a correction for that cell type.\n"
           "- **Study** -- it continues its training with the 50 as a small new lesson, without forgetting the old ones.\n"
           "- **Both** -- study first, then correct.\n\n"
           "To stay fair, the AI first tries the three ways on two *other* cell types (RPE1 and HepG2, pretending it never saw them) and keeps the way that works best there. "
           "Only then comes the test on HCT116 and Jurkat. It must beat everything else that gets the same 50 -- including its own look-up and a simple method fitted on the 50 -- "
           "by the usual margin. Rules written first (ledger LEARN-1); the locked final test stays closed.\n\n"
           "**How to run:** Runtime -> Change runtime type -> **L4 GPU**, then **Run all**. About 40 minutes. When it says **tell Claude it is ready**, tell Claude."),
        code("import torch\nprint('GPU:', torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'NONE -- Runtime > Change runtime type > L4 GPU')"),
        code(f"COMMIT = '{c}'\nCODE = '{sha}'\n!mkdir -p /content/ai\n" + "".join(f"!curl -fsSL -o /content/ai/{f} {raw}{d}/{f}\n" for d, f in FILES_LEARN) +
             "import hashlib\nh = hashlib.sha256()\nfor f in " + repr(tuple(f for _, f in FILES_LEARN)) + ":\n    h.update(open('/content/ai/' + f, 'rb').read())\n"
             "assert h.hexdigest()[:16] == CODE, 'the code is not the declared code'\nprint('code', CODE, 'at commit', COMMIT, '-- matches (LEARN-1)')"),
        code("import os\nif not os.path.isdir('/content/drive/MyDrive'):\n    from google.colab import drive; drive.mount('/content/drive')\n"
             f"assert os.path.exists('{ai}/ai1x_NEW-HCT116.pt') and os.path.exists('{ai}/ai1x_NEW-Jurkat.pt'), 'phase 4 models not found on Drive (cellbrain_ai/)'"),
        code(f"!python3 /content/ai/learn.py run --data {data} --models {ai} --out {ai} --bundle /content/ai/xdata_bundle.npz --mc /content/ai/mc_bundle.npz --work /content/ai1x_work --code {sha}"),
        code(f"assert os.path.exists('{ai}/learn.json'), 'not written -- paste the last lines above to Claude'\nprint('saved to Google Drive: cellbrain_ai/learn.json -- tell Claude it is ready')"),
    ]
    nb = dict(nbformat=4, nbformat_minor=5, metadata=dict(colab=dict(provenance=[], gpuType="L4"), accelerator="GPU", kernelspec=dict(name="python3", display_name="Python 3"),
                                                          language_info=dict(name="python")), cells=cells)
    f = R("colab", "cellbrain_learn.ipynb"); json.dump(nb, open(f, "w"), indent=1); print(f, "code", sha, "commit", c)
    print(f"https://colab.research.google.com/github/{REPO}/blob/claude/vectorize-gex-propensity-zp09w8/colab/cellbrain_learn.ipynb")


def record_learn(path):
    r = json.load(open(path)); os.makedirs(R("outputs", "xdata"), exist_ok=True); json.dump(r, open(R("outputs", "xdata", "learn.json"), "w"), indent=1)
    print("\n".join(r.get("report", [])))


if __name__ == "__main__":
    {"seal": seal, "notebook": notebook, "record": lambda: record(sys.argv[2]), "gate4": gate4, "notebook4": notebook4, "record4": lambda: record4(sys.argv[2]),
     "sdx_note": sdx_note, "notebook_sdx": notebook_sdx, "record_sdx": lambda: record_sdx(sys.argv[2]),
     "eyes_note": eyes_note, "notebook_eyes": notebook_eyes, "record_eyes": lambda: record_eyes(sys.argv[2]),
     "lit_note": lit_note, "notebook_lit": notebook_lit, "record_lit": lambda: record_lit(sys.argv[2]),
     "web_note": web_note, "read_note": read_note, "notebook_web": notebook_web, "record_web": lambda: record_web(sys.argv[2]),
     "aim_note": aim_note, "notebook_aim": notebook_aim, "record_aim": lambda: record_aim(sys.argv[2]),
     "know_note": know_note, "notebook_know": notebook_know, "record_know": lambda: record_know(sys.argv[2]),
     "learn_note": learn_note, "notebook_learn": notebook_learn, "record_learn": lambda: record_learn(sys.argv[2])}[sys.argv[1]]()

"""Builds colab/cellgemma/bundle.json for the CellGemma ceiling test (colab/cellgemma/ceiltest.py), and the notebook colab/cellgemma_ceiling.ipynb.

Asked by the user: "what if we run the cellgemma on colab, just to get the predicted data for each cell type, at every variance, what is r value
of 2 indepepndent physical runs, and compare it with r value by cellgemma, and see if it can deliver it?"
The bundle fixes, before any run: the model and its revision, the generation settings of the model card, the data files (URLs, exact sizes),
the selection (bins, numbers, seeds, minimum cells), the DEV / EXAM chromosomes (house rule: DEV odd autosomes, EXAM even autosomes), and
the gene -> chromosome map (bank layer GENEWHOLE_K562 + HGNC symbols), and the claim texts.
Run: python3 -I rem/atlas/cgceilbundle.py bundle | notebook COMMIT
"""
import hashlib
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
ROOT = os.path.normpath(os.path.join(HERE, "..", ".."))
CG = os.path.join(ROOT, "colab", "cellgemma"); NB = os.path.join(ROOT, "colab", "cellgemma_ceiling.ipynb")
FS = "https://ndownloader.figshare.com/files/"; GEO = "https://ftp.ncbi.nlm.nih.gov/geo/series/GSE264nnn/GSE264667/suppl/"
CLAIMS = {
    "REP": "CELLGEMMA DELIVERS WHAT A REPEAT OF THE EXPERIMENT DELIVERS ({cell}): over the EXAM switch-offs (target gene on an even autosome), r(CellGemma, measured half) is not worse than r(half A, half B) "
           "by more than 0.01 -- one-sided sign test on (r_cg - r_rep + 0.01) > 0, p < 0.05. Halves = the switch-off's cells split by 10x lane. r = Pearson over the measured protein-coding genes CellGemma's decoder knows, target left out.",
    "RES": "... FOR THE SWITCH-OFF'S OWN PART ({cell}): as REP after subtracting the usual response (the decoder's mean shift) from every vector.",
    "MS": "CELLGEMMA BEATS THE USUAL RESPONSE ({cell}): gain rule on r_cg - r(mean shift, half) over the EXAM switch-offs (one-sided sign test p < 0.05 AND median gain >= +0.01).",
    "SEP": "CELLGEMMA DELIVERS WHAT A SEPARATE EXPERIMENT DELIVERS (K562): r(CellGemma, genome-wide screen) not worse than r(essential screen, genome-wide screen) by more than 0.01 (sign test as REP); separate transductions.",
}
CONTROLS = ("a claim counts only if (negative) a switch-off's half A agrees less with ANOTHER switch-off's half B than with its own (sign test p < 0.05; SEP: essential screen of X vs genome-wide screen of Y) and "
            "(gene check) CellGemma given the right gene beats CellGemma given a wrong gene's KG sentence on the claim's own r (sign test p < 0.05); otherwise VOID. BH over all claims of the run; counts if PASS and q < 0.10.")


def bundle():
    import cellbrain_bank as cbb
    W = np.load(cbb.layer("GENEWHOLE_K562")[1]); ens = W["gene"].astype(str); ch = W["chrom"].astype(str); e2s = cbb.hgnc()["e2s"]
    by_ens = {e: c for e, c in zip(ens, ch)}; by_sym = {}
    for e, c in zip(ens, ch):
        s = e2s.get(e)
        if s:
            by_sym.setdefault(s.upper(), c)
    B = dict(
        what="CGCEIL: can CellGemma predict a gene switch-off as well as a repeat of the experiment? (colab/cellgemma/ceiltest.py)",
        settings=dict(model="google/cellgemma-e4b", revision="6212145e0131d3744171739ea5232afc6aaa7c76", temperature=0.7, max_new_tokens=8192, top_k=1000, batch_size=8,
                      seed=20261202, bins=5, exam_per_bin=15, dev_per_bin=3, twice_per_bin=5, min_cells_per_half=15),
        cells=dict(
            K562=dict(decoder="k562", source="Replogle et al. 2022 Cell, figshare 20029387 (CC BY 4.0): K562 essential-gene screen", singlecell_file="K562_essential_raw_singlecell_01.h5ad", singlecell_url=FS + "35773219", singlecell_bytes=10661879995,
                      bulk_ess=dict(file="K562_essential_raw_bulk_01.h5ad", url=FS + "35773070", bytes=79766954), bulk_gw=dict(file="K562_gwps_raw_bulk_01.h5ad", url=FS + "35774443", bytes=374587922)),
            HEPG2=dict(decoder="hepg2", source="Nadig et al. 2025 Nat Genet, GEO GSE264667: HepG2 essential-gene screen", singlecell_file="GSE264667_hepg2_raw_singlecell_01.h5ad", singlecell_url=GEO + "GSE264667_hepg2_raw_singlecell_01.h5ad", singlecell_bytes=5614460941),
            JURKAT=dict(decoder="jurkat", source="Nadig et al. 2025 Nat Genet, GEO GSE264667: Jurkat essential-gene screen", singlecell_file="GSE264667_jurkat_raw_singlecell_01.h5ad", singlecell_url=GEO + "GSE264667_jurkat_raw_singlecell_01.h5ad", singlecell_bytes=9366490264),
            RPE1=dict(decoder="rpe1", source="Replogle et al. 2022 Cell, figshare 20029387 (CC BY 4.0): RPE1 essential-gene screen", singlecell_file="rpe1_raw_singlecell_01.h5ad", singlecell_url=FS + "35775606", singlecell_bytes=8700873216)),
        dev_chroms=[str(c) for c in range(1, 23, 2)], exam_chroms=[str(c) for c in range(2, 23, 2)],
        claims={f"CG-{c}-{k}": CLAIMS[k].format(cell=c) for c in ("K562", "HEPG2", "JURKAT", "RPE1") for k in ("REP", "RES", "MS")} | {"CG-K562-SEP": CLAIMS["SEP"]}, controls=CONTROLS,
        chrom_by_ens=by_ens, chrom_by_symbol=by_sym)
    os.makedirs(CG, exist_ok=True); json.dump(B, open(os.path.join(CG, "bundle.json"), "w"), indent=0, sort_keys=True)
    h = hashlib.sha256(open(os.path.join(CG, "ceiltest.py"), "rb").read()); h.update(open(os.path.join(CG, "bundle.json"), "rb").read())
    print("bundle written:", len(by_ens), "genes by Ensembl,", len(by_sym), "by symbol; code sha", h.hexdigest()[:16])


def notebook(commit):
    h = hashlib.sha256(open(os.path.join(CG, "ceiltest.py"), "rb").read()); h.update(open(os.path.join(CG, "bundle.json"), "rb").read()); code = h.hexdigest()[:16]
    md = lambda t: dict(cell_type="markdown", metadata={}, source=t)
    py = lambda t: dict(cell_type="code", metadata={}, execution_count=None, outputs=[], source=t)
    cells = [
        md("# Can CellGemma predict a gene switch-off as well as repeating the experiment?\n\n"
           "This notebook runs Google DeepMind's **CellGemma** on four cell types (K562, HepG2, Jurkat, RPE1) and asks one question: when a gene is switched off, "
           "does CellGemma's predicted change of the cell's genes match the measurement **as well as a second run of the same experiment** does?\n\n"
           "* **Two runs of the experiment**: each switch-off's cells are split by sequencing lane into two halves (for K562 also: two separate experiments).\n"
           "* **r**: how closely two lists of gene changes agree (1 = the same, 0 = unrelated).\n"
           "* Done at every strength of effect: switch-offs from barely visible to very strong (5 groups).\n\n"
           "**You need** a Colab GPU with at least 24 GB (Runtime > Change runtime type > **L4** or **A100**), and about 40 GB of disk. "
           "Step 2 is long (several hours); it saves every prediction to your Google Drive as it goes, so if Colab stops, just run the notebook again: it continues where it left off.\n\n"
           "The test and its pass/fail rules were written down before the run (ledger, commit below)."),
        py(f'# Settings\nCOMMIT = "{commit}"\nEXPECTED_CODE = "{code}"\nCELLS = "K562,HEPG2,JURKAT,RPE1"\nOUT = "/content/drive/MyDrive/cellbrain_cellgemma"   # results and predictions are kept here\n\n'
           'import subprocess\nprint(subprocess.run(["nvidia-smi", "--query-gpu=name,memory.total", "--format=csv,noheader"], capture_output=True, text=True).stdout or "no GPU found: choose an L4 or A100 runtime")\n'
           'from google.colab import drive\ndrive.mount("/content/drive")\nimport os; os.makedirs(OUT, exist_ok=True); print("saving to", OUT)'),
        py('# Libraries (a minute)\n!pip -q install -U "transformers>=4.57" accelerate safetensors huggingface_hub h5py scipy\nimport transformers; print("transformers", transformers.__version__)'),
        py('# Download the test code and its fixed settings from GitHub, and check they are the declared version\nimport hashlib, urllib.request\n'
           'BASE = f"https://raw.githubusercontent.com/Nikku03/cell/{COMMIT}/colab/cellgemma/"\nos.makedirs("/content/cg", exist_ok=True)\n'
           'for f in ["ceiltest.py", "bundle.json"]:\n    urllib.request.urlretrieve(BASE + f, f"/content/cg/{f}")\n'
           'h = hashlib.sha256(open("/content/cg/ceiltest.py", "rb").read()); h.update(open("/content/cg/bundle.json", "rb").read())\n'
           'assert h.hexdigest()[:16] == EXPECTED_CODE, "the downloaded code is not the declared version"\nprint("code ok:", EXPECTED_CODE)'),
        py('# Step 1: measured data (downloads each cell type\'s file, splits the cells into two halves, picks the switch-offs; ~20-40 min per cell type)\n'
           '!cd /content/cg && python ceiltest.py data --cells $CELLS --work /content/cg_work --out "$OUT"'),
        py('# Step 2: CellGemma\'s predictions (GPU; long; saved to Drive as they come -- re-run this cell to continue after a stop)\n'
           '!cd /content/cg && python ceiltest.py predict --cells $CELLS --work /content/cg_work --out "$OUT"'),
        py('# Step 3: compare and judge (a minute)\n!cd /content/cg && python ceiltest.py score --cells $CELLS --work /content/cg_work --out "$OUT"\n'
           'import json\nR = json.load(open(f"{OUT}/CGCEIL_results.json"))\nfor c, x in sorted(R["claims"].items()):\n'
           '    print(f"{c:16s} {x[\'verdict\']:16s} CellGemma {x[\'median\']:.3f}  vs  {x[\'median_comparison\']:.3f}")\n'
           'print("\\nResults file:", f"{OUT}/CGCEIL_results.json", "-- tell Claude it is ready")'),
    ]
    nb = dict(cells=cells, metadata=dict(accelerator="GPU", colab=dict(provenance=[], gpuType="L4"), kernelspec=dict(name="python3", display_name="Python 3"), language_info=dict(name="python")), nbformat=4, nbformat_minor=0)
    json.dump(nb, open(NB, "w"), indent=1); print("notebook written for commit", commit, "code", code)


if __name__ == "__main__":
    {"bundle": lambda: bundle(), "notebook": lambda: notebook(sys.argv[2])}[sys.argv[1]]()

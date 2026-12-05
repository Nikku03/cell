"""XDATABUNDLE -- the small input bundle for the plan's phase 2 data notebook (colab/cellbrain_data.ipynb, colab/xdata/pull.py).

Asked by the user: "make a plan of action" ... "follow the plan and build it" (rem/atlas/PLAN_SIGNAL.md, phase 2).

The notebook pulls the big tables itself (figshare 34002315, CC BY-NC-SA 4.0, and Tahoe-100M pseudobulk differential expression,
CC0) and keeps them on the user's Google Drive. This bundle carries only small, openly licensed pieces so that the Colab run uses the
bank's exact gene list and the sealing rules:
  measured            the brain's 8,248 measured genes (Ensembl), the rows every response is read on; measured_sym their HGNC symbols
  hgnc_sym_* / ali_*  HGNC approved symbol and alias / previous symbol -> Ensembl (CC0)
  chrom_gene / chrom  chromosome of every gene (bank layer GENEWHOLE_K562 first, then the HGNC location; CC0)
  vcc_exported        target genes of the VCC units exported for BR10 / CL10 (looked at before: never sealed)
  tahoe_exported      'drugkey|Cellosaurus id' of the 150 exported Tahoe units (looked at before: never sealed)
Run: python3 -I rem/atlas/xdatabundle.py     (writes colab/xdata/xdata_bundle.npz and xdata_bundle_info.json)
"""
from __future__ import annotations

import hashlib
import importlib.util
import json
import os
import re
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
R = lambda *p: os.path.normpath(os.path.join(HERE, "..", "..", *p))
OUTD = R("colab", "xdata")


def _load(name):
    argv = sys.argv; sys.argv = [sys.argv[0]]
    s = importlib.util.spec_from_file_location(name, os.path.join(HERE, name + ".py")); m = importlib.util.module_from_spec(s); s.loader.exec_module(m)
    sys.argv = argv; return m


def drug_key(name):
    return re.sub(r"[^a-z0-9]", "", str(name).lower())


def main():
    import pandas as pd
    c10 = _load("celltype10"); cbb = c10.cbb; A = {}
    H = cbb.hgnc(); meas = c10.gene_space().astype(str); e2s = {v: k for k, v in H["sym"].items()}
    A["measured"] = meas; A["measured_sym"] = np.array([e2s.get(e, "") for e in meas])
    A["hgnc_sym_k"], A["hgnc_sym_v"] = np.array(list(H["sym"].keys())), np.array(list(H["sym"].values()))
    A["hgnc_ali_k"], A["hgnc_ali_v"] = np.array(list(H["ali"].keys())), np.array(list(H["ali"].values()))
    W = np.load(cbb.layer("GENEWHOLE_K562")[1]); ch = dict(zip(W["gene"].astype(str), W["chrom"].astype(str)))
    h = pd.read_csv(os.path.join(os.path.dirname(cbb.__file__), "hgnc_complete_set.txt"), sep="\t", dtype=str, usecols=["ensembl_gene_id", "location"])
    for e, loc in zip(h.ensembl_gene_id, h.location):
        if isinstance(e, str) and isinstance(loc, str) and e not in ch:
            m = re.match(r"^(\d+|X|Y)(?=[pq]|$| )", loc)
            if m:
                ch[e] = m.group(1)
    ks = sorted(ch); A["chrom_gene"] = np.array(ks); A["chrom"] = np.array([ch[k] for k in ks])
    z = np.load(cbb.layer("PERTURB10_RUNS")[1])
    A["vcc_exported"] = np.array(sorted({e for t in json.loads(str(z["units_VCC"]))["targets"] for e in t["ensembl"]}))
    A["tahoe_exported"] = np.array(sorted({drug_key(u["pert"].rsplit("@", 1)[0]) + "|" + u["ctx"] for u in json.loads(str(z["units_TAHOE"]))["units"]}))
    os.makedirs(OUTD, exist_ok=True); f = os.path.join(OUTD, "xdata_bundle.npz"); np.savez_compressed(f, **A)
    info = dict(file="xdata_bundle.npz", bytes=os.path.getsize(f), sha256=hashlib.sha256(open(f, "rb").read()).hexdigest(),
                counts={k: int(len(v)) for k, v in A.items()},
                sources={"HGNC complete set": "CC0", "GENCODE 46 chromosomes (bank layer GENEWHOLE_K562)": "open",
                         "exported units (bank layer PERTURB10_RUNS)": "ids only"})
    json.dump(info, open(os.path.join(OUTD, "xdata_bundle_info.json"), "w"), indent=1); print(json.dumps(info, indent=1))


if __name__ == "__main__":
    main()

"""WASHBANK -- fresh maps for the brain's lesson on the motor: HCT116 cells in which cohesin was destroyed (6 h auxin)
and then allowed back, 20, 40, 60 and 180 minutes after wash-out (Rao et al. 2017 Cell; ENCODE in situ Hi-C, GRCh38,
free use): ENCFF775PBO, ENCFF944AII, ENCFF545AXP, ENCFF085TWV. The same 88 fixed 3 Mb regions at 25 kb as every map
set since G21. These maps were used once before only as loop pixels (G19-K2); they were never scored against the
simulator. Layer: FOLDLEARN_WASHOUT.

Run: python3 -I rem/atlas/washbank.py pull | bank      (committed before it ran)
"""

from __future__ import annotations
import importlib.util
import json
import os
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
R = lambda *p: os.path.normpath(os.path.join(HERE, "..", "..", *p))
argv = sys.argv; sys.argv = [sys.argv[0]]
_s = importlib.util.spec_from_file_location("foldsim2bank", os.path.join(HERE, "foldsim2bank.py")); f2b = importlib.util.module_from_spec(_s); _s.loader.exec_module(f2b)
sys.argv = argv
lb, cbb = f2b.lb, f2b.cbb
RAW = os.path.join(HERE, "_cache", "foldlearn")
WASH = {"20": "ENCFF775PBO", "40": "ENCFF944AII", "60": "ENCFF545AXP", "180": "ENCFF085TWV"}
cbb.SRC["encode_washout"] = ("ENCODE: HCT116 RAD21-degron in situ Hi-C after auxin wash-out (Rao et al. 2017)", "https://www.encodeproject.org", "ENCODE: free use")


def pull():
    d = os.path.join(RAW, "maps", "raw"); os.makedirs(d, exist_ok=True); out = {}
    for t, acc in WASH.items():
        out[f"maps_washout_{t}"] = f2b.region_maps(lb.ENC.format(acc, "hic"), "chr", os.path.join(d, f"washout_{t}.npz"), "washout_" + t)
    np.savez_compressed(os.path.join(cbb.LAY, "foldlearn_washout.npz"), **out)
    json.dump({k: float(np.median(v.sum((1, 2)))) for k, v in out.items()}, open(os.path.join(RAW, "build_info.json"), "w"), indent=1)


def bank():
    info = json.load(open(os.path.join(RAW, "build_info.json")))
    r = cbb.layer_fact("FOLDLEARN_RAW_WASHOUT", 1, "encode_washout", os.path.join(RAW, "maps", "raw"), "downloaded map regions", "-", "raw counts")
    a = cbb.layer_fact("FOLDLEARN_WASHOUT", 1, "encode_washout", os.path.join(cbb.LAY, "foldlearn_washout.npz"), "4 map sets x 88 regions (20, 40, 60, 180 min after wash-out)", "-", "raw counts", inputs=(r.ref,), tier="derived")
    n = cbb.bank().add_many([r, a]); json.dump(dict(added=time.strftime("%Y-%m-%d"), facts_written=n, layers={f.entity: f.ref for f in (r, a)}, build=info), open(R("outputs", "cellbrain", "foldlearn_report.json"), "w"), indent=1)
    print(n, info)


if __name__ == "__main__":
    {"pull": pull, "bank": bank}[sys.argv[1]]()

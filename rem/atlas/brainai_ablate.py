"""AI1 after the test (description only, not a claim): how much of the AI's gain in the four screens comes from the other screens' measurement
of the same switch-off (an input the current brain never had)? Scores the locked MAIN model on the same fresh switch-offs with that input
removed. Run: python3 -I rem/atlas/brainai_ablate.py"""
import importlib.util, json, os, sys
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__))
s = importlib.util.spec_from_file_location("brainai", os.path.join(HERE, "brainai.py")); argv = sys.argv; sys.argv = [sys.argv[0]]; ai = importlib.util.module_from_spec(s); s.loader.exec_module(ai); sys.argv = argv
D = ai.Data(); M = ai.Brain(D, "main"); M.load(); M.make_pools({"train", "val"}); out = {}
for E in ai.SCREENS:
    rws = ai.exam_rows(D, E); full = M.predict(rws); M.allowed, keep = [], M.allowed; no_oth = M.predict(rws); M.allowed = keep
    a = np.array([ai.b10.pr(full[i], D.y(r)) for i, r in enumerate(rws)]); b = np.array([ai.b10.pr(no_oth[i], D.y(r)) for i, r in enumerate(rws)])
    out[E] = dict(n=len(rws), ai=float(np.nanmedian(a)), ai_without_other_screens=float(np.nanmedian(b))); print(E, json.dumps({k: round(v, 3) if isinstance(v, float) else v for k, v in out[E].items()}), flush=True)
T = json.load(open(ai.TESTJ)); [out[E].update(current_brain_v0=T["description"][E]["r_v0"]) for E in out]
json.dump(dict(note="after the test; description only", results=out), open(os.path.join(ai.OUT, "ai1_ablate.json"), "w"), indent=1)

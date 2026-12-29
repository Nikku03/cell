"""EYES -- give the AI eyes: for a switch-off in a cell type it has never seen, Claude (Claude API, web search + web fetch) reads the
literature and public data, and the evidence is handed to the AI. Practice cells only here (Jurkat, HCT116); the sealed data stay closed.

Asked by the user: "literature should have all the data for genes in each new kind of cell. why don't we add websurfing capabilities to
it" ... "no, i want to give ai the eyes."

FOR EACH QUERY (one switch-off in one cell type):
  1 LOOK    claude-opus-5-5 with the server-side web_search_20260318 (up to 6 searches) and web_fetch_20260318 (up to 4 pages) tools is asked
            what happens to gene expression when that gene is knocked down / knocked out / inhibited in that cell type (or, failing
            that, in other cells), with sources. The two practice screens themselves (and the sealed ones) are blocked: blocked domains /
            paths on the search tool, and any evidence citing them is dropped afterwards (DOIs, titles, accessions in BLOCK below).
  2 READ    a second call (no tools, structured output) turns the answer into a list of genes reported up / down, each with its cell
            line, method and source.
  -> a vector over the AI's 8,248 read-out genes: +1 up / -1 down (weight 1 in the same cell type, 0.5 in another), 0 where nothing is known.
TEST (practice; the AI = the phase 4 model that never saw that cell type):
  coverage     how many switch-offs the eyes find anything for, and how many genes
  agreement    on read-out genes the eyes named and the lab measured as clearly changed: does the direction match?
  help         AI vs AI + eyes (prediction + w x evidence; w chosen on the OTHER practice cell type), share of a repeat, paired gain,
               sign test; and the gate margin for comparison (+0.05)
COST: Claude Opus 5.5 at $4 / $20 per million tokens in / out, web search $10 per 1,000 searches; about $0.2-0.5 per query (measured and
  printed as it runs); a budget cap stops new queries. Answers are cached on Drive (eyes_cache.jsonl) so a rerun never pays twice.
Run (Colab, L4, ANTHROPIC_API_KEY in Colab Secrets):
  python3 eyes.py run --data .../cellbrain_data --models .../cellbrain_ai --out .../cellbrain_ai --bundle ... --mc ... --per-cell 40 --budget 40
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import ai1x as A  # noqa: E402
import selfdx as S  # noqa: E402

log = A.log
MODEL = "claude-opus-5-5"
PRICE_IN, PRICE_OUT, PRICE_SEARCH = 4.0 / 1e6, 20.0 / 1e6, 10.0 / 1000
CELL_NAMES = {"Jurkat": "Jurkat (human T-cell leukemia cell line)", "HCT116": "HCT116 (human colorectal carcinoma cell line)"}
# the screens the AI is tested on (practice) or sealed against -- the eyes must not read them
BLOCK = {"dois": ["10.1038/s41588-025-02169-3", "10.1101/2025.06.11.659105", "10.1016/j.xgen.2025.101076", "10.1038/s41587-026-03199-w",
                  "10.64898/2026.05.16.725005", "10.1016/j.cell.2025.06.008"],
         "words": ["x-atlas", "orion", "xaira", "fix-cryopreserve", "transcriptome-wide analysis of differential expression in perturbation atlases",
                   "figshare.com/articles/dataset/34002315", "34002315", "crispyx", "uniformly processed single-cell crispri", "virtual cell challenge",
                   "29498366", "nourreddine", "genome-scale single-cell crispri map of trans gene regulation"],
         "domains": ["figshare.com", "huggingface.co", "virtualcellchallenge.org"],
         "paths": ["biorxiv.org/content/10.1101/2025.06.11.659105", "nature.com/articles/s41588-025-02169-3", "nature.com/articles/s41587-026-03199-w"]}
SYSTEM = ("You are a careful molecular biologist helping a model that predicts how human cells respond when one gene is switched off. You search the "
          "literature and public data (papers, supplementary tables, GEO) for MEASURED effects. Report only what a source actually measured; never guess "
          "from general knowledge. Prefer transcriptome-wide measurements (RNA-seq, microarray, Perturb-seq) of a knockdown / knockout / CRISPRi / "
          "degrader of that gene; targeted measurements (qPCR, western) count too. For every gene you report, give the direction (up or down after the "
          "switch-off), the cell line, the method and the source (DOI, PMID or GEO accession). If nothing measured is found, say so plainly.")
SCHEMA = {"type": "object", "additionalProperties": False, "required": ["found_any", "evidence", "sources"],
          "properties": {"found_any": {"type": "boolean"},
                         "evidence": {"type": "array", "items": {"type": "object", "additionalProperties": False, "required": ["gene", "direction", "cell_line", "same_cell_type", "method", "source"],
                                                                 "properties": {"gene": {"type": "string"}, "direction": {"type": "string", "enum": ["up", "down"]},
                                                                                "cell_line": {"type": "string"}, "same_cell_type": {"type": "boolean"},
                                                                                "method": {"type": "string"}, "source": {"type": "string"}}}},
                         "sources": {"type": "array", "items": {"type": "string"}}}}


def blocked(text):
    t = str(text).lower(); return any(d in t for d in BLOCK["dois"]) or any(w in t for w in BLOCK["words"]) or any(d in t for d in BLOCK["domains"])


class Eyes:
    def __init__(self, cache_path, budget):
        import anthropic
        self.anthropic = anthropic; self.client = anthropic.Anthropic(max_retries=4); self.cache_path = cache_path; self.budget = budget; self.spent = 0.0
        self.lock = threading.Lock(); self.cache = {}; self.use_paths, self.use_fallback, self.dropped = True, True, []
        if os.path.exists(cache_path):
            for line in open(cache_path):
                try:
                    x = json.loads(line); self.cache[x["key"]] = x; self.spent += x.get("cost", 0.0)
                except json.JSONDecodeError:
                    pass
        log(f"eyes: {len(self.cache)} cached answers, ${self.spent:.2f} spent before")

    def _cost(self, u):
        st = getattr(u, "server_tool_use", None); ns = (getattr(st, "web_search_requests", 0) or 0) if st else 0
        tin = (u.input_tokens or 0) + 1.25 * (getattr(u, "cache_creation_input_tokens", 0) or 0) + 0.1 * (getattr(u, "cache_read_input_tokens", 0) or 0)
        return tin * PRICE_IN + (u.output_tokens or 0) * PRICE_OUT + ns * PRICE_SEARCH, ns

    def _create(self, **kw):
        """one request; if the API rejects an optional setting (path entries in blocked_domains, the refusal fallback), drop it once and retry"""
        while True:
            extra = dict(betas=["server-side-fallback-2026-07-01"], fallbacks="default") if self.use_fallback else {}
            if "tools" in kw and not self.use_paths:
                kw["tools"] = [dict(t, blocked_domains=[d for d in t["blocked_domains"] if "/" not in d]) for t in kw["tools"]]
            try:
                return self.client.beta.messages.create(model=MODEL, **extra, **kw)
            except self.anthropic.BadRequestError as ex:
                msg = str(ex).lower()
                if self.use_paths and "tools" in kw and "domain" in msg:
                    self.use_paths = False; self.dropped.append("blocked_domains paths"); log("eyes: API refused path entries in blocked_domains; using domains only"); continue
                if self.use_fallback and "fallback" in msg:
                    self.use_fallback = False; self.dropped.append("refusal fallback"); log("eyes: API refused the fallback setting; running without it"); continue
                raise

    def look(self, gene_sym, cell):
        key = f"{gene_sym}|{cell}"
        if key in self.cache:
            return self.cache[key]
        if self.spent >= self.budget:
            return None
        tools = [{"type": "web_search_20260318", "name": "web_search", "max_uses": 6, "blocked_domains": BLOCK["domains"] + BLOCK["paths"]},
                 {"type": "web_fetch_20260318", "name": "web_fetch", "max_uses": 4, "max_content_tokens": 12000, "blocked_domains": BLOCK["domains"]}]
        ask = (f"Gene switched off: {gene_sym}. Cell type: {CELL_NAMES.get(cell, cell)}.\n"
               f"What happens to the expression of other genes when {gene_sym} is knocked down, knocked out, silenced by CRISPRi or degraded in {cell} cells? "
               f"If there is no measurement in {cell}, report measurements in other human cell lines and name them. "
               "Do not use these sources (they are the test data): " + "; ".join(BLOCK["dois"] + ["X-Atlas/Orion", "Nadig et al. 2025 perturbation atlases",
                                                                                                    "figshare 34002315", "Virtual Cell Challenge"]) + ".\n"
               "List up to 40 genes with direction, cell line, method and source.")
        msgs = [{"role": "user", "content": ask}]; cost, searches, t0 = 0.0, 0, time.time(); out = dict(key=key, gene=gene_sym, cell=cell)
        try:
            r = self._create(max_tokens=16000, system=SYSTEM, tools=tools, output_config={"effort": "medium"}, messages=msgs); c, n = self._cost(r.usage); cost += c; searches += n
            for _ in range(5):
                if r.stop_reason != "pause_turn":
                    break
                msgs.append({"role": "assistant", "content": r.content}); r = self._create(max_tokens=16000, system=SYSTEM, tools=tools, output_config={"effort": "medium"}, messages=msgs)
                c, n = self._cost(r.usage); cost += c; searches += n
            if r.stop_reason == "refusal":
                out.update(status="refusal", category=getattr(getattr(r, "stop_details", None), "category", None))
            else:
                text = "\n".join(b.text for b in r.content if b.type == "text"); out["answer"] = text[:20000]
                e = self._create(max_tokens=8000, output_config={"effort": "low", "format": {"type": "json_schema", "schema": SCHEMA}},
                                 messages=[{"role": "user", "content": "Turn this research answer into the JSON structure. Keep only genes with a stated direction "
                                                                        "and a stated source. same_cell_type = true only if measured in " + cell + " cells.\n\n" + text}])
                c, _ = self._cost(e.usage); cost += c
                if e.stop_reason == "refusal":
                    out.update(status="refusal_extract")
                else:
                    js = json.loads(next(b.text for b in e.content if b.type == "text")); out.update(status="ok", **js)
        except self.anthropic.APIStatusError as ex:
            out.update(status=f"api_error {ex.status_code}", error=str(ex)[:300])
        except self.anthropic.APIConnectionError as ex:
            out.update(status="connection_error", error=str(ex)[:300])
        except (json.JSONDecodeError, StopIteration) as ex:
            out.update(status="parse_error", error=str(ex)[:300])
        out.update(cost=round(cost, 4), searches=searches, seconds=round(time.time() - t0))
        with self.lock:
            self.spent += cost; self.cache[key] = out; open(self.cache_path, "a").write(json.dumps(out) + "\n")
        log(f"eyes {key}: {out['status']}, {len(out.get('evidence', []))} genes, ${cost:.3f} (total ${self.spent:.2f} of ${self.budget:.0f})"); return out


class FakeEyes:
    """code-path check without an API key or cost: random genes with random directions, one item citing a blocked study"""
    def __init__(self, syms, seed=0):
        self.syms, self.rng, self.spent = list(syms), np.random.default_rng(seed), 0.0

    def look(self, gene_sym, cell):
        ev = [dict(gene=str(g), direction=str(self.rng.choice(["up", "down"])), cell_line=cell, same_cell_type=bool(self.rng.random() < 0.5), method="RNA-seq",
                   source="doi:10.0000/fake") for g in self.rng.choice(self.syms, 20, replace=False)]
        ev.append(dict(gene=self.syms[0], direction="up", cell_line=cell, same_cell_type=True, method="Perturb-seq", source="X-Atlas/Orion doi:10.1101/2025.06.11.659105"))
        return dict(key=f"{gene_sym}|{cell}", status="ok", found_any=True, evidence=ev, sources=["fake"], cost=0.0)


def vector(D, ans):
    """evidence -> vector over the read-out genes, after dropping anything citing the blocked studies"""
    v = np.zeros(D.G, np.float32); kept = dropped = 0
    for e in (ans or {}).get("evidence", []) if (ans or {}).get("status") == "ok" else []:
        if blocked(e.get("source", "")) or blocked(e.get("method", "")):
            dropped += 1; continue
        g = str(e.get("gene", "")).strip(); ens = D.sym.get(g) or D.sym.get(g.upper()) or D.ali.get(g) or D.ali.get(g.upper()); i = D.mi.get(ens, -1) if ens else -1
        if i < 0:
            continue
        v[i] += (1.0 if e.get("direction") == "up" else -1.0) * (1.0 if e.get("same_cell_type") else 0.5); kept += 1
    return np.clip(v, -1, 1), kept, dropped


def run(a):
    import torch
    t0 = time.time(); dev = "cuda" if torch.cuda.is_available() else "cpu"; trial = a.step == "trial"; os.makedirs(a.out, exist_ok=True)
    D = A.Data(a.data, a.bundle, a.mc, a.work, max_rows=60 if trial else None, depmap=not a.no_depmap); X = A.Engine(D, dev); r = D.r
    B = np.load(a.bundle); sym_of = dict(zip(B["measured"].astype(str), B["measured_sym"].astype(str))); sym_of.update({v: k for k, v in D.sym.items() if v not in sym_of})
    eyes = FakeEyes([s for s in sym_of.values() if s]) if a.fake else Eyes(os.path.join(a.out, "eyes_cache.jsonl"), a.budget); R = dict(fake=a.fake, code=a.code, model=MODEL, per_cell=a.per_cell, budget=a.budget, cells={})
    per = {}
    for cell in ("Jurkat", "HCT116"):
        rows = np.nonzero((r["cellname"] == cell) & (r["kind"] == 0) & (r["split"] == 0) & (r["ceil"] >= A.MIN_CEIL))[0]
        rows = np.array(sorted(rows, key=lambda i: A.H("eyes1:" + r["tg"][i][0])))[:a.per_cell]
        syms = [sym_of.get(r["tg"][i][0], r["tg"][i][0]) for i in rows]
        with ThreadPoolExecutor(a.threads) as ex:
            answers = list(ex.map(lambda s: eyes.look(s, cell), syms))
        m = S.load_or_fit(D, X, f"NEW-{cell}", cell, a.models, 40 if trial else A.MAX_STEPS, 20 if trial else A.EVAL_EVERY); S.pool(m)
        P = S.pred(m, rows, zs=True); Y = D.Y[rows].astype(np.float32); car = A.carry_np(m, rows)
        V = []; kept = dropped = 0
        for ans in answers:
            v, k, d = vector(D, ans); V.append(v); kept += k; dropped += d
        V = np.stack(V) if V else np.zeros((0, D.G), np.float32); S.free(m)
        per[cell] = dict(rows=rows, P=P, Y=Y, V=V, car=car, answers=answers, kept=kept, dropped=dropped)
    # w for each cell chosen on the other cell's rows (leave-one-cell-out)
    def mix(P, V, w):
        sd = np.nanstd(P, 1, keepdims=True); return P + w * sd * V
    grid = [0.0, 0.05, 0.1, 0.2, 0.3, 0.5, 0.75, 1.0, 1.5, 2.0]
    for cell, other in (("Jurkat", "HCT116"), ("HCT116", "Jurkat")):
        p, o = per[cell], per[other]; has_o = np.abs(o["V"]).sum(1) > 0
        w = max(grid, key=lambda w: np.nanmedian(A.rowr(mix(o["P"][has_o], o["V"][has_o], w), o["Y"][has_o])) if has_o.sum() >= 3 else (1 if w == 0 else 0))
        c = r["ceil"][p["rows"]]; has = np.abs(p["V"]).sum(1) > 0
        ai = A.rowr(p["P"], p["Y"]) / c; both = A.rowr(mix(p["P"], p["V"], w), p["Y"]) / c; carry = A.rowr(np.where(np.isfinite(p["car"]), p["car"], 0), p["Y"]) / c
        agree, n_ag = [], 0
        for v, y in zip(p["V"], p["Y"]):
            k = (v != 0) & np.isfinite(y)
            if k.sum():
                thr = np.nanpercentile(np.abs(y), 90); kk = k & (np.abs(np.nan_to_num(y)) >= thr)
                agree += list(np.sign(v[kk]) == np.sign(y[kk])); n_ag += int(kk.sum())
        st = [x.get("status") if x else "not asked (budget)" for x in p["answers"]]
        R["cells"][cell] = dict(queries=len(p["rows"]), answered=int(sum(s == "ok" for s in st)), statuses={s: st.count(s) for s in set(st)},
                                with_evidence=int(has.sum()), genes_per_query=round(float(np.mean([np.count_nonzero(v) for v in p["V"]])) if len(p["V"]) else 0, 1),
                                evidence_kept=p["kept"], evidence_dropped_as_test_data=p["dropped"],
                                direction_agreement=dict(genes=n_ag, agree=round(float(np.mean(agree)), 3) if agree else None, sign_p=A.sign_p(np.array(agree, float) - 0.5) if agree else None),
                                w_from_other_cell=w, share=dict(ai=A.med(ai), ai_plus_eyes=A.med(both), carry_over=A.med(carry)),
                                share_rows_with_evidence=dict(n=int(has.sum()), ai=A.med(ai[has]), ai_plus_eyes=A.med(both[has])) if has.any() else None,
                                gain_all=dict(median=A.med(both - ai), sign_p=A.sign_p(both - ai)),
                                gain_with_evidence=dict(median=A.med((both - ai)[has]), sign_p=A.sign_p((both - ai)[has])) if has.any() else None)
        log(cell, json.dumps(R["cells"][cell]))
    R["settings_dropped"] = getattr(eyes, "dropped", []); R["spent_usd"] = round(eyes.spent, 2); R["seconds"] = round(time.time() - t0); R["report"] = report(R)
    f = os.path.join(a.out, "eyes.json" if not trial else "eyes_trial.json"); json.dump(R, open(f, "w"), indent=1, default=float)
    print("\n" + "\n".join(R["report"])); print("\nsaved:", f); return R


def report(R):
    L = [f"THE AI WITH EYES (practice; Claude reads the literature for each switch-off; ${R['spent_usd']} spent)"]
    for cell, c in R["cells"].items():
        ag = c["direction_agreement"]; sh = c["share"]; g = c["gain_with_evidence"] or {}
        L.append(f"{cell}: asked {c['queries']}, answered {c['answered']}, found evidence for {c['with_evidence']} (about {c['genes_per_query']} genes each; "
                 f"{c['evidence_dropped_as_test_data']} items dropped as test data)")
        L.append(f"  does what the eyes read match the lab? {ag['agree']} of {ag['genes']} clearly changed genes in the right direction (0.5 = coin flip; p {ag['sign_p']})")
        L.append(f"  share of a repeat: AI {sh['ai']} -> AI + eyes {sh['ai_plus_eyes']} (carry-over {sh['carry_over']}); on switch-offs with evidence: "
                 f"gain {g.get('median')} (p {g.get('sign_p')}); the gate asks +0.05")
    return L


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("step", choices=["run", "trial"]); ap.add_argument("--data", required=True); ap.add_argument("--models", required=True)
    ap.add_argument("--out", required=True); ap.add_argument("--bundle", required=True); ap.add_argument("--mc", required=True); ap.add_argument("--work", default="/content/ai1x_work")
    ap.add_argument("--per-cell", type=int, default=40); ap.add_argument("--budget", type=float, default=40.0); ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--code", default=""); ap.add_argument("--no-depmap", action="store_true"); ap.add_argument("--fake", action="store_true"); run(ap.parse_args())


if __name__ == "__main__":
    main()

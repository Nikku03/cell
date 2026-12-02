"""CELLGEMMA DATA -> the bank (layer CELLGEMMA_DATA). Asked by the user: "get the data" (after: how does CellGemma, Google DeepMind 2026, work?).

Source: the public data files of the CellGemma model repository (huggingface.co/google/cellgemma-e4b, Apache 2.0), downloaded into
_cache/cellgemma_raw (untrusted data: read as JSON only; the 15.5 GB model weights and the training datasets were NOT downloaded --
no room, and not needed for the data):
  kg_sentences.json         the 'knowledge-graph sentence' CellGemma reads for a switched-off gene: for 19,881 genes, the gene's
                            neighbourhood in a gene-gene graph as lines 'A functional B' (the gene's own links and the links among
                            its partners; one relation type: functional)
  controls_sample.json      100 example untreated samples each for K562 and the Tahoe drug screen (log1p expression, ranked-gene
                            prompt sentence)
  decoders/<d>/mean_delta_global.json   the dataset-wide average response ('mean shift', the answer CellGemma starts from) for 13
                            datasets: dong, emeraldbay, hepg2, jurkat, k562, l1000, norman, parse, rpe1, sciplex, tahoe, tisch, vcc
  decoders/<d>/config.json, model.safetensors   the small expression decoders (kept in the raw folder, not used)
Layer arrays: kg_a / kg_b (every graph link once, Ensembl), kg_gene / kg_partners (direct partners per gene), md_<dataset> + md_genes_<dataset>
(the average responses), ctl_<dataset>_X / _genes / _ids (control samples). Symbols -> Ensembl through the bank's HGNC table.
Report (outputs/cellgemma/cellgemma_report.json, description, not a claim): counts; how much the graph overlaps the bank's partner data
(HPA interactions, Complex Portal); and CellGemma's K562 average response against the bank's (Nadig 2025 / Replogle 2022 genome-wide K562
table, mean over all switch-offs and over the 3,740 strong ones).
Run: python3 -I rem/atlas/cellgemmabank.py
"""
import json
import os
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import cellbrain_bank as cbb

RAW = os.path.join(HERE, "_cache", "cellgemma_raw"); OUTD = os.path.join(HERE, "..", "..", "outputs", "cellgemma"); REPORT = os.path.join(OUTD, "cellgemma_report.json")
DATASETS = ("dong", "emeraldbay", "hepg2", "jurkat", "k562", "l1000", "norman", "parse", "rpe1", "sciplex", "tahoe", "tisch", "vcc")


def main():
    t0 = time.time(); os.makedirs(OUTD, exist_ok=True); ens = lambda s: cbb.to_ens(str(s).upper())
    kg = json.load(open(os.path.join(RAW, "kg_sentences.json"))); edges = set(); direct = {}; unmapped = set()
    for g, s in kg.items():
        eg = ens(g); toks = s.split(); body = toks[1:] if toks and toks[0] == g else toks
        for i in range(0, len(body) - 2, 3):
            a, r, b = body[i], body[i + 1], body[i + 2]
            if r != "functional":
                continue
            ea, eb = ens(a), ens(b)
            if not ea or not eb:
                unmapped.update([x for x, e in ((a, ea), (b, eb)) if not e]); continue
            if ea != eb:
                edges.add(tuple(sorted((ea, eb))))
                if eg and (ea == eg or eb == eg):
                    direct.setdefault(eg, set()).add(eb if ea == eg else ea)
    E = sorted(edges); A = {}
    A["kg_a"] = np.array([e[0] for e in E]); A["kg_b"] = np.array([e[1] for e in E])
    gs = sorted(direct); A["kg_gene"] = np.array(gs); A["kg_partners"] = np.array(["|".join(sorted(direct[g])) for g in gs])
    md = {}
    for d in DATASETS:
        m = json.load(open(os.path.join(RAW, "decoders", d, "mean_delta_global.json"))); keep = [(ens(k), float(v)) for k, v in m.items()]; keep = [(e, v) for e, v in keep if e]
        A[f"md_genes_{d}"] = np.array([e for e, _ in keep]); A[f"md_{d}"] = np.array([v for _, v in keep], np.float32); md[d] = dict(genes_in_file=len(m), mapped=len(keep))
    C = json.load(open(os.path.join(RAW, "controls_sample.json"))); ctl = {}
    for d, v in C.items():
        g = [ens(x) for x in v["genes"]]; ok = np.array([e is not None for e in g]); X = np.array([c["expression"] for c in v["cells"]], np.float32)[:, ok]
        A[f"ctl_{d}_X"] = X; A[f"ctl_{d}_genes"] = np.array([e for e in g if e]); A[f"ctl_{d}_ids"] = np.array([str(c["cell_id"]) for c in v["cells"]])
        ctl[d] = dict(samples=int(X.shape[0]), genes=int(X.shape[1]), cell_line=str(v.get("cell_line")))
    lay = cbb.save_layer("CELLGEMMA_DATA", **A)
    # overlap with the bank's partner data
    pz = np.load(cbb.layer("PPI_HPA")[1]); hpa = {tuple(sorted((a, b))) for a, b in zip(pz["a"].astype(str), pz["b"].astype(str)) if a != b}
    comp = set()
    for k, v in json.load(open(cbb.layer("SETS_COMPLEX")[1])).items():
        mem = sorted({m for m in v["members"] if str(m).startswith("ENSG")})
        comp.update((a, b) for i, a in enumerate(mem) for b in mem[i + 1:])
    ov = dict(graph_links=len(E), genes_with_partners=len(gs), partners_per_gene_median=int(np.median([len(direct[g]) for g in gs])), hpa_links=len(hpa), hpa_links_in_graph=round(len(hpa & edges) / max(len(hpa), 1), 3),
              graph_links_in_hpa=round(len(hpa & edges) / max(len(E), 1), 4), complex_pairs=len(comp), complex_pairs_in_graph=round(len(comp & edges) / max(len(comp), 1), 3))
    # CellGemma's K562 average response vs the bank's
    z = np.load(cbb.layer("XCELL_K562GW")[1]); rows = z["rows"].astype(str); L = z["lfc"].astype(np.float32); hits = (np.nan_to_num(z["nlp"].astype(np.float32)) > 3).sum(0)
    tide_all, tide_strong = np.nanmean(L, 1), np.nanmean(L[:, hits >= 50], 1); mk = dict(zip(A["md_genes_k562"], A["md_k562"])); sh = [i for i, g in enumerate(rows) if g in mk]
    from scipy.stats import pearsonr, spearmanr
    cg = np.array([mk[rows[i]] for i in sh]); cmp_ = {}
    for name, t in (("all_switch_offs", tide_all), ("strong_switch_offs", tide_strong)):
        v = t[sh]; ok = np.isfinite(v); cmp_[name] = dict(genes=int(ok.sum()), pearson=round(float(pearsonr(cg[ok], v[ok])[0]), 3), spearman=round(float(spearmanr(cg[ok], v[ok])[0]), 3),
                                                       same_direction_top200=round(float(np.mean(np.sign(cg[ok][np.argsort(-np.abs(cg[ok]))[:200]]) == np.sign(v[ok][np.argsort(-np.abs(cg[ok]))[:200]]))), 3))
    e2s = cbb.hgnc()["e2s"]; top = lambda d, k, rev: [e2s.get(g, g) for g in A[f"md_genes_{d}"][np.argsort(A[f"md_{d}"])][::-1 if rev else 1][:k]]
    rep = dict(built=cbb.now(), source="huggingface.co/google/cellgemma-e4b (Apache 2.0): data files only; weights and training datasets not downloaded", kg_sentences=dict(genes=len(kg), unmapped_symbols=len(unmapped), **ov),
               average_response={d: dict(md[d], top_up=top(d, 5, True), top_down=top(d, 5, False)) for d in DATASETS}, controls=ctl,
               k562_average_response_vs_bank=dict(what="CellGemma's K562 mean shift (log1p expression, its own normalisation) against the bank's mean log2 fold change of the Nadig/Replogle K562 genome-wide table", **cmp_),
               layer=os.path.relpath(lay, os.path.join(HERE, "..", "..")), seconds=round(time.time() - t0))
    f = cbb.layer_fact("CELLGEMMA_DATA", 1, "cellgemma", lay, f"{len(gs)} genes with knowledge-graph partners; {len(DATASETS)} dataset average responses; control samples for {', '.join(ctl)}", "graph links, average responses, control expression",
                       "graph: links; responses: log1p expression shift; controls: log1p expression", inputs=(cbb.layer("PPI_HPA")[0].ref, cbb.layer("SETS_COMPLEX")[0].ref, cbb.layer("XCELL_K562GW")[0].ref), tier="reported",
                       extra=dict(datasets=list(DATASETS)))
    cbb.bank().add_many([f]); rep["layer_fact"] = f.ref
    json.dump(rep, open(REPORT, "w"), indent=1); print(json.dumps(rep, indent=1)[:3500])


if __name__ == "__main__":
    main()

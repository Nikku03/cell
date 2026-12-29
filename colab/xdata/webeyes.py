"""WEBEYES -- the AI's own eyes: a search-and-read module inside the model. No language model, no Claude, no cost.

Asked by the user: "literature should have all the data for genes in each new kind of cell. why don't we add websurfing capabilities to
it" ... "no, i want to give ai the eyes" ... "no i dont wanna use claude, i want its own capability."

A small numeric network cannot read sentences, but it can read numbers -- and the literature's switch-off experiments exist as numbers in
open databases. The eyes do three things themselves, live on the web (answers cached on the user's Drive):
  SEARCH   open libraries of published gene switch-off experiments (Enrichr, Ma'ayan lab): PerturbAtlas (bulk RNA-seq knockdowns /
           knockouts mined from GEO / SRA), RummaGEO gene perturbations, CREEDS gene perturbations from GEO, TF perturbations followed by
           expression, TF loss-of-function from GEO, LINCS L1000 CRISPR knockout consensus signatures
  LOOK UP  every experiment's record at NCBI GEO (E-utilities): title, summary, sample names -> which cell type it was done in
           (K562, HepG2, Jurkat, HCT116, RPE1, HEK293, hESC, iPSC; else other / unknown)
  READ     each experiment as a vector over the AI's 8,248 read-out genes: +1 genes reported up after the switch-off, -1 genes reported down
Never read: the Perturb-seq libraries of the screens the AI is graded on (PerturbSeq_ReplogleK562 / RPE1), sci-Plex; any study whose GEO
record says it is a Perturb-seq / CROP-seq / single-cell CRISPR screen; the screens' own accessions.

HOW THE AI USES WHAT IT SEES (four new sources next to AI1's six, each with a learnt gate per gene and per switch-off -- the network
learns for itself how far to trust its eyes; trained end to end like the rest):
  seen: this gene, this cell type      published switch-offs of the same gene in the same cell type
  seen: this gene, other cells         the same gene elsewhere, and the L1000 knockout consensus
  seen: this cell type, other genes    how this cell type has responded to switch-offs in print (its 'published behaviour')
  seen: related genes                  published switch-offs of genes sharing a complex or pathway
The eyes stay open when everything else is hidden (a cell type the AI has never seen).

READING NEURONS (asked by the user: "can you add neurons and weights so that it can understand?" ... "you can do the neural weight editing
directly, so why not we do that"). Weights cannot be written by hand into understanding; what can be done directly is to copy in neurons
that already learnt to read: a PubMed-trained text encoder (NeuML/pubmedbert-base-embeddings, 110 million weights, Apache-2.0), placed in
the model as it is, never trained here. It reads the description of every published experiment (GEO title, summary, sample names) and a
one-line description of each of our cell types, and judges how alike the cells are (weight = how far the likeness stands out, z - 1,
floored at 0; one vote per study). Two more sources with learnt gates:
  read: cells like this one, other genes   the published behaviour of cells the reading neurons judge alike (e.g. other T-cell leukemia
                                           lines for Jurkat, other colorectal lines for HCT116)
  read: this gene, by cell likeness        the same gene's published switch-offs, weighted by how alike the cells are

TEST (practice data only; sealed data closed). Three models with eyes: MAIN, NEW-HCT116, NEW-JURKAT (cell type left out), against the
phase 4 models without eyes on the same practice rows. Gates written down before the run (ledger EYES-2; share = r / ceiling, rows with
ceiling >= 0.45; PASS = median paired gain >= +0.05, sign test p < 0.05, controls p < 0.05):
  E-CELL  never-seen HCT116 + Jurkat: AI with eyes vs the best of {AI without eyes, carry-over, generic, nearest cell type};
          controls: eyes open beats eyes closed; the right cell type's published behaviour beats a wrong one's (HEK293's)
  E-PERT  practice switch-offs of HCT116 + H1: AI with eyes vs the best of {AI without eyes, hand-built learner with the same eyes, usual};
          control: the right switch-off beats another
  R-CELL  the same with eyes + reading neurons (ledger READ-1); controls: reading on beats reading off; the right descriptions beat
          shuffled descriptions
  R-PERT  the same as E-PERT with eyes + reading neurons; control: the right switch-off beats another
Also reported: what the eyes found (experiments per cell type, coverage of the practice switch-offs), whether what they read agrees
with the lab (direction of clearly changed genes), and what the reading neurons add on top of the eyes alone.
Run (Colab, L4):  python3 webeyes.py run --data .../cellbrain_data --models .../cellbrain_ai --out .../cellbrain_ai --bundle ... --mc ...
"""
from __future__ import annotations

import argparse
import json
import os
import re
import sys
import time
import urllib.parse
import urllib.request

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import ai1x as A  # noqa: E402
import selfdx as S  # noqa: E402

log = A.log
ENRICHR = "https://maayanlab.cloud/Enrichr/geneSetLibrary?mode=text&libraryName="
EUTILS = "https://eutils.ncbi.nlm.nih.gov/entrez/eutils/"
LIBS = ["PerturbAtlas", "RummaGEO_GenePerturbations_2025", "Gene_Perturbations_from_GEO_up", "Gene_Perturbations_from_GEO_down",
        "TF_Perturbations_Followed_by_Expression", "TF-LOF_Expression_from_GEO", "LINCS_L1000_CRISPR_KO_Consensus_Sigs"]
NEVER = ["PerturbSeq_ReplogleK562", "PerturbSeq_ReplogleRPE1", "Sciplex_Drug_Perturbation_Signatures_2025"]   # the screens the AI is graded on
BLOCK_ACC = {"GSE264667", "GSE133344", "GSE146194", "GSE139944", "GSE90063", "GSE90546"}
BLOCK_TEXT = re.compile(r"perturb-?seq|crop-?seq|crisp-?seq|single[- ]cell crispr|genome[- ](wide|scale) (perturb|crispr)|crispri screen|x-atlas|virtual cell", re.I)
LOF = re.compile(r"^(KD|KO|KNOCKDOWN|KNOCKOUT|SIRNA|SHRNA|DEPLETION|DEFICIENCY|LOF|SILENCING|DELETION|NULL|INACTIVATION|CRISPR|CRISPRI)$", re.I)
FAMS = [("K562", r"\bK-?562\b"), ("HepG2", r"\bHep ?G2\b"), ("Jurkat", r"\bJurkat\b"), ("HCT116", r"\bHCT[- ]?116\b"), ("RPE1", r"\bRPE-?1\b|hTERT[- ]?RPE"),
        ("HEK293", r"\bHEK[- ]?293\w*|\b293(T|FT|A)?\b|\bHEK\b"), ("iPSC", r"\bh?iPSCs?\b|induced pluripotent"),
        ("hESC", r"\bhESCs?\b|embryonic stem|\bH1[- ]?hESC|\bH9\b|\bH1\b")]
FAM_OF_CELL = {"K562": "K562", "HepG2": "HepG2", "Jurkat": "Jurkat", "HCT116": "HCT116", "RPE1": "RPE1", "H1": "hESC", "HEK293T": "HEK293", "iPSC": "iPSC"}
WRONG_FAM = "HEK293"
NWEB, SCALE, MAXQ = 4, 0.25, 24
WEB_NAMES = ["seen_gene_this_cell", "seen_gene_other_cells", "seen_this_cell_other_genes", "seen_related_genes"]


READER = "NeuML/pubmedbert-base-embeddings"       # 110 million weights trained on PubMed (Apache-2.0); copied in as they are, never trained here
CELL_TEXT = {"K562": "K562 cells, a human chronic myelogenous leukemia cell line (erythroleukemia, blood)",
             "RPE1": "hTERT RPE-1 cells, a human retinal pigment epithelial cell line (non-cancer, epithelium)",
             "Jurkat": "Jurkat cells, a human T-cell acute lymphoblastic leukemia cell line (T lymphocyte, blood)",
             "HepG2": "HepG2 cells, a human hepatocellular carcinoma cell line (liver)",
             "HCT116": "HCT116 cells, a human colorectal carcinoma cell line (colon epithelium)",
             "H1": "H1 human embryonic stem cells, undifferentiated pluripotent stem cells",
             "HEK293T": "HEK293T cells, a human embryonic kidney cell line",
             "iPSC": "human induced pluripotent stem cells (iPSC), undifferentiated pluripotent stem cells"}
READ_NAMES = ["read_cells_like_this_other_genes", "read_gene_weighted_by_cell_likeness"]


class Reader:
    """neurons that already learnt to read science text (a PubMed-trained encoder): text -> a vector of 768 numbers"""
    def __init__(self, dev):
        import torch
        from transformers import AutoModel, AutoTokenizer
        self.t, self.dev = torch, dev; self.tok = AutoTokenizer.from_pretrained(READER); self.mod = AutoModel.from_pretrained(READER).to(dev).eval()
        self.weights = int(sum(p.numel() for p in self.mod.parameters()))

    def read(self, texts, bs=32):
        t = self.t; out = []
        with t.no_grad():
            for i in range(0, len(texts), bs):
                x = self.tok(texts[i:i + bs], padding=True, truncation=True, max_length=256, return_tensors="pt").to(self.dev)
                h = self.mod(**x).last_hidden_state; m = x["attention_mask"][:, :, None].float(); out.append(t.nn.functional.normalize((h * m).sum(1) / m.sum(1), dim=1).cpu().numpy())
        return np.concatenate(out) if out else np.zeros((0, 768), np.float32)

    def free(self):
        del self.mod; self.t.cuda.empty_cache() if self.t.cuda.is_available() else None


def get(url, tries=5, data=None):
    for k in range(tries):
        try:
            with urllib.request.urlopen(urllib.request.Request(url, data=data, headers={"User-Agent": "cellbrain-eyes/1.0"}), timeout=120) as r:
                return r.read()
        except Exception:
            if k == tries - 1:
                raise
            time.sleep(2 * 2 ** k)


def family(text, derived_ok=False):
    hits = [f for f, pat in FAMS if re.search(pat, text or "", re.I)]
    if len(hits) == 1:
        f = hits[0]
        if f in ("iPSC", "hESC") and not derived_ok and re.search(r"derived|differentiat|neuron|cardiomyocyte|organoid|progenitor", text, re.I):
            return "other"
        return f
    return "mixed" if len(hits) > 1 else ("other" if (text or "").strip() else "unknown")


# ---------------------------------------------------------------- 1. search + look up + read
class Web:
    def __init__(self, cache_dir, sym, ali, refresh=False):
        self.dir = cache_dir; os.makedirs(cache_dir, exist_ok=True); self.sym, self.ali, self.refresh = sym, ali, refresh; self.log = dict(libraries={}, never_read=NEVER)

    def lib(self, name):
        assert name not in NEVER; f = os.path.join(self.dir, name + ".gmt")
        if self.refresh or not os.path.exists(f):
            log("eyes: searching", name); open(f, "wb").write(get(ENRICHR + urllib.parse.quote(name)))
        return [(p[0], [g.split(",")[0] for g in p[2:] if g]) for p in (line.rstrip("\n").split("\t") for line in open(f, encoding="utf-8", errors="replace")) if len(p) > 2]

    def parse(self):
        """-> signatures {key: dict(lib, acc, gene, cell_text, up, down)}: human, one gene, loss of function"""
        sig = {}

        def add(key, lib, acc, gene, cell_text, direction, genes):
            s = sig.setdefault(key, dict(lib=lib, acc=acc, gene=gene, cell_text=cell_text, up=[], down=[])); s["up" if direction == "up" else "down"] += genes
        for term, genes in self.lib("PerturbAtlas"):
            w = term.split()
            if len(w) == 6 and w[0] == "PERTURB" and w[2] in ("KD", "KO"):
                add("pa:" + w[1], "PerturbAtlas", w[4], w[3], "", w[5].lower(), genes)
        for term, genes in self.lib("RummaGEO_GenePerturbations_2025"):
            w = term.split(); k = next((i for i, x in enumerate(w) if x in ("Knockdown", "Knockout")), None); v = next((i for i, x in enumerate(w) if x == "V"), None)
            if k == 2 and v and w[-2] == "Human" and w[0].startswith("GSE"):
                add("rg:" + " ".join(w[:-1]), "RummaGEO", w[0], w[1], " ".join(w[k + 1:v - 1]), w[-1].lower(), genes)
        creeds = set()
        for lib, d in (("Gene_Perturbations_from_GEO_up", "up"), ("Gene_Perturbations_from_GEO_down", "down")):
            for term, genes in self.lib(lib):
                w = term.split()
                if len(w) >= 6 and w[-2] == "sample" and w[-4] == "human" and all(LOF.match(x) for x in w[1:-4]):
                    creeds.add(w[-1]); add("creeds:" + w[-1], "CREEDS", w[-3], w[0], "", d, genes)
        for term, genes in self.lib("TF_Perturbations_Followed_by_Expression"):
            w = term.split(); h = next((i for i, x in enumerate(w) if x == "HUMAN"), None)
            if h and h >= 2 and LOF.match(w[1]) and h + 1 < len(w) and w[h + 1].startswith("GSE") and not ("CREEDSID" in w and w[-2] in creeds):
                add("tf:" + " ".join(w[:-1]), "TF_Perturbations", w[h + 1], w[0], " ".join(w[2:h]), w[-1].lower(), genes)
        for term, genes in self.lib("TF-LOF_Expression_from_GEO"):
            w = term.split(); h = next((i for i, x in enumerate(w) if x == "human"), None)
            if h and h >= 3 and w[h - 1] == "lof" and len(w) >= h + 4:
                add("tflof:" + " ".join(w[:-1]), "TF-LOF", w[h + 2].upper(), w[0].upper(), " ".join(w[2:h - 1]), w[-1].lower(), genes)
        for term, genes in self.lib("LINCS_L1000_CRISPR_KO_Consensus_Sigs"):
            w = term.split()
            if len(w) == 2 and w[1] in ("Up", "Down"):
                add("l1000:" + w[0], "L1000_KO_consensus", "", w[0], "", w[1].lower(), genes)
        return sig

    def lookup(self, accs):
        """accession -> GEO record text (title, summary, sample names), by NCBI E-utilities; cached"""
        f = os.path.join(self.dir, "geo_records.json"); rec = json.load(open(f)) if os.path.exists(f) and not self.refresh else {}
        todo = sorted(a for a in accs if a and a not in rec)
        if todo:
            log(f"eyes: looking up {len(todo)} experiments at NCBI GEO")
        for i in range(0, len(todo), 20):
            part = todo[i:i + 20]
            try:
                ids = json.loads(get(EUTILS + "esearch.fcgi?db=gds&retmode=json&retmax=500&term=" + urllib.parse.quote(" OR ".join(part))))["esearchresult"]["idlist"]
                found = {}
                for j in range(0, len(ids), 200):
                    res = json.loads(get(EUTILS + "esummary.fcgi?db=gds&retmode=json&id=" + ",".join(ids[j:j + 200])))["result"]
                    for u in res.get("uids", []):
                        x = res[u]; text = dict(title=x.get("title", ""), summary=x.get("summary", "")[:1500], samples=" ; ".join(s.get("title", "") for s in x.get("samples", [])[:60]),
                                                taxon=x.get("taxon", ""), n=x.get("n_samples", 0), gse=x.get("accession", ""))
                        names = {x.get("accession", "").upper()} | {r.get("targetobject", "").upper() for r in x.get("extrelations", [])} | {("GDS" + str(x.get("gds", ""))).upper()}
                        for a in part:
                            if a.upper() in names and (a not in found or x.get("entrytype") == "GSE"):
                                found[a] = text
                    time.sleep(0.35)
                for a in part:
                    rec[a] = found.get(a, {})
            except Exception as e:  # the eyes carry on without this batch
                log("eyes: NCBI lookup failed for a batch:", str(e)[:120])
            time.sleep(0.35)
            if i % 400 == 0:
                json.dump(rec, open(f, "w")); log(f"eyes: {min(i + 20, len(todo))}/{len(todo)} looked up")
        json.dump(rec, open(f, "w")); return rec

    def build(self, mi):
        """-> dict(V [n x G] int8, gene (Ensembl), fam, lib, acc), with blocked studies dropped"""
        sig = self.parse(); rec = self.lookup({s["acc"] for s in sig.values()}); G = len(mi); rows = []; drop = dict(blocked=0, no_gene=0, empty=0, record_mismatch=0); bylib = {}
        nsig = {}
        for s in sig.values():
            nsig[s["acc"]] = nsig.get(s["acc"], 0) + 1
        ens = lambda s: self.sym.get(s) or self.sym.get(s.upper()) or self.ali.get(s) or self.ali.get(s.upper()) or ""
        for key, s in sig.items():
            r = rec.get(s["acc"], {})
            if r and int(r.get("n") or 0) < nsig[s["acc"]] + 1:                 # fewer samples than experiments: not the right record (umbrella projects such as ENCODE)
                r = {}; drop["record_mismatch"] += 1
            text = " ".join([r.get("title", ""), r.get("summary", ""), r.get("samples", "")])
            if s["acc"].upper() in BLOCK_ACC or r.get("gse", "").upper() in BLOCK_ACC or BLOCK_TEXT.search(r.get("title", "") + " " + r.get("summary", "")):
                drop["blocked"] += 1; continue
            e = ens(s["gene"])
            if not e:
                drop["no_gene"] += 1; continue
            v = np.zeros(G, np.int8)
            for g in s["up"]:
                i = mi.get(ens(g), -1)
                if i >= 0:
                    v[i] += 1
            for g in s["down"]:
                i = mi.get(ens(g), -1)
                if i >= 0:
                    v[i] -= 1
            v = np.clip(v, -1, 1)
            if not v.any():
                drop["empty"] += 1; continue
            fam = "consensus" if s["lib"].startswith("L1000") else (family(s["cell_text"]) if s["cell_text"] else "unknown")
            if fam in ("unknown", "other", "mixed") and text.strip():
                f2 = family(text); fam = f2 if f2 not in ("unknown",) else fam
            rtext = (r.get("title", "") + ". " + r.get("summary", "")[:600] + " Samples: " + r.get("samples", "")[:300]) if r.get("title") else ""
            rows.append((key, e, fam, s["lib"], s["acc"], v, rtext)); bylib[s["lib"]] = bylib.get(s["lib"], 0) + 1
        fams = {}
        for r in rows:
            fams[r[2]] = fams.get(r[2], 0) + 1
        self.log.update(libraries=bylib, dropped=drop, experiments=len(rows), by_cell_type=dict(sorted(fams.items(), key=lambda x: -x[1])),
                        genes_with_any=len({r[1] for r in rows}), geo_records_found=int(sum(bool(v) for v in rec.values())), geo_records_asked=len(rec))
        log("eyes: read", json.dumps(self.log))
        return dict(key=[r[0] for r in rows], gene=np.array([r[1] for r in rows]), fam=np.array([r[2] for r in rows]), lib=np.array([r[3] for r in rows]),
                    acc=np.array([r[4] for r in rows]), V=np.stack([r[5] for r in rows]) if rows else np.zeros((0, G), np.int8), text=[r[6] for r in rows])


# ---------------------------------------------------------------- 2. the eyes inside the model
class EyesEngine(A.Engine):
    """AI1's engine + four sources made from what the eyes read. With A.NS == 6 it behaves exactly like the engine without eyes."""

    def attach(self, W):
        t = self.t; D = self.D; r = D.r; dev = self.dev; self.W = W; nw = len(W["V"])
        self.WV = t.tensor(W["V"], dtype=t.float16, device=dev) * SCALE
        fams = sorted(set(W["fam"]) | set(FAM_OF_CELL.values())); self.fams = fams; fi = {f: i for i, f in enumerate(fams)}
        self.wfam = t.tensor([fi[f] for f in W["fam"]], device=dev); self.wcons = t.tensor(W["fam"] == "consensus", device=dev)
        specific = t.tensor(np.isin(W["fam"], list(FAM_OF_CELL.values())), device=dev)
        per = {}                                                               # one vote per study: an experiment weighs 1 / (experiments of its study in that cell type)
        for f, acc in zip(W["fam"], W["acc"]):
            per[(f, acc)] = per.get((f, acc), 0) + 1
        self.ww = t.tensor([1.0 / per[(f, acc)] for f, acc in zip(W["fam"], W["acc"])], dtype=t.float32, device=dev)
        self.Sfam = t.zeros((len(fams), D.G), device=dev); self.Cfam = t.zeros(len(fams), device=dev)
        self.Sfam.index_add_(0, self.wfam[specific], self.WV[specific].float() * self.ww[specific][:, None]); self.Cfam.index_add_(0, self.wfam[specific], self.ww[specific])
        bygene = {}
        for j, e in enumerate(W["gene"]):
            bygene.setdefault(e, []).append(j)
        q = [bygene.get(tg[0], [])[:MAXQ] if (k == 0 and len(tg)) else [] for tg, k in zip(r["tg"], r["kind"])]
        self.WQ = self.pad(q, max(1, max(len(x) for x in q)))
        self.rfam = t.tensor([fi.get(FAM_OF_CELL.get(c, ""), -1) if k == 0 else -1 for c, k in zip(r["cellname"], r["kind"])], device=dev)
        V = len(D.lvocab); self.TLw = t.zeros((nw, max(V, 1)), dtype=t.float16, device=dev)
        ri = [j for j, e in enumerate(W["gene"]) for x in D.sets.get(e, []) if x in D.lvocab]; ci = [D.lvocab[x] for e in W["gene"] for x in D.sets.get(e, []) if x in D.lvocab]
        if ri:
            self.TLw[t.tensor(ri, device=dev), t.tensor(ci, device=dev)] = 1.0
        self.wgene_code = t.tensor(self._gcodes(W["gene"]), device=dev); self.rgene_code = t.tensor(self._gcodes([tg[0] if len(tg) else "" for tg in r["tg"]]), device=dev)
        self.eyes_mode, self.wrong = "open", fi[WRONG_FAM]; self.fi = fi

    def attach_reader(self, reader):
        """the reading neurons judge how alike each published experiment's cells are to each of our cell types (from the descriptions);
        weight = how far the likeness stands out (z - 1, floored at 0), one vote per study"""
        t = self.t; D = self.D; r = D.r; W = self.W; dev = self.dev; has = np.array([bool(x) for x in W["text"]]); idx = np.nonzero(has)[0]
        uniq = sorted(set(W["text"][j] for j in idx)); emb = dict(zip(uniq, reader.read(uniq))); E = np.stack([emb[W["text"][j]] for j in idx]) if len(idx) else np.zeros((0, 768), np.float32)
        self.rcells = list(CELL_TEXT); Q = reader.read([CELL_TEXT[c] for c in self.rcells]); sim = Q @ E.T
        z = (sim - sim.mean(1, keepdims=True)) / (sim.std(1, keepdims=True) + 1e-9); per = {}
        for j in idx:
            per[W["acc"][j]] = per.get(W["acc"][j], 0) + 1
        vote = np.array([1.0 / per[W["acc"][j]] for j in idx]); Wt = np.zeros((len(self.rcells), len(W["V"])), np.float32); Wt[:, idx] = np.maximum(z - 1.0, 0.0) * vote[None, :]
        perm = idx.copy(); np.random.default_rng(A.SEED + 5).shuffle(perm); Ws = np.zeros_like(Wt); Ws[:, perm] = Wt[:, idx]
        self.Wt = {"open": t.tensor(Wt, device=dev), "shuffled_text": t.tensor(Ws, device=dev)}
        self.St = {k: v @ self.WV.float() for k, v in self.Wt.items()}; self.Ct = {k: v.sum(1) for k, v in self.Wt.items()}
        ci = {c: i for i, c in enumerate(self.rcells)}; self.rcell = t.tensor([ci.get(c, -1) if k == 0 else -1 for c, k in zip(r["cellname"], r["kind"])], device=dev)
        top = {c: [(round(float(z[i, k]), 1), W["text"][idx[k]][:90]) for k in np.argsort(-z[i])[:5]] for i, c in enumerate(self.rcells)}
        return dict(reader=READER, weights=reader.weights, experiments_with_text=int(len(idx)), studies_read=len(uniq),
                    experiments_like_each_cell={c: int((z[i] > 1).sum()) for i, c in enumerate(self.rcells)}, most_alike=top)

    def _gcodes(self, names):
        if not hasattr(self, "_gc"):
            self._gc = {}
        return np.array([self._gc.setdefault(n, len(self._gc)) for n in names])

    def sources(self, b, zs=False):
        src, fl = super().sources(b, zs)
        if A.NS == 6 or self.eyes_mode == "closed":
            return src, fl
        t = self.t; Q = self.WQ[b]; ok = Q >= 0; Qz = Q.clamp(min=0); fam = self.rfam[b]
        if self.eyes_mode == "wrong_cell":
            fam = t.where(fam >= 0, t.full_like(fam, self.wrong), fam)
        if A.NS >= 12 and self.eyes_mode != "reading_off":                                      # what the reading neurons add
            k = "shuffled_text" if self.eyes_mode == "shuffled_text" else "open"; c = self.rcell[b]; cz = c.clamp(min=0); live = (c >= 0).float()
            wq = self.Wt[k][cz].gather(1, Qz) * ok.float() * live[:, None]; Vw = (self.WV[Qz].float() * wq[:, :, None]).sum(1); sw = wq.sum(1)
            rest = (self.Ct[k][cz] - sw) * live
            src[:, 10] = t.where(rest[:, None] > 1e-6, (self.St[k][cz] - Vw) / rest.clamp(min=1e-6)[:, None], t.zeros_like(Vw)); fl[:, 10] = (rest > 1e-6).float()
            src[:, 11] = t.where(sw[:, None] > 1e-6, Vw / sw.clamp(min=1e-6)[:, None], t.zeros_like(Vw)); fl[:, 11] = (sw > 1e-6).float()
        same = ok & (self.wfam[Qz] == fam[:, None]) & (fam[:, None] >= 0); other = ok & ~same
        Vq = self.WV[Qz].float()                                                               # B x m x G

        def pool(mask):
            n = mask.sum(1).float(); return (Vq * mask[:, :, None].float()).sum(1) / n.clamp(min=1)[:, None], (n > 0).float(), n
        src[:, 6], fl[:, 6], n_same = pool(same); src[:, 7], fl[:, 7], _ = pool(other)
        fz = fam.clamp(min=0); wq = self.ww[Qz] * same.float(); cnt = (self.Cfam[fz] - wq.sum(1)) * (fam >= 0).float()
        src[:, 8] = t.where(cnt[:, None] > 0.5, (self.Sfam[fz] - (Vq * wq[:, :, None]).sum(1)) / cnt.clamp(min=0.5)[:, None], t.zeros_like(src[:, 8])); fl[:, 8] = (cnt > 0.5).float()
        link = self.TL[b] @ self.TLw.T; link = link * (self.wgene_code[None, :] != self.rgene_code[b][:, None]).to(link.dtype) * (self.kind[b] == 0)[:, None].to(link.dtype)
        tot = link.sum(1, keepdim=True); link = link / tot.clamp(min=1); src[:, 9] = (link @ self.WV).float(); fl[:, 9] = (tot[:, 0] > 0).float()
        return src, fl


class ns:
    """run a block with AI1's number of sources set to n (6 = without eyes, 10 = with eyes)"""
    def __init__(self, n):
        self.n = n

    def __enter__(self):
        self.old = A.NS; A.NS = self.n

    def __exit__(self, *a):
        A.NS = self.old


# ---------------------------------------------------------------- 3. practice test
def shares(m, rows, zs=False, **kw):
    D = m.D; return S.share(D, S.pred(m, rows, zs=zs, **kw), rows)


def looker(D, X):
    """just enough of a model for the source helpers (no network needed to look)"""
    import torch
    return type("Looker", (), dict(torch=torch, X=X, D=D))()


def agreement(D, X, rows):
    """do the eyes agree with the lab? direction of the clearly changed genes (top 10% by |measured|) among genes the eyes named"""
    out = {}
    with ns(10):
        for a in range(0, len(rows), 256):
            sub = rows[a:a + 256]; s, f = S.src(looker(D, X), sub, zs=True); Y = D.Y[sub].astype(np.float32)
            for j, name in ((6, WEB_NAMES[0]), (7, WEB_NAMES[1]), (8, WEB_NAMES[2]), (9, WEB_NAMES[3])):
                v = s[:, j]; o = out.setdefault(name, dict(rows=0, genes=0, agree=0))
                for vi, yi, has in zip(v, Y, f[:, j]):
                    if not has:
                        continue
                    k = (np.abs(vi) > (0.5 * SCALE if j in (6, 7) else 0.02 * SCALE)) & np.isfinite(yi)
                    if k.sum():
                        thr = np.nanpercentile(np.abs(yi), 90); kk = k & (np.abs(np.nan_to_num(yi)) >= thr)
                        o["rows"] += 1; o["genes"] += int(kk.sum()); o["agree"] += int((np.sign(vi[kk]) == np.sign(yi[kk])).sum())
    for o in out.values():
        o["share_agree"] = round(o["agree"] / o["genes"], 3) if o["genes"] else None
    return out


def run(a):
    import torch
    t0 = time.time(); dev = "cuda" if torch.cuda.is_available() else "cpu"; trial = a.step == "trial"; os.makedirs(a.out, exist_ok=True); rng = np.random.default_rng(A.SEED + 11)
    steps, ev = (40, 20) if trial else (A.MAX_STEPS, A.EVAL_EVERY)
    D = A.Data(a.data, a.bundle, a.mc, a.work, max_rows=60 if trial else None, depmap=not a.no_depmap); r = D.r
    B = np.load(a.bundle); D.sym_of = dict(zip(B["measured"].astype(str), B["measured_sym"].astype(str)))
    web = Web(os.path.join(a.out, "web_cache"), D.sym, D.ali, refresh=a.refresh); W = web.build(D.mi)
    X = EyesEngine(D, dev); X.attach(W); R = dict(code=a.code, device=dev, trial=trial, eyes=web.log)
    # coverage of the practice rows
    pk = (r["kind"] == 0) & (r["ceil"] >= A.MIN_CEIL); gp = np.nonzero(pk & (r["split"] == 2) & np.isin(r["cellname"], ["HCT116", "H1"]))[0]
    cellrows = {}
    for cell in A.NEW:
        rows = np.nonzero((r["cellname"] == cell) & pk & (r["split"] == 0))[0]
        cellrows[cell] = np.sort(rng.choice(rows, 1500, replace=False)) if len(rows) > 1500 else rows
    cov = {}
    for name, rows in [("practice switch-offs (HCT116, H1)", gp)] + [(f"never-seen {c}", v) for c, v in cellrows.items()]:
        if len(rows):
            X.set_pool((r["split"] == 0))
            with ns(10):
                f = np.concatenate([S.src(looker(D, X), rows[i:i + 256], zs=True)[1] for i in range(0, len(rows), 256)])
            cov[name] = dict(n=int(len(rows)), **{w: round(float(f[:, 6 + j].mean()), 3) for j, w in enumerate(WEB_NAMES)})
    R["coverage"] = cov; log("coverage", json.dumps(cov))
    X.set_pool(r["split"] == 0); R["agreement_with_lab"] = {name: agreement(D, X, rows) for name, rows in [("practice switch-offs (HCT116, H1)", gp)] + [(f"never-seen {c}", v) for c, v in cellrows.items()] if len(rows)}
    log("agreement", json.dumps(R["agreement_with_lab"]))
    # without eyes: the phase 4 models
    base = {}
    with ns(6):
        M0 = S.load_or_fit(D, X, "MAIN", None, a.models, steps, ev); S.pool(M0)
        R["where_I_fail_corrected"] = S.q1(D, M0, rng)                      # the self-diagnosis table again, with rows grouped by dataset (ledger SELFDX-FIX-1)
        S.pool(M0)
        if len(gp):
            Sx, _ = S.src(M0, gp); base["pert"] = dict(ai=shares(M0, gp), usual=S.share(D, Sx[:, 0], gp))
        S.free(M0)
        for cell in A.NEW:
            rows = cellrows[cell]
            if len(rows) < 5:
                continue
            m = S.load_or_fit(D, X, f"NEW-{cell}", cell, a.models, steps, ev); S.pool(m); Sx, _ = S.src(m, rows, zs=True); car = A.carry_np(m, rows)
            base[cell] = dict(ai=shares(m, rows, zs=True), carry=S.share(D, np.where(np.isfinite(car), car, Sx[:, 0]), rows), generic=S.share(D, Sx[:, 0], rows),
                              nearest=S.share(D, A.nearest_np(D, X, rows, cell, car), rows)); S.free(m)
    # with eyes (10 sources), then with eyes + reading neurons (12 sources)
    names = {"closed": "eyes_closed", "wrong_cell": "wrong_cell_eyes", "reading_off": "reading_off", "shuffled_text": "shuffled_text"}

    def arm(n, tag, cell_modes):
        """MAIN and the two never-seen models with n sources, scored on the practice rows"""
        out = {}
        with ns(n):
            M = A.Model(D, X, f"{tag}-MAIN", None).fit(steps, ev); torch.save(dict(state=M.net.state_dict(), hist=M.hist, best=M.best, code=a.code), os.path.join(a.out, f"web{tag.lower()}_MAIN.pt"))
            if len(gp):
                S.pool(M); Wl = A.fit_linear(M, rng); Sx, _ = S.src(M, gp)
                lin = np.stack([Sx[k, 0] + Wl.get(int(r["ds"][i]), np.zeros(A.NS - 1)) @ Sx[k, 1:] for k, i in enumerate(gp)]); del Sx
                wrong = np.full(len(gp), np.nan)
                for k, sub in S.by_ds(D, gp):
                    wrong[k] = S.share(D, M.predict(sub, pert_from=np.roll(sub, 1)), sub)
                sh = dict(ai=shares(M, gp), no_eyes=base["pert"]["ai"], learner_same_inputs=S.share(D, lin, gp), usual=base["pert"]["usual"], wrong=wrong)
                X.eyes_mode = "closed"; sh["eyes_closed"] = shares(M, gp); X.eyes_mode = "open"; out["pert"] = sh
            S.free(M)
            for cell in A.NEW:
                rows = cellrows[cell]
                if cell not in base:
                    continue
                m = A.Model(D, X, f"{tag}-NEW-{cell}", cell).fit(steps, ev)
                torch.save(dict(state=m.net.state_dict(), hist=m.hist, best=m.best, code=a.code), os.path.join(a.out, f"web{tag.lower()}_NEW-{cell}.pt"))
                S.pool(m); sh = dict(ai=shares(m, rows, zs=True), no_eyes=base[cell]["ai"], carry=base[cell]["carry"], generic=base[cell]["generic"], nearest=base[cell]["nearest"])
                for mode in cell_modes:
                    X.eyes_mode = mode; sh[names[mode]] = shares(m, rows, zs=True)
                X.eyes_mode = "open"; out[cell] = sh; S.free(m); log(tag, cell, json.dumps({k: A.med(v) for k, v in sh.items()}))
        return out

    def table(sh, label):
        for k, v in sh.items():
            rows = gp if k == "pert" else cellrows[k]; nm = "practice switch-offs (HCT116, H1)" if k == "pert" else f"never-seen {k}"
            R["screens"][f"{label}: {nm}"] = dict(n=int(len(rows)), share={x: A.med(y) for x, y in v.items()})

    R["screens"], R["gates"] = {}, {}
    e10 = arm(10, "EYES", ["closed", "wrong_cell"]); table(e10, "eyes")
    if "pert" in e10:
        R["gates"]["E-PERT"] = A.gate([(gp, e10["pert"])], ["no_eyes", "learner_same_inputs", "usual"], ["wrong"])
    cells = [c for c in A.NEW if c in e10]
    R["gates"]["E-CELL"] = A.gate([(cellrows[c], e10[c]) for c in cells], ["no_eyes", "carry", "generic", "nearest"], ["eyes_closed", "wrong_cell_eyes"])
    for c in cells:
        R["gates"][f"info-E-CELL-{c}"] = A.gate([(cellrows[c], e10[c])], ["no_eyes", "carry", "generic", "nearest"], ["eyes_closed", "wrong_cell_eyes"])
    if not a.no_reader:
        rd = Reader(dev); R["reading_neurons"] = X.attach_reader(rd); rd.free(); log("reader", json.dumps(R["reading_neurons"])[:900])
        e12 = arm(12, "READ", ["closed", "reading_off", "shuffled_text"])
        for k in e12:
            e12[k]["eyes_only"] = e10[k]["ai"]
        table(e12, "eyes + reading neurons")
        if "pert" in e12:
            R["gates"]["R-PERT"] = A.gate([(gp, e12["pert"])], ["no_eyes", "learner_same_inputs", "usual"], ["wrong"])
            R["gates"]["info-R-PERT-over-eyes"] = A.gate([(gp, e12["pert"])], ["eyes_only"], [])
        R["gates"]["R-CELL"] = A.gate([(cellrows[c], e12[c]) for c in cells], ["no_eyes", "carry", "generic", "nearest"], ["reading_off", "shuffled_text"])
        R["gates"]["info-R-CELL-over-eyes"] = A.gate([(cellrows[c], e12[c]) for c in cells], ["eyes_only"], [])
        for c in cells:
            R["gates"][f"info-R-CELL-{c}"] = A.gate([(cellrows[c], e12[c])], ["no_eyes", "carry", "generic", "nearest"], ["reading_off", "shuffled_text"])
    R["seconds"] = round(time.time() - t0); R["report"] = report(R)
    f = os.path.join(a.out, "webeyes.json" if not trial else "webeyes_trial.json"); json.dump(R, open(f, "w"), indent=1, default=float)
    print("\n" + "\n".join(R["report"])); print("\nsaved:", f); return R


def report(R):
    e = R["eyes"]; L = ["THE AI WITH ITS OWN EYES AND READING NEURONS (practice data; no Claude, no chat model; share of a repeat; the gates ask for +0.05)",
                        f"What the eyes found on the web: {e.get('experiments')} published switch-off experiments for {e.get('genes_with_any')} genes "
                        f"(GEO records read: {e.get('geo_records_found')} of {e.get('geo_records_asked')}; dropped as possible test data: {e.get('dropped', {}).get('blocked')})",
                        "  by cell type: " + ", ".join(f"{k} {v}" for k, v in e.get("by_cell_type", {}).items())]
    for name, c in R.get("coverage", {}).items():
        L.append(f"Coverage, {name} ({c['n']}): " + ", ".join(f"{w} {round(100 * c[w])}%" for w in WEB_NAMES))
    for name, ag in R.get("agreement_with_lab", {}).items():
        L.append(f"Do the eyes agree with the lab, {name}: " + ", ".join(f"{w} {o['share_agree']} ({o['genes']} genes)" for w, o in ag.items() if o["genes"]) + "  (0.5 = coin flip)")
    q = R.get("where_I_fail_corrected")
    if q:
        L.append(f"Where the AI without eyes fails (self-diagnosis table, corrected): median {q['ai']} on {q['n']} practice switch-offs; by cell type: "
                 + ", ".join(f"{k} {x['ai']}" for k, x in q.get("by_cell", {}).items()) + "; by agreement with other cells: "
                 + ", ".join(f"{k} {x['ai']}" for k, x in q.get("by_agreement_with_other_cells", {}).items()) + "; by essentiality: "
                 + ", ".join(f"{k} {x['ai']}" for k, x in q.get("by_target_essential", {}).items()))
    for name, s in R.get("screens", {}).items():
        L.append(f"{name} ({s['n']}): " + ", ".join(f"{k} {v}" for k, v in s["share"].items()))
    rn = R.get("reading_neurons")
    if rn:
        L.append(f"Reading neurons ({rn['weights'] // 1000000} million trained weights, copied in): read {rn['studies_read']} study descriptions; experiments in cells like ours: "
                 + ", ".join(f"{c} {n}" for c, n in rn["experiments_like_each_cell"].items()))
    for k, g in R.get("gates", {}).items():
        if k.startswith("info-R") and k.endswith("over-eyes") and g.get("n"):
            L.append(f"{k}: reading neurons on top of the eyes: paired gain {g.get('median_gain')} (p {g.get('sign_p')})")
    for k, g in R.get("gates", {}).items():
        if k.startswith("E-") or k in ("R-PERT", "R-CELL"):
            L.append(f"{k}: {g.get('verdict')} -- AI with eyes {g.get('share', {}).get('ai')}, best other ({g.get('best_baseline')}) {g.get('share', {}).get(g.get('best_baseline'))}, "
                     f"paired gain {g.get('median_gain')} (p {g.get('sign_p')}); controls " + json.dumps({c: (v['median_gain'], v['sign_p']) for c, v in g.get('controls', {}).items()}))
    return L


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("step", choices=["run", "trial", "look"]); ap.add_argument("--data"); ap.add_argument("--models"); ap.add_argument("--out", required=True)
    ap.add_argument("--bundle", required=True); ap.add_argument("--mc"); ap.add_argument("--work", default="/content/ai1x_work"); ap.add_argument("--code", default="")
    ap.add_argument("--no-depmap", action="store_true"); ap.add_argument("--refresh", action="store_true"); ap.add_argument("--no-reader", action="store_true"); a = ap.parse_args()
    if a.step == "look":                                                        # only search, look up and read; print what the eyes found
        B = np.load(a.bundle); sym = dict(zip(B["hgnc_sym_k"].astype(str), B["hgnc_sym_v"].astype(str))); ali = dict(zip(B["hgnc_ali_k"].astype(str), B["hgnc_ali_v"].astype(str)))
        web = Web(os.path.join(a.out, "web_cache"), sym, ali, a.refresh); W = web.build({e: i for i, e in enumerate(B["measured"].astype(str))}); print(json.dumps(web.log, indent=1)); return W
    run(a)


if __name__ == "__main__":
    main()

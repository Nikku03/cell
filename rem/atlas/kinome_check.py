"""AlphaFold kinome check -- asked by the user: "take a look at alphafold kinome."

WHAT IT IS  AlphaFold2 models of the active ("on") form of all 437 catalytic human protein kinase domains (429 proteins), Dunbrack lab,
            KinCoRe, release of February 2026 (https://dunbrack.fccc.edu/kincore/activemodels; AF2_Active_Models_v2.zip, 93 MB). 3-D shapes
            of the part of each kinase that drugs bind; nothing about what happens in a cell when the kinase is switched off.
THE LOOK    (public data only; of our own data only the list of switch-off genes and the drug list with its labelled targets)
  1 how much of our problem are kinases: among the switch-off genes, among the drugs
  2 the one use the shapes could have for the AI: telling which OTHER kinases a drug hits (fairness control: the plain sequence
    identity of the same kinase parts -- is it the shape, or just the sequence?). Measured truth: two public kinase-drug
    binding tables in ChEMBL -- Davis 2011 (CHEMBL1908390: 72 inhibitors x 379 targets, binding assay) and Klaeger 2017 (CHEMBL3991601:
    243 clinical kinase drugs x 320 targets, in cell extracts). For kinases measured against >= 80% of a table's drugs and bound
    (Kd <= 1 uM) by >= 3: "hit by the same drugs" = correlation of two kinases' binding profiles (pKd, not bound = 5). How well does
    each kind of similarity agree with it (rank correlation; AUC for the 5% most alike pairs)?  shape = TM-score (TM-align, C-alpha)
    between the models; against the knowledge of cycle 2 (know.py): sequence (ProtT5), annotation, partners, dependency, expression
  3 our drugs: the kinases the label names vs the kinases measured to bind
Run:  python3 kinome_check.py <work dir> <know_cache dir with know.npz and uniprot_human.tsv.gz> <tahoe meta.npz>
      (steps are cached in the work dir: models, TM-scores (about 30 min on 4 cores), ChEMBL tables, the report)
"""
from __future__ import annotations

import collections
import json
import os
import re
import sys
import time
import urllib.request
import zipfile

import numpy as np

R = lambda *p: os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", *p)
ZIP = "https://dunbrack.fccc.edu/kincore/static/downloads/af2activemodels/AF2_Active_Models_v2.zip"
API = "https://www.ebi.ac.uk/chembl/api/data/"
DOCS = (("CHEMBL1908390", "Davis 2011 (72 inhibitors, binding assay)"), ("CHEMBL3991601", "Klaeger 2017 (243 clinical kinase drugs, cell extracts)"))
AA = dict(ALA="A", ARG="R", ASN="N", ASP="D", CYS="C", GLN="Q", GLU="E", GLY="G", HIS="H", ILE="I", LEU="L", LYS="K", MET="M", PHE="F", PRO="P", SER="S", THR="T", TRP="W", TYR="Y", VAL="V", SEP="S", TPO="T", PTR="Y", MSE="M")
SALTS = re.compile(r"\b(hydrochloride|dihydrochloride|sulfate|mesylate|tosylate|maleate|phosphate|hcl|citrate|fumarate|succinate|acetate|ditosylate|dimesylate|hydrate|monohydrate|sodium|potassium|free base|hemifumarate|malate|besylate|esylate|tartrate|lactate|bromide|chloride)\b", re.I)
key = lambda s: re.sub(r"[^a-z0-9]", "", SALTS.sub("", re.sub(r"\(.*?\)", "", str(s or "").lower())))
S_ = []                                                                     # the models' C-alpha traces (filled in the worker processes too)


def ca(path):
    """C-alpha coordinates and sequence from an mmCIF _atom_site loop (plain text; the file is data, nothing in it is run)"""
    cols, X, seq, on = [], [], [], False
    for line in open(path):
        if line.startswith("_atom_site."):
            cols.append(line.strip().split(".")[1]); on = True
        elif on and line.startswith(("ATOM", "HETATM")):
            d = dict(zip(cols, line.split()))
            if d.get("label_atom_id") == "CA":
                X.append([float(d["Cartn_x"]), float(d["Cartn_y"]), float(d["Cartn_z"])]); seq.append(AA.get(d.get("label_comp_id", ""), "X"))
        elif on and X and line.startswith("#"):
            break
    return np.array(X), "".join(seq)


def _tm_row(i):
    from tmtools import tm_align
    out = np.zeros(len(S_), np.float32)
    for j in range(i + 1, len(S_)):
        r = tm_align(S_[i][0], S_[j][0], S_[i][1], S_[j][1]); out[j] = (r.tm_norm_chain1 + r.tm_norm_chain2) / 2
    return i, out


def _id_row(i):
    """sequence identity of the modelled domains (global alignment, BLOSUM62, end gaps free): is it the shape, or just the sequence?"""
    from Bio import Align
    from Bio.Align import substitution_matrices
    al = Align.PairwiseAligner(); al.substitution_matrix = substitution_matrices.load("BLOSUM62"); al.open_gap_score = -10; al.extend_gap_score = -0.5; al.mode = "global"; al.end_gap_score = 0.0
    out = np.zeros(len(S_), np.float32); a = S_[i][1].replace("X", "A")
    for j in range(i + 1, len(S_)):
        b = S_[j][1].replace("X", "A"); x = al.align(a, b)[0]; out[j] = sum(sum(1 for u, v in zip(a[s0:e0], b[s1:e1]) if u == v) for (s0, e0), (s1, e1) in zip(*x.aligned)) / min(len(a), len(b))
    return i, out


def get(u, tries=5):
    for k in range(tries):
        try:
            return json.loads(urllib.request.urlopen(urllib.request.Request(u, headers={"Accept": "application/json"}), timeout=120).read())
        except Exception:
            if k == tries - 1:
                raise
            time.sleep(2 * 2 ** k)


def main():
    from concurrent.futures import ThreadPoolExecutor
    from multiprocessing import Pool
    from scipy.stats import spearmanr
    import pandas as pd
    W, KC, META = sys.argv[1], sys.argv[2], sys.argv[3]; os.makedirs(os.path.join(W, "cif"), exist_ok=True); os.makedirs(os.path.join(W, "chembl"), exist_ok=True)
    B = np.load(R("colab", "xdata", "xdata_bundle.npz")); sym = dict(zip(B["hgnc_sym_k"].astype(str), B["hgnc_sym_v"].astype(str))); ali = dict(zip(B["hgnc_ali_k"].astype(str), B["hgnc_ali_v"].astype(str)))
    ens = lambda s: sym.get(s) or sym.get(str(s).upper()) or ali.get(s) or ali.get(str(s).upper()) or ""
    # ---- the models
    f = os.path.join(W, "models.json")
    if not os.path.exists(f):
        zp = os.path.join(W, "models.zip")
        if not os.path.exists(zp):
            open(zp, "wb").write(urllib.request.urlopen(ZIP, timeout=600).read())
        z = zipfile.ZipFile(zp); rows = []
        for n in z.namelist():
            m = re.match(r"([A-Za-z0-9]+)_(.+?)_([0-9.]+)_HUMAN_(.+)_AF-([A-Z0-9]+)-(K\w+)$", os.path.basename(n)[:-4]) if n.endswith(".cif") and "__MACOSX" not in n else None
            if m:
                fn = os.path.basename(n); open(os.path.join(W, "cif", fn), "wb").write(z.read(n)); rows.append(dict(group=m.group(1), gene=m.group(2), score=float(m.group(3)), state=m.group(4), acc=m.group(5), file=fn))
        json.dump(rows, open(f, "w"))
    rows = json.load(open(f)); acc = np.array([r["acc"] for r in rows]); grp = np.array([r["group"] for r in rows]); n = len(rows)
    U = pd.read_csv(os.path.join(KC, "uniprot_human.tsv.gz"), sep="\t", dtype=str).fillna(""); a2g = dict(zip(U.iloc[:, 0], U.iloc[:, 1])); kin_e = np.array([ens(a2g.get(r["acc"], "")) or ens(r["gene"]) for r in rows]); kin = set(kin_e) - {""}
    print(f"MODELS: {n} kinase domains of {len(set(acc))} proteins, all in the active form; families {dict(collections.Counter(grp))}")
    # ---- 1 how much of our problem are kinases
    Z = np.load(R("colab", "markov", "mc_bundle.npz")); M = np.load(META, allow_pickle=False); drugs = M["drug"].astype(str); tgs = [json.loads(t) for t in M["targets"].astype(str)]; te = [[ens(x) for x in t] for t in tgs]
    for k in ("colsens_K562GW", "colsens_K562ESS", "colsens_HEPG2ESS", "colsens_JURKATESS", "colsens_RPE1ESS"):
        g = set(Z[k].astype(str)); print(f"  switch-off genes {k[8:]:10s} {len(g):5d}, kinases among them {len(g & kin):4d} ({100 * len(g & kin) / len(g):.1f}%)")
    kd = [any(e in kin for e in t) for t in te]; print(f"  drugs {len(drugs)}, with a kinase among the labelled targets {sum(kd)} ({100 * sum(kd) / len(drugs):.0f}%); labelled kinases per such drug (median) {int(np.median([sum(e in kin for e in t) for t, k in zip(te, kd) if k]))}")
    # ---- shape similarity
    f = os.path.join(W, "tm.npz")
    if not os.path.exists(f):
        S_.extend(ca(os.path.join(W, "cif", os.path.basename(r["file"]))) for r in rows); T = np.eye(n, dtype=np.float32)
        with Pool(4) as p:
            for i, out in p.imap_unordered(_tm_row, range(n), chunksize=4):
                T[i, i + 1:] = out[i + 1:]; T[i + 1:, i] = out[i + 1:]
        np.savez_compressed(f, T=T, acc=acc)
    T = np.load(f)["T"]; f = os.path.join(W, "seqid.npz")
    if not os.path.exists(f):
        if not S_:
            S_.extend(ca(os.path.join(W, "cif", os.path.basename(r["file"]))) for r in rows)
        I = np.eye(n, dtype=np.float32)
        with Pool(4) as p:
            for i, out in p.imap_unordered(_id_row, range(n), chunksize=4):
                I[i, i + 1:] = out[i + 1:]; I[i + 1:, i] = out[i + 1:]
        np.savez_compressed(f, I=I)
    I = np.load(f)["I"]
    # ---- measured kinase-drug binding (ChEMBL)
    keep = ("molecule_chembl_id", "molecule_pref_name", "target_chembl_id", "target_pref_name", "standard_relation", "standard_value", "pchembl_value")
    for doc, _ in DOCS:
        f = os.path.join(W, "chembl", f"act_{doc}.json")
        if not os.path.exists(f):
            tot = get(f"{API}activity.json?document_chembl_id={doc}&limit=1")["page_meta"]["total_count"]
            with ThreadPoolExecutor(4) as ex:
                acts = [{k: a.get(k) for k in keep} for pg in ex.map(lambda o: get(f"{API}activity.json?document_chembl_id={doc}&limit=1000&offset={o}")["activities"], range(0, tot, 1000)) for a in pg]
            json.dump(acts, open(f, "w"))
    f = os.path.join(W, "chembl", "targets.json")
    if not os.path.exists(f):
        ids = sorted({a["target_chembl_id"] for doc, _ in DOCS for a in json.load(open(os.path.join(W, "chembl", f"act_{doc}.json")))}); TG = {}
        for i in range(0, len(ids), 50):
            for t in get(f"{API}target.json?target_chembl_id__in={','.join(ids[i:i + 50])}&limit=100")["targets"]:
                TG[t["target_chembl_id"]] = dict(type=t.get("target_type"), acc=[c.get("accession") for c in t.get("target_components", [])])
        json.dump(TG, open(f, "w"))
    TG = json.load(open(f)); t2a = {t: v["acc"][0] for t, v in TG.items() if v["type"] == "SINGLE PROTEIN" and len(v["acc"]) == 1}; ai = {}
    for i, a in enumerate(acc):
        ai.setdefault(a, i)                                                # proteins with two kinase domains: the first

    def matrix(doc):
        A = json.load(open(os.path.join(W, "chembl", f"act_{doc}.json"))); mols = sorted({a["molecule_chembl_id"] for a in A}); mi = {m: j for j, m in enumerate(mols)}; name = {a["molecule_chembl_id"]: a["molecule_pref_name"] for a in A}
        P = np.full((n, len(mols)), np.nan, np.float32)
        for a in A:
            i = ai.get(t2a.get(a["target_chembl_id"], ""), -1)
            if i >= 0:
                v = float(a["pchembl_value"]) if a["pchembl_value"] else 5.0 if a["standard_relation"] == ">" else 9 - np.log10(max(float(a["standard_value"]), 1e-3)); j = mi[a["molecule_chembl_id"]]
                P[i, j] = v if not np.isfinite(P[i, j]) else max(P[i, j], v)
        return P, mols, name
    # ---- 2 does shape tell which kinases the same drugs hit?
    K = np.load(os.path.join(KC, "know.npz")); gi = {g: i for i, g in enumerate(K["genes"].astype(str))}; kix = np.array([gi.get(e, -1) for e in kin_e]); sims = {"shape (AlphaFold kinome, TM-score)": T, "sequence of the kinase part alone (identity)": I}
    for b, lab in (("sequence", "cycle 2: what it is made of (ProtT5)"), ("annotation", "cycle 2: recorded annotations"), ("partners", "cycle 2: who it works with"), ("dependency", "cycle 2: needed together"), ("expression", "cycle 2: switched on together")):
        V = np.zeros((n, K[b].shape[1]), np.float32); ok = kix >= 0; V[ok] = K[b][kix[ok]].astype(np.float32); has = np.zeros(n, bool); has[ok] = K["has_" + b][kix[ok]]; s = V @ V.T; s[~has] = np.nan; s[:, ~has] = np.nan; sims[lab] = s
    sims["kinase family label (same of 9 groups)"] = (grp[:, None] == grp[None, :]).astype(np.float32); iu = np.triu_indices(n, 1); sq = sims["cycle 2: what it is made of (ProtT5)"][iu]; ok = np.isfinite(sq)
    print(f"SHAPE over all {len(iu[0])} kinase pairs: rank correlation with whole-protein sequence (ProtT5) {spearmanr(T[iu][ok], sq[ok])[0]:.3f}, with the kinase part's sequence identity {spearmanr(T[iu], I[iu])[0]:.3f}; "
          f"TM-score 1% / median / 99%: {np.round(np.quantile(T[iu], [0.01, 0.5, 0.99]), 2)}")

    def auc(s, y):
        ok = np.isfinite(s); s, y = s[ok], y[ok]; r = s.argsort().argsort().astype(float); n1 = y.sum(); return float((r[y].mean() - (n1 - 1) / 2) / (len(s) - n1))
    Ps = {}
    for doc, lab in DOCS:
        P, mols, name = matrix(doc); Ps[doc] = (P, mols, name); use = np.nonzero((np.isfinite(P).sum(1) >= 0.8 * len(mols)) & ((P >= 6).sum(1) >= 3))[0]
        X = np.where(np.isfinite(P[use]), P[use], 5.0); X = X - X.mean(1, keepdims=True); X /= np.linalg.norm(X, axis=1, keepdims=True) + 1e-9; iu = np.triu_indices(len(use), 1); y = (X @ X.T)[iu]; top = y >= np.quantile(y, 0.95)
        print(f"HIT BY THE SAME DRUGS -- {lab}: {len(use)} kinases, {len(y)} pairs")
        for k, s in sims.items():
            v = s[np.ix_(use, use)][iu]; ok = np.isfinite(v); print(f"   {k:44s} rank correlation {spearmanr(v[ok], y[ok])[0]:.3f} | finds the 5% most alike pairs: AUC {auc(v, top):.3f}")
    # ---- 3 our drugs: labelled vs measured kinases
    out = []
    for doc in ("CHEMBL3991601", "CHEMBL1908390"):
        P, mols, name = Ps[doc]; byname = {key(name[m]): j for j, m in enumerate(mols) if name[m]}
        for d, t in zip(drugs, te):
            j = byname.get(key(d))
            if j is not None and not any(r[0] == d for r in out):
                col = np.nan_to_num(P[:, j], nan=0); named = set(t) & kin; tested = set(kin_e[np.isfinite(P[:, j])]); m1 = set(kin_e[col >= 6]); out.append((d, len(named), len(named & tested), len(m1), int((col >= 7).sum()), len(named & m1)))
    r = np.array([x[1:] for x in out], float)
    print(f"OUR DRUGS in the measured tables: {len(out)} (of {sum(kd)} kinase drugs, {len(drugs)} drugs). Per drug, median: kinases on the label {np.median(r[:, 0]):.0f}; measured to bind at <= 1 uM {np.median(r[:, 2]):.0f} "
          f"(quartiles {np.quantile(r[:, 2], .25):.0f}-{np.quantile(r[:, 2], .75):.0f}); at <= 100 nM {np.median(r[:, 3]):.0f}")
    print(f"   labelled kinases that were tested {int(r[:, 1].sum())}, confirmed {int(r[:, 4].sum())}; measured binders in all {int(r[:, 2].sum())}; the labels name {100 * r[:, 4].sum() / r[:, 2].sum():.0f}% of them")
    print("   widest:", ", ".join(f"{x[0]} (label {x[1]}, measured {x[3]})" for x in sorted(out, key=lambda x: -x[3])[:6]))


if __name__ == "__main__":
    main()

# cellbrain: both data groups in the brain's memory bank

Built by `rem/atlas/cellbrain_bank.py build`. It uses the brain's own bank (Nikku03/money `brain/bank.py`; brain commit in `outputs/cellbrain/bank_report.json`):
- append-only;
- bitemporal;
- every fact names its source and tier;
- derived facts cite their inputs.

The bank itself lives in `rem/atlas/_cache/cellbrain/bank`, which is local and git-ignored, because some inputs are CC BY-NC-SA or of unclear licence. This directory documents it.

## What is in it (2026-11-20)

- **75 layer facts.** One per dataset, from both groups:
  - 42 pointer layers: files as pulled;
  - 33 derived layers: gene-indexed matrices built here, with rows as Ensembl ids.

  Each layer fact gives the path, sha256, shape, rows and columns, units, transform, group, source and licence. `layer(name)` refuses a file whose sha changed.
- **Genes (about 45,000 entities):**
  - identity: GENCODE 46 and HGNC;
  - memberships: Complex Portal complexes, Reactome pathways, HPA locations, Open Targets drugs;
  - which layers hold the gene.
- **Other entities:**
  - 17 screens;
  - 496 ENCODE biosample terms;
  - 883 CELLxGENE cell types and 64 tissues;
  - 2,143 complexes;
  - 2,180 pathways;
  - 13,128 drugs.
- **The connections:** added by `rem/atlas/cellbrain.py` as derived facts named `link/<family>/<other entity>`, each citing the layers it used.

## Commands

| Command | What it does |
|---|---|
| `python3 -P rem/atlas/cellbrain_bank.py check` | checks every layer's sha and verifies 500 entities |
| `python3 -P rem/atlas/cellbrain_bank.py card ENSG00000102145` | everything the bank holds about a gene (here GATA1), connections included |

## Connections the brain made (cellbrain C2/C3, 2026-11-20; `rem/atlas/RESULTS_TWOPROBLEMS.txt`)

| Family | Confirmed links | Verdict |
|---|---|---|
| F1 data <-> data | 507 view pairs | PASS |
| F2 gene <-> gene | 9,074 pairs, >= 3 kinds of data | PASS (C3) |
| F3 cell type <-> cell type | 100,440 among 4,512 units | PASS |
| F4 disease <-> cell type | 7,426 trait-biosample links, 959 of 1,507 traits | PASS |
| F5 disease <-> gene <-> tissue | 171,854 shared-variant links | descriptive |
| F6 knockdown <-> cell identity | 107,872 (75,514 genome-wide) | PASS |
| F7 complex / pathway <-> cell type | 10,623 | FAIL (planted 87% < 90%) |
| F8 drug <-> disease | 35,810 untested candidates; OR 1.24 | PASS (weak) |
| F9 disease <-> disease | 9,398 | PASS |

The strongest 20,000 public links per family are in `outputs/cellbrain/F*_connections.json`. Every link is in the bank: `python3 -P rem/atlas/cellbrain.py card ENSG00000102145`.

## Added from Biohub (2026-11-20; `rem/atlas/biohubbank.py`, `outputs/cellbrain/biohub_report.json`)

- **OpenCell** (CC BY-SA 4.0), human proteins tagged in HEK293T cells:
  - where 1,310 proteins sit in the cell (17 compartments);
  - 29,922 protein-protein interactions from 1,260 pull-downs;
  - RNA and absolute protein amounts for 19,255 genes;
  - library metadata.

  Gene facts: `opencell/localization`, `opencell/interactors`, `opencell/abundance_hek293t`. Layers: `SETS_OPENCELL_LOCATION`, `PPI_OPENCELL`, `EXPR_OPENCELL_HEK293T`.
- **Psoriasis CRISPR screen** (Zhao, Shih et al. 2026; CC BY-NC-ND, **local only**):
  - genome-wide knockout in primary human skin cells (keratinocytes), sorted on IL17RA, with results for 18,785 genes;
  - protein profiles of the ALOX5 and OXTR knockouts;
  - mouse skin proteomics under three treatments.

  Gene fact: `screen/psoriasis_il17ra`. Entity: `SCREEN-PSORIASIS_IL17RA`.

In total, 44,082 facts and 16 layers were added.

## Connections re-run with the Biohub data (C4, 2026-11-20)

- **Data ↔ data:** PASS. 551 view pairs; OpenCell interactions agree with HPA interactions, knockdowns and complexes.
- **Gene ↔ gene:** PASS. 9,408 gene pairs.
- **New F10, psoriasis screen ↔ the bank:** FAIL. No link to skin-cell expression, psoriasis genetics or IL17RA's network.
  - ALOX5 and IL17RA (brodalumab) were found.
  - OXTR missed the cutoff.
  - Gene rows stay local (CC BY-NC-ND).

## Active genes per cell type and gene influence (genereg G1, 2026-11-20)

- **Active genes per cell type** (layer `ACTIVE_GENES_CELLTYPE`): 841 cell types × 49,451 genes, with share of cells, level and specificity. Gene facts `role/housekeeping` and `role/marker_of`; per-cell-type facts `active/summary`.
- **Who switches whom in K562** (layer `GENE_INFLUENCE_K562`): 110,034 links confirmed in two independent screens (32,558 activations, 77,476 repressions). Gene facts `influence/activates`, `represses`, `activated_by`, `repressed_by`.
- **Co-expression switch map** (layer `GENE_COEXPRESSION_TF`): 71,131 transcription factor → gene links across cell types. Gene fact `influence/coexpressed_targets`.
- **Concepts per regulator** (Reactome): gene facts `concepts/activates`, `concepts/represses`, `concepts/coexpression`.
- **Tests:** all 3 FAIL as declared.
  - The textbook K562 examples were too weak in this data.
  - Activations are only slightly co-expressed across the body.
  - The co-expression map does not predict K562 knockdowns.

  The per-cell-type regulators and programmes read like the textbook.

## Influence across cell types, and its level (generegx G2, 2026-11-21)

- **New data** (`xcellbank.py`): the same ~2,400 knockdowns read out gene by gene in K562, RPE1, HepG2 and Jurkat, plus the K562 genome-wide screen (Nadig 2025, CC BY 4.0). Layers `XCELL_K562ESS`, `XCELL_RPE1ESS`, `XCELL_HEPG2ESS`, `XCELL_JURKATESS`, `XCELL_K562GW`. CollecTRI TF → target (`REG_COLLECTRI`, local only).
- **Results:**
  - **Influence changes with cell type:** PASS. Agreement with K562: second K562 experiment 1.12, Jurkat 0.78, HepG2 0.49, RPE1 0.41.
  - **Follows the gene's own expression:** FAIL.
  - **Effect per unit of knockdown as the level:** PASS, but weak (raw effect is still the steadier measure).
  - **Direct vs through another gene:** FAIL (does not match curated TF targets).
- **Gene facts:**
  - `xcell/influence_by_cell_type` (reach and expression per line, agreement with K562);
  - `xcell/targets_*` and `xcell/regulators_*` (everywhere, flips_sign, only_<line>, with log2 fold change and effect per unit of knockdown);
  - `xcell/k562_direct_targets`, `k562_indirect_targets` (with the middle gene);
  - `xcell/tf_hierarchy_k562`.
- **Monte Carlo check (generegmc, 2026-11-22):** all four G2 verdicts are stable.
  - Chance runs: 10,000 / 10,000 / 200 / 1,000 scrambled-data runs. Chance never matched the two passes (p 0.0001 and 0.005) and easily matched the two fails (p 0.97 and 0.83).
  - Re-drawn runs: each verdict was the same in 200 of 200 runs (fresh random seeds plus re-sampled genes).
  - Bank facts: `montecarlo` on `CLAIM-G2-X1` … `CLAIM-G2-L2`.

## Prediction (generegp G3, 2026-11-22)

- **Predicting a knockdown in another cell type:**
  - Using the other three cell types beats the simple guess in K562, HepG2 and Jurkat. RPE1 misses the bar, so the declared claim FAILS.
  - In K562, the prediction is better than repeating the experiment.
- **Predicting from K562 alone:** works only for Jurkat (the other blood cell). Predictions for 1,149 knockdowns are stored as gene facts `predict/knockdown_effect_Jurkat`, marked as predictions, not measurements.
- **Predicting the next step (chain reaction):** FAIL. Effects do not chain in this simple linear way.
- **Claim facts:** `prediction_test` on `CLAIM-G3-T1`, `CLAIM-G3-T2`, `CLAIM-G3-C1`.

## The interaction-room rule (generegppi G4, 2026-11-22)

- **Rule:** if two proteins interact in one cell, they work together in another cell when both are made there and share a compartment.
- **Results:**
  - **Same compartment matters:** PASS in all five screens.
  - **Interactions seen in HEK293T carry over:** PASS in K562, RPE1, HepG2 and Jurkat, beyond simply sharing a compartment. Monte Carlo floor: none of 1,000 random draws matched.
  - **Not made → no partnership:** right direction, under the bar → FAIL.
- **Prediction from partners:**
  - Partners beat the earlier transfer model in K562, HepG2 and Jurkat. RPE1 misses the bar → declared FAIL.
  - In all four cell types, 200 random "partners" never matched (p 0.005).
  - In K562, partners alone (r 0.30) beat the other cell types (0.26) and a repeat experiment (0.24).
- **Facts:** `ppi_rule_test` on `CLAIM-G4-R1` … `CLAIM-G4-P2`. Details: `outputs/genereg/ppi_rule_summary.json`.

## Substitute proteins (paralogbank + generegpara G5, 2026-11-22)

- **New layers:**
  - `PARALOGS_ENSEMBL` (Ensembl Compara 116);
  - `EXPR_DEPMAP` (DepMap 24Q4 RNA, 1,673 lines; CC BY 4.0).
- **Results:** substitutes are real but small on average.
  - **Cover across cancer lines:** beats random genes, p 0.001, but under the bar → FAIL.
  - **Cover across the four screened cell types:** right direction, under the bar → FAIL.
  - **Stepping up:** the substitute rises a little, p 0.001, under the bar → FAIL.
- **Prediction:** the substitute's level helps predict which cancer lines need a gene → PASS.
- **Gene fact:** `substitute/closest_paralog` (substitute, identity, DepMap cover rho).

## One combined predictor (generegc G6, 2026-11-22)

- **Cancer lines (DepMap):** PASS. Combining line strength, partners (made, same room) and the substitute predicts which lines need a gene: r 0.05 (own RNA alone) → 0.25.
  - Partners add the most.
  - The substitute adds little: +0.005 among genes that have one.
- **The four screened cell types:** FAIL. The combined predictor beats the generic guess (0.34 → 0.41 pooled) but adds only +0.007 over strength alone. Clear gains in K562 and Jurkat.
- **Claim facts:** `combined_predictor_test` on `CLAIM-G6-*`.

## Cell maps down to single proteins (cellmap, 2026-11-22)

- **Layers:** `CELLMAP_BODY` (841 cell types), `CELLMAP_LINES` (4), `CELLMAP_CANCER` (1,673).
- **Per protein and cell:** made or not, room, number of active partners (interacting + both made + same room), estimated log2 amount.
- **Per cell:** complex completeness.
- **Fact `cellmap/summary`** on `CELL-<family>-<id>`: proteins per room, complete and nearly complete machines (with the missing parts), core and distinctive jobs, distinctive proteins, hubs, backups.
- **Also banked:** the G1 layers, and the Complex Portal human file.
- **Test G7-M1 (a complete machine needs its parts):** FAIL. RNA presence is too coarse for this in general. Some machines show it, for example cFLIP-CASP8-FADD.

## Limits fixed where possible (fixbank, cellfix G8, cellmap2; 2026-11-23)

- **New layers:**
  - Protein: `PROT_PROCAN`, `PROT_CCLE` (local), `PROT_HPA_IHC`.
  - Deeper RNA: `EXPR_HPA_SCT`.
  - Interactions and pathways: `PPI_BIOPLEX` (local), `PATH_PROGENY` (local).
  - Timing: `TIMING_HPA_CCD`.
  - Maps: `CELLMAP_DEEP`, `CELLMAP_CANCERPROT`, `PROTEIN_OFFSET_PROCAN`.
- **Tests:**
  - **PASS:** protein from RNA in cancer lines (0.46 → 0.84); deeper RNA finds real proteins; jobs of unknown proteins from neighbours (AUROC 0.77).
  - **FAIL:** protein offsets in tissues; partners by cell line (just under the bar); TF on/off in general (39 TFs confirmed); machine tests with protein.
- **New facts:**
  - Cell summaries: `CELL-DEEP-*` (with `tf_on`, `pathways`, `protein_stain`, `cell_cycle_varying`) and `CELL-CANCERPROT-*`.
  - Gene facts: `protein/per_rna_offset_cancer_lines`, `predict/job_from_neighbours`, `partners/bioplex_by_cell_line`.
  - Complex facts: `COMPLEX-*` `machine/protein_comovement`.
- **The completed list of limits:** see `rem/atlas/RESULTS_TWOPROBLEMS.txt`.

## Address tags, partner finder, RNA versions (addressbank, addresstest G9; 2026-11-24)

- **New layers:** `ADDR_UNIPROT` (signal / transit peptides, transmembrane segments, NLS, ER-retention, peroxisome signal, GPI, Pfam domains, isoforms whose alternative sequence touches the tag), `ADDR_MITOCARTA` (local), `RNA_FRACTIONS_ENCODE` (K562 and HepG2 cell fractions), `ISOFORM_HPA_TISSUE` (each RNA version in 40 tissues).
- **Tests:**
  - **PASS:** address tag → room (signal OR 5.7, mito transit OR 88, NLS OR 6.3); the common-sense partner finder (fit → same destination → made together) finds a known partner in the first 10 tries for 18.3% of held-out proteins (random 1.2%) and beats fit alone (median +0.38 log2).
  - **FAIL:** RNA in the membrane fraction (the ENCODE fraction is not an ER read-out); RNA versions that change the tag vs dual-room proteins (imaging cannot tell isoforms apart).
- **New facts:** `CLAIM-G9-*`; gene facts `isoform/tag_changing_by_tissue` (189 genes: where the tag-changing version is used, and splicing proteins that follow it; correlation, not cause).
- **Outputs:** `outputs/address/address_tests.json`, `outputs/address/isoform_when_and_governors.json`.

## RNA at the ER and mitochondria, measured in place (erlocbank, erloctest G12; 2026-11-24)

- **New layer:** `APEX_SEQ_HEK293T` (local; Fazal et al. 2019 APEX-seq: RNA enrichment at the ER membrane, ER lumen, mitochondrial surface and matrix, cytosol and four nuclear places; mitochondrial surface under puromycin / cycloheximide / CCCP).
- **Tests (all FAIL as declared):** ER-made proteins' RNA at the ER membrane AUROC 0.69 (bar 0.70; strongly real, +0.66 vs −0.08 log2); mitochondrial proteins' RNA at the mitochondrial surface 0.42 (no); puromycin sensitivity 0.57 (real, under the bar).
- **New facts:** `CLAIM-G12-*`; gene facts `rna_location/er_membrane_without_er_tag` (289 RNAs at the ER whose protein has no annotated ER tag). Lists stay local (source terms).
- **Meaning:** the RNA of ER proteins travels to the ER while being made; for mitochondria in these cells it mostly does not.

## ESM C protein language model (esmcbundle, colab/esmc G10; 2026-11-24)

- **Run:** on the user's Colab L4 from a fixed bundle (`colab/esmc/`, sha256 in `manifest.json`) and declared code; results checked against the declared code id and recorded with `esmcbundle.py record`.
- **Tests:**
  - **PASS:** address from the whole sequence beats tags alone (61% of held-out proteins better; e.g. nuclear AUROC 0.65 → 0.76); partner finder + ESM C: partner within 10 tries 40.5% → 51.0%, median tries 21 → 10.
  - **FAIL (real, just under the bars):** hidden addresses (AUROC 0.687 vs 0.70); isoform moves (0.57 vs 0.60).
- **New facts:** `CLAIM-G10-*`. Fingerprints were not kept (re-run the notebook with `KEEP_FINGERPRINTS_IN_DRIVE = True` to bank them).

## What governs RNA versions (splicebank, splicetest G11; 2026-11-24)

- **New layer:** `SPLICE_KD_ENCODE` (ENCODE shRNA knockdowns of 451 RNA-binding proteins in K562 and HepG2, summed per UniProt isoform; TPM and counts per replicate).
- **Tests:** **PASS** — splicing-protein knockdowns shift the address-changing RNA versions more than other RNA-binding-protein knockdowns (72% of genes; also true for all other versions). **FAIL** — the tissue correlation does not pick the right governor.
- **New facts:** `CLAIM-G11-*`; gene facts `isoform/governors_measured` (205 genes; noisy — single hits are weak).
- **Disclosure:** G9's descriptive "candidate governors" used sums that skipped most splicing proteins; prefer `isoform/governors_measured`.
- **Page (2026-11-25):** the cell-map page now has a Proteins view (address tags, likely partners from the tested finder, RNA versions with ESM C predictions, tissue use and measured controllers) and a Tests view. Built by `rem/atlas/proteinpage.py`; partner suggestions in `outputs/address/partner_suggestions.json.gz`.

## Partner-list checks (partnercheck G13; 2026-11-25)

- **PASS:** ESM C helps outside big machines (contacts only: within 10 tries 25.8% → 36.4%).
- **PASS:** the page's lists find BioPlex partners never used to build them (9.9% within 10 tries, 9.8× chance; ESM C beats the finder alone).
- Output: `outputs/address/partner_checks.json` (summary; BioPlex itself stays local).

## Ribosomes in 3D pictures of human cells (cryoetbundle, colab/cryoet G14; 2026-11-25)

- **Run** on the user's Colab L4 (CryoET Data Portal; local only, no data licence stated).
- **R1 FAIL (under the bar):** template-matching finder F1 0.46 on held-out hand-labelled HSC-3 tomograms (bar 0.50; scrambled control 0.13). The depositors' own picks reach 0.74.
- **R2 VOID:** Jurkat membrane-near share 0.35 vs predicted 0.19, but random positions give 0.25 and scrambled picks 0.43 — not a specific measure in cryo-sections.
- **Lesson:** counting machines in cells needs a better finder (finer voxels, CTF-aware search, or a model trained on the portal's many automated picks) and whole-cell lamellae rather than old cryo-sections.

## Predicting the next state (lagtagbank, lagtagtest G15; 2026-11-27)

- **New layer:** `LAGTAG_GATA4` (local; Takei et al. 2026 GEO GSE305653: mouse ES cells before / after Gata4, RNA Pol II per gene, with human orthologs).
- **FAIL:** CollecTRI GATA4 targets do not specifically switch on (OR 1.65, p 0.17); two-step targets enrich (OR 1.71, p 8e-5) but no more than any regulator's two-step set.
- **Meaning:** tissue-derived regulator lists do not carry over to an early fate switch in another species; the next-step problem needs cell-type-specific regulator data (e.g. measured before/after pairs in the cell type of interest).

## 3D chromosome map vs gene expression over time (k3dbank, k3dtest G16; 2026-11-27)

- **New layer:** `K562_PMA_3D` (local; Bond et al. 2023 GEO GSE213909): K562 + PMA, per gene RNA TPM and intron signal at 8 times x 2 replicates; open/closed compartment value per 100-kb bin at 0, 6, 72 h; 33,914 loops with counts in 30 libraries. Hi-C read remotely with `hicremote.py` (no 6 GB downloads).
- **C1 PASS:** genes in the 10% most-shifted bins move with the shift (median +0.38 log2, 67% agree; p_MC 0.001).
- **L1 PASS:** genes at gained loops go up, at lost loops go down (median +0.25 log2, 62%; p_MC 0.001).
- **T1 FAIL (reverse):** at 6 h transcription has made 67% of its 72 h change, loops 31% — genes move first, loops follow.
- **Meaning:** 3D shape and expression are tightly linked, but in this switch loops lock in activity changes rather than start them. Next: repeat on THP-1 (8 matched time points) and A549 (ENCODE) to see if the order holds.

## Same test in THP-1 macrophages, 8 matched time points (t3dbank, t3dtest G17; 2026-11-27)

- **New layer:** `THP1_LPIF_3D` (local; Reed et al. 2022 GEO GSE201376; files on GRCh37 -> genes placed with GENCODE 46 lift37): RNA TPM + intron signal and compartment E1 at 0, 30, 60, 90, 120, 240, 360 min, 24 h; 42,690 loops with counts in 5 replicate columns.
- **C1 PASS (repeats, stronger):** genes in the most-shifted bins move with the shift (median +0.64 log2, 78%; already +0.16 at 2 h).
- **L1 FAIL (does not repeat):** changing loops at the gene start do not predict direction (median +0.06, 51%).
- **T1 PASS (repeats G16's finding):** transcription reaches 46% / 68% / 74% of its 24 h change at 2 / 4 / 6 h, loops 32% / 39% / 42%; mature mRNA lags about as much as the loops.
- **Meaning (K562 + THP-1):** the open/closed neighbourhood is a robust 3D partner of gene activity in both; loops track genes in the slow K562 switch but not in the fast immune switch; in both, gene activity changes first and the 3D map follows.

## Same test in A549 + dexamethasone, ENCODE (a3dbank, a3dtest G18; 2026-11-27)

- **New layer:** `A549_DEX_3D` (ENCODE, free use): RNA TPM + intron signal (4 replicates) and compartment E1 at 0, 1, 4, 8, 12 h; 60,457 joined HiCCUPS loops with counts in 20 replicate maps. `hicremote.pixels()` fetches only the blocks around given pixels.
- **The steroid barely changes the 3D map:** compartments r >= 0.98 to 0 h; 4 of 60,457 loops change at q < 0.1.
- **C1 PASS (third cell type):** the most-shifted bins' genes follow (median +0.27 log2, 79%).
- **L1 FAIL:** most-changed loops lean the right way (60%) but no more than shuffled labels (p_MC 0.23).
- **Timing not measurable** (no loop change to time) -- genes respond without the 3D map moving.
- **Across G16-G18:** open/closed neighbourhood tracks genes in all 3 cell types; loops only in K562; gene activity leads and the 3D map follows (or does not need to move).

## The folding rules (loopcodebank, loopcodetest G19, loopdyntest G20; 2026-11-28)

- **New layers:** `LOOPCODE_K562` (local; K562 CTCF sites with motif direction from the hg38 sequence, cohesin / H3K27ac / JUN / ATAC site counts at 0, 6, 72 h, six ENCODE histone marks per 100-kb bin) and `LOOPCODE_HCT116` (ENCODE; loop and control pixel counts with cohesin present, destroyed, and returning; E1 with and without cohesin). `hicremote.py` now reads .hic v7-9.
- **Loops = motor + stop signs (G19, all PASS on unseen chromosomes):** 77% of loops with a clear CTCF site at each end are convergent (chance 25%); the CTCF map with directions ranks loop pairs 13x above chance (AP 0.08 distance -> 0.18 -> 0.32 with direction); destroying cohesin removes 89% of loop signal, and it returns within an hour of cohesin coming back.
- **Zones = like with like (G19):** unchanged without cohesin (r 0.98); predicted from chromatin marks at r 0.84.
- **Change follows activity (G20, all PASS):** loop change r 0.44 from CTCF + cohesin, 0.57 with activity added; anchors' H3K27ac reaches 52% of its change by 6 h, loops 37%, zones 33%; zone change predicted at r 0.48 from activity change.
- **Loops act by contact (G20):** a gene follows a looped enhancer's activity change (r 0.22) better than an equally distant unlooped one (0.12).
- **Open:** CTCF explains about half of the loops (19% have no clear CTCF site at either end); no physical 3D simulation yet; cause shown only for cohesin.

## The folding simulator (foldsim, foldsimbank, foldsimtest G21, foldpage; 2026-11-28)

- **`rem/atlas/foldsim.py`:** motors + directional stop signs on a line of 5-kb sites -> loops and contact maps; four numbers fitted once on DEV (motor reels ~200 kb, one per 150 kb, capture 1.0, contact ~ distance^-0.75), optional landing preference for active DNA. Never sees a measured contact. `python3 -I rem/atlas/foldsim.py demo`.
- **New layers:** `FOLDSIM_K562_MAPS` (local; 88 fixed 3-Mb regions at 25 kb) and `FOLDSIM_HCT116` (ENCODE; the same regions with / without cohesin + HCT116 CTCF sites with motif direction). `hicremote.region()` reads a map window.
- **S1 PASS:** simulated vs measured K562 maps 0.38 (random stop signs 0.13). **S2 PASS:** finds loops, AP 0.175 vs 0.081 for distance (fitted formulas: 0.18 / 0.32). **S3 PASS:** predicts loop change over 72 h, r 0.24, mostly from motors landing where activity is. **S4 VOID:** zones r 0.49 but its planted control failed. **S5 PASS:** transfers to HCT116 (0.40) and the match drops without cohesin (0.23).
- **Final page:** "How a Chromosome Folds" (rules, in-browser simulator, measured vs simulated maps, evidence), built by `foldpage.py` from the results files; copy in `outputs/foldsim/page/`.
- **Open:** a 3D physical model; loops made without CTCF; a properly powered zone test; perturbation tests (single stop-sign deletions / inversions).

## Folding simulator, version 2 and 3D model (foldsim v2, foldsim2bank, foldsim2test G22; 2026-11-28)

- **What changed in `foldsim.py`:** version 2 = version 1 + the zone rule in the map (`exp(0.1 x z_i x z_j)`, z from smoothed H3K27ac) + weak stop signs + motor reach 400 kb. Tried and left out (DEV): denser motors, leaky signs, anchors without direction, landing on active DNA. `chain3d()` = beads-and-springs 3D model (motor springs, weak zone springs, no volume exclusion); `border_calls()` = borders in single chromosomes.
- **New layers:** `FOLDSIM2_ENCODE` (HCT116 CTCF / RNA polymerase II degron maps; GM12878, IMR-90, HepG2 maps, CTCF and H3K27ac sites) and `FOLDSIM2_LOCAL` (K562 repeat-half maps; medians of Bintu 2018 microscope traces).
- **Ceiling:** repeats agree at 0.84 -> best possible score about 0.96. Version 1 = 42% of it, version 2 = 60%, 3D model = 49%.
- **PASS (9):** U1 maps 0.58 vs 0.40; U2 loops 76% vs 73%; B3 polymerase removal costs 0.00 vs CTCF removal 0.07; B4 3D model gets the shape of contact-with-distance change (r 0.83, but 23% of the size); D1 3D maps 0.47; D2 microscope distances in K562 r 0.58; E1 GM12878 0.48, IMR-90 0.47, HepG2 0.45; E2 single-chromosome borders r 0.54; Z1 zone rule r 0.49 (repairs the void S4).
- **FAIL (3):** B1 / B2 -- the whole cell needs stop signs and motors (0.44 -> 0.22, 0.52 -> 0.31 when removed from the simulator), but the cell that lost the part is not matched better by the simulator without it; D3 -- the 3D model with zone springs does not match HCT116 microscope distances (0.02; without zone springs 0.69 / 0.39 on DEV runs).
- **Open:** predict the broken cell (better zone model than one activity mark; partial removal); loops without stop signs (54%, chance 50%); volume exclusion in 3D; more traced regions.

## The epigenetic layer (epibank, epitest G23; 2026-11-28)

- **New layer `EPI_ENCODE`** (local cache): six histone marks per 25 kb bin in five cell types; WGBS methylation (bins, CTCF motif sites, promoters) in K562, GM12878, IMR-90, HepG2 (+ HCT116 bins, Blattler 2014, local only); Repli-seq timing lifted to hg38; all 712,290 clear CTCF motifs of the genome.
- **Version 3 of the simulator:** zone term = H3K4me1 + methylation, each sticking to its own kind (strengths 0.06 / 0.06, fitted in K562). Blending all marks into one zone value, or one term per mark, did not help (DEV).
- **PASS (8):** Z2 better maps in 3 of 4 other cell types (HCT116 0.61 vs 0.53); Z3 methylation term adds in 3 of 5; L1 loops without stop signs share marks a little (54%, chance 50%); P1 methylated CTCF motifs are almost never bound (0.7% vs 9.8%); P2 a site is 8.5 points more methylated in the cell type where it is empty; P3 simulator runs on stop signs read from DNA + marks (keeps 64% of the gain; sequence alone nearly as good); R1 open zone copied first (r 0.85); R2 marks predict copy timing in three other cell types (0.83-0.86).
- **FAIL (5):** Z1 no gain in K562 (0.603 vs 0.602); Z4 / Z5 the cell without cohesin or CTCF is still not matched best by the simulator without that part; M1 promoter mask vs zone AUC 0.68 vs 0.65; M2 masked genes wake only slightly less (8.6% vs 10.8%, p 0.06).
- **Open:** a time course of methylation (demethylation -> folding?); a better gene mask (nucleosomes, repressor proteins); why the broken cell keeps its structure; loops without stop signs.

## Foldbrain: the folding rules as weights in the brain, no training (foldbrain.py; 2026-11-30)

- **What it is:** a *planted* network in the brain's sense (docs/NEURO.md: written by hand, never trained). Entity `NN-8AE07D0B09B9` in the cellbrain bank: one `subject` fact + 13 `weights/<block>` facts, each citing the CLAIM facts it was read from. Numbers in `outputs/foldbrain/foldbrain_weights.json`.
- **Rule for a weight:** it must already be on record in a claim that passed on unseen chromosomes (G19-G23), or follow from such records by a stated formula. Failed claims write no weight (masked genes, predicting a broken cell, the 3D chain in HCT116, DEV-stage negatives); these are listed in the `subject` fact.
- **Blocks:** stop-sign direction and strength; methylation gate on stop signs (sigmoid(-1.88 - 3.35 x methylation)); signs from DNA alone (top 6.2% of motifs); motor (400 kb reach, one per 150 kb); zone terms (H3K4me1 0.06, methylation 0.06; H3K27ac 0.1 where methylation is missing); large zones from 12 tracks; 3D chain; copy timing from 7 tracks; rates per hour (activity 0.12, loops 0.076, zones 0.068); loop-to-gene weight (0.217 vs 0.123); motor removal (89% lost, 58 min to return).
- **Use:** `python3 -I rem/atlas/foldbrain.py card` (print), `build` (rewrite from the results files), `check` (DEV chromosomes). In code: `FoldBrain.load()` then `.stop_sign_in_use(methylation)`, `.copy_timing(Z7)`, `.fold(D, cell, chroms, rng)`, `.share_after(layer, hours)`, `.loops_back(minutes)`, `.params()`.
- **Check on DEV chromosomes:** gate 12.4 / 3.2 / 0.7% vs measured 11.5 / 3.1 / 0.7%; copy timing r 0.81-0.88 in four cell types; folded maps K562 0.52, HCT116 0.47.

## Foldlearn: the brain's self-learning loop (foldlearn.py, washbank.py; 2026-11-30)

- **Loop:** per lesson: fit on DEV -> gate on held-out DEV chromosomes (thresholds = half of the DEV value) -> controls-only trial -> declare + commit -> confirm once on EXAM -> write weights only if every claim passed (controls ok, BH q < 0.10). `python3 -I rem/atlas/foldlearn.py cycle | status | fit | declare | test [--trial] | write | close | reopen`.
- **State:** `outputs/foldbrain/learn_fit.json` (fits, gates, lesson history), `learn_tests.json` (claims), `learned.json` (blocks written), `learn_state.json` (cycles, exam-use counter). A lesson that failed on EXAM is not rerun unless `reopen` records a design change.
- **Cycle 1 learnt:** `gene.mask` (start open + Polycomb cover; AUC 0.85 vs zone 0.65; masked off-genes wake 6% vs 18%) and `motor.dose` (motor effect 9% without cohesin; 10 / 30 / 45 / 73% at 20 / 40 / 60 / 180 min back; fresh layer `FOLDLEARN_WASHOUT`). Network `NN-8AE07D0B09B9` -> `NN-FD2CE68908E6`.
- **Not learnt:** zone scale (LRN-Z1 failed, 0 of 5 cell types); 3D springs (closed in the trial in cycles 1 and 2: the K562 microscope claim cannot tell the right region from others).
- **Audit:** the stricter control built for the 3D lesson was applied to G22-D2 (K562 microscope distances): the old chain also 'matches' 29% of other regions -> G22-D2 is no longer counted (`outputs/foldbrain/audit_g22_d2.json`).
- **Waiting for data:** removing the stop signs (fresh CTCF-dose maps); marks or folding first (methylation over time).


## Neurolearn: the hybrid brain (neurocell.py, neurolearn.py; 2026-11-30)

- **What:** the brain's plain weights **plus** a layer of 16 neurons from He et al. 2024 (*Network model with internal complexity bridges artificial intelligence and neuroscience*, Nat Comput Sci 4:584, [doi](https://doi.org/10.1038/s43588-024-00674-9)), trained on top of the plain answer. Neurons re-written from the authors' MIT code (github.com/helx-20/complexity@3c4dfdc; nothing of it run; the article is paywalled). Two versions: `hh` (image-task networks; its gates stay shut in the steps a network runs) and `hh2` (control-task networks; gates move). Compared with simple neurons (`lif`, `lif4` = four times as many) and an ordinary unit (`ann`).
- **Connected to the bank:** a lesson's inputs and true answers both come from bank layers (`cellbrain_bank.layer`, checksum-checked); the learner asks the bank which lessons it can pose; results go back as facts (`CLAIM-NRN-*`, `LESSON-NEURO-*`, `weights/neuro.*` under the network entity).
- **Loop:** fit on DEV -> gate (hybrid BETTER than plain alone) -> controls-only trial -> declare + commit -> EXAM once -> write on PASS (BH q < 0.10). `python3 -I rem/atlas/neurolearn.py tables | fit | trial | declare | test | write | status | cycle | inside | transfer fit|declare|test`.
- **Cycle 1 (10 lessons):** gate passed by `copy_timing` and `zone` only. EXAM: **NRN-COPY-A PASS** 0.879 vs 0.857; **NRN-ZONE-A PASS** 0.882 vs 0.866. Stopped at the DEV gate: `gene_on` (+0.006), `sign_in_use` (+0.007), `gene_wakes` (0), `rna_k562` / `rna_thp1` / `rna_a549` (0), `fold_thp1` (0), `fold_a549` (+0.0100, under the bar). Network **NN-FD2CE68908E6 -> NN-C5AFF4C7F874** (blocks `neuro.copy_timing`, `neuro.zone`; `FoldBrain.neuro(lesson, X)` runs them with numpy).
- **Cycle 2:** **NRN-COPY-T PASS** -- the K562-trained block, unchanged, beats its plain weights in GM12878 (+0.013) and IMR-90 (+0.034), not in HepG2 (+0.005).
- **The paper's statement** (complex neuron beats simple; one for four) was **not tested as a claim** (needs 3 lessons on EXAM, 2 got there). Reported: every unit type adds the same on top of the plain weights (within 0.01).
- **What the neurons learnt** (`outputs/foldbrain/neuro_inside.json`, DEV): the link from marks to copy time / zone is curved (methylation, H3K27me3 and their interplay), not a straight line.
- **Design history (DEV only, before declaring):** design 1 (neurons replace the plain weights) was worse on time courses and was dropped (`outputs/foldbrain/neuro_fit_design1.json`); ledger note `NEUROLEARN-1`.
- **Files:** `outputs/foldbrain/neuro_fit.json`, `neuro_tests.json`, `neuro_blocks.json`, `neuro_state.json`, `neuro_inside.json`; lesson tables stay in the local cache (some layers have no licence).
- **Cycle 3 -- fluid until learnt, locked for the test** (`fluid fit|trial|lock|declare|test|write|drill|seal`): while a block learns every number may move (plain weights, neuron weights, the neurons' inner numbers: gate rates and time step of `hh` / `hh2`, leak and threshold of `lif`), trained until validation stops improving; a block that passes the gate is trained once on DEV and **locked** under the sha of its numbers (`outputs/foldbrain/neuro_locked.json`, sha in the declaration); `test` only runs locked numbers with numpy and refuses a changed block; `FoldBrain.load()` is read-only and checks each neuron block against its lock. **Result:** no lesson passed the DEV gate (gene_on +0.008, sign_in_use +0.007, zone +0.006 over the frozen design, copy_timing -0.0005, the rest 0), so nothing was declared, EXAM was not touched and the network is unchanged. Lock drill inside DEV and tamper check: `outputs/foldbrain/neuro_lock_drill.json`; DEV record: `outputs/foldbrain/neuro_fit3.json`; ledger note `NEUROLEARN-3`.


## Wholelearn: the brain learns from the whole cell (genewhole.py, wholelearn.py; 2026-11-30)

- **Data:** `genewhole.py build | bank` -> layer `GENEWHOLE_K562` (local only): 19,989 K562 genes x 43 columns from 18 bank layers, groups gene_body, rna, protein, function, switches, network, elsewhere. Not to be confused with `wholecell.py` (an earlier knockdown-response test).
- **Learner:** `wholelearn.py tables | fit | trial | lock | declare | test | write | status`: per lesson the same block (plain + 16 hh2 neurons, fluid until learnt, locked for the test) on the inputs before vs with the whole cell; leak rules per lesson in the docstring.
- **EXAM:** NRN-ON2-W PASS (gene on, AUC 0.862 -> 0.924), NRN-PROT-W PASS (protein, 0.458 -> 0.544), NRN-KOI-W PASS (knockdown influence, 0.258 -> 0.374), NRN-RNAT2-W PASS (RNA over time, 0.604 -> 0.690). Closed in the trial: gene wakes, essential (planted check found the signal on 3 of 5 chromosomes only).
- **What carries it:** enhancer links and partners (gene on), a second RNA measurement and nuclear share (protein), complexes / partners and protein level (knockdown influence), gene length (RNA over time). Neurons add nothing on top.
- **Network:** NN-C5AFF4C7F874 -> **NN-B9A4D0CD9D9B** (blocks `neuro.cell_*`). Files: `outputs/genewhole/` (fit, locks, tests, state); ledger note `WHOLELEARN-1`.
- **Cycle 2 (stronger trial on all 11 DEV chromosomes; tied ranks in the planted answer):** NRN-WAKE2-W PASS (gene wakes, AUC 0.669 -> 0.716), NRN-ESS-W PASS (essential, 0.852 -> 0.897). Network -> **NN-936068DB1A09**; all six whole-cell lessons learnt. Ledger notes `WHOLELEARN-2`, `WHOLELEARN-2R`.


## Celllearn: the whole cell at once (celllearn.py; 2026-11-30)

- **Question:** when a gene is knocked down in K562 (Replogle 2022), how do all 8,248 measured genes and 998 Reactome processes respond? Before (start + RNA) vs with the whole cell (GENEWHOLE facts, memberships, partners' responses); tide + 50 patterns, ridge, locked. `python3 -I rem/atlas/celllearn.py build | fit | trial | lock | declare | test | write`.
- **EXAM:** NRN-CELL-P PASS (processes r 0.340 -> 0.394); NRN-CELL-G FAIL (genes 0.194 -> 0.206, +0.009 under the bar). Not written into the network (rule: both must pass). Ledger note `CELLLEARN-1`; files `outputs/celllearn/`.
- **Cycle 2:** process skill kept after a fresh test on chromosome X knockdowns (NRN-CELL-PX PASS, 0.391 -> 0.424); block `cell.process_response`, layer `CELLRESP_K562`, network **NN-84538BC11C07**, `FoldBrain.cell_response(X, level)`. Partners did not lift the gene level: single switch-off measurements agree at r 0.23 between two screens; cleaner answers and direct partners gave +0.008 to +0.010 on DEV (current +0.011). Ledger notes `CELLLEARN-2`, `CELLLEARN-2R`.


## Cellfluid: fluid weights, chromosome + whole cell, tested over the whole cell (cellfluid.py; 2026-12-01)

- **Design:** whole-cell response (as celllearn) with a fluid block (plain + 16 hh2 neurons, 50 answers at once, every number fluid until validation stops improving, ridge restraint on every weight), chromosome inputs (start tracks, copy timing, loops, CTCF sites, RNA) with / without the whole cell; test = 23 leave-one-chromosome-out folds, each locked. `python3 -I rem/atlas/cellfluid.py build | fit | trial | declare | cv | test | write`.
- **Result:** NRN-CELLF-P PASS (processes r 0.347 -> 0.417, 22 of 23 chromosomes); NRN-CELLF-G stopped at the DEV gate (+0.008). Fluid learning settled on the plain weights (neurons added nothing). Network **NN-19DFF082E20B** (block `neuro.cell.response`, layer `CELLRESP2_K562`, `FoldBrain.cell_response`). Ledger note `CELLFLUID-1`.
- **How good (description):** clear process moves called in the right direction 83% (chromosome only 53%); each process tracked across switch-offs at median r 0.56 (chromosome only 0.06); `outputs/cellfluid/how_good.json`, `rem/atlas/cellfluid_howgood.py`, ledger note `CELLFLUID-HOWGOOD`.


## Cellside: the Perturb-seq side data in the brain, tested with all the other data (cellside.py; 2026-12-01)

- **Data:** the side measurements of the Replogle 2022 K562 genome-wide release (cells captured, knockdown left, RNA per cell, mitochondrial share, CIN score, TE share, mean / std leverage score) as bank layer `PERTURBSIDE_K562` (9,854 switched-off genes). `python3 -I rem/atlas/cellside.py build | fit | trial | declare | cv | test | write`.
- **Part A (side data as answers):** one fluid block answers the 8 side measurements of a switch-off it never saw (23 leave-one-chromosome-out folds, locked); all data (chromosome + whole cell + partners' side data) vs chromosome only. 7 claims PASS on 23/23 chromosomes: response size 0.197 -> 0.377, knockdown left 0.257 -> 0.370, TE share 0.144 -> 0.294, mito share 0.060 -> 0.220, RNA per cell 0.038 -> 0.212, CIN 0.119 -> 0.193, response spread 0.088 -> 0.188 (Spearman). Cells captured stopped at the DEV gate.
- **Part B (major data with side data):** the whole-cell response with all inputs + the switch-off's own readouts vs the locked cellfluid block: NRN-CELLS-P PASS (processes 0.417 -> 0.480, 22/23), NRN-CELLS-G PASS (genes 0.215 -> 0.240, 23/23). Readouts come from the same experiment (a fill-in, not a forecast).
- **Brain:** network **NN-984497835CF8** (blocks `neuro.cell.side`, `neuro.cell.response_readouts`; layer `CELLRESP3_K562`). Ledger notes `CELLSIDE-1`, `CELLSIDE-HOWGOOD`; files `outputs/cellside/`.
- **How good (description):** top-10% picks right 18-54% (chance 10%); with readouts clear process moves called right 91% (83% without), processes tracked at median r 0.65 (0.56).


## Qubitbrain: qubit-style neurons (qubitbrain.py; 2026-12-01)

- **Design:** qubit weights (+-s when measured, chance cos^2(theta/2)) and qubit neurons turned by the data (angle a = w.x + b, +1 with chance cos^2(a/2)) on top of plain weights; average = prediction, spread = sureness (exact moments, checked against 4,000 simulated measurements); fluid until validation stops improving; locked. Same inputs as the current brain on two tasks (side data, cell response). `python3 -I rem/atlas/qubitbrain.py fit | trial | declare | cv | test | write`.
- **Result:** not more accurate (A claims stopped on DEV; frozen folds CELL 0.405 vs 0.417); sureness honest on the cell response: NRN-QB-CELL-C PASS (surer half better by r +0.168, 22/23 chromosomes; surest 10% r 0.80 vs least sure 10% 0.31); SIDE-C closed in the trial; a plain error-predictor sorts better (S claims stopped). Spread too wide on the cell task (85% inside +-1 spread).
- **Brain:** network **NN-5C1C1602B8B1**, block `qubit.cell` (trusted for sureness only), `FoldBrain.qubit(lesson, X)` -> (average, spread). Ledger notes `QUBITBRAIN-1`, `FLUID-START-LEAK` (earlier fluid starts had seen their validation rows); files `outputs/qubitbrain/`.
- **Top-10 guesses (description):** per switched-off gene, its 10 surest process-direction guesses: 7.5/10 right on average, all 10 right for 40% of genes; 10 least sure 5.1/10 (coin flip 5); the current brain's 10 biggest moves 7.5/10; `rem/atlas/qubit_top10.py`, `outputs/qubitbrain/qb_top10.json`, ledger note `QUBIT-TOP10`.
- **Top-10 hits (description):** 'which process moves most?' -- the real one is in the brain's 10 named 24% of the time (random 1%), but naming the same 10 jumpy processes every time gets 33%; `rem/atlas/qubit_hit10.py`, `outputs/qubitbrain/qb_hit10.json`, ledger note `QUBIT-HIT10`.


## CellGemma data (cellgemmabank.py; 2026-12-02)

- **Data:** the public data files of Google DeepMind's CellGemma repository (huggingface.co/google/cellgemma-e4b, Apache 2.0) as bank layer `CELLGEMMA_DATA`: gene knowledge-graph partners (19,881 genes, 295,951 links), 100 control samples each for K562 and A549, the average response of 13 perturbation datasets. Raw files local in `_cache/cellgemma_raw`; model weights and training datasets not downloaded. `python3 -I rem/atlas/cellgemmabank.py`.
- **Check (description):** CellGemma's K562 average response matches the bank's (Spearman 0.71 with the strong switch-offs). Ledger note `CELLGEMMA-DATA`; report `outputs/cellgemma/cellgemma_report.json`.

## CG10: CellGemma vs a repeat of the experiment, all 10 datasets (declared 2026-12-02, not yet run)

- **Question (user):** does CellGemma predict a perturbation's effect as well as a second physical run of the same experiment does? Published, quality-filtered tables only.
- **Test:** `colab/cellgemma/ceil10.py` + `bundle10.json` (code `4fe83796851815c9`, commit `71950274`), notebook `colab/cellgemma_ceiling10.ipynb` (user's Colab GPU). 13 entries (Nadig/Replogle x4, Norman, VCC, sci-Plex, L1000, Tahoe, EmeraldBay, Parse 10M, TISCH2, Dong), 40 EXAM units each over 5 strength bins; runs = the most independent repeat each dataset's tables allow (plates, replicates, donors, patients, lanes; random halves only for Dong).
- **Claims:** 27 (`CG10-<ENTRY>-REP`, `-MS`, `CG10-NADIG_K562-SEP`), BH over all, controls (mismatch, wrong perturbation). Earlier `CG-*` claims withdrawn (never run; ledger `CG-SUPERSEDED`).
- **Dry run on made-up data:** all formats read; fake perfect predictor passes MS in all 13, random passes nothing (`outputs/cellgemma/cg10_trial.json`).
- **Quick version CG10Q (user: "is there easier and faster way" ... "do it"):** 6 small datasets (K562 two separate screens, Norman, sci-Plex, Parse, TISCH2, Dong), 20 EXAM units each, ~11 GB and ~240 predictions; code `0e679938d448f937` (commit `8b879b83`), notebook `colab/cellgemma_quick.ipynb`; 12 claims `CG10Q-*` declared (ledger note `CG10Q-CHOSEN`); dry run `outputs/cellgemma/cg10q_trial.json`. The full CG10 claims stay declared but are not being run now.

## BR10: the brain and memory bank on the 10 CellGemma datasets (brain10.py; 2026-12-02)

- **Data:** the user's Colab export (colab/cellbrain_data10.ipynb, code `5e058f131011c27e`; 7 Drive parts, sha256 checked) as layer `PERTURB10_RUNS` (local only, source `perturb10`): 13 entries, 1,587 perturbations, two separate runs each, over the brain's 8,248 response genes.
- **Test:** per perturbation, the locked brain's forecast, the bank's measured K562 response (gene or drug targets) and the dataset's usual response, each against the runs and against the repeat. 40 claims (`BR10-<ENTRY>-BANK/BRAIN-MS/REP`) declared after a DEV trial (controls only).
- **Result:** 0 of 40 pass (21 FAIL, 17 VOID, 2 not run). In K562 bank and brain sit above the usual response (0.18, 0.19 vs 0.12; not enough to count); in HepG2, Jurkat, RPE1 and H1 the usual response wins; drugs are not their targets' K562 switch-offs (r about 0). Repeat r: 0.14-0.33 (single-cell essential screens) to 0.80 (H1). `outputs/brain10/br10_tests.json`; page section "Ten more datasets".

## CL10: the brain learns each new cell type (celltype10.py; 2026-12-02)

- **How:** one learner per dataset, trained on that cell type's own DEV half (bank screen tables for K562 / HepG2 / Jurkat / RPE1; DEV units elsewhere), weighing its usual response, its context, related perturbations seen there, the K562 memory and the locked brain (one weight each). 22 claims (`CL10-<ENTRY>-MS/REP`) declared before scoring; second look at BR10's EXAM units.
- **Result:** 2 of 22 pass: K562 (0.19 vs usual 0.12) and EmeraldBay (0.17 vs 0.13). Far above K562-only knowledge elsewhere (HepG2 0.25, RPE1 0.28, switch-on 0.54, Tahoe 0.44) but mostly equal to each cell type's usual response; drug and cytokine gains come from knowing the cell line, not the perturbation (controls VOID). Nothing reaches a repeat. `outputs/celltype10/cl10_tests.json`; page section "Ten more datasets".

## Cell-line atlas for the 10 CellGemma datasets (linesbank.py; 2026-12-02)

- **Asked:** "get all the data that you can find for these cell lines ... which genes are active ... processes and chromosome folding or epigenetics or anything".
- **New layers (local):** `LINES_DNA` (DepMap 24Q4 copy number, mutations, genome signatures, fusions; 66 models), `LINES_CCLE2019` (promoter methylation 50 lines, 225 metabolites, 42 global histone marks, RPPA), `LINES_DRUGS` (PRISM 1,489 drugs x 53 lines), `LINES_FOLD` (Hi-C compartments / loops / boundaries for 15 lines and blood cell types), `LINES_EPI` (293 histone-mark / open-chromatin files and 28 RNA-seq for 61 lines and blood types), `LINES_METH` (10 WGBS promoter methylation). Already held: RNA, dependency, proteins, promoter DNase, CELLxGENE active genes.
- **Checks:** compartments, promoter marks and methylation all line up with gene activity in the expected directions. Gaps: replication timing, Hi-C for most drug-screen lines, WGBS for most cancer lines. Summaries in `outputs/linesbank/`.

## CL11: does the cell-line atlas help the learnt brain? (celltype11.py; 2026-12-03)

- **How:** each CL10 learner gets the atlas as extra sources (forecasts weighted by how active each gene and each perturbed target is in that cell line, and by whether the gene's promoter is open). DEV-only fit; control: a wrong cell line's atlas. 15 claims declared before scoring; fresh test of 808-961 never-scored switch-offs per screen (K562, HepG2, Jurkat, RPE1), third look elsewhere.
- **Result:** 0 of 11 atlas claims pass (3 FAIL, 8 VOID): the atlas moves median r by -0.012 to +0.004 and in 8 of 11 datasets a wrong cell line's atlas does as well. 2 of 4 "beats the usual response" claims pass: K562 (0.226 vs 0.164) and Jurkat (0.211 vs 0.190), both from the learnt brain, not the atlas. The cell's identity is already carried by its usual response and related perturbations. Outputs in `outputs/celltype11/`.

## AI1: the brain as one AI model (brainai.py; 2026-12-03)

- **What:** one neural network (PyTorch) that learns from all the perturbation data at once (K562 genome-wide, the four cell-type screens, the seven CellGemma datasets) plus the cell-line atlas, the K562 memory and each switch-off measured in the other screens. Trained on DEV only, locked (four models: main + HepG2 / Jurkat / RPE1 left out). `python3 -I rem/atlas/brainai.py fit | trial | declare | test`; weights in `_cache/cellbrain/brainai`.
- **Result:** 4 of 14 claims pass. The AI beats the current brain on ~900 fresh switch-offs in all four cell types: K562 0.28 vs 0.23, HepG2 0.27 vs 0.24, Jurkat 0.24 vs 0.21, RPE1 0.54 vs 0.52. No gain on drugs, cytokines, switch-on or stem cells (too few training examples; controls void). A never-seen cell type is predicted better than by copying other cells (HepG2 0.18 vs 0.13, RPE1 0.30 vs 0.19), but another cell's atlas works as well, so those claims are void. Without the other screens' data the AI's lead shrinks to +0.02 (K562) and under +0.01 elsewhere (description after the test). Outputs in `outputs/brainai/`.

## AI2: the brain's neurons inside the AI model (brainai2.py; 2026-12-03)

- **What:** three versions of the AI1 model, retrained the same way: T gets the brain's 48 learnt neurons (He et al. 2024 hh2, from the locked whole-cell block) frozen, with the brain's forecast; N gets 16 neurons of the brain's kind that learn inside it; A gets 16 ordinary units (control). Test on 1,589 K562 genome-wide EXAM switch-offs and the four screens' fresh switch-offs the brain covers.
- **Result:** 0 of 10 pass. The transplanted neurons are used gene by gene but add only +0.01 in K562 genome-wide (0.231 vs 0.222) and nothing in the screens; the brain's kind of neuron does no better than an ordinary unit (VOID). The AI already holds what the brain's neurons know. `outputs/brainai2/`; ledger notes `AI2-FIX-1`, `AI2-NOTE`.

## MC1: the cell as a Markov chain (colab/markov/mc1.py; 2026-12-03; run in Colab on an L4 GPU)

- **What:** a switched-off gene's signal walks along known links (CollecTRI TF -> target with signs, HPA protein partners, Complex Portal complexes, Reactome pathways) with learnt transition weights; genes that are off cannot pass it on; where it reaches a measured switch-off of the same screen's training half, that response is added. Inputs for Colab: `colab/markov/mc_bundle.npz` (openly licensed pieces, `rem/atlas/markovbank.py`); the notebook downloads Nadig 2025 (figshare 29498366) and CollecTRI. Bookkeeping: `rem/atlas/markov1.py notebook | declare | record`.
- **Result:** 1 of 9 claims pass: added to the hand-built learner it helps in K562 (0.232 vs 0.221). The chain tracks real responses (0.08-0.32) where a scrambled network does not (~0.01), but mostly repeats the related-switch-off source; textbook links alone predict nothing; right vs wrong cell gates identical. `outputs/markov/`; ledger notes `MC1-NOTE`.

## MC2: the whole cell as coupled Markov chains (colab/markov/mc2.py; 2026-12-03; run in Colab on an L4 GPU)

- **What:** every gene its own on/off chain, re-drawn each step from its controllers' current state (each step starts where the whole cell got to); the cell starts from its own RNA state; the switched-off gene is held; 8 steps. Rules learnt on DEV (known links + measured influences). Main model + three never-seen-cell models. `rem/atlas/markov1.py notebook2 | declare2 | record2`.
- **Result:** 0 of 13 claims pass. About half as good as the single-walker chain MC1 (e.g. K562 0.09 vs 0.19), no gain on top of the hand-built learner, and for a never-seen cell its own starting state does no better than a wrong cell's (both far below copying the other cells). `outputs/markov/mc2_results.json`; ledger note `MC2-NOTE`.

## Yardstick: share of a repeat (rem/atlas/yardstick.py; 2026-12-05; plan phase 1, DEV only)

- **What:** each perturbation gets a ceiling (how well a repeat of the experiment agrees: standard errors calibrated on the switch-offs measured twice; K562 genome-wide via the other K562 screen). Only perturbations with ceiling >= 0.45 are scored, as r / ceiling. `python3 -I rem/atlas/yardstick.py ceilings | rescore`.
- **Result:** the yardstick separates good from bad (other K562 screen > usual > wrong perturbation everywhere). AI1 reaches 0.61 of a repeat in K562, 0.68 HepG2, 0.53 Jurkat, 0.74 RPE1 (usual response 0.33 / 0.61 / 0.41 / 0.71). Biggest gaps: Jurkat, K562, stem cells (VCC 0.22 vs repeat 0.83), cell lines x compounds (EmeraldBay 0.40 vs 0.72). Only 6% of K562 genome-wide switch-offs show signal with the current ceiling. `outputs/yardstick/`; ledger note `YARDSTICK-1`.

## Data at full size (colab/xdata/pull.py; 2026-12-05; plan phase 2, run in Colab, data on the user's Drive)

- **What:** 12 CRISPRi screens in 8 cell types (figshare 34002315, one pipeline, split halves for real repeat ceilings) and all of Tahoe-100M's pseudobulk drug responses, reduced to the brain's 8,248 genes. Final-test parts sealed before reading (ledger `SEAL-1`): iPSC and HEK293T whole, even-chromosome switch-offs in HCT116 / H1, half the drugs on half the cell lines.
- **Result:** about 10,000 open switch-offs with signal in 6 cell types (K562 3,701, RPE1 1,616, Jurkat 1,454, HepG2 1,208, HCT116 1,102, H1 990); sealed: 20,212 switch-offs in two new cell types + 4,671 new switch-offs. Drugs: 51,897 open units, 2,549 with signal (most drug responses are near noise: repeat r 0.10). Card: `outputs/xdata/data_card.json`; ledger `DATA-1`.

## Phase 4: the AI retrained on the full data, practice gate (colab/xdata/ai1x.py; 2026-12-05; Colab L4)

- **What:** AI1's design trained on 52,202 rows (6 cell types of switch-offs, Tahoe drug units, DepMap atlas, drug targets / mechanism / SMILES); MAIN + two models that never see HCT116 / Jurkat. Gate declared first (`P4-GATE-1`): beat the best simple method by >= 0.05 share of a repeat with controls passing.
- **Result:** all three gates FAIL, so the final test stays sealed. The AI beats every baseline everywhere (p 1e-9 to 1e-47) but by +0.033 (new switch-offs, 0.53 vs 0.42), +0.019 (never-seen cell types, 0.51 vs 0.48) and +0.014 (drugs, 0.975 vs 0.960 -- the simple learner is already at 96% of a repeat). A never-seen cell's atlas barely helps (HCT116). `outputs/xdata/ai1x_practice.json`; ledger `P4-RESULT-1`.

## Self-diagnosis: the AI tests itself (colab/xdata/selfdx.py; 2026-12-05; Colab L4; practice data only)

- **What:** asked by the user ("tell the ai to ask itself why is it failing"): the phase 4 models test where they fail, whether more data / cell types help, what missing information helps (measured switch-offs of a new cell type, atlas), and whether the network size matters.
- **Result:** fails where a switch-off acts cell-specifically (0.39 vs 0.84 of a repeat), on non-essential genes, stem cells (0.41) and cell-type marker genes. Best fix measured: 50-200 measured switch-offs of a new cell type (+0.09 to +0.11); the atlas helps only when a similar cell type was trained (Jurkat +0.11, HCT116 +0.01); doubling the data +0.06 (shrinking); bigger network and more cell types of the same kinds: no gain. The second-screen test was void by design. `outputs/xdata/selfdx.json`; ledger `SELFDX-RESULT-1`.

## The AI's own eyes and reading neurons (colab/xdata/webeyes.py; 2026-12-05; Colab L4; practice data only)

- **What:** asked by the user ("give ai the eyes", "its own capability", "add neurons and weights so that it can understand"). A search-and-read module inside the model, no chat model: open libraries of published switch-off experiments + each experiment's NCBI GEO record -> up/down vectors -> four new sources with learnt gates; plus a PubMed-trained text encoder (110M weights) copied in unchanged, which reads experiment descriptions and judges which cells are alike (two more sources). Gates declared first (`EYES-2`, `READ-1`).
- **Result:** all four gates FAIL. The eyes read true things (direction agrees with the lab 58-69% vs 50%), found 11,346 experiments, but almost never the same gene in the same cell type (0-1%). Never-seen cell types: 0.513 without eyes, 0.513 with, 0.522 with reading (+0.004); new switch-offs slightly worse (0.531 -> 0.49). The corrected "where it fails" table is in the same output. `outputs/xdata/webeyes.json`; ledger `EYES-RESULT-1`, `SELFDX-FIX-1`.

## The eyes identify what we have and learn what we don't (colab/xdata/weblearn.py; 2026-12-07; Colab L4; practice data only)

- **What:** asked by the user. Find 8,453 published switch-off experiments (PerturbAtlas), fetch their full data (ARCHS4, range reads), check each (switched-off gene down, batch part shared with the same controls removed), identify overlaps with our screens, and train the AI1 design on the 1,583 that pass (372 cell lines / tissues) as a new dataset. Gates first (`LIT-1`).
- **Result:** both gates FAIL. 339 experiments we already had, 1,103 are in 350 cells we do not have. The literature barely agrees with our own screens (r 0.049 for the same gene in the same cell type). Never-seen cell types 0.524 vs 0.513 without literature (+0.0075); new switch-offs 0.511 vs 0.531. `outputs/xdata/weblearn.json`; ledger `LIT-RESULT-1`.

## The AI with an aim, cycle 1 (colab/xdata/aim.py; 2026-12-08; Colab L4; practice data only)

- **What:** asked by the user ("give it aim, like listing all unknowns and searching and then working on obtaining those ... and also connecting the dots"). One cycle: where am I; list every unknown (gene x cell type, and why it is unknown) with the AI's own expected quality; search; obtain (the 1,583 literature experiments + 644 switch-offs from five single-cell CRISPR screens in new cell kinds, scPerturb, checksum-verified); trust each obtained source by its agreement with our screens; retrain; re-rate every unknown; name the 50 switch-offs to measure first in a cell type with nothing measured and test how much they help. Gates written first (ledger `AIM-1`). `ai1x.py` gained several obtained datasets at once and a per-row trust weight (1 for our own data: old numbers unchanged).
- **Result:** all three gates FAIL; retrained models not adopted. 118,304 questions, 8,878 answered with a clear signal, 51,929 never measured; for 96% of the unknowns nothing is published. Every obtained source got trust 0 (agreement with our screens 0.04 or less; our screens among themselves 0.32). New switch-offs 0.474 vs phase 4 AI 0.531; never-seen cell types 0.519 vs 0.513. With the AI's 50 switch-offs measured: 0.580 vs 0.493 with nothing measured, but 0.570 for a simple average of the same 50 + the same switch-off elsewhere (+0.016 paired). The AI's 50 beat a random 50 by +0.011 paired. `outputs/xdata/aim.json`, `outputs/xdata/aim_logbook.json`; ledger `AIM-RESULT-1`.

## ESM Atlas: checked, not added (rem/atlas/esmatlas_check.py; 2026-12-08; public data only)

- **What:** asked by the user. The ESM Atlas v1 (Biohub) holds 16,384 learned features for each of about 6.8 billion proteins, human ones included; a protein is found by the MD5 of its sequence (range reads, 53 requests and 4.5 MB per protein).
- **Result:** on 424 proteins from known complexes the atlas features separate same-complex pairs at AUC 0.69-0.74; the sequence reader already in cycle 2 reaches 0.76, annotation 0.95, partners 0.98. Same kind of knowledge, not better: not added, KNOW-1 unchanged. Ledger `ESMATLAS-CHECK-1`.

## AlphaFold kinome: checked, not added; a gap found on the drug side (rem/atlas/kinome_check.py; 2026-12-16; public data only)

- **What:** asked by the user. AlphaFold2 models of all 437 human kinase domains in their active form (KinCoRe, February 2026). Kinases are 2.5% of our switch-off genes but 22% of our drugs. Test: does the shape tell which kinases the same drugs hit, judged by two measured kinase-drug binding tables in ChEMBL (Davis 2011, Klaeger 2017)?
- **Result:** shape AUC 0.74 / 0.74; the plain sequence of the kinase part does the same (0.73 / 0.77); cycle 2 knowledge 0.52-0.65. Not added. For 48 of our drugs measured binding exists: the labels the AI uses name 15% of the kinases these drugs bind (median 2 named, 3 measured, a quarter 9 or more). Useful only for a drug nobody has measured, a test not built yet. Ledger `KINOME-CHECK-1`.

## Aim, cycle 2: knowledge about the genes' proteins (colab/xdata/know.py; 2026-12-17; Colab L4; practice data only)

- **What:** asked by the user. For 20,080 human proteins: sequence embeddings (ProtT5), UniProt terms, curated function text (read by PubMedBERT), STRING partners, DepMap co-dependency and co-expression, AlphaMissense. Each kind gives every gene its look-alikes; each kind is trusted by how well look-alikes behave alike on training rows; two new evidence sources + direct inputs for the AI1 design. New test: a gene nobody has measured (all its rows removed everywhere). Gates written first (ledger `KNOW-1`).
- **Result:** all three gates FAIL; models not adopted. Look-alikes agree at 0.06-0.20, all six kinds together 0.24, the complexes + pathways the AI already used 0.27. Never-measured gene (HCT116 + H1): 0.418 with knowledge vs 0.396 without (paired +0.002, p 0.30); a wrong gene's knowledge 0.247. Genes measured elsewhere: 0.561 vs phase 4 AI 0.531 (paired +0.002). Never-seen cell types: 0.513 vs 0.513. `outputs/xdata/know.json`; ledger `KNOW-RESULT-1`.

## Wave computer and quantum machine on our problem: checked, neither adopted (rem/atlas/light_check.py; 2026-12-28)

- **What:** asked by the user after reading the other project's quantum thread (`Nikku03/money`, `research/quantum`, read-only clone). Their wave computer does any matrix in one pass of light but needs one channel per number; their quantum machine searches in sqrt(N) looks but must be told measured numbers one by one (their experiment 56 measured 91x dearer on real data, and 20x cheaper when the target comes from a rule).
- **Result:** the wave model reproduces our own matrices exactly (our cycle-2 look-alike step on real numbers, off by 2e-15 to 1.4e-14 at 8-64 channels), but it would need 20,080 channels (0.40 billion couplers) for the look-alike search and 70,416 (4.96 billion) for the AI's evidence step, where chips today are ~100 channels; and the big multiplication is only ~3% of our measured 1,002 s run, so it is not our bottleneck. Every search of ours is defined by measured numbers, so the quantum machine loses for the reason their experiment 56 measured. Neither adopted. Found on the way: our evidence step reassociates exactly for an 8x cut in per-batch work, worth about 2% of a run, so the frozen trainer was left alone. Ledger `LIGHT-CHECK-1`.
- **Correction, same day:** the first pass used the wrong shape (a square mesh over all 8,248 read-out genes). Our prediction is rank 32, so a programmable mesh of **32 channels** (992 couplers) plus a fixed 32-to-8,248 spreader reproduces it exactly (off by 3.4e-15). The programmable part fits a chip today; the verdict is unchanged (about 3% of a run) but the obstacle is where the time goes, not the hardware's size. Ledger `LIGHT-CHECK-1-FIX`.

## The aim, restated by the user (2026-12-29; no run)

- **Aim:** "simulate a cell, calculate the missing measurements, all on a100 gpu and less time. hence the loop method." The product is a calculated value for every missing measurement, each with the AI's own expected quality; the loop (list the missing, calculate, check on unseen real measurements, keep what the check supports, improve, repeat) is how it gets there.
- **Standing (phase 4 AI, from AIM-RESULT-1):** 70,262 missing measurements in the six open cell types; 2,999 calculated at an expected 0.6 of a repeat or better, 12,710 at 0.3-0.6, 54,553 below 0.3; the AI's sense of its own quality 0.553. A whole turn of the loop: 1,288 s and 1,229 s on a Colab L4 (training alone 1,002 s); an A100 has not been timed. Quality is what is short, not time.
- **Rules kept:** a calculated value is trusted only as far as the check on real measurements goes; calculated values are never fed back as if measured; the measurements the loop learns from are published ones held back (no laboratory). Not claimed: a film of the cell through time. Ledger `AIM-RESTATED-1`.

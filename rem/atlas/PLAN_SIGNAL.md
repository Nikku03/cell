# Plan of action: stop changing the model, fix the yardstick and the data (2026-12-05)

Asked by the user: "what are we doing wrong?" ... "make a plan of action".

## Why (from our own results)

- Six kinds of model (hand-built learner, neural network AI1, brain neurons AI2, Markov chains MC1 / MC2, physics KIN1 practice check)
  land in the same place. The limit is the data and the yardstick, not the model.
- The yardstick scores mostly noise: for the weakest 40% of K562 switch-offs a repeat of the experiment agrees at r 0.05-0.07; in the
  strongest fifth a repeat gives 0.55, the brain 0.47, the usual response 0.32 (CL10, 150 exported units). The median over all hides it.
- Where there is room we trained on 40-79 examples (150 exported units per dataset): Tahoe strongest fifth repeat 0.74 vs 0.40,
  Parse 0.57 vs 0.27, Norman 0.73 vs 0.54.
- Cell-type questions were asked with 4 cell types.
- Test sets are worn: four screens scored 5 times, the 150-unit sets 5 times.
- Final tests were run after practice checks that already showed nothing (MC2).

## Goal

A model that reaches a stated share of what a repeat of the experiment reaches, on perturbations with real signal, for (1) new
perturbations in cells it knows, (2) cell types it has never seen, (3) drugs in new cell line x drug pairs. Tested once on data nothing
has touched.

## Phases

| # | What | Where | Rough time | Stop rule |
|---|------|-------|-----------|-----------|
| 0 | Close out: KIN1 Colab run is optional (declared; does not change this plan). AI1 MAIN is frozen as the reference model. No new model families. | - | - | - |
| 1 | New yardstick, on the practice half only | here | half a day | does not separate known-good from known-bad -> fix before going on |
| 2 | Data at full size | Colab + Drive | 1-2 days (downloads) | too few strong units / cell types -> say so, stop |
| 3 | Seal a fresh test set before any training | here + Colab | 1 hour | - |
| 4 | Retrain the same AI model on the big data; practice check | Colab L4 | 1-2 days | model does not beat the best baseline on practice data, or a control fails -> no final test |
| 5 | Final test, once; record; page | Colab | 1 hour | - |
| 6 | Decide what next from the result | - | - | - |

### Phase 1 -- the yardstick (DEV only, nothing from any test set)

1. Ceiling per perturbation = how well a repeat agrees. From two runs where they exist; otherwise from the standard errors
   (reliability = 1 - mean(se^2) / var(lfc)); check the standard-error ceiling against real two-run agreement on DEV units.
2. Score only perturbations with signal (ceiling above a threshold fixed on DEV).
3. Score = r / ceiling ("share of a repeat"); also r over the genes that respond. The old median r stays reported next to it.
4. A pass rule in these units, written down before use.
5. Re-score what we have (usual response, hand-built learner, AI1, wrong-perturbation control) on DEV validation rows: one table,
   share of a repeat by dataset and strength. That table says where the real gaps are.

### Phase 2 -- data (checked 2026-12-05: it exists and is downloadable)

- Knockdowns in 8 cell types: 12 CRISPRi screens processed with one pipeline (figshare 34002315, CC BY-NC-SA 4.0, stays on Colab /
  Drive, summaries only in git): K562 (genome-wide, essential), RPE1, Jurkat, HepG2, HCT116, HEK293T, iPSC (3 screens, 2 labs), H1 hESC
  (2 screens). "effect_" tables with standard errors, about 60 GB in all; "split_" half-replicates for real repeat ceilings.
  Five cell types have genome-wide screens.
- Drugs: Tahoe-100M pseudobulk differential expression (Hugging Face tahoebio/Tahoe-100M, CC0): 4.09 billion rows, 89 GB, 1,026 files,
  with lfcSE; 50 cell lines x about 1,100 drug conditions -> about 55,000 units (we used 150).
- Small sets at full size: Norman, sci-Plex, Parse cytokines (lift the 150-unit cap of the export).
- Inputs for perturbations the model has no way into yet: drug targets and chemistry (SMILES are in the metadata), cytokine receptors;
  the cell-line atlas we already have (60 lines).
- All heavy work in Colab (this computer has about 0.4 GB free): stream file by file, keep our 8,248 genes, write compact matrices to
  Drive; only small result files come back.
- Deliverable: a data card (units, strong units, ceilings per dataset) committed here.

### Phase 3 -- the sealed test set (written down before any training)

Done early (2026-12-05): the rules were written down before any of the new data were read (ledger SEAL-1) and are applied while
pulling (colab/xdata/pull.py writes sealed units to separate files). Sealed cell types: iPSC and HEK293T (HCT116 open).

- New cell types: two whole cell types never used for training or practice (chosen by a written rule; every screen of that cell type sealed).
- New perturbations: even-chromosome switch-offs in the newly added screens.
- Drugs: test drugs x test cell lines by the hash split already declared, outside the 150 exported units.
- The script refuses to read sealed data until the claims are declared (code hash check, as now).
- The old test sets (four screens' even chromosomes, the 150-unit sets) become practice data.

### Phase 4 -- train (same model, more data)

- AI1's design, retrained; the only additions are the perturbation inputs of Phase 2 and the atlas for every cell line.
- Baselines on the same data: usual response, hand-built learner, copy the nearest cell type.
- Gate before any test: on practice data the model beats the best baseline by the declared margin in share-of-repeat units AND the
  controls pass (wrong perturbation, wrong cell). If not: stop, diagnose on practice data, spend no test look.

### Phase 5 -- test once

Claims in share-of-repeat units for the three goals; ledger, RESULTS, README, page.

### Phase 6 -- what the result decides

- Passes for drugs or new cell types -> scale up (more lines, L1000, more inputs).
- Fails for new cell types even with 8 cell types and 50 lines -> the missing piece is a measurement of cell state we do not have
  (proteins, signalling); look for that data next, not for another model.
- Mechanism models (Markov chain, physics) return only as an input, and only if practice data show they help for control-protein
  switch-offs.

## Risks

- Colab disk and session limits for 89 GB + 60 GB: stream, reduce and delete file by file; resumable.
- Screens come from different labs: the one-pipeline collection reduces this; lab is recorded per screen and checked on practice data.
- Changing the yardstick after seeing results can look like moving the goalposts: it is fixed on practice data only, the old metric is
  still reported, and it is used only on the fresh sealed test set.

## What is needed from the user

Colab L4 runs (three or four: data, practice check, final test), about 10 GB free on Google Drive, and a yes / no on running KIN1.

## Status (2026-12-05)

- Phase 1 done (YARDSTICK-1). Phase 2 done (DATA-1). Phase 3 done early (SEAL-1).
- Phase 4: practice gate FAILED for all three families (P4-RESULT-1): AI ahead of every baseline by +0.01 to +0.03 share of a repeat, not +0.05. No final-test look spent; sealed data untouched. Drugs: the simple learner already reaches 96% of a repeat (no headroom for +0.05). New cell types: the atlas barely helps (phase 6 reading: missing cell-state measurement).
- Self-diagnosis (SELFDX-RESULT-1, corrected by SELFDX-FIX-1 / EYES-RESULT-1): the AI fails on cell-specific responses; 50-200 measured switch-offs of a new cell type give +0.09 to +0.11; network size and more cell types of the same kinds do not help.
- The AI's own eyes and reading neurons (EYES-RESULT-1): published evidence is true but thin; no gain (all four practice gates fail). Sealed data still untouched.
- The eyes identify and learn (LIT-RESULT-1): 1,583 checked published experiments in 372 cells added as study material; the literature barely agrees with our screens (r 0.05); gain under +0.01; both practice gates fail. Sealed data still untouched.
- The AI with an aim, cycle 1 (AIM-RESULT-1): 118,304 questions listed, 8,878 answered with a clear signal; for 96% of the unknowns nothing is published; nothing obtained agrees with our screens (trust 0); all three practice gates fail; retrained models not adopted. Measuring 50 switch-offs of a new cell type gives +0.06 to +0.09, and a simple method uses them as well as the AI. Sealed data still untouched.
- ESM Atlas and AlphaFold kinome checked on public data, not added (ESMATLAS-CHECK-1, KINOME-CHECK-1); the kinome check found that the drug labels name 15% of the kinases our kinase drugs are measured to bind.
- Aim, cycle 2, protein knowledge (KNOW-RESULT-1): 20,080 proteins described six ways; the AI uses it but gains +0.002 paired (medians +0.02 to +0.04); all three practice gates fail. A never-measured gene is predicted at 0.40-0.42 (HCT116, H1) and 0.68-0.72 (older cell types). Four kinds of outside information have now failed to move the score by 0.05; only measurements in the cell type did. Sealed data still untouched.
- Wave computer and quantum machine tried on our problem (LIGHT-CHECK-1): light does our arithmetic exactly but needs tens of thousands of channels, and our arithmetic is only ~3% of a run; every search of ours is defined by measured numbers, which is the case their own experiment measured as 91 times dearer. Neither adopted; the frozen trainer untouched.
- The aim, restated by the user (AIM-RESTATED-1, 2026-12-29): simulate a cell = calculate the missing measurements, on one A100, in as little time as possible; the loop is the method. Standing today (phase 4 AI): of 70,262 missing measurements in the open cell types, 2,999 calculated at an expected 0.6 of a repeat or better, 12,710 at 0.3-0.6, 54,553 below 0.3. A whole turn of the loop takes about 21 minutes on an L4, so time is not what is short; quality is. Calculated values are never fed back as if measured; the measurements the loop learns from are published ones held back, no laboratory needed.

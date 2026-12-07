# Epigenetic clocks: papers, original evaluation, and our datasets

This note maps every clock listed in `03_clocks/download_clocks.py` to its  
primary publication, what the authors evaluated, and how that relates to the  
GEO cohorts available under: `data/`

- Standardized matrices/meta: `data/02_standardized/<GSE>/` (`methylation.pkl`, `std_meta.csv`)
- Downloaded clocks (HF cache): `data/clocks/` (set `HF_HUB_CACHE` to this path)
- Catalog / selection: `shared/paths.py`, `data/selection/selection_cache.json`

**Main takeaway.** We can evaluate chronological-age accuracy and
disease/risk associations on independent blood GEO cohorts. We cannot
reproduce the primary mortality / longitudinal healthspan endpoints used in
PhenoAge, GrimAge, GrimAge2, and DunedinPACE papers, because those require
follow-up cohorts (FHS, WHI, Dunedin organ panels, etc.) that we do not have.

**This week’s primary paper angle (missing CpGs):** platform gaps and
explicit fills, not silent scoring. Walkthrough: `main.ipynb`. Notes:
`docs/eval/missing_cpg_lit_notes.md`, `docs/eval/week_results.md`. Code:
`04_eval/run_eval.py` (coverage / gold / disease), `04_eval/knn.py`
(incomplete fills + knn vs median after random cell masks).

**Data fact for deposited GEO betas:** GSE40279 / GSE42861 / GSE157131
series matrices have **0 cell NaNs** (Hannum filled remaining missings with
KNN before deposit). Real eval contrast here is **clock CpGs missing as
rows** (e.g. EPIC GSE157131 vs 450K clocks).
---

## 1. Clocks in this project

From `03_clocks/download_clocks.py`:

| Group | pyaging names |
|-------|----------------|
| Required | `horvath2013`, `hannum`, `dnamphenoage`, `grimage2`, `dunedinpace` |
| GrimAge2 components | `grimage2adm`, `grimage2b2m`, `grimage2cystatinc`, `grimage2gdf15`, `grimage2leptin`, `grimage2loga1c`, `grimage2logcrp`, `grimage2packyrs`, `grimage2pai1`, `grimage2timp1` |
| Optional | `wu`, `skinandblood`, `altumage`, `grimage`, `pcgrimage` |

GrimAge2 component clocks are **intermediate DNAm surrogates from the same
GrimAge2 paper**, not separate publications.

DOIs and citations below match pyaging’s `all_clock_metadata.pt` in
`data/clocks/` (where available).

---

## 2. Our datasets

| GSE | Title (short) | Platform | n (selection cache) | Age range (std_meta) | Phenotypes in `std_meta` | Standardized? | Selection status |
|-----|---------------|----------|---------------------|----------------------|---------------------------|---------------|------------------|
| GSE27097 | Pediatric age-associated DNAm (Alisch) | GPL8490 (27K) | 494 | ~3.6–17.8 | age, sex, ethnicity, tissue | yes | FAIL (no clinical outcome; not 450K/EPIC) |
| GSE40279 | Hannum human aging rates | GPL13534 (450K) | 656 | 19–101 | age, sex, ethnicity, tissue | yes | FAIL (no clinical outcome) |
| GSE41037 | Aging methylation modules in blood | GPL8490 (27K) | 720 | 16–88 | age, sex, disease, tissue | yes | FAIL (not 450K/EPIC) |
| GSE42861 | Rheumatoid arthritis DNAm | GPL13534 (450K) | 689 | 18–70 | age, sex, disease, smoking, tissue | yes | PASS |
| GSE84727 | Schizophrenia genetic–epigenetic | GPL13534 (450K) | 847 | ~18–81 | age, sex, disease, tissue | yes | PASS |
| GSE111629 | Parkinson’s disease whole blood | GPL13534 (450K) | 572 | 35–92 | age, sex, disease, ethnicity, tissue | yes | PASS |
| GSE157131 | GENOA African American leukocytes / BP | GPL21145 (EPIC) | 946 | ~26–92 | age, sex, ethnicity, tissue, sbp, dbp | yes | PASS |
| GSE197674 | Childhood cancer survivors (SJLIFE) | GPL21145 (EPIC) | 2138 | ~6–66 | age, sex, disease, tissue | yes | FAIL (no clinical outcome in selection keys) |
| GSE87571 | Continuous aging of the DNAmome | GPL13534 (450K) | 732 | (age present) | disease state in GEO; not yet std | **no** | PASS |
| GSE55763 | 450K QC / EWAS methods cohort | GPL13534 (450K) | 2711 | (age present) | mostly age/QC; not yet std | **no** | FAIL (no clinical outcome) |

### Overlap with published clock training / testing (critical)

| Dataset | Overlap |
|---------|---------|
| **GSE40279** | **Hannum 2013 source cohort** (whole blood, n=656, ages 19–101). Evaluating Hannum MAE here is **not independent**. Also used in Horvath 2013 train/test. |
| **GSE42861** | Used during Horvath 2013 train/test (reported in later literature). Independent for most other clocks; good for RA / smoking associations. |
| **GSE84727, GSE87571, GSE55763** | Appear in later multi-clock benchmarks; not the primary training sets for the clocks above. |
| **GSE27097** | Pediatric blood (Alisch). Relevant for **Wu**; out of domain for adult clocks. |

### What we can vs cannot evaluate

| Endpoint type | Typical in papers? | Feasible with our data? |
|---------------|--------------------|-------------------------|
| Chronological age accuracy (MAE, Pearson r) | Gen-1 clocks | **Yes** (age in most GSEs) |
| Age acceleration ~ disease / BP / smoking | Often secondary | **Yes** on PASS / phenotype-rich sets |
| Time-to-death, CHD, cancer incidence | PhenoAge, GrimAge, GrimAge2, DunedinPACE | **No** (no follow-up) |
| Longitudinal Pace of Aging (multi-wave organs) | DunedinPACE training | **No** |
| Technical replicate ICC (PC clocks) | PCGrimAge paper | **No** (no paired replicates) |

---

## 3. Clock-by-clock: paper, original evaluation, our match

### 3.1 Chronological-age clocks

#### `horvath2013` — Horvath multi-tissue clock (2013)

- **Citation.** Horvath S. DNA methylation age of human tissues and cell types. *Genome Biology*. 2013;14(10):R115.
- **DOI.** https://doi.org/10.1186/gb-2013-14-10-r115
- **PubMed.** https://pubmed.ncbi.nlm.nih.gov/24138928/
- **Predicts.** Chronological age (years), pan-tissue (353 CpGs).
- **Original evaluation.** Trained/validated on ~8,000 samples from 82 Illumina datasets spanning 51 healthy tissues/cell types; also applied to ~6,000 cancer samples (age acceleration). Preprocessing used Illumina betas and an adapted **gold standard BMIQ** so arrays match training (also the default “Normalize Data” path in the DNAm Age calculator).
- **Our data.** Blood GEO sets are suitable for age accuracy, but **GSE40279 and GSE42861 overlap Horvath train/test** — treat them as contaminated for independent MAE. Prefer GSE84727, GSE111629, GSE157131, GSE197674, and (once standardized) GSE87571 / GSE55763. Our pipeline scores GEO betas via pyaging without Horvath’s BMIQ calibration, so small gaps vs paper blood figures are expected.

#### `hannum` — Hannum blood clock (2013)

- **Citation.** Hannum G, Guinney J, Zhao L, et al. Genome-wide methylation profiles reveal quantitative views of human aging rates. *Molecular Cell*. 2013;49(2):359-367.
- **DOI.** https://doi.org/10.1016/j.molcel.2012.10.016
- **PubMed.** https://pubmed.ncbi.nlm.nih.gov/23177740/
- **Predicts.** Chronological age / methylomic aging rate in whole blood (71 CpGs).
- **Original evaluation.** Whole blood from **656 individuals aged 19–101** (Illumina 450K); elastic net with methylation plus clinical covariates (gender, BMI); sex and genetic effects; some extension to other tissues/tumors. That cohort is **GSE40279**. QC set detection *p* > 0.01 to missing, dropped high missing samples/markers, then **KNN imputed** remaining cells before deposit.
- **Our data.** **GSE40279 = same cohort → not independent for Hannum.** Use other adult blood GSEs for real validation. pyaging Hannum is CpG only (no sex/BMI in the scorer), so chronological MAE on GSE40279 is a pipeline check, not a reproduction of the paper’s full model.

#### `skinandblood` — Horvath Skin & Blood clock (2018)

- **Citation.** Horvath S, Oshima J, Martin GM, et al. Epigenetic clock for skin and blood cells applied to Hutchinson Gilford Progeria Syndrome and ex vivo studies. *Aging (Albany NY)*. 2018;10(7):1758-1775.
- **DOI.** https://doi.org/10.18632/aging.101508
- **PMC.** https://pmc.ncbi.nlm.nih.gov/articles/PMC6075434/
- **Predicts.** Chronological age (391 CpGs), optimized for skin, blood, buccal, fibroblasts, etc.
- **Original evaluation.** Skin/blood/related tissues; HGPS; cultured-cell / ex vivo experiments.
- **Our data.** Blood application is in-scope. We do **not** have skin, fibroblast, or HGPS panels from the paper.

#### `wu` — pediatric blood clock (2019)

- **Citation.** Wu X, Chen W, Lin F, et al. DNA methylation profile is a quantitative measure of biological aging in children. *Aging (Albany NY)*. 2019;11(22):10031-10051.
- **DOI.** https://doi.org/10.18632/aging.102399
- **PMC.** https://pmc.ncbi.nlm.nih.gov/articles/PMC6914436/
- **Predicts.** Chronological age in children (111 CpGs; published on a month scale; pyaging converts to years).
- **Original evaluation.** 716 blood samples from children aged **9–212 months** across 11 DNA methylation datasets (27K/450K); twin validation vs Horvath.
- **Our data.** **Only GSE27097** is clearly pediatric (~4–18 y). Adult PASS sets are **out of domain** (expect poor age accuracy). Useful as a pediatric-only arm or negative control on adults.

#### `altumage` — deep learning pan-tissue clock (2022)

- **Citation.** de Lima Camillo LP, Lapierre LR, Singh R. A pan-tissue DNA-methylation epigenetic clock based on deep learning. *npj Aging*. 2022;8:4.
- **DOI.** https://doi.org/10.1038/s41514-022-00085-y
- **PMC.** https://pmc.ncbi.nlm.nih.gov/articles/PMC9158789/
- **Predicts.** Chronological age via a neural net on 20,318 CpGs shared across 27K/450K/EPIC.
- **Original evaluation.** Trained/validated/tested across **142 datasets** (multi-tissue); compared to Horvath; applied to tumors and disease contrasts.
- **Our data.** Treat our GSEs as held-out **blood** cohorts for MAE (+ secondary disease age-acceleration). Training used a very large multi-GEO pool; for strict independence, check whether a given GSE appears in AltumAge’s supplementary dataset list before claiming “external validation.”

---

### 3.2 Healthspan / mortality / pace clocks

#### `dnamphenoage` — DNAm PhenoAge (2018)

- **Citation.** Levine ME, Lu AT, Quach A, et al. An epigenetic biomarker of aging for lifespan and healthspan. *Aging (Albany NY)*. 2018;10(4):573-591.
- **DOI.** https://doi.org/10.18632/aging.101414
- **PubMed.** https://pubmed.ncbi.nlm.nih.gov/29676998/
- **Predicts.** Phenotypic age (years) from 513 CpGs (trained to clinical PhenoAge, not calendar age alone).
- **Original evaluation.** Clinical PhenoAge from NHANES biomarkers → DNAm model on **InCHIANTI** blood; validated for **all-cause mortality**, cancers, healthspan, physical function, Alzheimer’s disease in large independent samples.
- **Our data.** **Cannot** redo mortality/healthspan follow-up. **Can** compute DNAm PhenoAge / AgeAccel and associate with RA, schizophrenia, Parkinson’s, cancer-survivor status, BP.

#### `grimage` — DNAm GrimAge (2019)

- **Citation.** Lu AT, Quach A, Wilson JG, et al. DNA methylation GrimAge strongly predicts lifespan and healthspan. *Aging (Albany NY)*. 2019;11(2):303-327.
- **DOI.** https://doi.org/10.18632/aging.101684
- **PubMed.** https://pubmed.ncbi.nlm.nih.gov/30669119/
- **Predicts.** Mortality-risk age (years) from DNAm surrogates of plasma proteins + smoking pack-years (+ age, sex).
- **Original evaluation.** Large-scale validation for **time-to-death**, coronary heart disease, cancer, fatty liver / visceral fat, comorbidity count; lifestyle correlates.
- **Our data.** No mortality/CHD follow-up. Feasible: AgeAccelGrim vs disease; smoking status on **GSE42861** (no pack-years gold standard).

#### `grimage2` (+ `grimage2*` components) — GrimAge version 2 (2022)

- **Citation.** Lu AT, Binder AM, Zhang J, et al. DNA methylation GrimAge version 2. *Aging (Albany NY)*. 2022;14(23):9484-9549.
- **DOI.** https://doi.org/10.18632/aging.204434
- **PubMed.** https://pubmed.ncbi.nlm.nih.gov/36516495/
- **Predicts.** Updated mortality-risk age; adds DNAm logCRP and DNAm logA1C among surrogates. Components are the DNAm protein/smoking estimators used inside the composite.
- **Original evaluation.** **13,399 blood samples across nine study cohorts**; mortality across ancestries; CHD, FEV1, fatty liver; evidence in younger individuals and saliva for metabolic syndrome markers.
- **Our data.** Same limitation as GrimAge: phenotype/association analyses only, not mortality meta-analysis. Component clocks share this paper (no separate refs).

#### `pcgrimage` — PC GrimAge (2022)

- **Citation.** Higgins-Chen AT, et al. A computational solution for bolstering reliability of epigenetic clocks: implications for clinical trials and longitudinal tracking. *Nature Aging*. 2022;2:644-661.
- **DOI.** https://doi.org/10.1038/s43587-022-00248-2
- **Journal page.** https://www.nature.com/articles/s43587-022-00248-2
- **Predicts.** Principal-component version of GrimAge (more reliable / less technical noise); age and sex are inputs.
- **Original evaluation.** Technical-replicate reliability (ICC) for original vs PC clocks; mortality associations still discussed in cohort settings (e.g. FHS); methods used datasets including **GSE40279** and **GSE55763**.
- **Our data.** Can compare PCGrimAge vs GrimAge and run phenotype associations. **Cannot** reproduce replicate-ICC reliability without technical duplicates. Standardizing **GSE55763** would help age/reliability-adjacent analyses used in that paper’s ecosystem.

#### `dunedinpace` — DunedinPACE (2022)

- **Citation.** Belsky DW, Caspi A, Corcoran DL, et al. DunedinPACE, a DNA methylation biomarker of the pace of aging. *eLife*. 2022;11:e73420.
- **DOI.** https://doi.org/10.7554/eLife.73420
- **PubMed.** https://pubmed.ncbi.nlm.nih.gov/35029144/
- **Project page.** https://moffittcaspi.trinity.duke.edu/dunedinpace
- **Predicts.** Pace of aging (~ biological years per chronological year; ~1.0 is “normal” midlife), not calendar age.
- **Original evaluation.** Trained from Dunedin Study multi-wave organ-system Pace of Aging into a single-timepoint DNAm blood test; validated in **five additional datasets** for morbidity, disability, and mortality; incremental prediction beyond GrimAge.
- **Our data.** Can associate DunedinPACE with disease / BP / smoking. **Cannot** replicate longitudinal organ decline or mortality validation. Output interpretation differs from age-in-years clocks.

---

## 4. Suggested evaluation matrix (what is defensible)

| Analysis | Clocks | Preferred GSEs | Independence notes |
|----------|--------|----------------|--------------------|
| Age MAE / correlation | horvath2013, hannum, skinandblood, altumage | GSE84727, GSE111629, GSE157131, GSE197674; + GSE87571, GSE55763 once standardized | Flag GSE40279/GSE42861 for Horvath; **exclude GSE40279 for Hannum independence** |
| Pediatric age accuracy | wu (± horvath2013 baseline) | GSE27097 (and young subset of GSE197674 if desired) | Adult PASS sets are out-of-domain for Wu |
| AgeAccel ~ disease | dnamphenoage, grimage, grimage2, pcgrimage, dunedinpace, (+ Gen-1) | GSE42861 (RA + smoking), GSE84727 (SCZ), GSE111629 (PD), GSE197674 (cancer survivors) | Valid association study; **not** paper mortality endpoints |
| Continuous risk | same Gen-2 / pace clocks | GSE157131 (SBP/DBP) | No disease label |
| GrimAge vs PCGrimAge agreement | grimage, pcgrimage | any adult blood set with age+sex | Reliability ICC needs replicates (missing) |

---

## 5. How to cite when writing results

Use the primary papers in Section 3 for each clock. For implementation, also cite pyaging (clock weights/metadata as used in this repo’s `data/clocks/` cache).

When reporting performance:

1. State whether the GSE was **independent**, **overlapping train/test**, or **out of domain** (see Sections 2–3).
2. Do not describe disease associations as “replicating GrimAge/PhenoAge mortality validation.”
3. For Hannum on GSE40279, label results as **same-cohort / non-independent**.

---

## 6. Reference list (APA-style)

1. Belsky, D. W., Caspi, A., Corcoran, D. L., Sugden, K., Poulton, R., Arseneault, L., … Moffitt, T. E. (2022). DunedinPACE, a DNA methylation biomarker of the pace of aging. *eLife, 11*, e73420. https://doi.org/10.7554/eLife.73420
2. de Lima Camillo, L. P., Lapierre, L. R., & Singh, R. (2022). A pan-tissue DNA-methylation epigenetic clock based on deep learning. *npj Aging, 8*, 4. https://doi.org/10.1038/s41514-022-00085-y
3. Hannum, G., Guinney, J., Zhao, L., Zhang, L., Hughes, G., Sadda, S., … Zhang, K. (2013). Genome-wide methylation profiles reveal quantitative views of human aging rates. *Molecular Cell, 49*(2), 359–367. https://doi.org/10.1016/j.molcel.2012.10.016
4. Higgins-Chen, A. T., et al. (2022). A computational solution for bolstering reliability of epigenetic clocks: Implications for clinical trials and longitudinal tracking. *Nature Aging, 2*, 644–661. https://doi.org/10.1038/s43587-022-00248-2
5. Horvath, S. (2013). DNA methylation age of human tissues and cell types. *Genome Biology, 14*, R115. https://doi.org/10.1186/gb-2013-14-10-r115
6. Horvath, S., Oshima, J., Martin, G. M., Lu, A. T., Quach, A., Cohen, H., … Raj, K. (2018). Epigenetic clock for skin and blood cells applied to Hutchinson Gilford Progeria Syndrome and ex vivo studies. *Aging (Albany NY), 10*(7), 1758–1775. https://doi.org/10.18632/aging.101508
7. Levine, M. E., Lu, A. T., Quach, A., Chen, B. H., Assimes, T. L., Bandinelli, S., … Horvath, S. (2018). An epigenetic biomarker of aging for lifespan and healthspan. *Aging (Albany NY), 10*(4), 573–591. https://doi.org/10.18632/aging.101414
8. Lu, A. T., Quach, A., Wilson, J. G., Reiner, A. P., Aviv, A., Raj, K., … Horvath, S. (2019). DNA methylation GrimAge strongly predicts lifespan and healthspan. *Aging (Albany NY), 11*(2), 303–327. https://doi.org/10.18632/aging.101684
9. Lu, A. T., Binder, A. M., Zhang, J., Yan, Q., Reiner, A. P., Cox, S. R., … Horvath, S. (2022). DNA methylation GrimAge version 2. *Aging (Albany NY), 14*(23), 9484–9549. https://doi.org/10.18632/aging.204434
10. Wu, X., Chen, W., Lin, F., Huang, Q., Zhong, J., Gao, H., Song, Y., & Liang, H. (2019). DNA methylation profile is a quantitative measure of biological aging in children. *Aging (Albany NY), 11*(22), 10031–10051. https://doi.org/10.18632/aging.102399

### Dataset accessions (GEO)

- GSE27097 — https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE27097
- GSE40279 — https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE40279
- GSE41037 — https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE41037
- GSE42861 — https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE42861
- GSE84727 — https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE84727
- GSE111629 — https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE111629
- GSE157131 — https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE157131
- GSE197674 — https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE197674
- GSE87571 — https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE87571
- GSE55763 — https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE55763

---

## 7. Sources used to assemble this note

- Project files: `03_clocks/download_clocks.py`, `shared/paths.py`, `data/selection/selection_cache.json`, `data/02_standardized/*/std_meta.csv`, pyaging `all_clock_metadata.pt` under `data/clocks/`.
- Primary literature pages linked above (PubMed / journal / PMC / DOI).
- Secondary confirmations of GSE overlap with Horvath train/test (e.g. Nature Aging extended-data discussion noting GSE40279 and GSE42861 in Horvath’s original train/test).

*Last updated: 2026-12-07.*

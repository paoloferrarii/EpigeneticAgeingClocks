# This week (Barry)

Not mortality. Not FHS. Three jobs, then disease if time.

---

## A. Show our clocks match the authors

- Pick 1–2 clocks first: `horvath2013`, `hannum` (maybe `dnamphenoage`)
- Run them on a dataset where author ages exist
  - Hannum → **GSE40279**
  - Horvath → same GSE, or official calculator / published coeffs
- Plot **our age vs author age** (not just vs real age)
- Report MAE and correlation
- Only after that works: run the same clock on other GSEs

“Correct” = same numbers as the author tool. Not “predicts death.”

---

## B. Missing CpGs — be honest

Our code currently fills missing CpGs with the **median**. Barry does not want that as the default.

For each clock × GSE:

- How many clock CpGs are missing? (%)
- Which ones? (list them)
- Decide:
  - almost none missing → OK to predict
  - some missing → predict, but also test with/without fill
  - lots missing → do **not** use that clock on that dataset

If you fill anything:

- say what you did
- prefer something justified (e.g. KNN in that dataset), not silent global median

No author ages for a GSE? Then trust rests on:

- enough CpGs present
- clock matched gold on the reference set
- ages look sane vs chronological age

---

## C. Paper angle — pick 1 (maybe 2)

One clear problem with evidence. Prefer:

1. **Missing-CpG handling**  
   Papers often fill or ignore missing sites without saying so.  
   Show: same clock, different fill rules → different ages / AgeAccel / MAE.

Optional second:

2. **Leakage**  
   e.g. Hannum “validated” on GSE40279 (its own cohort) looks great; held-out GSEs look worse.

Skip the rest for now (wrong population, mixing clock meanings).

---

## D. Disease — only after A–C

One dataset:

- **GSE42861** — RA (+ smoking), or
- **GSE111629** — Parkinson’s

Model: AgeAccel ~ disease, control for age (± sex, smoking).

Say: association under a checked pipeline. Not “we found GrimAge mortality.”

---

## Done when

- [ ] ≥1 clock matches gold on ≥1 reference dataset
- [ ] same clock on 2–3 other GSEs + missing-CpG table
- [ ] written rule for missing data (no blind median)
- [ ] short note: problem → what papers do → what we do → what changes
- [ ] (optional) one disease analysis

Mortality = later. Not this week.

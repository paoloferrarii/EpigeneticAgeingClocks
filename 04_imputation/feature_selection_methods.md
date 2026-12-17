# Ranking of the CpGs

Four rankings, one per family of methods, written by `feature_selection/run_rankings.py`. A panel
is the first *K* CpGs of a ranking (*K* = 25k, 50k, 100k). Only the train split is used, and no
information about the clocks.

**Candidates.** 324,071 of the 485,505 CpGs: missing values ≤ 20 %, standard deviation ≥ 0.01,
probe not flagged as unreliable. The others go to the bottom of every ranking.

**Depth.** Every method follows one rule down to 100,000 CpGs, the largest panel.

**SVD.** Clustering and SVD/QR use the rank-1,000 SVD of the train matrix (CpGs centred, norm 1):
*X* ≈ *U* diag(*s*) *V*ᵀ, one row of *V* per CpG.

| Ranking | File | Rule |
|---|---|---|
| `variance_na20` | `variance.py` | highest variance |
| `mi_mrmr_diff_lam2.0` | `mutual_info.py` | highest relevance − 2 · redundancy |
| `cluster_hybrid_complete` | `clustering.py` | one representative per cluster of correlated CpGs |
| `svd_qr` | `svd_qr.py` | pivoted QR on the rows of *V* |

## Mutual information (mRMR)

- **Relevance:** mean mutual information with 5,000 reference CpGs, stratified by chromosome, CpG
  density and variance. Values are cut into 8 quantile bins on 5,000 train samples, with the
  Miller-Madow correction for the finite sample.
- **Redundancy:** mean mutual information with the CpGs already selected. A Gaussian copula makes
  it fast: MI = −0.5 log(1 − *r*²), with *r* the correlation of the normal scores.
- CpGs are selected one at a time among the 150,000 most relevant candidates.

## Clustering

1. K-means on the first 256 SVD coordinates gives about 400 macro-clusters of at most 4,000 CpGs.
   Two CpGs with correlation *r* and −*r* count as equally similar.
2. Inside each macro-cluster, hierarchical clustering with complete linkage and distance 1 − |*r*|.
   One cut height for all the trees gives 100,000 clusters in total.
3. The representative of a cluster is the CpG *c* that maximises
   (1 − na<sub>c</sub>) · ∑<sub>i</sub> *r*<sub>ci</sub>² σ<sub>i</sub>², and the representatives are
   ranked by ∑<sub>i</sub> *r*<sub>ci</sub>² σ<sub>i</sub>², the variance they explain in their cluster.

## SVD/QR

Pivoted QR selects the CpG whose row of *V* is the longest, removes its direction from all the
others and repeats. After 1,000 picks no direction is left, so it starts again on the CpGs not
selected yet, until 100,000 are selected.

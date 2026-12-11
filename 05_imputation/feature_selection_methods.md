# CpG Feature Selection Methods

Summary of the 16 ranking methods evaluated in `feature_selection_evaluation.ipynb`.

**Setup:** Standardized training matrix *X* of size *n* × *p* (*n* = 10,075 samples, *p* = 324,071 candidate CpGs with missing rate na<sub>j</sub> ≤ 0.20 and standard deviation σ<sub>j</sub> ≥ 0.01; only **variance** skips the missingness filter). Truncated rank-*r* SVD (*r* = 1,000): *X* ≈ *U* diag(*s*) *V*<sup>T</sup>, where *V* has size *p* × *r* and *s* holds the singular values. Filtered-out probes are appended at the bottom.

## 1. Clustering

Partitions candidates into ~50,000 clusters and picks one representative per cluster.

- **SVD embedding + antipodal spherical k-means:** Embeds each CpG in 256-D using its top-256 SVD coordinates, then clusters normalized vectors by |cos θ| into 400 macro-clusters (capped at 4,000 probes each). Using |cos θ| groups positively and negatively correlated probes together.
- **Hierarchical linkage + global τ:** Inside each macro-cluster, builds a dendrogram with distance *d*<sub>ij</sub> = 1 − |*r*<sub>ij</sub>|: **complete linkage** uses the maximum pairwise distance between clusters (compact clusters); **average linkage** uses the mean pairwise distance (looser clusters). Binary search finds one global cut height τ giving ~50,000 clusters total.
- **Representative and tail ordering:** Each cluster *C* picks the representative *c* ∈ *C* maximizing (1 − na<sub>c</sub>) · (∑<sub>i ∈ C</sub> *r*<sub>ci</sub><sup>2</sup> σ<sub>i</sub><sup>2</sup>) / (∑<sub>i ∈ C</sub> σ<sub>i</sub><sup>2</sup>), ranked by ∑<sub>i ∈ C</sub> *r*<sub>ci</sub><sup>2</sup> σ<sub>i</sub><sup>2</sup>. Leftover members follow, ranked by (1 − na<sub>i</sub>) σ<sub>i</sub><sup>2</sup> (1 − *r*<sub>ci</sub><sup>2</sup>).
- **Variants:** **cluster_hybrid_complete** (SVD macro-clusters + complete linkage), **cluster_hybrid** (SVD macro-clusters + average linkage), **cluster_genomic** (contiguous chromosome windows of 2,000 to 3,000 probes + average linkage).

## 2. SVD

- **svd_leverage_a0:** Unweighted leverage ∑<sub>k=1..r</sub> *V*<sub>jk</sub><sup>2</sup> (favors diverse subspace directions).
- **svd_leverage_a1:** Singular-value-weighted leverage ∑<sub>k=1..r</sub> (*s*<sub>k</sub> *V*<sub>jk</sub>)<sup>2</sup> (concentrates on top global variance modes; higher redundancy).
- **svd_qr** / **svd_qr_weighted:** **Deflated pivoted QR** on *V* or *V* diag(*s*) for the first 50,000 picks. Each step selects the largest-norm remaining probe and projects out its direction (deflation) so subsequent picks are linearly independent. Remainder ranked by **svd_leverage_a1**.

## 3. Mutual Information

- **Quantile-binned MI + Miller-Madow:** Discretizes each CpG into equal-frequency bins on 5,000 training samples and subtracts (*B* − 1) / (2*N*) to correct finite-sample upward bias.
- **Gaussian copula redundancy + batched mRMR:** Maps empirical ranks to standard normal scores so MI(*i*, *j*) = −0.5 log(1 − *r*<sub>ij</sub><sup>2</sup>), enabling fast matrix-based redundancy updates across batches of picks.
- **Variants:** **mi_relevance** (mean binned MI with stratified anchors, no redundancy penalty), **mi_mrmr** (λ = 1.0), **mi_mrmr_diff_lam0.5** (λ = 0.5), **mi_mrmr_diff_lam2.0** (λ = 2.0) maximizing rel<sub>j</sub> − λ · red<sub>j</sub>, and **mi_mrmr_quot** maximizing rel<sub>j</sub> / (red<sub>j</sub> + ε).

## 4. Baselines

- **variance** / **variance_na20:** Training variance σ<sub>j</sub><sup>2</sup> (without / with na<sub>j</sub> ≤ 0.20).
- **mean_r2:** Mean squared correlation (1/*p*) ∑<sub>i</sub> *r*<sub>ji</sub><sup>2</sup> across candidates.
- **mean_abs_r:** Mean absolute pairwise-complete correlation (1/|*A*|) ∑<sub>a ∈ A</sub> |*r*<sub>ja</sub>| with stratified anchors.

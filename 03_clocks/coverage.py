"""Coverage of each clock's CpGs in each standardized dataset.

For every dataset in data/02_standardized and every clock in clock_features.csv,
counts how many of the clock's CpGs are rows of the dataset's CpG matrix. That
matrix is the output of standardize_cpg.py, which drops CpGs present in fewer
than 90% of the samples, so a CpG can be missing because the array does not
have it or because of that filter. pyaging fills missing CpGs with reference
values: the lower the coverage, the more a prediction rests on those values.

Writes to the output folder:
    datasets.csv   gse, n_cpg, n_samples
    coverage.csv   clock, gse, n_cpg (CpGs of the clock), n_present, coverage (0-1)

Loading the pickles needs memory (GSE197674 alone needs ~32G): run it on a
compute node with -m 32G.

    python 03_clocks/coverage.py --out-dir ~/epiclock_test/03_clocks   # test
    python 03_clocks/coverage.py                                       # data/03_clocks
"""
import argparse
import pickle
from pathlib import Path

import pandas as pd

DATA_DIR = Path("/work/scitas-share/FellayMultiOmic/CS433/ML4Science_Barry/data")
STD_DIR = DATA_DIR / "02_standardized"
FEATURES_CSV = DATA_DIR / "clocks" / "clock_features.csv"
OUT_DIR = DATA_DIR / "03_clocks"
COVARIATES = ["age", "female"]  # clock inputs that are not CpGs


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("gse", nargs="*", help="datasets (default: every folder of 02_standardized with a methylation.pkl)")
    parser.add_argument("--out-dir", type=Path, default=OUT_DIR, help=f"output folder (default: {OUT_DIR})")
    args = parser.parse_args()

    gses = args.gse or sorted(p.parent.name for p in STD_DIR.glob("*/methylation.pkl"))
    feats = pd.read_csv(FEATURES_CSV)
    feats = feats[~feats["feature"].isin(COVARIATES)]

    datasets, coverage = [], []
    for gse in gses:
        with open(STD_DIR / gse / "methylation.pkl", "rb") as f:
            cpg = pickle.load(f)["CpG"]
        datasets.append({"gse": gse, "n_cpg": cpg.shape[0], "n_samples": cpg.shape[1]})
        present = set(cpg.index)
        del cpg
        for clock, g in feats.groupby("clock", sort=False):
            n_present = int(g["feature"].isin(present).sum())
            coverage.append({"clock": clock, "gse": gse, "n_cpg": len(g),
                             "n_present": n_present, "coverage": n_present / len(g)})
        print(f"{gse}: {datasets[-1]['n_cpg']} CpG x {datasets[-1]['n_samples']} samples", flush=True)

    out = args.out_dir.expanduser()
    out.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(datasets).to_csv(out / "datasets.csv", index=False)
    cov = pd.DataFrame(coverage)
    cov.to_csv(out / "coverage.csv", index=False)
    print(f"written: {out / 'datasets.csv'}, {out / 'coverage.csv'}\n")

    table = cov.pivot(index="clock", columns="gse", values="coverage").mul(100).round(1)
    print("coverage (%):")
    print(table.reindex(feats["clock"].unique()).to_string())


if __name__ == "__main__":
    main()

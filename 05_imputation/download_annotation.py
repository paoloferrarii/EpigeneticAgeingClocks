#!/usr/bin/env python3
"""Download the Illumina array annotations and build the CpG table used by the imputation model.

Source: Zhou et al., InfiniumAnnotation (github.com/zhou-lab/InfiniumAnnotationV1):
  HM450.hg19.manifest   probe positions on hg19 (the 450K universe)
  EPIC.hg19.manifest    which 450K probes exist on EPIC (panel diagnostics)
  HM27.hg19.manifest    which 450K probes exist on 27K  (panel diagnostics)
  HM450.hg38.mask       recommended probe mask (M_general: SNPs, cross-hybridization, ...)

Output: config.ANNOT_TABLE, one row per CpG of the universe, sorted by chromosome and position:
  probe, chrom, chrom_idx (1-22, X=23, Y=24), pos, on_epic, on_27k, mask_general,
  dens_500, dens_2k, dens_10k  (other array CpGs within +-500 bp / 2 kb / 10 kb)

The universe is every 450K cg/ch probe with a hg19 position on chr1-22, X, Y.

Usage (needs internet: compute node, not the login node):
    python 05_imputation/download_annotation.py
"""
from __future__ import annotations

import sys
import urllib.request
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from config import ANNOT_DIR, ANNOT_TABLE  # noqa: E402

BASE = "https://github.com/zhou-lab/InfiniumAnnotationV1/raw/main/Anno"
FILES = {
    "HM450.hg19.manifest.tsv.gz": f"{BASE}/HM450/HM450.hg19.manifest.tsv.gz",
    "EPIC.hg19.manifest.tsv.gz": f"{BASE}/EPIC/EPIC.hg19.manifest.tsv.gz",
    "HM27.hg19.manifest.tsv.gz": f"{BASE}/HM27/HM27.hg19.manifest.tsv.gz",
    "HM450.hg38.mask.tsv.gz": f"{BASE}/HM450/HM450.hg38.mask.tsv.gz",
}
CHROMS = [f"chr{i}" for i in range(1, 23)] + ["chrX", "chrY"]
WINDOWS = {"dens_500": 500, "dens_2k": 2_000, "dens_10k": 10_000}


def download(raw_dir: Path) -> None:
    raw_dir.mkdir(parents=True, exist_ok=True)
    for name, url in FILES.items():
        path = raw_dir / name
        if path.exists():
            print(f"  have {name}")
            continue
        print(f"  downloading {name}")
        tmp = path.with_name(name + ".tmp")
        urllib.request.urlretrieve(url, tmp)
        tmp.replace(path)


def density(pos: np.ndarray, window: int) -> np.ndarray:
    """Number of other probes within +-window bp (pos sorted, one chromosome)."""
    lo = np.searchsorted(pos, pos - window, side="left")
    hi = np.searchsorted(pos, pos + window, side="right")
    return (hi - lo - 1).astype(np.int32)


def build_table(raw_dir: Path) -> pd.DataFrame:
    man = pd.read_csv(raw_dir / "HM450.hg19.manifest.tsv.gz", sep="\t",
                      usecols=["CpG_chrm", "CpG_beg", "Probe_ID"], low_memory=False)
    n_all = len(man)
    man = man[man["Probe_ID"].str.startswith(("cg", "ch"))]
    man = man[man["CpG_chrm"].isin(CHROMS) & man["CpG_beg"].notna()]
    print(f"  450K manifest: {n_all} probes, {len(man)} cg/ch with a position on chr1-22/X/Y")

    tab = pd.DataFrame({
        "probe": man["Probe_ID"].to_numpy(),
        "chrom": man["CpG_chrm"].to_numpy(),
        "chrom_idx": man["CpG_chrm"].map({c: i + 1 for i, c in enumerate(CHROMS)}).to_numpy(),
        "pos": man["CpG_beg"].astype(np.int64).to_numpy(),
    })
    tab = tab.drop_duplicates("probe").sort_values(["chrom_idx", "pos", "probe"])
    tab = tab.reset_index(drop=True)

    epic = pd.read_csv(raw_dir / "EPIC.hg19.manifest.tsv.gz", sep="\t", usecols=["Probe_ID"])
    hm27 = pd.read_csv(raw_dir / "HM27.hg19.manifest.tsv.gz", sep="\t", usecols=["probeID"])
    mask = pd.read_csv(raw_dir / "HM450.hg38.mask.tsv.gz", sep="\t",
                       usecols=["Probe_ID", "M_general"])
    masked = set(mask.loc[mask["M_general"].astype(str).str.upper() == "TRUE", "Probe_ID"])

    tab["on_epic"] = tab["probe"].isin(set(epic["Probe_ID"]))
    tab["on_27k"] = tab["probe"].isin(set(hm27["probeID"]))
    tab["mask_general"] = tab["probe"].isin(masked)

    for col, window in WINDOWS.items():
        tab[col] = 0
        for _, idx in tab.groupby("chrom_idx").indices.items():
            tab.loc[tab.index[idx], col] = density(tab["pos"].to_numpy()[idx], window)

    print(f"  universe: {len(tab)} CpGs | on EPIC {tab['on_epic'].sum()} | "
          f"on 27K {tab['on_27k'].sum()} | masked {tab['mask_general'].sum()}")
    return tab


def main() -> None:
    raw_dir = ANNOT_DIR / "raw"
    download(raw_dir)
    tab = build_table(raw_dir)
    tmp = ANNOT_TABLE.with_name(ANNOT_TABLE.name + ".tmp")
    tab.to_csv(tmp, sep="\t", index=False, compression="gzip")
    tmp.replace(ANNOT_TABLE)
    print("wrote", ANNOT_TABLE)


if __name__ == "__main__":
    main()

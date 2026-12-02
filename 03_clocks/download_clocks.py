"""Download the project's pyaging clocks and record the features each one uses.

CLOCKS below is the full list of clocks used by the project. With no arguments
the script downloads all of them and rewrites clock_features.csv, so data/clocks
can be rebuilt with one command. To add a clock, add it to CLOCKS first, then
run the script with its name.

pyaging ignores its `dir` argument: clocks go to the Hugging Face cache, so set
HF_HUB_CACHE to the target folder and unset HF_HUB_OFFLINE. Needs internet: run
it on a compute node, not on the login node.

    export HF_HUB_CACHE=/work/scitas-share/FellayMultiOmic/CS433/ML4Science_Barry/data/clocks
    unset HF_HUB_OFFLINE
    umask 002                                   # new files writable by the team
    python 03_clocks/download_clocks.py         # all clocks
    python 03_clocks/download_clocks.py wu      # only the clocks named

The features CSV (columns clock, feature; default $HF_HUB_CACHE/clock_features.csv)
keeps the rows of the clocks not named. A clock already in the cache is
downloaded again only if its Hugging Face copy changed; the log prints the
Hugging Face commit of each clock, so two runs can be compared.
"""
import argparse
import os
import sys
from pathlib import Path

import pandas as pd
import pyaging as pya

CLOCKS = [
    # required by the project
    "horvath2013", "hannum", "dnamphenoage", "grimage2", "dunedinpace",
    # GrimAge2 components (its intermediate predictions)
    "grimage2adm", "grimage2b2m", "grimage2cystatinc", "grimage2gdf15", "grimage2leptin",
    "grimage2loga1c", "grimage2logcrp", "grimage2packyrs", "grimage2pai1", "grimage2timp1",
    # optional, added 2026-12-02
    "wu", "skinandblood", "altumage", "grimage", "pcgrimage",
]


def hf_commit(cache, name):
    """Hugging Face commit of the clock in the cache ('?' if pyaging used its fallback repo)."""
    ref = Path(cache) / f"models--pyaging--{name}" / "refs" / "main"
    return ref.read_text().strip()[:12] if ref.exists() else "?"


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("clocks", nargs="*", default=CLOCKS, help="clocks to download (default: all of CLOCKS)")
    parser.add_argument("--features", type=Path, help="clock,feature CSV to update (default: $HF_HUB_CACHE/clock_features.csv)")
    args = parser.parse_args()

    cache = os.environ.get("HF_HUB_CACHE")
    if not cache:
        sys.exit("HF_HUB_CACHE is not set: the clocks would go to ~/.cache/huggingface")
    if os.environ.get("HF_HUB_OFFLINE", "").lower() in ("1", "true", "yes"):
        sys.exit("HF_HUB_OFFLINE is set: run `unset HF_HUB_OFFLINE` to download")
    names = [c.lower() for c in args.clocks]
    unknown = [c for c in names if c not in CLOCKS]
    if unknown:
        sys.exit(f"not in CLOCKS: {' '.join(unknown)}. Add them to the list first, so that a full run downloads them too")
    features_csv = args.features or Path(cache) / "clock_features.csv"
    print(f"pyaging {pya.__version__}, cache: {cache}")

    frames, failed = [], []
    for name in names:
        try:
            clock = pya.pred.load_clock(name, verbose=False)
        except Exception as exc:  # report every clock, then fail at the end
            print(f"  {name}: FAILED ({type(exc).__name__}: {exc})")
            failed.append(name)
            continue
        features = list(clock.features)
        print(f"  {name}: {len(features)} features ({clock.metadata.get('year')}, "
              f"{clock.metadata.get('doi')}), Hugging Face commit {hf_commit(cache, name)}")
        frames.append(pd.DataFrame({"clock": name, "feature": features}))
        del clock

    if frames:
        new = pd.concat(frames, ignore_index=True)
        if features_csv.exists():
            old = pd.read_csv(features_csv)
            new = pd.concat([old[~old["clock"].isin(new["clock"])], new], ignore_index=True)
        order = {c: i for i, c in enumerate(CLOCKS)}  # same row order whichever clocks were run
        new = new.sort_values("clock", key=lambda s: s.map(order), kind="stable")
        tmp = features_csv.with_name(features_csv.name + ".tmp")
        new.to_csv(tmp, index=False)
        tmp.replace(features_csv)  # atomic: readers never see a half-written file
        print(f"{features_csv}: {new['clock'].nunique()} clocks, {len(new)} rows")

    if failed:
        sys.exit(f"failed: {' '.join(failed)}")


if __name__ == "__main__":
    main()

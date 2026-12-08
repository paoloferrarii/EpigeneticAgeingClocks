#!/usr/bin/env python3
"""Download the EWAS Data Hub bundles that contain the blood samples (450K, GMQN-normalized).

Bundles (ftp://download.big.ac.cn/ewas/datahub/download/), chosen because together they hold
~13K of the ~14.7K blood samples of all bundles:
    disease_methylation_v1.zip            20.1 GB
    age_methylation_v1.zip                11.7 GB
    blood_methylation_v1.zip               4.9 GB
    ancestry_category_methylation_v1.zip   2.0 GB
plus the matching sample_<name>_methylation_v1.zip (sample information, a few hundred KB).

The server gives ~70-90 KB/s per connection, so each file is downloaded in byte ranges
(chunks) over many parallel connections (curl). Chunks are kept in <out>/parts/ until the
file is complete, so the script can be stopped and restarted: finished chunks are skipped,
partial chunks continue where they stopped. A finished file is checked (size, zip directory)
and its chunks are deleted. The zips are not extracted (build step reads them directly).

Usage:
    python 05_imputation/download_ewas.py                      # all bundles, 32 connections
    python 05_imputation/download_ewas.py --workers 48
    python 05_imputation/download_ewas.py --bundles blood      # one bundle only
"""
from __future__ import annotations

import argparse
import re
import subprocess
import sys
import time
import zipfile
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from config import EWAS_DIR  # noqa: E402

BASE = "ftp://download.big.ac.cn/ewas/datahub/download/"
BUNDLES = ["disease", "age", "blood", "ancestry_category"]
CHUNK = 64 * 2**20          # bytes per range request
RETRIES = 20


def parse_args():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--out", type=Path, default=EWAS_DIR)
    p.add_argument("--bundles", nargs="+", default=BUNDLES, choices=BUNDLES)
    p.add_argument("--workers", type=int, default=32, help="parallel connections")
    return p.parse_args()


def remote_size(url: str) -> int:
    for attempt in range(RETRIES):
        r = subprocess.run(["curl", "-sI", "--max-time", "120", url], capture_output=True, text=True)
        m = re.search(r"Content-Length:\s*(\d+)", r.stdout, re.I)
        if m:
            return int(m.group(1))
        time.sleep(min(60, 5 * (attempt + 1)))
    raise RuntimeError(f"cannot get the size of {url}")


def fetch_chunk(url: str, part: Path, start: int, end: int) -> int:
    """Download bytes [start, end] into part (appending to what is already there)."""
    length = end - start + 1
    for attempt in range(RETRIES):
        have = part.stat().st_size if part.exists() else 0
        if have == length:
            return length
        if have > length:                       # corrupted part: start again
            part.unlink()
            have = 0
        with open(part, "ab") as f:
            subprocess.run(["curl", "-s", "--max-time", "3600",
                            "--speed-limit", "1000", "--speed-time", "120",   # stalled -> retry
                            "-r", f"{start + have}-{end}", url], stdout=f)
        if part.stat().st_size >= length:
            if part.stat().st_size > length:    # server ignored the range end: trim
                with open(part, "r+b") as f:
                    f.truncate(length)
            return length
        time.sleep(min(60, 2 * (attempt + 1)))
    raise RuntimeError(f"chunk {part.name} failed after {RETRIES} attempts")


def download(name: str, out: Path, workers: int):
    dest = out / name
    url = BASE + name
    size = remote_size(url)
    if dest.exists() and dest.stat().st_size == size:
        print(f"{name}: already complete ({size / 2**30:.2f} GB)", flush=True)
        return
    parts_dir = out / "parts" / name
    parts_dir.mkdir(parents=True, exist_ok=True)
    ranges = [(i, s, min(s + CHUNK, size) - 1) for i, s in enumerate(range(0, size, CHUNK))]
    print(f"{name}: {size / 2**30:.2f} GB in {len(ranges)} chunks, {workers} connections", flush=True)

    t0, done = time.time(), 0
    with ThreadPoolExecutor(workers) as pool:
        futs = [pool.submit(fetch_chunk, url, parts_dir / f"{i:05d}", s, e) for i, s, e in ranges]
        for k, fut in enumerate(as_completed(futs), 1):
            done += fut.result()
            if k % 10 == 0 or k == len(futs):
                rate = done / max(time.time() - t0, 1) / 2**20
                print(f"  {name}: {k}/{len(futs)} chunks, {done / 2**30:.2f} GB, "
                      f"{rate:.1f} MB/s (incl. resumed chunks)", flush=True)

    tmp = dest.with_suffix(".tmp")
    with open(tmp, "wb") as f:
        for i, _, _ in ranges:
            f.write((parts_dir / f"{i:05d}").read_bytes())
    if tmp.stat().st_size != size:
        raise RuntimeError(f"{name}: size {tmp.stat().st_size} != {size}")
    with zipfile.ZipFile(tmp) as z:             # central directory readable = file complete
        print(f"  {name}: zip ok, {len(z.namelist())} members: {z.namelist()[:5]}", flush=True)
    tmp.rename(dest)
    for i, _, _ in ranges:
        (parts_dir / f"{i:05d}").unlink()
    parts_dir.rmdir()
    print(f"{name}: done", flush=True)


def main():
    args = parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    # sample information first (small), then the data bundles, smallest first
    for b in args.bundles:
        download(f"sample_{b}_methylation_v1.zip", args.out, workers=1)
    for b in sorted(args.bundles, key=lambda b: BUNDLES.index(b), reverse=True):
        download(f"{b}_methylation_v1.zip", args.out, args.workers)
    print("all done:", sorted(p.name for p in args.out.glob("*.zip")))


if __name__ == "__main__":
    main()

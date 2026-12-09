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
partial chunks continue where they stopped. A chunk that keeps failing over FTP (the server
sometimes never answers a resume request at some offsets) is tried over HTTPS. A finished file is checked (size, zip directory)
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
RETRIES = 20                # for the size request
FTP_TRIES = 3               # failed FTP attempts on a chunk before one HTTPS attempt
MAX_WAIT = 300              # max seconds between attempts on a chunk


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


def curl_error(r: subprocess.CompletedProcess) -> str:
    lines = r.stderr.decode(errors="replace").strip().splitlines()
    return f"curl exit {r.returncode}: {lines[-1] if lines else ''}"


def fetch_ftp(url: str, part: Path, start: int, end: int, length: int) -> str | None:
    """FTP range request, appending to what part already holds. Returns an error or None."""
    have = part.stat().st_size if part.exists() else 0
    if have > length:                           # corrupted part: start again
        part.unlink()
        have = 0
    with open(part, "ab") as f:
        r = subprocess.run(["curl", "-sS", "--max-time", "3600",
                            "--speed-limit", "1000", "--speed-time", "120",   # stalled -> retry
                            "-r", f"{start + have}-{end}", url], stdout=f, stderr=subprocess.PIPE)
    size = part.stat().st_size
    if size > length:                           # server ignored the range end: trim
        with open(part, "r+b") as f:
            f.truncate(length)
    return None if part.stat().st_size == length else curl_error(r)


def fetch_https(url: str, part: Path, start: int, end: int, length: int) -> str | None:
    """Whole chunk over HTTPS (self-signed certificate: -k, redirect: -L) into a temporary
    file; it replaces part only if it has exactly the chunk length (not an HTML error page)."""
    tmp = part.with_suffix(".https")
    tmp.unlink(missing_ok=True)
    r = subprocess.run(["curl", "-k", "-L", "-sS", "--max-time", "3600",
                        "--speed-limit", "1000", "--speed-time", "120",
                        "-r", f"{start}-{end}", "-o", str(tmp), url.replace("ftp://", "https://", 1)],
                       stderr=subprocess.PIPE)
    size = tmp.stat().st_size if tmp.exists() else 0
    if size == length:
        tmp.replace(part)
        return None
    tmp.unlink(missing_ok=True)
    return f"{curl_error(r)}, got {size} bytes"


def fetch_chunk(url: str, part: Path, start: int, end: int) -> int:
    """Download bytes [start, end] into part. The FTP server sometimes never answers a resume
    request (REST) at some offsets: after FTP_TRIES failed FTP attempts the chunk is tried
    over HTTPS. Never gives up: retries with a growing wait (max MAX_WAIT seconds)."""
    length = end - start + 1
    attempt = 0
    while True:
        if part.exists() and part.stat().st_size == length:
            return length
        attempt += 1
        if attempt % (FTP_TRIES + 1) == 0:
            how, err = "https", fetch_https(url, part, start, end, length)
        else:
            how, err = "ftp", fetch_ftp(url, part, start, end, length)
        if err is None:
            return length
        wait = min(MAX_WAIT, 10 * attempt)
        print(f"    chunk {part.name} attempt {attempt} ({how}) failed: {err}; retry in {wait}s",
              flush=True)
        time.sleep(wait)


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

# SCITAS: Izar (GPU, academic / courses)

Login: `ssh <user>@izar.hpc.epfl.ch` 
Project: `/work/scitas-share/FellayMultiOmic/CS433/ML4Science_Barry/`

**Do not run downloads / ComBat / clocks on the login node.**

Izar is for **students / teaching**. There is **no** `academic` partition here (that is Jed-only). Default partition: `gpu`.

## Data download (no GPU needed)

Use QoS `build` (allows 0 GPU):

```bash
cd /work/scitas-share/FellayMultiOmic/CS433/ML4Science_Barry
mkdir -p logs
sbatch scripts/data/01_geo.sbatch
squeue -u "$USER"
```

Script uses: `--partition=gpu --qos=build`

## GPU job (clocks / torch later)

```bash
sbatch --partition=gpu --qos=normal --gres=gpu:1 --time=04:00:00 your_gpu_job.sbatch
```

## Jupyter via VS Code Remote

Jupyter runs on the **compute node**. VS Code Remote stays on the **login** node only to forward the port. Do not run kernels on `izar1`.

`build` ≈ **1 job/user**. If a download `sbatch` is running, wait / `scancel` / use `debug` before `Sinteract -q build`.

### Terminal A: compute (prompt like `USER@i31`, not `izar1`)

```bash
Sinteract -p gpu -q build -c 4 -m 16G -t 02:00:00
cd /work/scitas-share/FellayMultiOmic/CS433/ML4Science_Barry
conda activate MLproject1
jupyter lab --no-browser --ip=127.0.0.1 --port=8888
```

Copy the `token=...` from the log. Leave this running.

### Terminal B: login (`izar1`)

Replace `i31` with your `hostname` from Terminal A. Bind **IPv4** only (plain `-L 1889:...` can fail with `bind [::1]: Cannot assign requested address`):

```bash
ssh -N -L 127.0.0.1:1889:127.0.0.1:8888 i31
```

Leave this running (no prompt = OK).

### VS Code Ports → browser

1. **View → Ports** → **Forward a Port** → `1889`
2. Open in Browser: 
 `http://127.0.0.1:1889/lab?token=<paste-token>`

Optional check on `izar1`: `curl -I --max-time 3 http://127.0.0.1:1889/lab`

Avoid forwarding **8888/8899** on the laptop (Cursor often owns them). `1889` is fine.

## Docs

https://scitas-doc.epfl.ch/user-guide/using-clusters/slurm-qos-partitions/ 
https://scitas-doc.epfl.ch/faq/

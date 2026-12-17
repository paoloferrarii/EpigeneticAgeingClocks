"""Settings shared by the scripts of this folder: data folders and GEO cohorts."""
import os
from pathlib import Path

DATA_DIR = Path(os.environ.get(
    "EPICLOCK_DATA", "/work/scitas-share/FellayMultiOmic/CS433/ML4Science_Barry/data"))
RAW_DIR = DATA_DIR / "01_raw"                    # written by geo_data_download_raw.py
STANDARDIZED_DIR = DATA_DIR / "02_standardized"  # written by standardize_cpg.py and standardize_meta.py
SERIES_MATRIX_NAME = "{gse}_series_matrix.txt.gz"

GSE_LIST = [
    "GSE41037", "GSE40279", "GSE42861", "GSE27097",
    "GSE84727", "GSE111629", "GSE157131", "GSE197674",
]

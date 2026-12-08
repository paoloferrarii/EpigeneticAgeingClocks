#!/usr/bin/env python3
"""
standardize_meta.py

Builds a standardized metadata table for each GSE from the raw GEO metadata (the header of
RAW_DIR/<GSE>/<GSE>_series_matrix.txt.gz, read with standardize_cpg.load_metadata).

The decisions (for each attribute: which raw column, and how its values map to the standard
values) are stored in std_meta_choices.json, next to this script:
  - datasets already in that file are standardized with its decisions, without questions;
  - datasets not in the file (or passed with --ask) are decided interactively. For each
    attribute the script lists the candidate columns (found with the regexes in ATTRIBUTES)
    with a few examples and asks the number of the right one (0 = none). For categorical
    attributes it then lists the original values and the numbered standard values
    (STANDARD_VALUES) and asks one number per original value, in the same order.
    Age in months (column name containing "month") is converted to years.
    The answers are saved in the file.

Every dataset is checked before writing: the chosen columns must exist, every raw value must
have a mapping and every mapped value must be a standard value. Saved in OUT_DIR/<GSE>/
(the pickles are not touched):
    std_meta.csv   one row per sample: ID + the standard attributes
    meta_raw.csv   all raw columns (treatments, batch, ...), for anything not standardized

Usage (on a compute node with Sinteract; it asks questions only when decisions are missing):
    python standardize_meta.py                           # all GSE in GSE_LIST
    python standardize_meta.py GSE27097 GSE157131        # only the given GSE
    python standardize_meta.py GSE27097 --ask            # decide GSE27097 again, interactively
    python standardize_meta.py --out-dir ~/test          # write the tables to another folder
"""
import argparse
import json
import os
import re
import sys
from pathlib import Path

import pandas as pd

from standardize_cpg import OUT_DIR as STD_DIR, RAW_DIR, SERIES_MATRIX_NAME, load_metadata

# --------------------------------------------------------------------------
# CONSTANTS
# --------------------------------------------------------------------------
CHOICES_PATH = Path(__file__).with_name("std_meta_choices.json")   # decisions, kept in git
STD_META_NAME = "std_meta.csv"
RAW_META_NAME = "meta_raw.csv"

GSE_LIST = [
    "GSE41037", "GSE40279", "GSE42861", "GSE27097",
    "GSE84727", "GSE111629", "GSE157131", "GSE197674",
]

N_EXAMPLES = 5   # example values printed for each column

# standard attribute : regexes searched in the column names
ATTRIBUTES = {
    "age":       [r"^age", r"\bage\b"],
    "sex":       [r"sex", r"gender"],
    "disease":   [r"disease", r"diagnos", r"\bdx\b", r"status", r"condition", r"phenotype",
                  r"subject", r"group"],
    "smoking":   [r"smok", r"tobacco"],
    "ethnicity": [r"race", r"ethnic", r"ancestr"],
    "tissue":    [r"tissue", r"cell.?type", r"source"],
    "sbp":       [r"systolic", r"\bsbp\b"],
    "dbp":       [r"diastolic", r"\bdbp\b"],
}

NUMERIC = ["age", "sbp", "dbp"]   # age in years, blood pressure in mmHg

# standard attribute : allowed values (0 at the prompt / null in the file = missing)
STANDARD_VALUES = {
    "sex":       ["male", "female"],
    "disease":   ["control", "schizophrenia", "bipolar disorder", "rheumatoid arthritis",
                  "parkinson", "cancer", "hypertension", "other"],
    "smoking":   ["never", "former", "current", "occasional",
                  "ever"],   # ever = smoker, current vs former not given
    "ethnicity": ["european", "african", "asian", "hispanic", "other"],
    "tissue":    ["whole blood", "pbmc", "leukocytes", "cell line", "other"],
}


# --------------------------------------------------------------------------
# INTERACTIVE DECISIONS
# --------------------------------------------------------------------------
def find_columns(meta: pd.DataFrame, patterns: list) -> list:
    """Columns whose name matches at least one regex (case-insensitive)."""
    return [c for c in meta.columns
            if any(re.search(p, c, re.IGNORECASE) for p in patterns)]


def print_columns(meta: pd.DataFrame, columns: list) -> None:
    """Print the numbered columns with a few example values."""
    for i, col in enumerate(columns, 1):
        examples = meta[col].dropna().unique()[:N_EXAMPLES].tolist()
        print(f"  {i}) {col}: {examples}")


def ask_column(columns: list):
    """Ask for the column number. 0 = none."""
    while True:
        answer = input(f"  Column number [1-{len(columns)}, 0 = none]: ").strip()
        if answer.isdigit() and 0 <= int(answer) <= len(columns):
            return None if answer == "0" else columns[int(answer) - 1]
        print("  Invalid number.")


def ask_values(values: list, standard: list) -> dict:
    """Print original and standard values, ask one number per original value. 0 = missing."""
    print("  Original values (in order):")
    for i, value in enumerate(values, 1):
        print(f"    {i}. {value!r}")
    print("  Standard values:")
    print("    0) missing")
    for i, name in enumerate(standard, 1):
        print(f"    {i}) {name}")
    while True:
        answer = input(f"  Type {len(values)} numbers [0-{len(standard)}] separated by spaces, "
                       "one per original value: ").split()
        if len(answer) != len(values):
            print(f"  Need {len(values)} numbers, you typed {len(answer)}.")
            continue
        if not all(a.isdecimal() and int(a) <= len(standard) for a in answer):
            print("  Invalid number.")
            continue
        mapping = {v: standard[int(a) - 1] if int(a) else None for v, a in zip(values, answer)}
        for value, name in mapping.items():
            print(f"    {value!r} -> {name}")
        if input("  Confirm? [y/n]: ").strip().lower() == "y":
            return mapping


def ask_rule(meta: pd.DataFrame, attr: str, patterns: list):
    """Ask which column holds the attribute and, for categorical ones, how to map its values."""
    print(f"\n[{attr}]")
    columns = find_columns(meta, patterns)
    if not columns:
        print("  no matching column found")
        return None
    print_columns(meta, columns)
    col = ask_column(columns)
    if col is None:
        return None
    if attr in NUMERIC:
        if attr == "age" and re.search(r"month", col, re.IGNORECASE):
            print("  Age in months: it will be converted to years (divided by 12)")
            return {"column": col, "divided_by": 12}
        return {"column": col}
    values = sorted(meta[col].dropna().unique().tolist())
    return {"column": col, "map": ask_values(values, STANDARD_VALUES[attr])}


# --------------------------------------------------------------------------
# APPLYING THE DECISIONS
# --------------------------------------------------------------------------
def apply_rule(meta: pd.DataFrame, attr: str, rule) -> tuple[pd.Series, list]:
    """Apply one decision to the raw metadata. Return the standard values and the errors.

    A decision is null / has no "column" (attribute not available), {"value": v} (same value
    for every sample), {"column": c} or {"column": c, "divided_by": n} (numeric), or
    {"column": c, "map": {raw: standard}} (categorical). A "note" key is only a comment.
    """
    if rule is None or ("column" not in rule and "value" not in rule):
        return pd.Series([None] * len(meta), index=meta.index), []

    if "value" in rule:
        value = rule["value"]
        if attr not in NUMERIC and value not in STANDARD_VALUES[attr]:
            return None, [f"{attr}: {value!r} is not a standard value"]
        return pd.Series([value] * len(meta), index=meta.index), []

    column = rule["column"]
    if column not in meta.columns:
        return None, [f"{attr}: column {column!r} not found"]
    raw = meta[column]

    if attr in NUMERIC:
        numbers = pd.to_numeric(raw, errors="coerce") / rule.get("divided_by", 1)
        not_numeric = raw[numbers.isna() & raw.notna()].unique().tolist()
        if not_numeric:
            print(f"  {attr}: non-numeric values set to missing: {not_numeric}")
        return numbers, []

    mapping = rule.get("map")
    if mapping is None:
        return None, [f"{attr}: categorical attribute needs a 'map'"]
    errors = [f"{attr}: value {v!r} of column {column!r} has no mapping"
              for v in raw.dropna().unique() if v not in mapping]
    errors += [f"{attr}: {v!r} is not a standard value"
               for v in set(mapping.values()) if v is not None and v not in STANDARD_VALUES[attr]]
    return raw.map(mapping), errors


def standardize(meta: pd.DataFrame, rules: dict) -> tuple[pd.DataFrame, list]:
    """Build std_meta (ID + standard attributes) from the decisions of one dataset."""
    errors = [f"unknown attribute {a!r}" for a in rules if a not in ATTRIBUTES]
    std_meta = pd.DataFrame({"ID": meta["ID"]})
    for attr in ATTRIBUTES:
        values, attr_errors = apply_rule(meta, attr, rules.get(attr))
        errors += attr_errors
        if not attr_errors:
            std_meta[attr] = values
    return std_meta, errors


def print_summary(std_meta: pd.DataFrame) -> None:
    """For each attribute: how many values are present and, for categorical ones, the counts."""
    for attr in ATTRIBUTES:
        col = std_meta[attr]
        n = int(col.notna().sum())
        if n == 0:
            detail = ""
        elif attr in NUMERIC:
            detail = f"{col.min():.1f} - {col.max():.1f}"
        else:
            detail = col.value_counts().to_dict()
        print(f"  {attr:10s} {n}/{len(col)} present  {detail}")


# --------------------------------------------------------------------------
# FILES
# --------------------------------------------------------------------------
def write_atomic(path: Path, write) -> None:
    """Write to a .tmp file with write(tmp) and rename it only once it is complete."""
    tmp = path.with_name(path.name + ".tmp")
    write(tmp)
    os.replace(tmp, path)


def load_choices() -> dict:
    return json.loads(CHOICES_PATH.read_text()) if CHOICES_PATH.exists() else {}


def save_choices(choices: dict) -> None:
    text = json.dumps(choices, indent=2, ensure_ascii=False) + "\n"
    write_atomic(CHOICES_PATH, lambda p: p.write_text(text))


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Standardize the GSE metadata.")
    parser.add_argument("gse", nargs="*", default=GSE_LIST,
                        help="GSE to process (default: all in GSE_LIST)")
    parser.add_argument("--out-dir", type=Path, default=STD_DIR,
                        help="output folder for the tables (default: next to the pickles)")
    parser.add_argument("--ask", action="store_true",
                        help="decide again interactively, even if decisions already exist")
    return parser.parse_args()


# --------------------------------------------------------------------------
# MAIN
# --------------------------------------------------------------------------
def main():
    args = parse_args()
    choices = load_choices()
    not_written = []
    for gse in args.gse:
        path = RAW_DIR / gse / SERIES_MATRIX_NAME.format(gse=gse)
        if not path.exists():
            print(f"\n{gse}: {path} missing, skipping")
            not_written.append(gse)
            continue
        meta = load_metadata(path)
        print(f"\n===== {gse} ({len(meta)} samples) =====")

        if gse not in choices or args.ask:
            choices[gse] = {attr: ask_rule(meta, attr, patterns)
                            for attr, patterns in ATTRIBUTES.items()}
            save_choices(choices)
            print(f"\n  decisions saved in {CHOICES_PATH}")
        else:
            print(f"  using the decisions in {CHOICES_PATH.name}")

        std_meta, errors = standardize(meta, choices[gse])
        if errors:
            print("  ERRORS, nothing written:")
            for error in errors:
                print(f"   - {error}")
            not_written.append(gse)
            continue

        print_summary(std_meta)
        out_dir = args.out_dir.expanduser() / gse
        out_dir.mkdir(parents=True, exist_ok=True)
        write_atomic(out_dir / RAW_META_NAME, lambda p: meta.to_csv(p, index=False))
        write_atomic(out_dir / STD_META_NAME, lambda p: std_meta.to_csv(p, index=False))
        print(f"  saved {STD_META_NAME} and {RAW_META_NAME} in {out_dir}")

    if not_written:
        print(f"\nNot written: {', '.join(not_written)}")
        sys.exit(1)


if __name__ == "__main__":
    main()

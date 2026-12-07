"""
Open Pool loader (extra training data: passages merged from public competitor datasets,
Kaggle discussion https://www.kaggle.com/competitions/name-that-llm/discussion/752766).

Pass the main data FILE, e.g. open_pool/ntl_open_pool.parquet. The download also contains a side file
(gemini37_unverified.parquet, rows the curators removed) and many report CSVs, so a folder is only accepted
if exactly one file in it has both a text and a label column; otherwise you get an error listing the candidates.

What the loader does:
  - reads a .csv / .csv.gz / .parquet file (only the columns it needs)
  - finds the text column and the label column by common names (override with --text-col / --label-col in
    openpool.py, or --pool-text-col / --pool-label-col in experiments.py and submit.py)
  - maps labels onto the 18 train.csv labels: case-insensitive, vendor prefix like "openai/" removed,
    "_" and spaces treated as "-". Rows whose label cannot be mapped are dropped and counted.
  - drops rows the curators flagged as written for, or close to, a train.csv prompt (if those columns exist)
  - removes duplicates and copies:
      * inside the pool itself, after whitespace normalisation (if one text has two different labels,
        all its copies are dropped)
      * exact copies (after whitespace normalisation) of ANY train.csv passage or test.csv passage
      * NEAR-copies: rows that share at least half of their 8-word sequences with one train.csv / test.csv
        passage (catches copies with markdown, a "Here is ..." wrapper, other quotes or a trimmed ending).
    A pool copy of a validation passage would put that passage's label into the training fold.
  - shuffles the rows with SEED, so "the first n rows" is a random sample (used for the learning curve)

Run on its own to see the report:
    python openpool.py PATH_TO_POOL_FILE --data-dir PATH_WITH_TRAIN_CSV
"""
import argparse
import re
from pathlib import Path

import numpy as np
import pandas as pd

from common import SEED, load_test, load_train, normalise_whitespace

TEXT_COLUMN_NAMES = ["text", "response", "answer", "generation", "output", "completion", "content", "passage"]
LABEL_COLUMN_NAMES = ["model", "label", "source", "llm", "model_name", "generator", "author"]
# Columns of the curated Open Pool file that mark rows written for (or very close to) a train.csv prompt.
# Such rows would bring the held-out prompts back into the training folds, so they are dropped if present.
PROMPT_LEAK_FLAGS = ["flag_near_train_prompt", "flag_train_prompt_regen"]
SHINGLE_WORDS = 8          # length of the word sequences compared by the near-copy check
NEAR_COPY_SHARE = 0.5      # drop a pool row if at least this share of its 8-word sequences is in one passage


# ----------------------------------------------------------------------------- reading
def column_names(path):
    """Column names of a csv/parquet file, without reading the data."""
    if path.name.endswith(".parquet"):
        import pyarrow.parquet as pq
        return pq.read_schema(path).names
    return list(pd.read_csv(path, nrows=0).columns)


def pick_column(columns, candidates, override, what):
    """The override if given, otherwise the first column whose lower-case name is in `candidates`.
    Returns None if nothing matches."""
    if override:
        return override if override in columns else None
    lower = {c.lower(): c for c in columns}
    for name in candidates:
        if name in lower:
            return lower[name]
    return None


def find_pool_file(path, text_col, label_col):
    """`path` itself if it is a file; for a folder, the ONE data file in it that has a text and a label column."""
    path = Path(path)
    if not path.is_dir():
        return path
    files = sorted(p for p in path.rglob("*") if p.name.endswith((".csv", ".csv.gz", ".parquet")))
    candidates = [f for f in files
                  if pick_column(column_names(f), TEXT_COLUMN_NAMES, text_col, "text")
                  and pick_column(column_names(f), LABEL_COLUMN_NAMES, label_col, "label")]
    if len(candidates) != 1:
        raise ValueError(f"{path} has {len(candidates)} files with a text and a label column "
                         f"({[str(c) for c in candidates]}); pass the main data file itself, "
                         "e.g. open_pool/ntl_open_pool.parquet")
    return candidates[0]


def read_pool_file(path, text_col, label_col):
    """Read only the text column, the label column and the prompt-leak flags (if present)."""
    columns = column_names(path)
    found_text = pick_column(columns, TEXT_COLUMN_NAMES, text_col, "text")
    found_label = pick_column(columns, LABEL_COLUMN_NAMES, label_col, "label")
    for found, given, what in [(found_text, text_col, "text"), (found_label, label_col, "label")]:
        if found is None:
            raise KeyError(f"could not find a {what} column among {columns}"
                           + (f" ('{given}' is not one of them)" if given else "")
                           + f"; pass --{what}-col (openpool.py) or --pool-{what}-col (experiments.py / submit.py)")
    flags = [c for c in PROMPT_LEAK_FLAGS if c in columns]
    wanted = [found_text, found_label] + flags
    if path.name.endswith(".parquet"):
        raw = pd.read_parquet(path, columns=wanted)
    else:
        raw = pd.read_csv(path, usecols=wanted)
    return raw, found_text, found_label, flags


# ----------------------------------------------------------------------------- labels and near-copies
def normalise_label(raw, label_lookup):
    """'OpenAI/GPT-5.5' -> 'gpt-5.5' if that is one of our labels, else None."""
    if pd.isna(raw):
        return None
    name = str(raw).strip().lower().split("/")[-1]       # drop a vendor prefix like "openai/"
    name = name.replace("_", "-").replace(" ", "-")
    return label_lookup.get(name)


def shingles(text):
    """The set of 8-word sequences of a text, after lower-casing and keeping only letters and digits.
    So markdown stars, quote styles, punctuation and spacing do not matter."""
    words = re.findall(r"[a-z0-9]+", str(text).lower())
    return {" ".join(words[i:i + SHINGLE_WORDS]) for i in range(len(words) - SHINGLE_WORDS + 1)}


def near_copy_mask(pool_texts, reference_texts):
    """True for every pool text that shares at least NEAR_COPY_SHARE of its 8-word sequences with ONE
    reference passage (a train.csv or test.csv passage)."""
    # Which reference passage(s) each 8-word sequence comes from.
    owner = {}
    for i, text in enumerate(reference_texts):
        for s in shingles(text):
            owner.setdefault(s, set()).add(i)
    mask = np.zeros(len(pool_texts), dtype=bool)
    for row, text in enumerate(pool_texts):
        own = shingles(text)
        if not own:
            continue
        counts = {}
        for s in own:
            for i in owner.get(s, ()):
                counts[i] = counts.get(i, 0) + 1
        if counts and max(counts.values()) >= NEAR_COPY_SHARE * len(own):
            mask[row] = True
    return mask


# ----------------------------------------------------------------------------- main loader
def load_open_pool(path, labels, train_texts, test_texts=None, text_col=None, label_col=None):
    """
    Returns (pool, report). pool has columns text, model, y (y = index into labels), in a random order.
    report is a dict of counts describing what was dropped and why.
    """
    path = find_pool_file(path, text_col, label_col)
    raw, text_col, label_col, flags = read_pool_file(path, text_col, label_col)
    print(f"open pool: {path}: {len(raw):,} rows, text column '{text_col}', label column '{label_col}'")

    pool = pd.DataFrame({"text": raw[text_col].fillna("").astype(str), "raw_label": raw[label_col]})
    report = {"path": str(path), "text_column": text_col, "label_column": label_col, "rows_read": len(pool)}

    # 1. labels -> our 18 labels
    label_lookup = {label.lower(): label for label in labels}
    pool["model"] = [normalise_label(r, label_lookup) for r in pool["raw_label"]]
    unmapped = pool["model"].isna()
    report["dropped_unmappable_label"] = int(unmapped.sum())
    report["unmappable_label_examples"] = [str(x) for x in pool.loc[unmapped, "raw_label"]
                                           .value_counts(dropna=False).index[:10]]
    keep = ~unmapped

    # 2. rows the curators flagged as written for / close to a train.csv prompt
    if flags:
        flagged = raw[flags].fillna(False).astype(bool).any(axis=1)
        report["dropped_train_prompt_flag"] = int((flagged & keep).sum())
        keep &= ~flagged
    else:
        report["dropped_train_prompt_flag"] = "not checked - no prompt flag columns"
    pool = pool[keep]

    # 3. empty texts
    pool["key"] = [normalise_whitespace(t) for t in pool["text"]]
    empty = pool["key"] == ""
    report["dropped_empty_text"] = int(empty.sum())
    pool = pool[~empty]

    # 4. duplicates inside the pool: same text + same label -> keep one copy;
    #    same text with different labels -> we cannot trust any of them, drop all copies
    n_labels_per_text = pool.groupby("key")["model"].transform("nunique")
    conflicting = n_labels_per_text > 1
    report["dropped_conflicting_labels"] = int(conflicting.sum())
    pool = pool[~conflicting]
    before = len(pool)
    pool = pool.drop_duplicates("key")
    report["dropped_duplicate_in_pool"] = before - len(pool)

    # 5. exact copies, then near-copies, of a train.csv passage (would leak validation labels) or test passage
    references = {"train": list(train_texts)}
    if test_texts is not None:
        references["test"] = list(test_texts)
    else:
        report["dropped_matches_test"] = "not checked - test.csv not available"
        report["dropped_near_copy_of_test"] = "not checked - test.csv not available"
    for name, texts in references.items():
        exact = pool["key"].isin({normalise_whitespace(t) for t in texts})
        report[f"dropped_matches_{name}"] = int(exact.sum())
        pool = pool[~exact]
        near = near_copy_mask(pool["text"].tolist(), texts)
        report[f"dropped_near_copy_of_{name}"] = int(near.sum())
        pool = pool[~near]

    # 6. random order (fixed seed), so the first n rows are a random sample of the pool
    pool = pool[["text", "model"]].sample(frac=1, random_state=SEED).reset_index(drop=True)
    pool["y"] = pool["model"].map({label: i for i, label in enumerate(labels)})
    report["rows_kept"] = len(pool)
    for key, value in report.items():
        print(f"  {key}: {value}")
    return pool, report


def class_balance(pool, labels):
    """Count and share of each label in the pool, plus how skewed it is (largest / smallest class)."""
    counts = pool["model"].value_counts().reindex(labels, fill_value=0)
    table = pd.DataFrame({"model": labels, "count": counts.values,
                          "share": counts.values / max(counts.sum(), 1)})
    smallest = counts.min()
    skew = float("inf") if smallest == 0 else counts.max() / smallest
    return table, skew


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("pool_path")
    ap.add_argument("--data-dir", default=None, help="folder with train.csv (and test.csv if you have it)")
    ap.add_argument("--text-col", default=None)
    ap.add_argument("--label-col", default=None)
    args = ap.parse_args()

    train, labels = load_train(args.data_dir)
    test = load_test(args.data_dir)
    pool, _ = load_open_pool(args.pool_path, labels, train["text"],
                             None if test is None else test["text"], args.text_col, args.label_col)
    table, skew = class_balance(pool, labels)
    print(table.to_string(index=False))
    print(f"largest / smallest class: {skew:.2f}  (we always train with class_weight='balanced')")


if __name__ == "__main__":
    main()

"""
Trains the final solution-B configuration on ALL of train.csv (+ the Open Pool if given) and writes
submission.parquet with columns id, model.

Which configuration? results/summary.json written by experiments.py ("final_config"), or the file given
with --config. When that file is not there (e.g. in a Kaggle notebook where you only uploaded the .py
files), the FINAL_CONFIG below is used; it is a copy of the final_config from our local run.
If the configuration was trained with the Open Pool ("needs_open_pool"), --open-pool is required, and the
model is trained on the first "pool_rows" rows of the shuffled pool (the size that was cross-validated);
--pool-rows N (or all) overrides that number.

Where does the file go? /kaggle/working/submission.parquet if that folder exists (Kaggle), otherwise
--out-dir (default: the current folder).

Usage:
    python submit.py --data-dir PATH_WITH_TRAIN_AND_TEST_CSV [--open-pool POOL_FILE] [--out-dir DIR]
On Kaggle (internet off, competition data + Open Pool dataset attached), see README.md:
    !python submit.py --open-pool /kaggle/input/OPEN_POOL_DATASET/ntl_open_pool.parquet
"""
import argparse
import json
import time
from pathlib import Path

import pandas as pd

from common import HERE, load_test, load_train, predict_config, stylometric_features, zero_variance_columns
from openpool import load_open_pool

# Copy of results/summary.json -> "final_config" from our local run (see results.md).
# The final model is rung 4a's model trained on train.csv + the first 100,000 rows of the shuffled Open Pool.
FINAL_CONFIG = {
    "name": "r5_open_pool",
    "members": [{"features": "char_word", "clf": "logreg", "param": 3, "class_weight": "balanced",
                 "stylo_weight": 0.1}],
    "weights": [1.0],
    "needs_open_pool": True,
    "pool_rows": 100000,
}


def load_final_config(path):
    path = Path(path)
    if path.exists():
        config = json.loads(path.read_text())["final_config"]
        print(f"config from {path}: {config['name']}")
        if config != FINAL_CONFIG:
            print("  note: differs from FINAL_CONFIG in submit.py - update the copy if this is the new final model")
        return config
    print(f"{path} not found -> using FINAL_CONFIG from submit.py: {FINAL_CONFIG['name']}")
    return FINAL_CONFIG


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data-dir", default=None, help="folder with train.csv and test.csv")
    ap.add_argument("--config", default=str(HERE / "results" / "summary.json"))
    ap.add_argument("--open-pool", default=None, help="Open Pool csv/parquet FILE (needed if the config uses it)")
    ap.add_argument("--pool-text-col", default=None)
    ap.add_argument("--pool-label-col", default=None)
    ap.add_argument("--pool-rows", default=None,
                    help="how many Open Pool rows to train on: a number or 'all' (default: pool_rows of the config)")
    ap.add_argument("--out-dir", default=".", help="used only when /kaggle/working does not exist")
    args = ap.parse_args()
    start = time.time()

    train, labels = load_train(args.data_dir)
    test = load_test(args.data_dir)
    if test is None:
        raise FileNotFoundError("test.csv not found - it only exists on Kaggle (attach the competition data)")
    config = load_final_config(args.config)
    if config.get("needs_open_pool") and args.open_pool is None:
        raise ValueError(f"the final config {config['name']} was trained with the Open Pool: "
                         "pass --open-pool POOL_FILE")

    # The same stylometric columns as in experiments.py: drop those that are constant in train.csv.
    stylo_train = stylometric_features(train["text"])
    kept = [c for c in stylo_train.columns if c not in zero_variance_columns(stylo_train)]

    texts, y, stylo = train["text"].to_numpy(), train["y"].to_numpy(), stylo_train[kept].to_numpy()
    if args.open_pool:
        # drops pool rows that copy or nearly copy a train.csv OR a test.csv passage (see openpool.py).
        # train.csv rows come first: common.build_text_features learns the vocabulary from the first rows.
        pool, _ = load_open_pool(args.open_pool, labels, train["text"], test["text"],
                                 args.pool_text_col, args.pool_label_col)
        # The pool comes back shuffled with SEED, so the first n rows are a random sample, as in experiments.py.
        # (test.csv copies are removed first here, so it is not exactly the same sample as in the CV run.)
        pool_rows = args.pool_rows or config.get("pool_rows", "all")
        if str(pool_rows) != "all":
            pool = pool.iloc[:int(pool_rows)]
        print(f"Open Pool rows used: {pool_rows} -> {len(pool):,}")
        texts = pd.concat([train["text"], pool["text"]]).to_numpy()
        y = pd.concat([train["y"], pool["y"]]).to_numpy()
        stylo = pd.concat([stylo_train[kept], stylometric_features(pool["text"])[kept]]).to_numpy()
        print(f"training on {len(train)} train.csv rows + {len(pool)} Open Pool rows")

    stylo_test = stylometric_features(test["text"])[kept].to_numpy()
    proba = predict_config(config, texts, stylo, y, test["text"].to_numpy(), stylo_test, len(labels))
    submission = pd.DataFrame({"id": test["id"].values, "model": [labels[k] for k in proba.argmax(1)]})

    assert len(submission) == len(test), "one prediction per test row"
    assert submission["id"].is_unique, "ids must be unique"
    assert submission["model"].isin(labels).all(), "every prediction must be one of the 18 train labels"

    out_dir = Path("/kaggle/working") if Path("/kaggle/working").exists() else Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    submission.to_parquet(out_dir / "submission.parquet", index=False)
    print(submission["model"].value_counts().to_string())
    print(f"wrote {out_dir / 'submission.parquet'} ({len(submission)} rows) in {(time.time() - start) / 60:.1f} min")


if __name__ == "__main__":
    main()

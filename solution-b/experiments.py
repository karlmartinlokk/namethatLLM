"""
Runs every experiment of solution B on train.csv and saves the results (no figures, see figures.py).

All configurations are scored on the SAME 5 grouped folds (whole prompts held out, see common.make_folds).
The "ladder" (one row each in results/cv_results.csv):
   0  majority-class reference (balanced accuracy 1/18)
   1  baseline: TfidfVectorizer() defaults + LogisticRegression(C=1, no class weights)
   2  raw text: same, but keep case and punctuation tokens
   3  char_wb 2-5 grams + word 1-2 grams, best classifier of a sweep (LogReg C, LinearSVC C, SGD alpha)
   4a rung 3 + scaled stylometric columns appended to the sparse matrix
   4b rung 3 blended with LightGBM trained on the stylometric columns alone (blend weight tuned on the folds)
   5  rung 3/4a + Open Pool training data, with a learning curve (only with --open-pool PATH)
   6  ensemble: average of char-only, word-only and stylometric-LightGBM probabilities
      (kept only if it beats the best single model)

Outputs in --results-dir (default solution-b/results):
   cv_results.csv           one row per configuration / sweep point, with a status column (saved after every stage)
   summary.json             the final model, its config (submit.py reads it) and key numbers
   folds.csv                which fold each train row is in
   stylometric_features.csv the stylometric columns of every train row (for fig4 and results.md)
   oof/*.npy                out-of-fold probabilities (rows = train.csv order, columns = sorted labels)
   oof_predictions.csv      out-of-fold prediction of the final model for every train row
   learning_curve.csv, open_pool_report.json, open_pool_balance.csv   only with --open-pool

Usage:
   python experiments.py --data-dir PATH_WITH_TRAIN_CSV                        (~4-10 min)
   python experiments.py --data-dir PATH_WITH_TRAIN_CSV --open-pool POOL_FILE --folds-for-all 1
        (~3 hours on 12 cores / 16 GB RAM; the "all" curve point then runs on fold 0 only, see README.md)
With the Open Pool, each fold's predictions are saved in oof/curve5_pool_N_foldK.npy as soon as they are
ready; after a crash, add --reuse-pool-curve to load those instead of training them again.
"""
import argparse
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from sklearn.metrics import confusion_matrix

from common import (HERE, N_FOLDS, SEED, VOCAB_ROWS, describe_member, load_test, load_train, make_folds, predict_member,
                    stylometric_features, summarise, zero_variance_columns)
from openpool import class_balance, load_open_pool

# Hyperparameter grids for the rung-3 classifier sweep.
LR_C_GRID = [1, 3, 10, 30, 100]
SVC_C_GRID = [0.03, 0.1, 0.3, 1, 3]
SGD_ALPHA_GRID = [1e-5, 3e-5, 1e-4, 3e-4, 1e-3]
# Rung 4a: how strongly the standardised stylometric columns count next to the TF-IDF columns.
STYLO_WEIGHT_GRID = [0.03, 0.1, 0.3, 1.0]
# Rung 4b: share of the LightGBM probabilities in the blend (0 = linear model only).
BLEND_WEIGHT_GRID = [round(w, 2) for w in np.arange(0, 1.0001, 0.05)]
# Learning curve: how many Open Pool passages to add (the first n rows of the shuffled pool, so the
# smaller sets are inside the larger ones).
POOL_SIZES = [0, 10_000, 50_000, 100_000, "all"]

NOT_RUN_POOL = "not run - needs the Open Pool run (--open-pool, ~3 h with --folds-for-all 1)"


# ----------------------------------------------------------------------------- cross-validation
def run_one_fold(member, k, data, pool, cache_file=None):
    """Train `member` on every fold except k (plus the Open Pool rows, if any) and predict fold k.
    With a cache_file, a saved result is loaded instead of training, and a new result is saved there."""
    if cache_file is not None and cache_file.exists():
        print(f"    fold {k}: loaded {cache_file.name}", flush=True)
        return np.load(cache_file)
    start = time.time()
    train_rows = data["folds"] != k
    valid_rows = data["folds"] == k
    texts, stylo, y = data["texts"][train_rows], data["stylo"][train_rows], data["y"][train_rows]
    if pool is not None and len(pool["y"]) > 0:
        # Open Pool rows only ever go on the TRAINING side. They are never scored.
        # train.csv rows come first: common.build_text_features learns the vocabulary from the first rows.
        texts = np.concatenate([texts, pool["texts"]])
        stylo = np.vstack([stylo, pool["stylo"]])
        y = np.concatenate([y, pool["y"]])
    proba = predict_member(member, texts, stylo, y, data["texts"][valid_rows], data["stylo"][valid_rows],
                           data["n_classes"])
    if cache_file is not None:
        np.save(cache_file, proba)
    if pool is not None:
        # progress line for the long Open Pool runs (tail the log to follow it)
        print(f"    fold {k}: trained on {len(y):,} rows in {(time.time() - start) / 60:.1f} min", flush=True)
    return proba


def out_of_fold_proba(member, data, pool=None, jobs=None, cache_name=None, fold_ids=None):
    """Out-of-fold probabilities for one member: every train row is predicted by a model that never saw
    its prompt. `jobs` folds run in parallel (default --jobs).
    fold_ids: run only these folds (default all); the rows of the other folds are left as NaN."""
    fold_ids = list(range(N_FOLDS)) if fold_ids is None else list(fold_ids)
    cache_files = [None] * N_FOLDS
    if cache_name is not None:
        cache_files = [data["out"] / "oof" / f"{cache_name}_fold{k}.npy" for k in range(N_FOLDS)]
    fold_probas = Parallel(n_jobs=jobs or data["jobs"])(
        delayed(run_one_fold)(member, k, data, pool, cache_files[k]) for k in fold_ids)
    proba = np.full((len(data["y"]), data["n_classes"]), np.nan)
    for k, fold_proba in zip(fold_ids, fold_probas):
        proba[data["folds"] == k] = fold_proba
    return proba


# ----------------------------------------------------------------------------- bookkeeping
def log_row(rows, data, rung, stage, name, classifier, params, features, scores, status="ok", note="",
            seconds=None):
    """Add one row to cv_results, print it, and save cv_results.csv (so a later crash keeps it)."""
    row = {"rung": rung, "stage": stage, "config": name, "classifier": classifier, "params": params,
           "features": features, "status": status, "note": note,
           "seconds": None if seconds is None else round(seconds, 1)}
    if scores is not None:
        row.update({"ba_mean": scores["ba_mean"], "ba_std": scores["ba_std"], "oof_ba": scores["oof_ba"]})
        row.update({f"fold_{k}": s for k, s in zip(scores["fold_ids"], scores["fold_scores"])})
        print(f"  [{rung:>4}] {name:<38} BA {scores['ba_mean']:.4f} +- {scores['ba_std']:.4f}"
              f"  pooled {scores['oof_ba']:.4f}  {params}", flush=True)
    else:
        print(f"  [{rung:>4}] {name:<38} {status}", flush=True)
    rows.append(row)
    pd.DataFrame(rows).to_csv(data["out"] / "cv_results.csv", index=False)


def evaluate_member(rows, results, data, rung, stage, name, member, pool=None, note="", jobs=None,
                    cache_name=None, fold_ids=None, status="ok"):
    """Cross-validate one member (on all folds, or only on fold_ids), log it, keep its probabilities in
    `results`."""
    start = time.time()
    proba = out_of_fold_proba(member, data, pool, jobs, cache_name, fold_ids)
    scores = summarise(data["y"], proba, data["folds"], fold_ids)
    log_row(rows, data, rung, stage, name, member["clf"], describe_member(member), member["features"], scores,
            status=status, note=note, seconds=time.time() - start)
    results[name] = {"config": {"name": name, "members": [member], "weights": [1.0]},
                     "proba": proba, "scores": scores}
    return results[name]


def copy_result(result, new_name, **extra_config):
    """A copy of a result under a new name (e.g. the best sweep point becomes the ladder row
    "r3_char_word"). extra_config adds keys to its config, e.g. needs_open_pool=True."""
    config = dict(result["config"])
    config["name"] = new_name
    config.update(extra_config)
    return {"config": config, "proba": result["proba"], "scores": result["scores"]}


def blend(probas, weights):
    """Weighted average of probability matrices (same formula as common.predict_config)."""
    return sum(w * p for p, w in zip(probas, weights)) / sum(weights)


def most_confused_pairs(y, pred, labels, top=3):
    """The model pairs that are mixed up most often (both directions added up)."""
    cm = confusion_matrix(y, pred, labels=range(len(labels)))
    pairs = []
    for i in range(len(labels)):
        for j in range(i + 1, len(labels)):
            pairs.append({"a": labels[i], "b": labels[j], "total": int(cm[i, j] + cm[j, i]),
                          "a_predicted_as_b": int(cm[i, j]), "b_predicted_as_a": int(cm[j, i])})
    return sorted(pairs, key=lambda p: -p["total"])[:top]


def check_zero_variance_per_fold(stylo_all, folds, dropped):
    """We decide which stylometric columns to drop once, on all train rows. That only follows the rule
    "never look at validation rows" if every training fold on its own would drop the same columns.
    This checks it and returns True / False (saved in summary.json)."""
    same = True
    for k in range(N_FOLDS):
        fold_dropped = zero_variance_columns(stylo_all[folds != k])
        if fold_dropped != dropped:
            print(f"  WARNING: training rows of fold {k} would drop {fold_dropped}, not {dropped}")
            same = False
    return same


def pool_jobs(n_pool, max_jobs):
    """How many folds can train side by side with n_pool Open Pool rows without running out of memory.
    Measured in Docker with 16 GB: one fold with 10,000 pool rows peaks at ~2.7 GB, with 100,000 at ~5 GB,
    with all 245,586 at ~11 GB (see README.md, "Memory and time with the Open Pool")."""
    if n_pool <= 20_000:
        return max_jobs
    if n_pool <= 120_000:
        return min(max_jobs, 2)
    return 1


# ----------------------------------------------------------------------------- the ladder, stage by stage
def run_rungs_0_to_2(rows, results, data):
    print("\nrungs 0-2: reference, baseline, raw text")
    evaluate_member(rows, results, data, "0", "ladder", "r0_majority",
                    {"features": "baseline_word", "clf": "majority", "param": None, "class_weight": None},
                    note="always predicts the most common training label")
    evaluate_member(rows, results, data, "1", "ladder", "r1_baseline",
                    {"features": "baseline_word", "clf": "logreg", "param": 1.0, "class_weight": None},
                    note="TfidfVectorizer() defaults + LogisticRegression(C=1, lbfgs, max_iter=2000)")
    evaluate_member(rows, results, data, "2", "ladder", "r2_raw_text",
                    {"features": "raw_word", "clf": "logreg", "param": 1.0, "class_weight": None},
                    note="as rung 1 but lowercase=False and punctuation tokens")


def run_rung3_sweep(rows, results, data):
    """Returns the best member (classifier + parameter) on the char + word matrix."""
    print("\nrung 3: char_wb 2-5 + word 1-2 grams, classifier sweep")
    sweep = []
    for clf, grid in [("logreg", LR_C_GRID), ("linearsvc", SVC_C_GRID), ("sgd", SGD_ALPHA_GRID)]:
        for param in grid:
            member = {"features": "char_word", "clf": clf, "param": param, "class_weight": "balanced"}
            sweep.append(evaluate_member(rows, results, data, "3", "sweep", f"sweep3_{clf}_{param:g}", member))
    best3 = max(sweep, key=lambda r: r["scores"]["ba_mean"])  # first one wins a tie
    best_member = best3["config"]["members"][0]
    results["r3_char_word"] = copy_result(best3, "r3_char_word")
    log_row(rows, data, "3", "ladder", "r3_char_word", best_member["clf"], describe_member(best_member),
            "char_word", best3["scores"], note=f"best of {len(sweep)} sweep points (chosen on these same folds)")
    return best_member


def run_stylometric(rows, results, data, best_member):
    """Rungs 4a and 4b. Returns (4a stylometric weight, 4b LightGBM weight, the LightGBM member)."""
    print("\nrung 4a: + scaled stylometric columns appended")
    sweep4a = []
    for weight in STYLO_WEIGHT_GRID:
        member = dict(best_member, stylo_weight=weight)
        sweep4a.append(evaluate_member(rows, results, data, "4a", "sweep", f"sweep4a_w{weight:g}", member))
    best4a = max(sweep4a, key=lambda r: r["scores"]["ba_mean"])
    m4a = best4a["config"]["members"][0]
    results["r4a_plus_stylo"] = copy_result(best4a, "r4a_plus_stylo")
    log_row(rows, data, "4a", "ladder", "r4a_plus_stylo", m4a["clf"], describe_member(m4a), "char_word+stylo",
            best4a["scores"], note="stylometric weight chosen on these same folds")

    print("\nrung 4b: LightGBM on stylometric columns alone, blended with rung 3")
    lgbm_member = {"features": "stylo", "clf": "lgbm", "param": None, "class_weight": "balanced"}
    lgbm = evaluate_member(rows, results, data, "4b", "member", "m_lgbm_stylo", lgbm_member,
                           note="300 trees, lr 0.05, 15 leaves, min_child_samples 10")
    p3, p_lgbm = results["r3_char_word"]["proba"], lgbm["proba"]
    blend_points = []
    for w in BLEND_WEIGHT_GRID:
        scores = summarise(data["y"], blend([p3, p_lgbm], [1 - w, w]), data["folds"])
        blend_points.append((w, scores))
        log_row(rows, data, "4b", "sweep", f"sweep4b_w{w:g}", "blend", f"lgbm weight={w:g}", "char_word | stylo",
                scores)
    w_best, s_best = max(blend_points, key=lambda p: p[1]["ba_mean"])
    config4b = {"name": "r4b_lgbm_blend", "members": [best_member, lgbm_member], "weights": [1 - w_best, w_best]}
    results["r4b_lgbm_blend"] = {"config": config4b, "proba": blend([p3, p_lgbm], [1 - w_best, w_best]),
                                 "scores": s_best}
    log_row(rows, data, "4b", "ladder", "r4b_lgbm_blend", "blend", f"lgbm weight={w_best:g}", "char_word | stylo",
            s_best, note=f"blend weight chosen by mean fold BA over {len(BLEND_WEIGHT_GRID)} grid points "
                         "(on these same folds)")
    return m4a["stylo_weight"], w_best, lgbm_member


def run_open_pool(rows, results, data, pool_df, args):
    """Rung 5 and the learning curve (fig3). Returns the status text for summary.json."""
    # The base for the Open Pool rung is the better of rung 3 and rung 4a (one linear model).
    base5 = max([results["r3_char_word"], results["r4a_plus_stylo"]], key=lambda r: r["scores"]["ba_mean"])
    base5_member = base5["config"]["members"][0]
    if pool_df is None or len(pool_df) == 0:
        status = NOT_RUN_POOL if pool_df is None else "not run - Open Pool empty after de-duplication"
        # an old learning curve in the results folder would otherwise end up in fig3
        (data["out"] / "learning_curve.csv").unlink(missing_ok=True)
        log_row(rows, data, "5", "ladder", "r5_open_pool", base5_member["clf"], describe_member(base5_member),
                base5_member["features"], None, status=status)
        return status

    print(f"\nrung 5: + Open Pool (training side only), learning curve; base = {base5['config']['name']}")
    pool_stylo = stylometric_features(pool_df["text"])[data["stylo_columns"]].to_numpy()
    sizes = sorted({len(pool_df) if s == "all" else min(int(s), len(pool_df)) for s in args.pool_sizes})
    curve, full_sizes = [], []
    for n in sizes:
        # the pool is already shuffled (openpool.py), so the first n rows are a random sample, and the
        # smaller samples are inside the larger ones
        pool = {"texts": pool_df["text"].to_numpy()[:n], "y": pool_df["y"].to_numpy()[:n],
                "stylo": pool_stylo[:n]}
        name = f"curve5_pool_{n}"
        cache_name = name if n > 0 else None
        if cache_name and not args.reuse_pool_curve:
            for old in (data["out"] / "oof").glob(f"{cache_name}_fold*.npy"):
                old.unlink()  # results of an earlier run: do not reuse them unless asked to
        # The whole pool needs ~65 min and ~11 GB per fold, one fold at a time. --folds-for-all K runs that
        # point on folds 0..K-1 only; it is then labelled "reduced" everywhere and not used as rung 5.
        fold_ids = list(range(N_FOLDS))
        if n == len(pool_df) and n > 0 and args.folds_for_all < N_FOLDS:
            fold_ids = list(range(args.folds_for_all))
        status = "ok" if len(fold_ids) == N_FOLDS else \
            f"reduced - fold {','.join(map(str, fold_ids))} only (of {N_FOLDS}), to save time"
        jobs = pool_jobs(n, data["jobs"])
        print(f"  {n:,} pool rows: folds {fold_ids}, {jobs} fold(s) at a time", flush=True)
        start = time.time()
        res = evaluate_member(rows, results, data, "5", "learning-curve", name, base5_member, pool=pool,
                              note=f"{n} Open Pool rows added to every training fold", jobs=jobs,
                              cache_name=cache_name, fold_ids=fold_ids, status=status)
        if status == "ok":
            full_sizes.append(n)
        scores = res["scores"]
        point = {"n_pool": n, "n_folds": len(fold_ids), "status": status, "ba_mean": scores["ba_mean"],
                 "ba_std": scores["ba_std"], "oof_ba": scores["oof_ba"],
                 "minutes_this_run": round((time.time() - start) / 60, 1)}  # ~0 when loaded from oof/
        point.update({f"fold_{k}": s for k, s in zip(scores["fold_ids"], scores["fold_scores"])})
        curve.append(point)
        pd.DataFrame(curve).to_csv(data["out"] / "learning_curve.csv", index=False)  # saved after every size

    # Rung 5 = the largest pool size that was run on ALL folds (so it is comparable with the other rungs).
    n5 = max(full_sizes, default=0)
    if n5 == 0:
        status = "not run - no Open Pool size was run on all folds"
        log_row(rows, data, "5", "ladder", "r5_open_pool", base5_member["clf"], describe_member(base5_member),
                base5_member["features"], None, status=status)
        return status
    best5 = results[f"curve5_pool_{n5}"]
    pool_rows = "all" if n5 == len(pool_df) else n5
    results["r5_open_pool"] = copy_result(best5, "r5_open_pool", needs_open_pool=True, pool_rows=pool_rows)
    reduced = [n for n in sizes if n not in full_sizes]
    note = f"first {n5} rows of the shuffled Open Pool ({'all' if pool_rows == 'all' else 'not all'} of " \
           f"{len(pool_df)})"
    if reduced:
        note += f"; larger size(s) {reduced} only run on some folds, see learning_curve.csv"
    log_row(rows, data, "5", "ladder", "r5_open_pool", base5_member["clf"],
            describe_member(base5_member) + f", +{n5} Open Pool rows", base5_member["features"],
            best5["scores"], note=note)
    return "ok"


def run_ensemble(rows, results, data, best_member, lgbm_member):
    """Rung 6. Returns (best ensemble result, name of the best single model, kept?)."""
    print("\nrung 6: ensemble of diverse models")
    char_member = dict(best_member, features="char")
    word_member = dict(best_member, features="word12")
    m_char = evaluate_member(rows, results, data, "6", "member", "m_char", char_member,
                             note="char_wb 2-5 only, classifier/param from the rung-3 sweep")
    m_word = evaluate_member(rows, results, data, "6", "member", "m_word", word_member,
                             note="word 1-2 grams only, classifier/param from the rung-3 sweep")
    candidates = [("e_char_word", [char_member, word_member], [m_char["proba"], m_word["proba"]]),
                  ("e_char_word_lgbm", [char_member, word_member, lgbm_member],
                   [m_char["proba"], m_word["proba"], results["m_lgbm_stylo"]["proba"]])]
    ensembles = []
    for name, members, probas in candidates:
        weights = [1.0] * len(members)
        proba = blend(probas, weights)
        scores = summarise(data["y"], proba, data["folds"])
        log_row(rows, data, "6", "ensemble-candidate", name, "average", "equal weights",
                " | ".join(m["features"] for m in members), scores)
        results[name] = {"config": {"name": name, "members": members, "weights": weights},
                         "proba": proba, "scores": scores}
        ensembles.append(results[name])
    best_ens = max(ensembles, key=lambda r: r["scores"]["ba_mean"])

    # "single model" = one fitted model (not a blend). The Open Pool model counts too: it is one model.
    singles = ["r1_baseline", "r2_raw_text", "r3_char_word", "r4a_plus_stylo", "r5_open_pool",
               "m_char", "m_word", "m_lgbm_stylo"]
    best_single = max([n for n in singles if n in results], key=lambda n: results[n]["scores"]["ba_mean"])
    kept = best_ens["scores"]["ba_mean"] > results[best_single]["scores"]["ba_mean"]
    note = (f"{best_ens['config']['name']}: " + ("KEPT" if kept else "NOT kept") +
            f" (best single model {best_single}: {results[best_single]['scores']['ba_mean']:.4f})")
    results["r6_ensemble"] = copy_result(best_ens, "r6_ensemble")
    log_row(rows, data, "6", "ladder", "r6_ensemble", "average", "equal weights", best_ens["config"]["name"],
            best_ens["scores"], status="ok" if kept else "ok - not kept", note=note)
    return best_ens, best_single, kept


# ----------------------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data-dir", default=None, help="folder with train.csv (and test.csv if available)")
    ap.add_argument("--results-dir", default=str(HERE / "results"))
    ap.add_argument("--open-pool", default=None, help="Open Pool csv/parquet FILE (optional)")
    ap.add_argument("--pool-text-col", default=None)
    ap.add_argument("--pool-label-col", default=None)
    ap.add_argument("--reuse-pool-curve", action="store_true",
                    help="load saved Open Pool fold predictions (oof/curve5_pool_*_fold*.npy) instead of retraining")
    ap.add_argument("--pool-sizes", default=",".join(map(str, POOL_SIZES)),
                    help="learning-curve sizes, comma separated; 'all' = every kept pool row")
    ap.add_argument("--folds-for-all", type=int, default=N_FOLDS,
                    help="run the 'all' learning-curve point on folds 0..K-1 only (it takes ~65 min per fold); "
                         "the point is then labelled 'reduced' and rung 5 uses the largest size run on all folds")
    ap.add_argument("--jobs", type=int, default=N_FOLDS, help="folds trained in parallel (Open Pool: fewer, "
                                                              "see pool_jobs)")
    args = ap.parse_args()
    args.pool_sizes = [s if s == "all" else int(s) for s in args.pool_sizes.split(",")]

    # Fail in seconds, not after 6 minutes of training, if LightGBM is missing.
    try:
        import lightgbm  # noqa: F401
    except ImportError:
        raise SystemExit("lightgbm is not installed: pip install -r requirements.txt")

    t_start = time.time()
    out = Path(args.results_dir)
    (out / "oof").mkdir(parents=True, exist_ok=True)
    np.random.seed(SEED)

    # ---------------------------------------------------------------- data, folds, stylometric columns
    train, labels = load_train(args.data_dir)
    folds = make_folds(train)  # computed ONCE, reused by every configuration below
    train.assign(fold=folds)[["id", "prompt_id", "model", "fold"]].to_csv(out / "folds.csv", index=False)
    print(f"{len(train)} rows, {len(labels)} labels, fold sizes {np.bincount(folds).tolist()}")

    # The Open Pool is loaded now, before any training, so a wrong path or column name fails in seconds.
    pool_df, pool_report = None, None
    if args.open_pool is not None:
        test = load_test(args.data_dir)
        pool_df, pool_report = load_open_pool(args.open_pool, labels, train["text"],
                                              None if test is None else test["text"],
                                              args.pool_text_col, args.pool_label_col)
        balance, skew = class_balance(pool_df, labels)
        balance.to_csv(out / "open_pool_balance.csv", index=False)
        pool_report["largest_over_smallest_class"] = skew
        (out / "open_pool_report.json").write_text(json.dumps(pool_report, indent=2, default=str))
        print(f"  class balance: largest / smallest = {skew:.2f} (class_weight='balanced' is used anyway)")

    stylo_all = stylometric_features(train["text"])
    dropped = zero_variance_columns(stylo_all)
    kept = [c for c in stylo_all.columns if c not in dropped]
    same_in_every_fold = check_zero_variance_per_fold(stylo_all, folds, dropped)
    print(f"stylometric: {len(stylo_all.columns)} columns, zero variance (dropped from modelling): {dropped}; "
          f"same list from every training fold: {same_in_every_fold}")
    pd.concat([train[["id", "model"]], pd.Series(folds, name="fold"), stylo_all], axis=1).to_csv(
        out / "stylometric_features.csv", index=False)

    data = {"texts": train["text"].to_numpy(), "y": train["y"].to_numpy(), "folds": folds,
            "stylo": stylo_all[kept].to_numpy(), "stylo_columns": kept, "n_classes": len(labels),
            "jobs": args.jobs, "out": out}
    rows, results = [], {}

    # ---------------------------------------------------------------- the ladder
    run_rungs_0_to_2(rows, results, data)
    best_member = run_rung3_sweep(rows, results, data)
    stylo_weight, lgbm_weight, lgbm_member = run_stylometric(rows, results, data, best_member)
    pool_status = run_open_pool(rows, results, data, pool_df, args)
    best_ens, best_single, ensemble_kept = run_ensemble(rows, results, data, best_member, lgbm_member)

    # ---------------------------------------------------------------- final model
    final_candidates = ["r3_char_word", "r4a_plus_stylo", "r4b_lgbm_blend"]
    if ensemble_kept:
        final_candidates.append("r6_ensemble")
    if "r5_open_pool" in results:
        final_candidates.append("r5_open_pool")
    final_name = max(final_candidates, key=lambda n: results[n]["scores"]["ba_mean"])
    final = results[final_name]
    final_pred = final["proba"].argmax(1)
    print(f"\nfinal model: {final_name}  BA {final['scores']['ba_mean']:.4f} +- {final['scores']['ba_std']:.4f}"
          f"  pooled {final['scores']['oof_ba']:.4f}")

    # ---------------------------------------------------------------- save everything
    keep_oof = ["r0_majority", "r1_baseline", "r2_raw_text", "r3_char_word", "r4a_plus_stylo", "r4b_lgbm_blend",
                "r5_open_pool", "r6_ensemble", "m_char", "m_word", "m_lgbm_stylo"]
    for name in keep_oof:
        if name in results:
            np.save(out / "oof" / f"{name}.npy", results[name]["proba"].astype(np.float32))
    np.save(out / "oof" / "final.npy", final["proba"].astype(np.float32))
    pd.DataFrame({"id": train["id"], "prompt_id": train["prompt_id"], "fold": folds, "model": train["model"],
                  "predicted": [labels[k] for k in final_pred]}).to_csv(out / "oof_predictions.csv", index=False)
    pd.DataFrame(rows).to_csv(out / "cv_results.csv", index=False)

    summary = {
        "final_name": final_name,
        "final_config": dict(final["config"], name=final_name),
        "final_scores": final["scores"],
        "final_candidates": final_candidates,
        "best_single_model": best_single,
        "best_single_scores": results[best_single]["scores"],
        "ensemble_candidate": best_ens["config"]["name"],
        "ensemble_kept": bool(ensemble_kept),
        "rung3_best_member": best_member,
        "rung4a_stylo_weight": stylo_weight,
        "rung4b_lgbm_weight": lgbm_weight,
        "stylometric_features_all": list(stylo_all.columns),
        "stylometric_features_dropped_zero_variance": dropped,
        "stylometric_features_used": kept,
        "zero_variance_same_in_every_training_fold": same_in_every_fold,
        "most_confused_pairs": most_confused_pairs(data["y"], final_pred, labels),
        # how confident each model is on average (mean of its largest class probability); a model with much
        # sharper probabilities dominates an equal-weight average even when it is less accurate
        "mean_max_probability": {name: round(float(results[name]["proba"].max(1).mean()), 4)
                                 for name in keep_oof if name in results},
        "labels": labels,
        "n_train_rows": len(train),
        "validation": f"StratifiedGroupKFold(n_splits={N_FOLDS}, shuffle=True, random_state={SEED}), "
                      "groups=prompt_id; balanced accuracy",
        "open_pool": {"used": pool_df is not None, "status": pool_status, "report": pool_report,
                      "rung5_pool_rows": results.get("r5_open_pool", {}).get("config", {}).get("pool_rows"),
                      "folds_for_all": args.folds_for_all if pool_df is not None else None,
                      "vocab_rows": VOCAB_ROWS},
        "runtime_minutes": round((time.time() - t_start) / 60, 2),
    }
    (out / "summary.json").write_text(json.dumps(summary, indent=2, default=str))
    print(f"saved results to {out} in {summary['runtime_minutes']} min")


if __name__ == "__main__":
    main()

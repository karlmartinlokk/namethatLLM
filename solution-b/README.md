# Solution B: classic text features (no transformers)

A second, CPU-only solution for the Kaggle competition [Name That LLM](https://www.kaggle.com/competitions/name-that-llm):
TF-IDF word and character n-grams, hand-made stylometric features, linear classifiers, LightGBM, probability
blending and the Open Pool as extra training data, built step by step as a "ladder" where every step is scored on
the same grouped cross-validation folds. Only scikit-learn, LightGBM, pandas, numpy, scipy and matplotlib are used.

**Result:** the final model (char + word TF-IDF, 17 stylometric features, logistic regression, trained on
train.csv plus 100,000 Open Pool passages) reaches a balanced accuracy of **0.478 +- 0.020** in 5-fold
cross-validation on held-out prompts (baseline TF-IDF + logistic regression: 0.259). Full details:
[results.md](results.md) (generated from the numbers in `results/`).

**On Kaggle** it scored **0.441** on the public leaderboard, below solution A's 0.460, so the team's final
submission is solution A. Solution B stays in the repo as an experiment we tried.

## Files

| File | What it does |
|---|---|
| `common.py` | Shared code: finds and loads `train.csv` / `test.csv`, the fixed grouped fold assignment, the feature builders (baseline word TF-IDF, raw-text word TF-IDF, `char_wb` TF-IDF, stylometric features), all classifiers behind one function, balanced-accuracy helpers, `SEED = 42`. |
| `openpool.py` | Loads the Open Pool file, detects the text and label columns, maps labels to the 18 train labels, drops flagged rows, duplicates, and exact or near copies of `train.csv` / `test.csv` passages, shuffles the rows and reports the class balance. Can be run on its own. |
| `experiments.py` | Runs the whole ladder, the classifier sweep, both stylometric variants, the Open Pool rung with its learning curve (only with `--open-pool`) and the ensemble check. Writes everything to `results/`. |
| `figures.py` | Draws `figures/fig1.pdf` ... `fig4.pdf` (+ PNG copies in `figures/png/`) from `results/`, without retraining. |
| `make_results.py` | Writes `results.md` from `results/`, so the report never drifts from the data. |
| `submit.py` | Trains the final configuration on all of `train.csv` (+ the Open Pool if the final configuration uses it) and writes `submission.parquet` (`id`, `model`). |
| `kaggle/` | Files for submitting from Kaggle with the Kaggle CLI: `run.py` (the offline notebook script), `kernel-metadata.json` (notebook settings and inputs), `code-dataset-metadata.json` (metadata of the code dataset). See "On Kaggle" below. |
| `results/` | Committed: `cv_results.csv` (one row per configuration with a `status` column), `summary.json` (final model and its config), `learning_curve.csv` (one row per Open Pool size: folds run, status, per-fold scores), `open_pool_report.json`, `open_pool_balance.csv`. Not committed (written by `experiments.py`): `folds.csv`, `stylometric_features.csv` and `oof_predictions.csv` (they map train.csv ids to their true labels, i.e. competition data) and `oof/*.npy` (out-of-fold probabilities). |
| `figures/` | The four figures (PDF for the poster/report, PNG for this README). |
| `requirements.txt`, `Dockerfile` | Pinned package versions (Python 3.12) and the Docker image built from them. |

## Getting the data (not committed)

1. **Competition data:** join the competition on its [Kaggle page](https://www.kaggle.com/competitions/name-that-llm),
   open the *Data* tab and download it (or `kaggle competitions download -c name-that-llm`). Unzip it so that
   `solution-b/data/train.csv` exists, or pass the folder with `--data-dir`. `test.csv` only exists inside
   Kaggle notebooks, because this is a code competition.
2. **Open Pool:** passages merged from public competitor datasets, linked from the Kaggle discussion
   [752766](https://www.kaggle.com/competitions/name-that-llm/discussion/752766). We used **version v18:
   245,586 passages** in `ntl_open_pool.parquet` (30 columns; we read `text`, `model` and the two train-prompt
   flags). The discussion mentions 254,561 passages for an earlier version; the curators list the rows they
   removed since in `removal_summary.csv`. Download the dataset (`archive.zip`) and unzip it into `open_pool/`
   at the top of the repository (both are in the top-level `.gitignore`). Pass the **main file** to the scripts: `--open-pool ../open_pool/ntl_open_pool.parquet`.
   Do not pass the folder: it also contains `gemini37_unverified.parquet` (rows the curators removed) and
   report CSVs, so `openpool.py` refuses a folder with more than one data file. If the text / label columns
   are not found automatically (tried: `text, response, answer, generation, ...` and
   `model, label, source, llm, ...`), add `--pool-text-col NAME --pool-label-col NAME`.

`data/`, the Open Pool, `submission.parquet` and the result files that contain train.csv labels
(`results/folds.csv`, `results/stylometric_features.csv`, `results/oof_predictions.csv`) are in `.gitignore`.

## How to reproduce

Install the pinned packages (`pip install -r requirements.txt`) and run, from the `solution-b/` folder:

```bash
python experiments.py --data-dir data --open-pool ../open_pool/ntl_open_pool.parquet --folds-for-all 1
                                                                 # -> results/ (~3 hours, see below)
python figures.py                                                # -> figures/ (< 1 min)
python make_results.py                                           # -> results.md (seconds)
```

Without `--open-pool` the same command takes about 4-10 minutes, but then rung 5 (the final model) and fig3 are
skipped. `figures.py` and `make_results.py` also read `results/stylometric_features.csv` and
`results/oof_predictions.csv`, which are not committed (they contain train.csv labels), so run `experiments.py` first.

**Memory and time with the Open Pool** (measured in Docker, 12 cores, 16 GB RAM). The Open Pool part trains the
final train-only model (rung 4a) again on each training fold plus the first n pool passages, for
n = 0, 10,000, 50,000, 100,000 and all 245,586 (the learning curve, fig3). The model is not changed for the
scale: the same `LogisticRegression` (lbfgs, C=3, float64) on every row. Its cost grows with the number of rows:

| pool rows per fold | time per fold | peak RAM per fold | folds side by side |
|---|---|---|---|
| 10,000 | ~1.5 min (95 lbfgs iterations) | ~2.7 GB | 5 |
| 50,000 | ~9 min | ~4 GB | 2 |
| 100,000 | 22.5 min alone, 29 min with two side by side | ~5.2 GB | 2 |
| all 245,586 | 65 min (vectorizing ~6 min, the rest is the lbfgs fit) | 11.6 GB peak (while the sparse blocks are glued together; ~7.5 GB during the fit) | 1 |

All five folds of the whole pool would take about 5.5 hours on their own, so we ran that point on **fold 0 only**
(`--folds-for-all 1`). It is labelled "reduced" in `learning_curve.csv`, fig3 and results.md, and rung 5 uses the
largest size that ran on all 5 folds (100,000 rows). Two more changes keep the memory under 16 GB:
`experiments.py` runs the big points one or two folds at a time (`pool_jobs()`), and the TF-IDF vocabulary and
IDF weights are learned from the first 60,000 training rows of the fold (`VOCAB_ROWS` in `common.py`; this
affects only the 100,000-row and whole-pool points). Each fold's predictions are saved in `results/oof/` as soon
as they are ready: if the run stops, start it again with `--reuse-pool-curve` and the finished folds are loaded
instead of retrained (that is how our run was finished, after an interrupted first attempt).
`--pool-sizes 0,10000,50000` runs a shorter learning curve, and `--folds-for-all 5` runs the full one if you have
the time.

**Docker** (the environment all reported numbers come from). Build the image once, then run the scripts in it.
In Git Bash on Windows, `MSYS_NO_PATHCONV=1` stops Git Bash from rewriting the paths, and `$(pwd -W)` gives a
Windows path (`C:/...`) that Docker can mount; with plain `$PWD`, Docker may silently mount an empty folder.

```bash
cd solution-b
docker build -t ntl-sklearn .
MSYS_NO_PATHCONV=1 docker run --rm -v "$(pwd -W)/..:/work" -v "PATH_WITH_TRAIN_CSV:/data:ro" \
    -w /work/solution-b ntl-sklearn python experiments.py --data-dir /data \
    --open-pool /work/open_pool/ntl_open_pool.parquet --folds-for-all 1
```

(On Linux/macOS drop `MSYS_NO_PATHCONV=1` and use `$PWD` instead of `$(pwd -W)`.) The Open Pool is found at
`/work/open_pool/` because the whole repository is mounted at `/work`. Docker Desktop must be allowed to use
about 14 GB of RAM (Settings -> Resources), otherwise the whole-pool fold is killed. Add `--reuse-pool-curve` to
continue an interrupted run.

### On Kaggle (submission)

This is a code competition: the submission is made by a notebook that runs with the internet off. There are two
ways to set it up: by hand in the browser, or with the Kaggle CLI and the files in `kaggle/`.

**By hand (notebook in the browser)**

1. Create a notebook. *Add Input* -> the competition data, and the Open Pool dataset (the final model needs it):
   either the public Open Pool dataset `crtproduction/name-that-llm-open-pool` (linked from discussion 752766), or upload your own copy of
   `ntl_open_pool.parquet` as a private Kaggle dataset (*Datasets -> New Dataset*) and attach that.
2. Upload `common.py`, `openpool.py`, `submit.py` and `results/summary.json` as a Kaggle dataset and attach it.
3. Turn the internet off and run (replace the two dataset folder names with yours; check them with
   `!ls /kaggle/input`):
   ```
   !cp /kaggle/input/YOUR_DATASET/*.py .
   !mkdir -p results && cp /kaggle/input/YOUR_DATASET/summary.json results/
   !python submit.py --open-pool /kaggle/input/OPEN_POOL_DATASET/ntl_open_pool.parquet
   ```
   `submit.py` finds the competition data under `/kaggle/input/...`, uses `results/summary.json` (or, if that
   file is missing, the `FINAL_CONFIG` copy inside `submit.py`), drops Open Pool rows that copy a train or
   **test** passage, and writes `/kaggle/working/submission.parquet`. It stops with an error if the final
   configuration needs the Open Pool and `--open-pool` is missing, and it checks that the ids are unique and
   every label is one of the 18 train labels. The final configuration trains on all of train.csv plus the
   first `pool_rows` = 100,000 passages of the shuffled pool (the size that was cross-validated on 5 folds):
   about 5 GB of RAM and roughly 25 minutes on CPU (estimated from the 22.5-minute 100,000-row fold). `--pool-rows all`
   trains on the whole pool instead (about 12 GB of RAM and 65-70 minutes; a Kaggle CPU notebook has 30 GB); that is what the fold-0-only learning-curve point measured, not the 5-fold rung 5.
4. *Save Version* -> *Save & Run All (Commit)*. When it has finished, open the version and press
   *Submit to Competition* (the notebook's output `submission.parquet` is what gets scored).

**With the Kaggle CLI** (`pip install kaggle`, then log in with your own API token from Kaggle -> Settings -> API;
never commit the token). Replace the user name `karlmartinlokk` in the two metadata files with yours.

1. Upload the code as a private dataset. Put `common.py`, `openpool.py`, `submit.py`, `results/summary.json` and
   `kaggle/code-dataset-metadata.json` (renamed to `dataset-metadata.json`) into one empty folder and run
   `kaggle datasets create -p FOLDER` (later updates: `kaggle datasets version -p FOLDER -m "message"`).
2. Push the notebook: copy `kaggle/run.py` and `kaggle/kernel-metadata.json` into another folder and run
   `kaggle kernels push -p FOLDER`. `kernel-metadata.json` makes it a private CPU script with the internet off and
   attaches the competition data (`name-that-llm`), the code dataset (`karlmartinlokk/ntl-solution-b-code`) and
   the public Open Pool dataset [`crtproduction/name-that-llm-open-pool`](https://www.kaggle.com/datasets/crtproduction/name-that-llm-open-pool).
   `run.py` finds the code and `ntl_open_pool.parquet` under `/kaggle/input`, copies the code into
   `/kaggle/working`, runs `submit.py --open-pool ...` and leaves only `submission.parquet` in the output.
3. Follow the run with `kaggle kernels status karlmartinlokk/ntl-solution-b-submit`. When it is complete, submit
   the notebook's output to the competition (on the notebook's page: *Submit to Competition*, or
   `kaggle competitions submit name-that-llm -k karlmartinlokk/ntl-solution-b-submit -f submission.parquet -v VERSION -m "solution-b"`).

## Validation and leakage rules

- **Folds:** `StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=42)` with `groups=prompt_id`,
  computed once (`results/folds.csv`) and reused by every configuration, including the Open Pool runs.
- **Score:** balanced accuracy (the competition metric). We report the mean +- std of the 5 per-fold scores
  and the pooled out-of-fold score. Only `train.csv` passages are ever scored.
- **No fitting on validation text:** every vectorizer, scaler and model is fitted on the training rows of the fold
  only (including the TF-IDF vocabulary). The one data-wide step is the label-free choice of which stylometric
  columns are constant; `experiments.py` checks that every training fold on its own gives the same list.
- **Open Pool:** rows only ever go on the training side. Dropped: rows the curators flagged as written for a
  `train.csv` prompt, duplicates inside the pool, and exact copies (after whitespace normalisation) and near
  copies (at least half of their 8-word sequences found in one passage, ignoring case, punctuation and markdown)
  of ANY `train.csv` passage or a `test.csv` passage. A pool passage that answers a held-out train prompt in
  different words cannot be detected (the pool's prompt ids are not train.csv's); the curators say they removed
  those. See results.md for the counts.
- **Seeds:** `SEED = 42` for the folds, every model (LightGBM with `deterministic=True`, fixed `n_jobs`) and the
  Open Pool shuffling.

## Deviations from the spec (and why)

| Spec said | We did | Why |
|---|---|---|
| Stratified 5-fold CV | `StratifiedGroupKFold` on `prompt_id`, fixed once | The test prompts never appear in train.csv. With plain stratified folds, passages for the same prompt land in both train and validation, and shared topic words inflate the score. |
| (not specified) | Vectorizers, scalers and models are fitted only on the training rows of each fold | Fitting even an unsupervised TF-IDF vocabulary on validation text lets information from the held-out prompts leak into training. |
| Drop Open Pool rows matching a test passage | Also drop rows matching ANY train.csv passage (exactly or nearly), flagged train-prompt rows, and in-pool duplicates | A pool copy of a validation passage would put that passage's label into the training fold. |
| (not specified) | C / alpha / weights are chosen on the same grouped folds that report the score | With 2,699 rows a separate tuning split would be too small. The best scores are therefore slightly optimistic (said in results.md). |
| Classifier sweep with LinearSVC and SGD | Scored with their own predictions; softmax of their scores where probabilities are needed | Wrapping them in `CalibratedClassifierCV` (first version) changed their predictions and lowered their scores. Balanced accuracy only needs the predicted class. |
| Train on train.csv + Open Pool | With the pool, the TF-IDF vocabulary/IDF is learned from the first 60,000 training rows of the fold | Learning it from all ~248,000 rows does not fit into 16 GB of RAM. The model is still trained on all rows. Only the 100,000-row and whole-pool points are affected. |
| Open Pool of 254,561 passages | Version v18 with 245,586 passages | That is the version we downloaded; the curators removed rows since (their `removal_summary.csv`). Our loader dropped none of the 245,586 (no duplicates, copies of train.csv passages or flagged rows). |
| Learning curve 0 / 10k / 50k / 100k / all, each on the 5 folds | 0, 10k, 50k and 100k on all 5 folds; **all (245,586) on fold 0 only**, labelled "reduced" | One whole-pool fold takes 65 minutes and peaks at 11.6 GB of RAM, so only one fits at a time and 5 folds would take about 5.5 hours on our 16 GB laptop (on top of ~3 hours for the rest). The fold-0 point is compared with fold 0 of the other sizes (fig3, results.md). |
| Rung 5 = final model + all Open Pool rows | Rung 5 = final model + the first 100,000 rows of the shuffled pool | The largest size we could cross-validate on all 5 folds, so rung 5 is comparable with the other rungs. `submit.py --pool-rows all` trains on the whole pool if you prefer to trust the fold-0 point. |
| (solver choice at scale) | No change: the same lbfgs `LogisticRegression(C=3)`, float64, every row, also for the 0-row point | Keeping the model identical makes the learning curve compare like with like, and the 0-row point is exactly rung 4a. A faster solver (SGD / saga) would have needed new tuning. C was not re-tuned with the pool. |
| Stylometric line / bullet / bold / header / emoji counts, stock opening phrase | Computed, but dropped from modelling | They are constant in train.csv (the hosts removed the markdown), so they carry no information. The code stays in case test or Open Pool text has them. |
| "Check the metric" | Settled: balanced accuracy | So no calibrated probabilities are needed for scoring, but class balance matters: `class_weight="balanced"` from rung 3 on. |

## Figures and font sizes

All text in the figures is at least 14 pt when a figure is printed at its natural size: fig1 11 x 6.5 in,
fig2 15 x 13.5 in, fig3 10 x 6.5 in, fig4 16 x 10 in (poster size). If you shrink a figure to fit a narrow
report column, the fonts shrink with it. All four PDFs are pure vector graphics.

## Expected runtimes

Measured in Docker on an otherwise idle 12-core machine with 16 GB RAM: `experiments.py` without the Open Pool
about 4 minutes (up to 10 on a busy machine); `figures.py` and `make_results.py` under a minute; `submit.py` without the pool about a
minute. With the Open Pool and `--folds-for-all 1`, `experiments.py` takes about 3 hours from scratch
(per-fold times in the table under "How to reproduce"); with all 5 folds of the whole pool it would be about
7.5 hours. `submit.py` with the final 100,000 pool rows takes roughly 25 minutes (estimated). Running other heavy jobs at the
same time can make it several times slower (each run starts up to 5 worker processes); lower `--jobs` to share
the CPU.

## Possible future work

The Open Pool file has more columns than we use (we only read `text`, `model` and the two train-prompt flags):
`prompt_canon` (about 36,000 prompt groups, which could be used to group the pool rows by prompt, e.g. for
prompt-grouped folds on the pool itself), `match_weight` (a per-row weight from the curators) and
`flag_kb_proxy` (set on about 90,000 rows). They are outside the spec, so we did not build on them.

## Labelled extras

Nothing in the scripts is unused, but some code paths are idle on the current data: the zero-variance
stylometric columns (computed, dropped), the prompt-flag and test-copy checks in `openpool.py` (no flags set;
test.csv only exists on Kaggle), and `--reuse-pool-curve` (only needed after an interrupted Open Pool run).
`--pool-sizes` and `--folds-for-all` only change how much of the learning curve is run.

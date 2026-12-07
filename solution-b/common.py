"""
Shared code for solution B (experiments.py, submit.py, figures.py and make_results.py all import it).

What lives here:
  - SEED and other constants
  - finding and loading train.csv / test.csv
  - the fixed grouped fold assignment (computed once, reused by every configuration)
  - the feature builders (word TF-IDF, char TF-IDF, stylometric features)
  - the classifiers, all behind one function: fit_predict_proba()
  - predict_member() / predict_config(), shared by experiments.py and submit.py
  - balanced-accuracy helpers

Everything that is "fitted" (vectorizers, scalers, models) is fitted inside the functions below on the
rows we pass in as training rows only. The caller decides which rows those are.
"""
import re
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import scipy.sparse as sp
from scipy.special import softmax
from sklearn.dummy import DummyClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression, SGDClassifier
from sklearn.metrics import balanced_accuracy_score
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.preprocessing import StandardScaler
from sklearn.svm import LinearSVC

SEED = 42
N_FOLDS = 5
# With the Open Pool a training fold has ~250,000 passages. Learning the TF-IDF vocabulary on all of them needs
# more memory than our 16 GB machine has, so the vocabulary and IDF weights are learned on the first
# VOCAB_ROWS training rows only (the train.csv rows come first, then a random part of the Open Pool), and then
# every training row is transformed with it. Without the Open Pool a fold has ~2,200 rows, so nothing changes.
VOCAB_ROWS = 60_000

# LightGBM 4.6 + scikit-learn 1.7 print "X does not have valid feature names" even though we pass
# plain numpy arrays both times. It is harmless, so we hide it to keep the logs readable.
warnings.filterwarnings("ignore", message="X does not have valid feature names")
HERE = Path(__file__).resolve().parent

# Where train.csv / test.csv can be. The first folder that has the file wins.
# The two /kaggle paths are the ones the competition data is mounted at in a Kaggle notebook.
DATA_DIRS = ["/kaggle/input/competitions/name-that-llm", "/kaggle/input/name-that-llm",
             str(HERE / "data"), "data"]

# Keeps words AND every single punctuation mark / symbol as its own token.
# The default sklearn pattern (?u)\b\w\w+\b throws away punctuation and 1-letter words,
# but em dashes, semicolons and quote styles are exactly what tells the models apart.
PUNCT_TOKEN_PATTERN = r"(?u)\b\w+\b|[^\w\s]"


# ----------------------------------------------------------------------------- data
def find_data_file(name, data_dir=None):
    """Return the path of train.csv / test.csv, or None if it is nowhere to be found."""
    dirs = ([data_dir] if data_dir else []) + DATA_DIRS
    for d in dirs:
        p = Path(d) / name
        if p.exists():
            return p
    # Kaggle sometimes mounts the competition under a different folder name: search for it.
    if Path("/kaggle/input").exists():
        hits = sorted(Path("/kaggle/input").rglob(name))
        if hits:
            return hits[0]
    return None


def load_train(data_dir=None):
    """Returns (train DataFrame with an integer column 'y', sorted list of the 18 labels)."""
    path = find_data_file("train.csv", data_dir)
    if path is None:
        raise FileNotFoundError("train.csv not found: pass --data-dir or put it in solution-b/data/")
    print(f"train: {path}")
    train = pd.read_csv(path)
    train["text"] = train["text"].fillna("").astype(str)
    labels = sorted(train["model"].unique())
    train["y"] = train["model"].map({label: i for i, label in enumerate(labels)})
    return train.reset_index(drop=True), labels


def load_test(data_dir=None):
    """Returns the test DataFrame, or None when test.csv is not available (it is only on Kaggle)."""
    path = find_data_file("test.csv", data_dir)
    if path is None:
        return None
    print(f"test: {path}")
    test = pd.read_csv(path)
    test["text"] = test["text"].fillna("").astype(str)
    return test.reset_index(drop=True)


def normalise_whitespace(text):
    """'a  b\n c' -> 'a b c'. Used to find duplicates that only differ in spacing."""
    return " ".join(str(text).split())


# ----------------------------------------------------------------------------- folds
def make_folds(train):
    """
    One fold number (0-4) per train row. Whole prompts are held out together (groups=prompt_id),
    because the hidden test set only has prompts that never appear in train.csv.
    Stratified so every fold has roughly the same number of passages per model.
    """
    cv = StratifiedGroupKFold(n_splits=N_FOLDS, shuffle=True, random_state=SEED)
    folds = np.full(len(train), -1)
    for k, (_, va) in enumerate(cv.split(train["text"], train["y"], groups=train["prompt_id"])):
        folds[va] = k
    assert (folds >= 0).all()
    return folds


# ----------------------------------------------------------------------------- text features
def make_vectorizer(kind):
    """A new, unfitted TF-IDF vectorizer of the given kind."""
    if kind == "baseline_word":
        # sklearn defaults: lowercases, drops punctuation and 1-letter words, unigrams only
        return TfidfVectorizer()
    if kind == "raw_word":
        # same as the baseline, but keeps case and punctuation (rung 2)
        return TfidfVectorizer(lowercase=False, token_pattern=PUNCT_TOKEN_PATTERN)
    if kind == "word12":
        # word 1-2 grams on raw text, used together with the char n-grams (rung 3)
        return TfidfVectorizer(lowercase=False, token_pattern=PUNCT_TOKEN_PATTERN, ngram_range=(1, 2),
                               sublinear_tf=True, min_df=2, max_features=300_000)
    if kind == "char":
        # character 2-5 grams inside word boundaries; keeps case, punctuation, dashes, quotes
        return TfidfVectorizer(analyzer="char_wb", ngram_range=(2, 5), sublinear_tf=True, min_df=3,
                               max_features=300_000, lowercase=False)
    raise ValueError(f"unknown vectorizer kind {kind}")


# Which vectorizers make up each named text feature set.
TEXT_FEATURE_SETS = {
    "baseline_word": ["baseline_word"],
    "raw_word": ["raw_word"],
    "char_word": ["char", "word12"],
    "char": ["char"],
    "word12": ["word12"],
}


def build_text_features(feature_set, train_texts, other_texts):
    """
    Fit the vectorizer(s) of `feature_set` on train_texts ONLY, then transform both lists.
    Returns (X_train, X_other) as sparse matrices. Several vectorizers are glued side by side.
    Only the first VOCAB_ROWS training texts are used to learn the vocabulary (see VOCAB_ROWS above).
    """
    train_parts, other_parts = [], []
    for kind in TEXT_FEATURE_SETS[feature_set]:
        vec = make_vectorizer(kind)
        if len(train_texts) <= VOCAB_ROWS:
            train_parts.append(vec.fit_transform(train_texts))
        else:
            vec.fit(train_texts[:VOCAB_ROWS])
            train_parts.append(vec.transform(train_texts))
        other_parts.append(vec.transform(other_texts))
    return sp.hstack(train_parts).tocsr(), sp.hstack(other_parts).tocsr()


# ----------------------------------------------------------------------------- stylometric features
STOCK_OPENINGS = ("great question", "certainly", "of course", "absolutely", "sure", "here's", "here is",
                  "what a", "ah,", "i'd be happy", "as an ai", "good question", "okay", "ok,")
EMOJI_PATTERN = r"[\U0001F000-\U0001FAFF☀-➿]"


def stylometric_row(text):
    """About 20 hand-made numbers describing one passage's style."""
    words = text.split()
    n_words = max(len(words), 1)
    letters = [c for c in text if c.isalpha()]
    sentences = [s for s in re.split(r"(?<=[.!?])\s+", text.strip()) if s]
    return {
        "n_chars": len(text),
        "n_words": len(words),
        "n_lines": text.count("\n") + 1,
        "n_bullets": len(re.findall(r"(^|\n)\s*([-*•]|\d+\.) ", text)),
        "n_bold": text.count("**"),
        "n_headers": len(re.findall(r"(^|\n)#+ ", text)),
        "n_em_dash": text.count("—"),
        "n_en_dash": text.count("–"),
        "n_emoji": len(re.findall(EMOJI_PATTERN, text)),
        "n_sentences": len(sentences),
        "mean_sentence_words": n_words / max(len(sentences), 1),
        "n_question": text.count("?"),
        "n_exclaim": text.count("!"),
        "n_semicolon": text.count(";"),
        "n_colon": text.count(":"),
        "commas_per_word": text.count(",") / n_words,
        "n_parentheses": text.count("("),
        "n_curly_quotes": len(re.findall(r"[‘’“”]", text)),
        "n_straight_quotes": len(re.findall(r"['\"]", text)),
        "uppercase_share": sum(c.isupper() for c in letters) / max(len(letters), 1),
        "mean_word_len": sum(len(w) for w in words) / n_words,
        "digit_share": sum(c.isdigit() for c in text) / max(len(text), 1),
        "stock_opening": int(text.strip().lower().startswith(STOCK_OPENINGS)),
    }


def stylometric_features(texts):
    """DataFrame with one row per text and one column per stylometric feature."""
    return pd.DataFrame([stylometric_row(t) for t in texts]).astype(float)


def zero_variance_columns(stylo_df):
    """Columns that have the same value in every row (e.g. no passage has a newline). They carry no
    information, so we drop them before modelling. experiments.py runs this once on all of train.csv and
    then checks that every training fold gives the same list, so the choice does not depend on validation
    rows (see check_zero_variance_per_fold in experiments.py)."""
    return [c for c in stylo_df.columns if stylo_df[c].nunique() <= 1]


def append_scaled_stylometric(X_train, X_other, stylo_train, stylo_other, weight):
    """Rung 4a: standardise the stylometric columns (scaler fitted on training rows only), multiply them
    by `weight` so they do not drown out the small TF-IDF values, and glue them to the sparse matrix."""
    scaler = StandardScaler().fit(stylo_train)
    s_train = sp.csr_matrix(scaler.transform(stylo_train) * weight)
    s_other = sp.csr_matrix(scaler.transform(stylo_other) * weight)
    return sp.hstack([X_train, s_train]).tocsr(), sp.hstack([X_other, s_other]).tocsr()


# ----------------------------------------------------------------------------- classifiers
def make_classifier(name, param, class_weight="balanced"):
    """
    name:  "logreg" (param = C), "linearsvc" (param = C), "sgd" (param = alpha), "lgbm" (param unused).
    LinearSVC and SGD (hinge loss) have no predict_proba; fit_predict_proba turns their scores into
    probability-like numbers (see there).
    """
    if name == "logreg":
        return LogisticRegression(C=param, class_weight=class_weight, max_iter=2000, random_state=SEED)
    if name == "linearsvc":
        return LinearSVC(C=param, class_weight=class_weight, max_iter=5000, random_state=SEED)
    if name == "sgd":
        return SGDClassifier(loss="hinge", alpha=param, class_weight=class_weight, max_iter=1000, tol=1e-4,
                             random_state=SEED)
    if name == "majority":
        # rung 0 reference: always predicts the most common training label -> balanced accuracy 1/18
        return DummyClassifier(strategy="most_frequent")
    if name == "lgbm":
        from lightgbm import LGBMClassifier  # imported here so the rest works without lightgbm
        # Small trees, because we only have ~2,000 training rows per fold.
        return LGBMClassifier(n_estimators=300, learning_rate=0.05, num_leaves=15, min_child_samples=10,
                              class_weight=class_weight, random_state=SEED, deterministic=True,
                              force_row_wise=True, n_jobs=2, verbose=-1)
    raise ValueError(f"unknown classifier {name}")


def fit_predict_proba(clf_name, param, X_train, y_train, X_other, n_classes, class_weight="balanced"):
    """Fit one classifier on the training rows and return an (n_other x n_classes) probability matrix.
    Columns are always the classes 0..n_classes-1, even if a class is missing from y_train."""
    model = make_classifier(clf_name, param, class_weight)
    model.fit(X_train, y_train)
    if hasattr(model, "predict_proba"):
        proba = model.predict_proba(X_other)
    else:
        # LinearSVC and hinge-loss SGD only give one score per class. softmax turns the scores into positive
        # numbers that sum to 1, and the largest score stays the largest, so argmax gives exactly the model's
        # own predict(). These are NOT calibrated probabilities. That is fine for balanced accuracy; they
        # would only be averaged with other models if LinearSVC or SGD won the rung-3 sweep.
        # (An earlier version used CalibratedClassifierCV here; its one-vs-rest sigmoids changed the
        # predictions and lowered these models' balanced accuracy, see results.md.)
        proba = softmax(model.decision_function(X_other), axis=1)
    full = np.zeros((proba.shape[0], n_classes))
    full[:, model.classes_] = proba
    return full


# ----------------------------------------------------------------------------- configurations
# A "member" is one model, described by a small dict, for example
#   {"features": "char_word", "clf": "logreg", "param": 10, "class_weight": "balanced", "stylo_weight": None}
#   features: a key of TEXT_FEATURE_SETS, or "stylo" for the stylometric columns alone
#   stylo_weight: if set, the scaled stylometric columns are appended to the text features (rung 4a)
# A "config" is what we finally predict with: one or more members and their weights, e.g.
#   {"name": "...", "members": [member1, member2], "weights": [0.7, 0.3]}
# Its probabilities are the weighted average of the members' probabilities.
# experiments.py and submit.py both go through these two functions, so they cannot drift apart.

def describe_member(member):
    """Short human-readable text such as 'logreg C=10, class_weight=balanced'."""
    parts = [member["clf"]]
    if member.get("param") is not None:
        parts.append(f"{'alpha' if member['clf'] == 'sgd' else 'C'}={member['param']:g}")
    parts.append(f"class_weight={member.get('class_weight', 'balanced')}")
    if member.get("stylo_weight"):
        parts.append(f"stylo_weight={member['stylo_weight']:g}")
    return ", ".join(parts)


def predict_member(member, train_texts, train_stylo, y_train, other_texts, other_stylo, n_classes):
    """Fit one member on the training rows and return probabilities for the other rows.
    train_stylo / other_stylo are numpy arrays of the stylometric columns (same rows as the texts)."""
    if member["features"] == "stylo":
        X_train, X_other = train_stylo, other_stylo
    else:
        X_train, X_other = build_text_features(member["features"], train_texts, other_texts)
        if member.get("stylo_weight"):
            X_train, X_other = append_scaled_stylometric(X_train, X_other, train_stylo, other_stylo,
                                                         member["stylo_weight"])
    return fit_predict_proba(member["clf"], member.get("param"), X_train, y_train, X_other, n_classes,
                             member.get("class_weight", "balanced"))


def predict_config(config, train_texts, train_stylo, y_train, other_texts, other_stylo, n_classes):
    """Weighted average of the members' probabilities."""
    total = np.zeros((len(other_texts), n_classes))
    for member, weight in zip(config["members"], config["weights"]):
        if weight == 0:
            continue
        total += weight * predict_member(member, train_texts, train_stylo, y_train, other_texts,
                                         other_stylo, n_classes)
    return total / sum(config["weights"])


# ----------------------------------------------------------------------------- scores
def fold_scores(y, pred, folds, fold_ids=None):
    """Balanced accuracy of each fold separately (one number per fold in fold_ids, default all N_FOLDS)."""
    fold_ids = range(N_FOLDS) if fold_ids is None else fold_ids
    return [balanced_accuracy_score(y[folds == k], pred[folds == k]) for k in fold_ids]


def summarise(y, proba_or_pred, folds, fold_ids=None):
    """mean and std of the per-fold balanced accuracy, plus the pooled out-of-fold balanced accuracy
    (all 2,699 out-of-fold predictions scored at once).
    fold_ids: only score these folds (used for a learning-curve point that was too slow to run on all 5
    folds); the pooled score then uses only the rows of those folds."""
    fold_ids = list(range(N_FOLDS)) if fold_ids is None else list(fold_ids)
    pred = proba_or_pred.argmax(1) if proba_or_pred.ndim == 2 else proba_or_pred
    per_fold = fold_scores(y, pred, folds, fold_ids)
    rows = np.isin(folds, fold_ids)
    return {"ba_mean": float(np.mean(per_fold)), "ba_std": float(np.std(per_fold)),
            "oof_ba": float(balanced_accuracy_score(y[rows], pred[rows])),
            "fold_scores": [float(s) for s in per_fold], "fold_ids": fold_ids}

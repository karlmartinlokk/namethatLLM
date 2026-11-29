"""
Name That LLM - submission pipeline (offline, 2x T4, < 9 h).

  1. 4-view stylometric LinearSVC  (+ a prompt-centred twin)        [CPU]
  2. LoRA sequence-classifier readouts, one subprocess per backbone [GPU, 2 in parallel]
  3. Weighted log-prob blend
  4. Data-driven typography masks (e.g. classes that never emit curly quotes)
  5. Sinkhorn prior-shift balancing (balanced accuracy rewards equal recall)
  -> /kaggle/working/submission.parquet  (id, model)

Usage in a Kaggle notebook cell:      !python submit.py
Local validation of the CPU branch:   python submit.py --cv
If you have LoRA OOF folders:         python submit.py --cv --oof /path/lora_qwen3_8b_f   (suffix 0..4)
"""
import argparse, json, os, re, subprocess, sys, time
from pathlib import Path

import numpy as np
import pandas as pd
import scipy.sparse as sp
from scipy.special import log_softmax, softmax
from sklearn.cluster import AgglomerativeClustering
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import adjusted_rand_score, balanced_accuracy_score
from sklearn.model_selection import GroupKFold
from sklearn.svm import LinearSVC

# ----------------------------------------------------------------------------- config
DATA_DIRS = ["/kaggle/input/competitions/name-that-llm", "/kaggle/input/name-that-llm", "data"]
WORK = Path("/kaggle/working") if Path("/kaggle/working").exists() else Path(".")

# Fill these with your Kaggle Dataset / Model paths. Missing paths are skipped automatically.
BACKBONES = [
    dict(name="qwen3_14b", base="/kaggle/input/qwen-3/transformers/14b/1",
         adapter="/kaggle/input/ntl-lora-qwen3-14b", w=3.0),
    dict(name="qwen3_8b", base="/kaggle/input/qwen-3/transformers/8b/1",
         adapter="/kaggle/input/ntl-lora-qwen3-8b", w=2.0),
    dict(name="qwen25_14b", base="/kaggle/input/qwen2.5/transformers/14b-instruct/1",
         adapter="/kaggle/input/ntl-lora-qwen25-14b", w=2.5),
    dict(name="llama31_8b", base="/kaggle/input/llama-3.1/transformers/8b-instruct/1",
         adapter="/kaggle/input/ntl-lora-llama31-8b", w=1.0),
]
SVC_W = 1.5          # plain 4-view SVC
SVC_C_W = 1.0        # prompt-centred SVC twin
CENTER_LAMBDA = 0.35 / 1.35   # damped centring (full centring hurts small test clusters)
SVC_TEMP = 4.0       # decision_function -> log-prob temperature (refit by --cv)
MASK_PEN = 6.0       # log-prob penalty for "class never shows this glyph in train"
MASK_MIN_SUPPORT = 25
SINK_RHO = 1.0       # target marginals = rho*uniform + (1-rho)*predicted ; 1.0 = exact balance
SINK_ITERS = 100
MAX_LEN = 512
SEED = 42

FUNCTION_WORDS = set("""a about above after again against all also although am an and any are as at be because been
before being below between both but by can could did do does doing down during each either even ever every few for from
further had has have having he her here hers herself him himself his how however i if in into is it its itself just
least less like may me might more most much must my myself neither no nor not now of off often on once only or other
our ours ourselves out over own perhaps quite rather really same shall she should since so some such than that the
their theirs them themselves then there therefore these they this those though through thus to too under until up upon
us very was we were what when where whether which while who whom whose why will with within without would yet you your
yours yourself yourselves""".split())

TYPO_PATTERNS = {
    "curly_apos": r"[’‘]", "curly_dquote": r"[“”]", "spaced_emdash": r" — ",
    "tight_emdash": r"\S—\S", "en_dash": r"–", "ellipsis_char": r"…", "markdown_bold": r"\*\*",
    "markdown_head": r"(^|\n)#", "bullet": r"(^|\n)\s*[-*•] ", "newline": r"\n", "semicolon": r";",
    "nbsp": " ", "arrow": r"[→⟶]", "double_space": r"\S  \S",
}


# ----------------------------------------------------------------------------- utils
def find_file(name):
    for d in DATA_DIRS:
        p = Path(d) / name
        if p.exists():
            return p
    hits = sorted(Path("/kaggle/input").rglob(name)) if Path("/kaggle/input").exists() else []
    if hits:
        print(f"using {hits[0]}")
        return hits[0]
    raise FileNotFoundError(f"{name} not found - attach the competition data via Add Input")


def shape_text(t):
    t = re.sub(r"[A-Z]+", "A", t)
    t = re.sub(r"[a-z]+", "a", t)
    return re.sub(r"[0-9]+", "0", t)


def fw_text(t):
    return " ".join(w if w in FUNCTION_WORDS else ("P" if not w.isalnum() else "X")
                    for w in re.findall(r"\w+|[^\w\s]", t.lower()))


def build_views(all_texts):
    vecs = [
        TfidfVectorizer(analyzer="word", ngram_range=(1, 2), max_features=60000, min_df=2,
                        sublinear_tf=True, lowercase=False, token_pattern=r"(?u)\b\w+\b|[^\w\s]"),
        TfidfVectorizer(analyzer="char", ngram_range=(3, 5), max_features=80000, min_df=3,
                        sublinear_tf=True, lowercase=False),
        TfidfVectorizer(analyzer="char", ngram_range=(1, 4), max_features=25000, min_df=3,
                        sublinear_tf=True, lowercase=False, preprocessor=shape_text),
        TfidfVectorizer(analyzer="word", ngram_range=(1, 3), max_features=20000, min_df=2,
                        sublinear_tf=True, lowercase=False, token_pattern=r"\S+", preprocessor=fw_text),
    ]
    mats = [v.fit_transform(all_texts) for v in vecs]  # unsupervised fit on train+test text (transductive vocab)
    return sp.hstack(mats).tocsr()


def group_mean_matrix(groups):
    """Sparse n x n operator P with (P X)_i = mean of X over rows in i's group."""
    groups = np.asarray(groups)
    _, inv, cnt = np.unique(groups, return_inverse=True, return_counts=True)
    n = len(groups)
    G = sp.csr_matrix((np.ones(n), (np.arange(n), inv)))
    D = sp.diags(1.0 / cnt)
    return (G @ D @ G.T).tocsr()


def center(X, groups, lam):
    return (X - lam * (group_mean_matrix(groups) @ X)).tocsr()


def topic_matrix(texts):
    v = TfidfVectorizer(stop_words="english", min_df=1, sublinear_tf=True, max_features=50000)
    return v.fit_transform(texts)


def cluster_prompts(texts, threshold):
    """Recover hidden prompt groups in test from topical overlap."""
    if len(texts) < 2:
        return np.zeros(len(texts), dtype=int)
    T = topic_matrix(texts).toarray().astype(np.float32)
    ac = AgglomerativeClustering(n_clusters=None, metric="cosine", linkage="average",
                                 distance_threshold=threshold)
    return ac.fit_predict(T)


def subsample_groups(prompt_ids, rng, kmin=1, kmax=3):
    """Pseudo-groups inside a train prompt of size 1..3 to mimic test cluster sizes."""
    out = np.empty(len(prompt_ids), dtype=object)
    for p in np.unique(prompt_ids):
        idx = rng.permutation(np.where(prompt_ids == p)[0])
        g, i = 0, 0
        while i < len(idx):
            k = rng.integers(kmin, kmax + 1)
            out[idx[i:i + k]] = f"{p}_{g}"
            g += 1; i += k
    return out


def typo_flags(texts):
    return np.array([[bool(re.search(p, t)) for p in TYPO_PATTERNS.values()] for t in texts])


def typo_mask(train_texts, train_y, test_texts, K):
    """Penalty matrix: if a test text has glyph g and class k NEVER used g in train (with support), penalise."""
    Ftr, Fte = typo_flags(train_texts), typo_flags(test_texts)
    never = np.zeros((Ftr.shape[1], K), dtype=bool)
    for j in range(Ftr.shape[1]):
        if Ftr[:, j].sum() < MASK_MIN_SUPPORT:
            continue
        for k in range(K):
            never[j, k] = Ftr[train_y == k, j].sum() == 0
    pen = (Fte.astype(np.float32) @ never.astype(np.float32)) > 0
    return -MASK_PEN * pen, never


def sinkhorn(logp, rho=SINK_RHO, iters=SINK_ITERS):
    """Re-weight class priors so predicted marginals match target (uniform when rho=1)."""
    n, K = logp.shape
    pred_marg = softmax(logp, 1).mean(0)
    target = rho / K + (1 - rho) * pred_marg
    c = np.zeros(K)
    for _ in range(iters):
        m = softmax(logp + c, 1).mean(0)
        c += np.log(target + 1e-12) - np.log(m + 1e-12)
    return logp + c


def fit_svc(X, y):
    m = LinearSVC(C=0.5, class_weight="balanced", max_iter=5000, random_state=SEED)
    m.fit(X, y)
    return m


def sample_per_prompt(prompt_ids, rng, kmin=1, kmax=3):
    """Row indices with 1..3 random passages per prompt (test-like)."""
    prompt_ids = np.asarray(prompt_ids)
    out = []
    for p in np.unique(prompt_ids):
        idx = np.where(prompt_ids == p)[0]
        out.extend(rng.choice(idx, size=min(len(idx), int(rng.integers(kmin, kmax + 1))), replace=False))
    return np.array(sorted(out))


def tune_threshold(train, rng):
    """Pick the clustering cut that best recovers prompt groups on test-like subsamples."""
    sub = train.iloc[sample_per_prompt(train["prompt_id"], rng)]
    best = (-1, 0.8)
    for th in [0.5, 0.6, 0.7, 0.75, 0.8, 0.85, 0.9, 0.95]:
        ari = adjusted_rand_score(sub["prompt_id"], cluster_prompts(sub["text"].tolist(), th))
        print(f"  cluster threshold {th:.2f}  ARI {ari:.3f}")
        if ari > best[0]:
            best = (ari, th)
    print(f"  -> threshold {best[1]} (ARI {best[0]:.3f})")
    return best[1]


# ----------------------------------------------------------------------------- GPU worker
def run_worker(spec, test_csv, out_path):
    import torch
    from transformers import AutoModelForSequenceClassification, AutoTokenizer, BitsAndBytesConfig
    from peft import PeftModel
    labels = json.load(open(Path(spec["adapter"]) / "labels.json"))
    tok = AutoTokenizer.from_pretrained(spec["adapter"])
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    tok.padding_side = "right"
    bnb = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4",
                             bnb_4bit_compute_dtype=torch.float16, bnb_4bit_use_double_quant=True)
    model = AutoModelForSequenceClassification.from_pretrained(
        spec["base"], num_labels=len(labels), quantization_config=bnb,
        torch_dtype=torch.float16, device_map={"": 0})
    model.config.pad_token_id = tok.pad_token_id
    model = PeftModel.from_pretrained(model, spec["adapter"]).eval()

    texts = pd.read_csv(test_csv)["text"].fillna("").tolist()
    order = np.argsort([len(t) for t in texts])
    out = np.zeros((len(texts), len(labels)), dtype=np.float32)
    bs = 8
    with torch.no_grad():
        for b0 in range(0, len(order), bs):
            idx = order[b0:b0 + bs]
            enc = tok([texts[i] for i in idx], truncation=True, max_length=MAX_LEN,
                      padding=True, return_tensors="pt").to("cuda")
            with torch.autocast("cuda", dtype=torch.float16):
                lg = model(**enc).logits.float()
            out[idx] = torch.log_softmax(lg, -1).cpu().numpy()
    np.save(out_path, out)
    json.dump(labels, open(str(out_path) + ".labels.json", "w"))


def find_base_model():
    """A folder under /kaggle/input with a full model (config.json + weights), not a LoRA adapter."""
    for cfg in sorted(Path("/kaggle/input").rglob("config.json")):
        d = cfg.parent
        if (d / "adapter_config.json").exists():
            continue
        if list(d.glob("*.safetensors")) or list(d.glob("*.bin")):
            return d
    return None


def get_specs():
    specs = [s for s in BACKBONES if Path(s["adapter"]).exists() and Path(s["base"]).exists()]
    if specs or not Path("/kaggle/input").exists():
        return specs
    # auto-detect: every attached LoRA adapter (except validation folds *_f0..*_f9) + the attached base model
    base = find_base_model()
    adapters = [p.parent for p in sorted(Path("/kaggle/input").rglob("adapter_config.json"))
                if not re.search(r"_f\d$", p.parent.name) and (p.parent / "labels.json").exists()]
    if base is None or not adapters:
        print(f"auto-detect: base={base}, adapters={adapters}")
        return []
    return [dict(name=a.name, base=str(base), adapter=str(a), w=2.0) for a in adapters]


def run_backbones(test_csv, labels):
    specs = get_specs()
    print("backbones:", [(s["name"], s["base"], s["adapter"]) for s in specs])
    if not specs:
        print("no LoRA backbones found -> SVC-only submission")
        return []
    try:
        import torch
        n_gpu = max(1, torch.cuda.device_count())
    except Exception:
        n_gpu = 1
    results, queue, running = [], list(enumerate(specs)), {}
    while queue or running:
        free = [g for g in range(n_gpu) if g not in running]
        while queue and free:
            i, s = queue.pop(0); g = free.pop(0)
            out = WORK / f"lp_{s['name']}.npy"
            env = dict(os.environ, CUDA_VISIBLE_DEVICES=str(g))
            p = subprocess.Popen([sys.executable, __file__, "--worker", str(i), "--test", str(test_csv),
                                  "--out", str(out)], env=env)
            running[g] = (p, s, out, time.time())
            print(f"[gpu{g}] started {s['name']}")
        time.sleep(5)
        for g, (p, s, out, t0) in list(running.items()):
            if p.poll() is not None:
                del running[g]
                if p.returncode == 0 and out.exists():
                    lp = np.load(out)
                    blabels = json.load(open(str(out) + ".labels.json"))
                    lp = lp[:, [blabels.index(l) for l in labels]]  # align class order
                    results.append((s["name"], lp, s["w"]))
                    print(f"[gpu{g}] done {s['name']} in {(time.time() - t0) / 60:.1f} min")
                else:
                    print(f"[gpu{g}] FAILED {s['name']} (rc={p.returncode}) - skipped")
    return results


# ----------------------------------------------------------------------------- main paths
def svc_branch(Xtr, ytr, tr_groups, Xte, te_groups):
    """Returns (plain_scores, centred_scores) decision functions for Xte."""
    d1 = fit_svc(Xtr, ytr).decision_function(Xte)
    d2 = fit_svc(center(Xtr, tr_groups, CENTER_LAMBDA), ytr).decision_function(
        center(Xte, te_groups, CENTER_LAMBDA))
    return d1, d2


def postprocess(logp, pen, rho=SINK_RHO):
    return sinkhorn(logp + pen, rho=rho)


def cv_mode(train, labels, oof_prefix=None):
    global SVC_TEMP
    rng = np.random.default_rng(SEED)
    y = train["y"].to_numpy(); K = len(labels)
    print("tuning prompt clustering...")
    th = tune_threshold(train, rng)
    X = build_views(train["text"].tolist())
    d1 = np.zeros((len(train), K)); d2 = np.zeros((len(train), K)); pen = np.zeros((len(train), K))
    for f, (tr, va) in enumerate(GroupKFold(5).split(X, y, train["prompt_id"])):
        tr_g = subsample_groups(train["prompt_id"].to_numpy()[tr], rng)
        va_g = cluster_prompts(train["text"].iloc[va].tolist(), th)  # realistic: no oracle groups
        a, b = svc_branch(X[tr], y[tr], tr_g, X[va], va_g)
        d1[va], d2[va] = a, b
        pen[va], _ = typo_mask(train["text"].iloc[tr].tolist(), y[tr], train["text"].iloc[va].tolist(), K)
        print(f"fold {f}: svc {balanced_accuracy_score(y[va], a.argmax(1)):.4f} "
              f"centred {balanced_accuracy_score(y[va], b.argmax(1)):.4f}")

    # temperature for decision -> log-prob
    best = min(((-(log_softmax(d1 * T, 1)[np.arange(len(y)), y]).mean(), T) for T in
                [1, 2, 3, 4, 6, 8, 12]))
    SVC_TEMP = best[1]
    print(f"SVC temperature -> {SVC_TEMP} (nll {best[0]:.3f})")

    comps = {"svc": (log_softmax(d1 * SVC_TEMP, 1), SVC_W), "svc_c": (log_softmax(d2 * SVC_TEMP, 1), SVC_C_W)}
    if oof_prefix:
        for name in ["lora"]:
            lp = np.full((len(train), K), np.nan)
            for f in range(5):
                d = Path(f"{oof_prefix}{f}")
                if (d / "oof_logp.npy").exists():
                    lp[np.load(d / "oof_idx.npy")] = np.load(d / "oof_logp.npy")
            if not np.isnan(lp).any():
                comps[name] = (lp, 3.0)
                print(f"loaded LoRA OOF: BA {balanced_accuracy_score(y, lp.argmax(1)):.4f}")

    def blend(ws):
        return sum(w * comps[k][0] for k, w in ws.items())

    # coordinate-ascent weight fit on OOF
    ws = {k: v[1] for k, v in comps.items()}
    score = lambda ws_: balanced_accuracy_score(y, (blend(ws_) + pen).argmax(1))
    cur = score(ws)
    for _ in range(3):
        for k in ws:
            for m in [0, 0.5, 0.75, 1.25, 1.5, 2]:
                trial = dict(ws, **{k: ws[k] * m})
                if sum(trial.values()) == 0:
                    continue
                s = score(trial)
                if s > cur + 1e-4:
                    cur, ws = s, trial
    print("fitted weights:", {k: round(v, 3) for k, v in ws.items()}, f"BA {cur:.4f}")

    # evaluate on test-like subsamples (1-3 passages per prompt, natural imbalance) with Sinkhorn
    L = blend(ws)
    for rho in [0.0, 0.35, 0.7, 1.0]:
        bas = []
        for r in range(20):
            sub = sample_per_prompt(train["prompt_id"], rng)
            bas.append(balanced_accuracy_score(y[sub], postprocess(L[sub], pen[sub], rho).argmax(1)))
        print(f"sinkhorn rho={rho:.2f}: BA {np.mean(bas):.4f} ± {np.std(bas):.4f}")
    print(f"no masks / no sinkhorn: BA {balanced_accuracy_score(y, L.argmax(1)):.4f}")


def submit_mode(train, test, labels, test_csv):
    rng = np.random.default_rng(SEED)
    y = train["y"].to_numpy(); K = len(labels)
    t0 = time.time()
    lora = run_backbones(test_csv, labels) if len(test) > 0 else []
    if get_specs() and not lora:
        raise RuntimeError("LoRA model(s) found but all failed to run - check the GPU setting "
                           "(Accelerator must be GPU T4 x2) and the error above.")

    print("tuning prompt clustering...")
    th = tune_threshold(train, rng)
    te_groups = cluster_prompts(test["text"].tolist(), th)
    print(f"test: {len(test)} rows -> {len(set(te_groups))} clusters")

    X = build_views(train["text"].tolist() + test["text"].tolist())
    Xtr, Xte = X[:len(train)], X[len(train):]
    tr_groups = subsample_groups(train["prompt_id"].to_numpy(), rng)
    d1, d2 = svc_branch(Xtr, y, tr_groups, Xte, te_groups)
    L = SVC_W * log_softmax(d1 * SVC_TEMP, 1) + SVC_C_W * log_softmax(d2 * SVC_TEMP, 1)
    for name, lp, w in lora:
        L += w * lp
    pen, never = typo_mask(train["text"].tolist(), y, test["text"].tolist(), K)
    for j, name in enumerate(TYPO_PATTERNS):
        if never[j].any():
            print(f"  mask {name}: never used by {[labels[k] for k in np.where(never[j])[0]]}")
    final = postprocess(L, pen) if len(test) > 1 else L + pen
    pred = [labels[k] for k in final.argmax(1)]

    sub = pd.DataFrame({"id": test["id"].values, "model": pred})
    assert sub["id"].is_unique and sub["model"].isin(labels).all()
    sub.to_parquet(WORK / "submission.parquet", index=False)
    print(sub["model"].value_counts().to_string())
    print(f"wrote {WORK / 'submission.parquet'} in {(time.time() - t0) / 60:.1f} min")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cv", action="store_true")
    ap.add_argument("--oof", default=None, help="prefix of LoRA fold dirs, e.g. /x/lora_qwen3_8b_f")
    ap.add_argument("--worker", type=int, default=None)
    ap.add_argument("--test", default=None)
    ap.add_argument("--out", default=None)
    args = ap.parse_args()

    if args.worker is not None:
        specs = get_specs()
        return run_worker(specs[args.worker], args.test, args.out)

    train = pd.read_csv(find_file("train.csv"))
    train["text"] = train["text"].fillna("")
    labels = sorted(train["model"].unique())
    train["y"] = train["model"].map({l: i for i, l in enumerate(labels)})
    if args.cv:
        return cv_mode(train, labels, args.oof)
    test_csv = find_file("test.csv")
    test = pd.read_csv(test_csv)
    test["text"] = test["text"].fillna("")
    submit_mode(train, test, labels, test_csv)


if __name__ == "__main__":
    main()

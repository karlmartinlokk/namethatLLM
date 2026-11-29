"""
Name That LLM - LoRA sequence-classification fine-tune (QLoRA, fits one 16 GB T4).

Run on a Kaggle GPU notebook (internet ON for training is fine; the submission
notebook is the one that must be offline), or on any bigger GPU you have.

    # full-data model for submission
    python train_lora.py --base /kaggle/input/qwen-3/transformers/8b/1 --out /kaggle/working/lora_qwen3_8b
    # out-of-fold logits for blend-weight fitting (run folds 0..4)
    python train_lora.py --base ... --out /kaggle/working/lora_qwen3_8b_f0 --fold 0

Upload the --out folder as a Kaggle Dataset and point submit.py's BACKBONES at it.
Recommended backbones (what top public solutions use): Qwen3-8B, Qwen3-14B,
Qwen2.5-14B, Llama-3.1-8B. More *diverse* backbones > more epochs on one.
"""
import argparse, json, math, os, random
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.model_selection import GroupKFold
from transformers import (AutoModelForSequenceClassification, AutoTokenizer,
                          BitsAndBytesConfig, get_cosine_schedule_with_warmup)
from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training

DATA_DIRS = ["/kaggle/input/competitions/name-that-llm", "/kaggle/input/name-that-llm", "data"]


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


def augment(text, rng):
    """Light augmentation: occasionally drop trailing sentences (passages are 40-250 words)."""
    if rng.random() < 0.3:
        sents = text.split(". ")
        if len(sents) > 3:
            k = rng.randint(max(2, len(sents) // 2), len(sents) - 1)
            text = ". ".join(sents[:k]) + "."
    return text


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--fold", type=int, default=-1, help="-1 = train on all data")
    ap.add_argument("--n_folds", type=int, default=5)
    ap.add_argument("--epochs", type=float, default=3)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--r", type=int, default=24)          # 'LoRA24' in public notebooks
    ap.add_argument("--alpha", type=int, default=48)
    ap.add_argument("--max_len", type=int, default=448)
    ap.add_argument("--bs", type=int, default=4)
    ap.add_argument("--accum", type=int, default=4)
    ap.add_argument("--smoothing", type=float, default=0.05)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    random.seed(args.seed); np.random.seed(args.seed); torch.manual_seed(args.seed)
    out = Path(args.out); out.mkdir(parents=True, exist_ok=True)

    train = pd.read_csv(find_file("train.csv"))
    labels = sorted(train["model"].unique())
    lab2id = {l: i for i, l in enumerate(labels)}
    train["y"] = train["model"].map(lab2id)

    if args.fold >= 0:
        gkf = GroupKFold(n_splits=args.n_folds)
        tr_idx, va_idx = list(gkf.split(train, groups=train["prompt_id"]))[args.fold]
    else:
        tr_idx, va_idx = np.arange(len(train)), np.array([], dtype=int)
    tr, va = train.iloc[tr_idx], train.iloc[va_idx]

    tok = AutoTokenizer.from_pretrained(args.base)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    tok.padding_side = "right"

    bnb = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4",
                             bnb_4bit_compute_dtype=torch.float16, bnb_4bit_use_double_quant=True)
    model = AutoModelForSequenceClassification.from_pretrained(
        args.base, num_labels=len(labels), quantization_config=bnb,
        torch_dtype=torch.float16, device_map={"": 0})
    model.config.pad_token_id = tok.pad_token_id
    model = prepare_model_for_kbit_training(model, use_gradient_checkpointing=True)
    model = get_peft_model(model, LoraConfig(
        r=args.r, lora_alpha=args.alpha, lora_dropout=0.05, task_type="SEQ_CLS",
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]))
    model.print_trainable_parameters()

    params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=args.lr, weight_decay=0.01)
    steps_per_epoch = math.ceil(len(tr) / (args.bs * args.accum))
    total = int(steps_per_epoch * args.epochs)
    sched = get_cosine_schedule_with_warmup(opt, int(0.06 * total), total)
    scaler = torch.amp.GradScaler("cuda")
    loss_fn = torch.nn.CrossEntropyLoss(label_smoothing=args.smoothing)
    rng = random.Random(args.seed)

    texts, ys = tr["text"].tolist(), tr["y"].to_numpy()
    model.train()
    step = 0
    while step < total:
        order = np.random.permutation(len(tr))
        for b0 in range(0, len(order), args.bs):
            idx = order[b0:b0 + args.bs]
            enc = tok([augment(texts[i], rng) for i in idx], truncation=True,
                      max_length=args.max_len, padding=True, return_tensors="pt").to("cuda")
            with torch.autocast("cuda", dtype=torch.float16):
                logits = model(**enc).logits.float()
            loss = loss_fn(logits, torch.tensor(ys[idx], device="cuda")) / args.accum
            scaler.scale(loss).backward()
            if (b0 // args.bs + 1) % args.accum == 0:
                scaler.unscale_(opt)
                torch.nn.utils.clip_grad_norm_(params, 1.0)
                scaler.step(opt); scaler.update(); opt.zero_grad(set_to_none=True); sched.step()
                step += 1
                if step % 20 == 0:
                    print(f"step {step}/{total} loss {loss.item() * args.accum:.4f}", flush=True)
                if step >= total:
                    break

    model.save_pretrained(out)
    tok.save_pretrained(out)
    json.dump(labels, open(out / "labels.json", "w"))

    if len(va):
        model.eval()
        all_lp = []
        vt = va["text"].tolist()
        with torch.no_grad():
            for b0 in range(0, len(vt), 8):
                enc = tok(vt[b0:b0 + 8], truncation=True, max_length=args.max_len,
                          padding=True, return_tensors="pt").to("cuda")
                with torch.autocast("cuda", dtype=torch.float16):
                    lg = model(**enc).logits.float()
                all_lp.append(torch.log_softmax(lg, -1).cpu().numpy())
        lp = np.concatenate(all_lp)
        np.save(out / "oof_logp.npy", lp)
        np.save(out / "oof_idx.npy", va_idx)
        from sklearn.metrics import balanced_accuracy_score
        print("fold", args.fold, "BA", balanced_accuracy_score(va["y"], lp.argmax(1)))


if __name__ == "__main__":
    main()

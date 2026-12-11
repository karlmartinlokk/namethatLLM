# Name That LLM: Identifying Which AI Model Wrote a Text

*Authors:* Amanda Vaarmann, Kaur Ilison, Karl-Martin Lokk

Our solution to the Kaggle competition [Name That LLM](https://www.kaggle.com/competitions/name-that-llm).

## Motivation and goal

AI-generated text is everywhere, but it is usually unclear which model produced it.
Telling models apart is hard, especially models from the same company, which write very similarly.

*Goal:* given a passage of 40–250 words, predict which of 18 language models
(from OpenAI, Google, Anthropic, Qwen, ZAI and Moonshot AI) wrote it.
Performance is measured with *balanced accuracy* (every model counts equally),
on test passages written for prompts that never appear in the training data.

## Data

The competition's `train.csv`: 2,699 passages (columns `id`, `prompt_id`, `text`, `model`),
written for 150 prompts, about one passage per model per prompt.
The data was already clean, so we use it as given. We deliberately keep case and punctuation,
because those style details are what tells the models apart.

## Approach

Our final solution is *solution A*. We also tried a second, CPU-only approach (*solution B*, below),
but it scored lower on Kaggle, so we did not use it.

*Solution A* (`solution-a/`, GPU):

1. *Fine-tuned language model:* Qwen3-8B fine-tuned as an 18-class classifier with QLoRA
   (4-bit base model + small trainable LoRA layers), so it fits on a free Kaggle T4 GPU.
2. *Style classifier:* a linear classifier (LinearSVC) on four kinds of writing-style features:
   word n-grams, character n-grams, word-shape patterns and function-word sequences,
   plus a version with the shared prompt topic removed.
3. *Combination:* weighted blend of both, a penalty for punctuation a model never uses
   in training, and class balancing (Sinkhorn) to suit the balanced-accuracy metric.

Validation holds out whole prompts (5-fold GroupKFold on `prompt_id`), matching the unseen-prompt
test setting, and scores on 1–3 passages per prompt to mimic the test set.
The TF-IDF vocabulary is fitted only on the training folds.
Blend weights, class-balancing strength, temperature and the prompt-grouping threshold
were all chosen by the best validation score.

*What else we tried: solution B* (`solution-b/`, CPU only, scikit-learn): logistic regression on
TF-IDF character and word n-grams plus 17 stylometric features, trained with 100,000 extra passages from the
[Open Pool](https://www.kaggle.com/competitions/name-that-llm/discussion/752766)
(public Kaggle dataset [`crtproduction/name-that-llm-open-pool`](https://www.kaggle.com/datasets/crtproduction/name-that-llm-open-pool),
passages merged from other competitors' datasets).
The extra data was by far the largest gain in cross-validation (0.370 → 0.478), but on the Kaggle public
leaderboard it scored 0.441, below solution A's 0.460.
Details: [solution-b/README.md](solution-b/README.md) and [solution-b/results.md](solution-b/results.md).

## Results

| Model | Evaluated on | Balanced accuracy |
|---|---|---|
| Majority class | any data | 0.056 |
| TF-IDF + logistic regression (baseline) | held-out prompts | 0.270 |
| Fine-tuned Qwen3-8B | fold 0 (30 held-out prompts) | 0.398 |
| Full pipeline | Kaggle public leaderboard | 0.460 |
| Tried: solution B (scikit-learn + Open Pool) | 5-fold CV, held-out prompts | 0.478 |
| Tried: solution B (scikit-learn + Open Pool) | Kaggle public leaderboard | 0.441 |

"Fine-tuned Qwen3-8B" and "Full pipeline" are solution A.
The models confuse versions of the same family most, e.g. gemini-3.7-flash / gemini-3.8-flash.

## Repository contents

| File | Purpose |
|---|---|
| `solution-a/train_lora.py` | Fine-tunes a language model (e.g. Qwen3-8B) as an 18-class classifier. `--fold k` holds out fold k and saves its predictions for validation. |
| `solution-a/submit.py` | Full prediction pipeline: style classifier, fine-tuned model(s), blending, balancing; writes `submission.parquet`. `--cv` runs validation of the style classifier and post-processing on the training data. |
| `solution-a/prepare.ipynb` | Kaggle notebook (internet on) that downloads the Python packages and the Qwen3-8B base model, so the submission can run offline. |
| `solution-b/` | Solution B: experiments (`experiments.py`), final model and submission (`submit.py`), Kaggle CLI files (`kaggle/`), results (`results.md`, `results/`) and figures (`figures/`). See [solution-b/README.md](solution-b/README.md) for the per-file table. |
| `README.md` | This file. |

## How to reproduce

*Requirements:* a Kaggle account that has joined the competition (the data is only available there).
Python packages: torch, transformers, peft, bitsandbytes, scikit-learn, pandas, pyarrow.

1. *Prepare offline files.* Run `solution-a/prepare.ipynb` on Kaggle with internet on and save its output as a Kaggle Dataset.
2. *Train the model.* Make a Kaggle notebook with GPU T4 ×2, internet on, and the competition data attached.
   Install packages (`pip install -U bitsandbytes peft`), save `train_lora.py` into the notebook, and run:

   ```
   python train_lora.py --base Qwen/Qwen3-8B --out lora_qwen3_8b             # final model
   python train_lora.py --base Qwen/Qwen3-8B --out lora_qwen3_8b_f0 --fold 0  # validation
   ```

   Commit the notebook (Save & Run All) and save the output folders as a Kaggle Dataset.
3. *Validate.* With the competition data attached, run `python submit.py --cv`
   to get the style classifier's validation scores and the tuned blend settings.
4. *Submit.* Make an offline Kaggle notebook (GPU T4 ×2, internet off) with the competition data,
   the trained model Dataset and the Dataset from step 1 attached.
   Set the paths in `BACKBONES` at the top of `submit.py`, run `python submit.py`,
   and submit the notebook to the competition.

*Solution B:* see [solution-b/README.md](solution-b/README.md). In short: put `train.csv` in `solution-b/data/`
and the Open Pool in `open_pool/`, then run `experiments.py`, `figures.py` and `make_results.py`
(Docker image and pinned versions included); `submit.py` makes the submission in an offline Kaggle notebook.

The competition data and the Open Pool are not committed (`.gitignore`); download them from Kaggle.

## Next steps

Realistic easy improvements would come from using open pool data on the fine-tuned Qwen model, our Solution A. The current submission was trained on only official Kaggle data, since we only had the Kaggle free tier GPUs, which have quite strict limitations. Training the fine-tuned model on open pool data would've taken a predicted time of 3 days, which is well over the 9 hour single training session limit and the 30 hour weekly training limit Kaggle provides. Since the competition runs through January, one of us *could* buy the paid tier of Kaggle to let us train more and for longer, with hopes of achieving the initial optimistic goal of reaching top 2000 on the leaderboard.

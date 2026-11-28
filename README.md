# Project B3: Knowledge Distillation and Model Compression

**Whose text should a small model practise on? Distilling `Qwen3-4B` into `Qwen3-0.6B` on GSM8K.**

*AAI2 Practical Project B3 — Technical University of Applied Sciences Ingolstadt (THI)*

---

## 1. Research Question and Experimental Setup

When a small language model learns from a larger teacher's next-token probability distribution, does it matter whose text it practises on? We fine-tune **Qwen3-0.6B** (student, 0.6B parameters) to match the full next-token probabilities of frozen **Qwen3-4B** (teacher, 4.0B parameters) on **GSM8K** grade-school math problems using forward KL divergence ($T=1$), holding the questions, question order, optimizer, learning rate, and update budget (500 steps over 2,000 questions) identical across arms.

Two comparisons in one controlled experiment:

1. **Source of the training text** (same forward KL loss, same 500 updates):
   - **`human`**: GSM8K's own human-written solutions (cleaned so every solution grades as correct).
   - **`teacher`**: Greedy solutions generated once by `Qwen3-4B` and cached (`data/teacher_sequences.jsonl`, unfiltered for correctness; 92.1% correct).
   - **`onpolicy`**: Solutions sampled live from the student itself at each step (`temperature=0.7`, `top_p=0.8`, `top_k=20`) and scored token-by-token by the teacher.
2. **Soft targets vs. hard labels** (classic Hinton et al. 2015 comparison):
   - **`ref_hardlabel`**: Standard next-token cross-entropy on the exact same cleaned `human` solutions, isolating the value of the teacher's full probability distribution.
3. **Untrained references (no training)**:
   - **`ref_teacher`**: Zero-shot `Qwen3-4B` accuracy on all 1,319 GSM8K test questions (ceiling).
   - **`ref_student0`**: Zero-shot `Qwen3-0.6B` accuracy before training (floor).

---

## 2. Headline Results (All 3 Seeds, 1,319 GSM8K Test Questions)

All numbers below come directly from `results/runs/` via `python -m kd.stats --tables results/tables` and `python scripts/40_make_figures.py` (config hash `85bee6cac023`, 512-token cap, greedy evaluation):

| Model / Arm | Params | Seed 1 | Seed 2 | Seed 3 | Mean (range) | Train GPU-h | Eval time (speedup) | Teacher agree % |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `ref_teacher` (4B) | 4.0 B | — | — | — | **90.3%** [88.6, 91.8] | — | 5,017 s (1.00×) | — |
| `ref_student0` (0.6B) | 0.6 B | — | — | — | **62.0%** [59.4, 64.6] | — | 2,809 s (1.79×) | 61.0% |
| **`onpolicy`** (KD) | 0.6 B | 65.4% | 68.3% | 69.1% | **67.6%** (65.4–69.1) | 3.12 h | 3,466 s (1.45×) | 65.0–68.8% |
| **`teacher`** (KD) | 0.6 B | 63.5% | 60.2% | 62.5% | **62.1%** (60.2–63.5) | 0.34 h | 3,234 s (1.55×) | 59.5–63.3% |
| **`human`** (KD) | 0.6 B | 56.2% | 56.8% | 60.1% | **57.7%** (56.2–60.1) | 0.28 h | 3,353 s (1.50×) | 55.7–60.0% |
| **`ref_hardlabel`** (CE) | 0.6 B | 40.1% | 41.2% | 42.8% | **41.4%** (40.1–42.8) | 0.21 h | 2,243 s (2.24×) | 39.3–41.3% |

**Key findings:**
- **Only on-policy text improved the student across all 3 seeds** (+3.4, +6.3, and +7.1 percentage points over `ref_student0`, every 95% paired bootstrap CI excluding 0), beating `teacher` text by +5.6 points on average (significant in 2 of 3 seeds), at ~9–11× the training GPU time.
- **Soft targets mattered most**: on identical human solutions, matching teacher probabilities beat hard-label cross-entropy by **+15.6 to +17.3 points** in every seed.
- **Compression trade-off**: `Qwen3-0.6B` uses **6.7× fewer parameters** (~1.3 GB vs ~7.7 GB fp16) and runs **1.45×–1.79× faster** at evaluation, closing ~20% of the 28.3-point gap to `Qwen3-4B` in 500 updates.

---

## 3. Repository Structure

```text
.
├── README.md                          # Project overview, structure, data, and reproduction guide
├── requirements.txt                   # Pinned package versions (tested on Kaggle)
├── pyproject.toml                     # Installs the `kd` package (`pip install -e .`) and pytest config
├── configs/
│   ├── default.yaml                   # Locked experiment settings (config hash 85bee6cac023)
│   └── smoke.yaml                     # Tiny 16-question end-to-end check (~15 min on Kaggle T4 x2)
├── src/kd/                            # Reusable Python library (single source of truth)
│   ├── data.py                        # GSM8K loading, deterministic pool, Qwen3 prompt, cleaning, sequence builders
│   ├── answer_extraction.py           # Final-number grading rule (`extract_last_number`, `gold_answer`)
│   ├── losses.py                      # Forward KL, reverse KL, and hard-label CE (response-masked)
│   ├── train.py                       # Separate data-order & sampling RNGs, OOM-retry loop, on-policy rollouts
│   ├── evaluate.py                    # Batched greedy decoding with automatic OOM batch halving
│   └── stats.py                       # Wilson CIs, paired bootstrap, seed summaries, agreement, fairness check
├── scripts/                           # Numbered CLI entry points (run in order)
│   ├── 10_cache_teacher_sequences.py  # Generates `data/teacher_sequences.jsonl` (+ `.meta.json`) once
│   ├── 20_train.py                    # Runs one arm/seed, logs to `results/run_log.csv` & `run_info.json`
│   ├── 30_evaluate.py                 # Evaluates a checkpoint or reference (`ref_teacher`, `ref_student0`)
│   └── 40_make_figures.py             # Reads only `results/` -> generates all 4 figures & size/speed table
├── data/
│   ├── teacher_sequences.jsonl        # Cached greedy teacher answers for all 2,000 pool questions (~3 MB)
│   └── teacher_sequences.meta.json    # Settings fingerprint, SHA-256 hash, truncation & accuracy stats
├── notebooks/
│   ├── kaggle_run.ipynb               # Thin Kaggle launcher: clones repo, installs, calls scripts 10/20/30
│   ├── kaggle_pilot_sweep.ipynb       # Learning-rate & sampling-temperature pilot sweep notebook
│   └── archive/                       # Original feasibility (`v1`) and headroom notebooks (unchanged)
├── tests/                             # Offline unit tests (5 files, CPU-only by default)
│   ├── test_data.py                   # Cleaning rule, prompt guard, pool determinism, sequence masks
│   ├── test_answer_extraction.py      # Commas, $, decimals, negatives, no-number edge cases
│   ├── test_losses.py                 # KL=0 identity, matches `F.kl_div`, prompt/padding mask invariance
│   ├── test_train.py                  # Seed-only question order fairness, tiny-model CPU loop for all arms
│   └── test_stats.py                  # Wilson CIs, paired bootstrap, agreement, fairness checks
├── results/
│   ├── run_log.csv                    # Master ledger: commit, config hash, timestamps, GPU-hours per run
│   ├── runs/<run_id>/                 # Per-run `predictions.jsonl`, `eval_summary.json`, `train_log.jsonl`, `run_info.json`
│   ├── figures/                       # `fig1`–`fig4` (`.png` and `.pdf`), generated strictly by script 40
│   └── tables/                        # CSV/Markdown tables generated strictly by `kd.stats` and script 40
├── report/
│   ├── note.qmd                       # Standalone scientific note (Quarto, 3–4 pages + references)
│   ├── references.bib                 # Verified BibTeX bibliography
│   └── slides/                        # Beamer LaTeX slide source (`main.tex`, `preamble.tex`, `sections/`)
├── notes/
│   └── theory/                        # Six focused theory notes (one per team member)
└── Sources/README.md                  # Annotated literature table
```

**Repository rules:**
1. Shared logic (prompt template, answer extraction, losses) lives once in `src/kd/` and is imported everywhere—never copied.
2. Every experimental hyperparameter lives in `configs/*.yaml`, never hard-coded in scripts.
3. Every reported table and figure is generated deterministically from `results/` via `python -m kd.stats --tables results/tables` and `python scripts/40_make_figures.py`—never edited by hand.
4. Model weights (`results/runs/*/checkpoint/`) and secrets (`.env`, `kaggle.json`) are never committed to git.

---

## 4. Software Environment and Hardware

### Requirements
- **Python**: `>= 3.11` (see `pyproject.toml`)
- **Pinned dependencies** (`requirements.txt`):
  - `torch==2.11.0`, `transformers==5.22.1`, `datasets==5.1.0`, `accelerate==1.15.0`
  - `pyyaml==6.0.2`, `numpy==2.2.6`, `matplotlib==3.10.1`, `pytest==7.4.2`
- **Optional (for rendering the report/slides)**: [Quarto](https://quarto.org/) (for `report/note.qmd`) and `pdflatex` / Overleaf (for `report/slides/main.tex`).

### Installation

```bash
git clone https://github.com/redkitex/Knowledge-Distillation-and-Model-Compression.git
cd Knowledge-Distillation-and-Model-Compression
pip install -r requirements.txt && pip install -e .
```

### Hardware Needed
- **Regenerating tables, figures, and running unit tests**: CPU only (runs in seconds on any laptop).
- **Training (`scripts/20_train.py`)**: **2× NVIDIA T4 GPUs (15 GB each)** (e.g., Kaggle free tier, Accelerator = `GPU T4 x2`). The student (`Qwen3-0.6B`, fp32 weights + fp16 autocast) runs on `cuda:0` (~11 GB) and the frozen teacher (`Qwen3-4B`, fp16) runs on `cuda:1` (~8 GB).
- **Evaluation (`scripts/30_evaluate.py`) & teacher caching (`scripts/10_cache_teacher_sequences.py`)**: **1× NVIDIA T4 GPU**.

---

## 5. Where the Data and Models Come From

No manual dataset or model downloads are required—everything downloads automatically from Hugging Face Hub on first run:

- **Dataset (`openai/gsm8k`, config `main`)**: Loaded via `datasets.load_dataset("openai/gsm8k", "main")` in `src/kd/data.py`.
  - **Training pool**: A fixed pool of **2,000 questions** chosen deterministically from the 7,473 GSM8K training questions by ranking `sha256("kd-pool:<pool_seed>:<split>:<index>")` (`pool_seed: 0`). Run seeds (`1, 2, 3`) shuffle only the presentation order of this fixed pool.
  - **Test set**: All **1,319** official GSM8K test questions.
- **Models**: `Qwen/Qwen3-4B` (teacher) and `Qwen/Qwen3-0.6B` (student), loaded via `transformers.AutoModelForCausalLM` and `AutoTokenizer` with non-thinking chat template (`enable_thinking=False`). Optionally set `HF_TOKEN` for faster Hub downloads.
- **Pre-cached teacher sequences (`data/teacher_sequences.jsonl`)**: Greedy `Qwen3-4B` answers for all 2,000 pool questions (512-token cap, mean 259.8 tokens, 2.0% truncated, 92.1% correct) are committed to git along with `data/teacher_sequences.meta.json`. Script `10_cache_teacher_sequences.py` verifies the settings fingerprint and exits immediately if the cache is already up to date (use `--force` to regenerate).

---

## 6. How to Reproduce the Project

### A. Regenerate All Tables and Figures Without a GPU (~10 seconds)

Because all 12 main runs (`human`, `teacher`, `onpolicy`, `ref_hardlabel` × seeds 1–3) and both references (`ref_teacher`, `ref_student0`) have their `predictions.jsonl`, `eval_summary.json`, `train_log.jsonl`, and `run_info.json` committed under `results/runs/`, every reported number and figure can be regenerated locally on CPU:

```bash
# 1. Regenerate all statistical tables (accuracy, CIs, paired diffs, agreement, note table)
python -m kd.stats --tables results/tables

# 2. Regenerate Figures 1–4 (.png and .pdf) and the size/speed/accuracy table
python scripts/40_make_figures.py

# 3. Verify training-order fairness across all arms for each seed (prints FAIR)
python -m kd.stats --fair human_s1 teacher_s1 onpolicy_s1 ref_hardlabel_s1
python -m kd.stats --fair human_s2 teacher_s2 onpolicy_s2 ref_hardlabel_s2
python -m kd.stats --fair human_s3 teacher_s3 onpolicy_s3 ref_hardlabel_s3
```

**Outputs written by `scripts/40_make_figures.py`:**
- `results/figures/fig1_accuracy_per_arm.{png,pdf}` — GSM8K accuracy per arm (all 3 seeds, 95% Wilson CIs, teacher & untrained lines)
- `results/figures/fig2_paired_differences.{png,pdf}` — Per-seed paired accuracy differences with 95% paired bootstrap CIs
- `results/figures/fig3_training_loss.{png,pdf}` — 500-step training loss curves across all 4 arms and 3 seeds (20-step moving average)
- `results/figures/fig4_answer_length_truncation.{png,pdf}` — Mean generated answer length and 512-token truncation rate per arm
- `results/tables/size_speed_accuracy.{csv,md}` — Teacher vs. student parameter count, compression ratio, accuracy, train s/step, GPU-hours, and eval speedup

### B. Quick End-to-End Smoke Test (~15 minutes on Kaggle T4 ×2)

Set `CFG=configs/smoke.yaml` (16 training questions → 4 optimizer steps, 128-token cap, 20 test questions) to verify the entire pipeline end to end:

```bash
CFG=configs/smoke.yaml
python scripts/10_cache_teacher_sequences.py --config $CFG
python scripts/20_train.py --config $CFG --arm onpolicy --seed 1 --run-id smoke_onpolicy_s1
python scripts/30_evaluate.py --config $CFG --run smoke_onpolicy_s1
python scripts/40_make_figures.py
```

*(Replace `--arm onpolicy` with `human`, `teacher`, or `ref_hardlabel` to smoke-test any arm. Numbers from `configs/smoke.yaml` are never reported.)*

### C. Full Experiment Runs (`configs/default.yaml`)

```bash
CFG=configs/default.yaml

# 1. Verify or generate cached teacher sequences (~1.5 h if --force; instant if committed file matches)
python scripts/10_cache_teacher_sequences.py --config $CFG

# 2. Train one arm for one seed (writes results/runs/<arm>_s<seed>/checkpoint and train_log.jsonl)
#    --arm choices: human | teacher | onpolicy | ref_hardlabel
#    --seed choices: 1 | 2 | 3
python scripts/20_train.py --config $CFG --arm onpolicy --seed 1

# 3. Evaluate the trained checkpoint on all 1,319 GSM8K test questions
python scripts/30_evaluate.py --config $CFG --run onpolicy_s1

# 4. Evaluate the untrained references (no training step needed)
python scripts/30_evaluate.py --config $CFG --run ref_teacher
python scripts/30_evaluate.py --config $CFG --run ref_student0

# Optional: 300-question headroom harness check (seed-42 subset)
python scripts/30_evaluate.py --config $CFG --run ref_student0 --harness

# 5. Regenerate all tables and figures
python -m kd.stats --tables results/tables
python scripts/40_make_figures.py
```

**Locked configuration (`configs/default.yaml`, SHA-256 prefix `85bee6cac023`):**
- `pool_size: 2000` (`pool_seed: 0`), `questions_per_step: 4`, `epochs: 1` (500 optimizer steps)
- `optimizer: adamw`, `lr: 5.0e-6`, `grad_clip: 1.0`, `loss: forward_kl`, `temperature: 1.0`
- `student_dtype: float32`, `autocast_dtype: float16`, `oom_retries: 2`
- `generation.max_new_tokens: 512`, on-policy sampling `temperature: 0.7`, `top_p: 0.8`, `top_k: 20`; greedy teacher & evaluation decoding
- `eval.split: test` (all 1,319 questions), `eval.batch_size: 8` (auto-halves on OOM)

**Run naming convention:**
- Main training runs: `<arm>_s<seed>` (e.g., `human_s1`, `teacher_s2`, `onpolicy_s3`, `ref_hardlabel_s1`)
- Untrained references: `ref_teacher`, `ref_student0`
- Pilot runs (100 steps, excluded from main figures): `pilot_<arm>_s1` / `pilot_onpolicy_lr*_t*_s1`

### D. Running on Kaggle (`notebooks/kaggle_run.ipynb`)

Every main run was executed on Kaggle's free tier using [`notebooks/kaggle_run.ipynb`](notebooks/kaggle_run.ipynb):

1. Open `notebooks/kaggle_run.ipynb` on Kaggle with **Accelerator = GPU T4 x2** and **Internet = On**.
2. Edit only the first code cell (`REF`, `CONFIG`, `MODE`, `ARM`, `SEED`, `ACCOUNT`).
   - `MODE = "train+eval"` for main/smoke runs, `"eval"` for `ref_teacher`/`ref_student0`, `"cache"` for teacher sequences.
   - To reproduce the reported results, set `REF = "f2accc6"` and `CONFIG = "configs/default.yaml"`. Seed 1 ran on `86a02e9`, which has identical code and configs; the notebook's default `REF = "main"` is for new runs.
3. Click **Save Version -> Save & Run All**. The notebook clones the repo, checks out `REF`, installs dependencies, and calls scripts `10`/`20`/`30` directly.
4. Download `<run_id>.zip` from the Kaggle Output tab (checkpoints are excluded from the zip and never enter git) and unpack into `results/runs/<run_id>/`.

---

## 7. Statistics and Results Tables (`kd.stats`)

`src/kd/stats.py` turns the evaluated runs into all statistical tables: accuracy with 95% Wilson intervals, paired bootstrap comparisons between arms, cross-seed mean and range, answer length and truncation, accuracy stratified by length, and teacher agreement (fidelity). It reads only `results/runs/<run_id>/predictions.jsonl` and `train_log.jsonl`, requiring no GPU.

**Quick terminal overview of every evaluated run:**

```bash
python -m kd.stats
```

**Generate all statistical tables (`results/tables/`):**

```bash
python -m kd.stats --tables results/tables
```

| File | Generated by | Contents |
| --- | --- | --- |
| `results.md` | `kd.stats` | Full readable Markdown summary of all tables below |
| `results_table.csv` | `kd.stats` | One row per run (pilots included): accuracy, CI, length, truncation, agreement |
| `arm_summary.csv` | `kd.stats` | Accuracy per arm: seeds 1–3, mean, and min–max range |
| `paired_comparisons.csv` | `kd.stats` | Paired differences between arms per seed with 95% bootstrap intervals |
| `agreement.csv` | `kd.stats` | Share of questions where each student's final number equals the teacher's (overall and on teacher mistakes) |
| `note_table.md` | `kd.stats` | Accuracy table included directly by `report/note.qmd` |
| `size_speed_accuracy.{csv,md}` | `40_make_figures.py` | Teacher vs. student parameter size, compression ratio, accuracy, train cost, eval time, and speedup |

**Statistical settings:** 95% Wilson score intervals ($z = 1.96$), 10,000 paired bootstrap resamples (`seed = 42`), paired by `question_id`. A missing extracted number never counts as agreeing with the teacher. See `notes/theory/e1-fair-evaluation-statistics.md` for details.

---

## 8. Running the Test Suite

Run all offline unit tests (no GPU or internet required):

```bash
pytest
```

| Test file | What it verifies |
| --- | --- |
| `tests/test_data.py` | GSM8K cleaning rule, Qwen3 non-thinking prompt guard, deterministic pool hashing, prompt/response masking (set `KD_RUN_DATA_TESTS=1` to also run online dataset/tokenizer checks) |
| `tests/test_answer_extraction.py` | Commas, `$`, decimals, negative numbers, trailing punctuation, missing numbers, and `####` gold extraction |
| `tests/test_losses.py` | KL = 0 for identical logits, matches `torch.nn.functional.kl_div`, prompt/padding logit invariance, hard-label CE |
| `tests/test_train.py` | Seed-only data-order fairness across all arms (guards against shared-RNG bug) + CPU end-to-end training loop on a tiny 2-layer Qwen3 |
| `tests/test_stats.py` | Closed-form Wilson CIs, paired bootstrap against headroom baseline, agreement, seed summaries, and `--fair` checks |

---

## 9. Building the Scientific Note and Slides

- **Scientific note (`report/note.qmd`)**: Standalone 3–4 page Quarto report using `report/references.bib`, `results/tables/note_table.md`, and `results/figures/`. Render from the repository root:
  ```bash
  quarto render report/note.qmd
  ```
- **Presentation slides (`report/slides/`)**: Beamer LaTeX deck (`main.tex`, `preamble.tex`, `sections/00-opening.tex` through `10-backup.tex`). Compile with `pdflatex` (or upload `report/slides/` to Overleaf with compiler set to **pdfLaTeX** and main document `main.tex`). See [`report/slides/README.md`](report/slides/README.md) for deck conventions.

---

## 10. Team and Provenance

| Team | Member | Primary Ownership |
| --- | --- | --- |
| **Training** | **T1** | Training loop & losses (`losses.py`, `train.py`), Seed 1 runs, KL & exposure-bias theory |
| **Training** | **T2** | Data pipeline & teacher cache (`data.py`, `10_cache_teacher_sequences.py`), Seed 2 runs, soft targets & temperature theory, reproduction check |
| **Training** | **T3** | Configs, run driver, Kaggle launcher (`20_train.py`, `kaggle_run.ipynb`), Seed 3 runs, slides lead |
| **Evaluation** | **E1** | Statistics & tables (`stats.py`), scientific note lead (`report/note.qmd`), fair evaluation theory |
| **Evaluation** | **E2** | Answer grading & evaluation (`answer_extraction.py`, `evaluate.py`, `30_evaluate.py`), reference runs, literature & bibliography |
| **Evaluation** | **E3** | Figures, compression table, repository lead (`40_make_figures.py`, `README.md`, `requirements.txt`), compression & contamination theory |

Every run's exact git commit (`86a02e9` for seed 1; `f2accc6` for seeds 2, 3, and `ref_teacher`), configuration hash (`85bee6cac023`), timestamps, and GPU-hours are recorded in [`results/run_log.csv`](results/run_log.csv) and each run's `run_info.json`.

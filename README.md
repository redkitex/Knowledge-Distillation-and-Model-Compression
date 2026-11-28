# Project B3: Knowledge Distillation and Model Compression

When a small model learns from a bigger one, does it matter whose text it practises on? We train **Qwen3-0.6B** (student) to match the full next-token probabilities of **Qwen3-4B** (teacher) on **GSM8K** maths problems using forward KL divergence ($T=1$), changing only where the training text comes from:
- **`human`**: The dataset's own human-written solutions.
- **`teacher`**: Answers written by the teacher (`Qwen3-4B`), generated once and saved.
- **`onpolicy`**: Answers the student (`Qwen3-0.6B`) writes itself, regenerated as it learns.
- **`ref_hardlabel`**: Standard cross-entropy on the same `human` solutions instead of teacher probabilities.
- **References (no training)**: `ref_teacher` (teacher accuracy ceiling) and `ref_student0` (untrained student floor).

## Repository Structure

```text
README.md                        # What it is, how to run it, where data comes from
requirements.txt                 # Pinned versions, tested on Kaggle
pyproject.toml                   # Lets every script and notebook `import kd`
configs/
  default.yaml                   # All settings for the real runs (locked Nov 20)
  smoke.yaml                     # Tiny version: all arms in about 15 minutes
src/kd/                          # Reusable code, six files
  data.py                        # GSM8K, training pool, prompts, text per arm
  answer_extraction.py           # Grading: the last number in an answer
  losses.py                      # Forward and reverse KL, hard-label loss
  train.py                       # Seeding, on-policy answers, training loop
  evaluate.py                    # Batched greedy evaluation
  stats.py                       # Confidence intervals, paired bootstrap
scripts/                         # Run in this order
  10_cache_teacher_sequences.py  # Writes data/teacher_sequences.jsonl (~3 MB)
  20_train.py                    # Reads config, writes results/runs/<run_id>/
  30_evaluate.py                 # Evaluates a run and writes predictions.jsonl
  40_make_figures.py             # Reads only results/ to make figures and tables
notebooks/
  kaggle_run.ipynb               # Clones the repo, runs scripts 20 and 30
  archive/                       # v1 and headroom notebooks, unchanged
tests/                           # pytest for the risky parts, five files
results/
  run_log.csv                    # One row per run
  runs/<run_id>/                 # predictions.jsonl, train_log.jsonl
  figures/                       # Made only by script 40
  tables/                        # Made by kd.stats / script 40
report/
  note.qmd                       # The scientific note (3 to 4 pages)
  references.bib                 # Checked references
  slides/                        # Slide source
notes/                           # Personal notes; notes/theory/ has one file each
Sources/README.md                # Literature table
```

## Where the Data and Models Come From

GSM8K and both models download automatically from Hugging Face:
- **Dataset**: `openai/gsm8k` (fixed pool of 2,000 training questions and all 1,319 test questions for evaluation) is downloaded from Hugging Face via `datasets` in `src/kd/data.py`.
- **Models**: `Qwen/Qwen3-4B` (teacher) and `Qwen/Qwen3-0.6B` (student) are downloaded from Hugging Face Hub via `transformers`.
- **Teacher Answers**: `data/teacher_sequences.jsonl` (~3 MB) and `data/teacher_sequences.meta.json` are committed to the repository so nobody has to regenerate them.

## How to Run

Set `CFG=configs/smoke.yaml` for a 15-minute check of the whole pipeline, or `CFG=configs/default.yaml` for the full experiment runs:

```bash
pip install -r requirements.txt && pip install -e .

CFG=configs/default.yaml
python scripts/10_cache_teacher_sequences.py --config $CFG
python scripts/20_train.py --config $CFG --arm onpolicy --seed 1
python scripts/30_evaluate.py --config $CFG --run onpolicy_s1
python -m kd.stats --tables results/tables
python scripts/40_make_figures.py
```

To regenerate all figures and tables without a GPU (from the committed `results/runs/` files alone):

```bash
python -m kd.stats --tables results/tables
python scripts/40_make_figures.py
```

To render the scientific note PDF (requires [Quarto](https://quarto.org/)):

```bash
quarto render report/note.qmd
```

Run names follow `<arm>_s<seed>` for training runs (`human_s1`, `ref_hardlabel_s3`), `ref_teacher` and `ref_student0` for the references, `pilot_<arm>` for the pilot, and `onpolicy_rkl_s<seed>` for the stretch run.

To run the full test suite:

```bash
pytest
```

## Statistics and results tables (E1)

`src/kd/stats.py` turns the evaluated runs into the numbers we report: accuracy with 95% Wilson intervals, paired bootstrap comparisons between arms, the spread across seeds, answer length and truncation, and agreement with the teacher. It only reads `results/runs/<run_id>/predictions.jsonl` and `train_log.jsonl`, so it needs no GPU and runs in a few seconds on any laptop.

Run everything from the repository root, after `pip install -r requirements.txt && pip install -e .`

**Quick look at every evaluated run**

```bash
python -m kd.stats
```

```text
run                        n   acc %         95% CI  tokens  trunc %  agree %
...
onpolicy_s1             1319    65.4      62.8-67.9     272      6.5     65.0
...
ref_student0            1319    62.0      59.4-64.6     232      1.7     61.0
ref_teacher             1319    90.3      88.6-91.8     270      1.9        -
teacher_s1              1319    63.5      60.9-66.1     284      8.6     63.3
...
```

**All tables for the note and the slides**

```bash
python -m kd.stats --tables results/tables
```

This rewrites every file in `results/tables/`. Never edit them by hand; rerun the command instead.

| File | Contents |
|---|---|
| `results.md` | Everything below in readable form |
| `results_table.csv` | One row per run (pilots included): accuracy, CI, length, truncation, agreement |
| `arm_summary.csv` | Accuracy per arm: each seed, mean and range |
| `paired_comparisons.csv` | Paired differences between arms per seed, with bootstrap intervals |
| `agreement.csv` | How often each student's final answer matches the teacher's |
| `note_table.md` | The accuracy table that `report/note.qmd` includes |

**Fairness check** (all arms of one seed saw the same questions in the same order)

```bash
python -m kd.stats --fair human_s1 teacher_s1 onpolicy_s1 ref_hardlabel_s1
```

It prints `FAIR` if every run has the same number of steps, no skipped step and the same `question_ids_hash` at every step. Otherwise it prints `NOT FAIR`, lists the problems and exits with code 1.

**Settings.** 95% intervals (z = 1.96), 10,000 bootstrap resamples with seed 42. Runs are paired by `question_id`. A missing final number never counts as agreeing with the teacher. The reasoning behind these choices is in `notes/theory/e1-fair-evaluation-statistics.md`.

**Tests**

```bash
pytest tests/test_stats.py
```

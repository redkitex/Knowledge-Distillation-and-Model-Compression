# Theory Note: e3-compression-and-contamination

**Compression: accuracy vs size and speed; contamination of public benchmarks**

Owner: E3 · Reviewer: T3 · Feeds: slides 10 (results: length, agreement, size and speed), 12 (limitations) and 13 (conclusion and reproducibility); note sections 5 (results: cost, length, size and speed) and 7 (limitations).

## Definitions

- **Model compression.** Reducing a model's parameter count, memory footprint, or inference latency while preserving as much task performance as possible. The main families for LLMs are **quantization** (lower-precision weights/activations), **pruning** (removing weights, heads, or layers), **low-rank factorization**, and **knowledge distillation** (training a smaller student to imitate a larger teacher) (`zhu2024compression`).
- **Compression ratio (parameter).** The ratio of teacher parameters to student parameters. Here Qwen3-4B (4.0B) to Qwen3-0.6B (0.6B) is a **6.7×** parameter reduction (~5.9× smaller fp16 weights in GPU memory: ~7.7 GB vs ~1.3 GB).
- **Inference latency / wall-clock speedup.** For autoregressive LLMs, wall-clock evaluation time depends on both **time per token** (smaller models run faster per forward pass) and **generated answer length** (more tokens mean more sequential decoding steps). A smaller model that writes much longer answers can lose part of its per-token speed advantage.
- **Training compute vs update count.** An off-policy update only runs forward passes on fixed text and one backward pass on the student. An on-policy update first autoregressively generates student rollouts up to `max_new_tokens`, which dominates wall-clock training time. Comparing arms at equal updates isolates sample efficiency per gradient step, not efficiency per GPU-hour.
- **Truncation at token cap.** Stopping generation when a response reaches `max_new_tokens` (512 here) before emitting an end-of-sequence token. On math word problems, a truncated answer rarely reaches the final calculation, so truncation directly lowers measured accuracy.
- **Data contamination (benchmark leakage).** Exposure of public benchmark test items (questions, solutions, or close paraphrases) during a model's pre-training or post-training. High benchmark scores can partly reflect memorization rather than generalizable reasoning (`wu2025contamination`).

## Formula

Parameter compression ratio and inference speedup:

```text
compression_ratio = params_teacher / params_student
eval_speedup      = eval_time_teacher / eval_time_student
```

Fraction of the teacher–student accuracy gap closed by distillation:

```text
gap_closed = (acc_student_distilled - acc_student_0) / (acc_teacher - acc_student_0)
```

For autoregressive generation of $L$ tokens with per-token decode time $t_{\text{tok}}$, total inference time scales as $T \approx T_{\text{prefill}} + L \cdot t_{\text{tok}}$, so changes in mean output length $L$ directly affect wall-clock evaluation speed.

## What we rely on (Established)

- [Established] Knowledge distillation sits alongside pruning and quantization as a core LLM compression paradigm; unlike post-training quantization or unstructured pruning, KD allows changing model depth and width freely to target strict memory and latency budgets (`zhu2024compression`).
- [Established] GSM8K consists of 7,473 training and 1,319 test grade-school math word problems requiring multi-step arithmetic reasoning (`cobbe2021gsm8k`). Because it has been public since 2021, modern open-weight LLMs risk benchmark contamination.
- [Established] Public math benchmarks including GSM8K show measurable contamination in the Qwen model family (specifically documented for Qwen2.5 in `wu2025contamination`), meaning absolute test accuracy can conflate reasoning with recall. Contamination is a major threat to absolute capability claims, though controlled comparisons that start from the same base student model are less confounded than cross-family comparisons (`wu2025contamination`).
- [Established] Small Qwen3 checkpoints such as Qwen3-0.6B are themselves produced via strong-to-weak distillation (off-policy followed by on-policy) from larger Qwen3 models (`qwen2025qwen3`).

## What we found (Ours)

- [Ours] **Accuracy vs size and speed (full test set, 1,319 questions, 512-token cap, single Kaggle T4, batch size 8).** Qwen3-4B (`ref_teacher`) reaches **90.3%** accuracy in **5,017.2 s** (83.6 min; 270 mean tokens, 1.9% truncated). The 6.7× smaller untrained student (`ref_student0`, 0.6B) reaches **62.0%** in **2,809.2 s** (46.8 min; 232 mean tokens, 1.7% truncated)—**1.79× faster** wall-clock than the teacher, at a 28.3-point accuracy cost. Source: `results/tables/size_speed_accuracy.md`, `results/tables/results.md`.
- [Ours] **Distilled trade-off.** After 500 updates, `onpolicy` reaches **67.6%** mean accuracy across seeds 1–3 (65.4%, 68.3%, 69.1%), closing **~20%** (`+5.6 / 28.3`) of the gap to the 4B teacher while remaining **21.2 to 24.9 points** behind it. Because `onpolicy` students write longer solutions (272–304 mean tokens vs 232 before training), their evaluation takes **3,387–3,615 s** (56–60 min), giving a **1.45×** wall-clock speedup over the 4B teacher—illustrating the length–latency trade-off directly. Source: `results/tables/size_speed_accuracy.md`.
- [Ours] **Training compute asymmetry.** Equal updates (500 steps = 2,000 questions) did not mean equal compute or equal tokens. Across the 3 seeds on Kaggle T4 ×2:
  - `onpolicy`: **3.00–3.34 GPU-h** (mean 3.12 h, 21.5–23.9 s/step; 559k–566k answer tokens).
  - `teacher`: **0.34–0.36 GPU-h** (mean 0.34 h, 2.27–2.40 s/step; 521k answer tokens, plus 1.47 h one-time caching).
  - `human`: **0.27–0.28 GPU-h** (mean 0.28 h, 1.79–1.82 s/step; 190k answer tokens).
  - `ref_hardlabel`: **0.20–0.22 GPU-h** (mean 0.21 h, 1.42–1.48 s/step; 190k answer tokens).
  On-policy training cost **9.1×** more GPU-hours per run than `teacher` and **11.2×** more than `human` (11.84 GPU-h total across all 12 training runs, plus 10.25 GPU-h evaluation). Source: `results/run_log.csv`, `results/runs/*/run_info.json`.
- [Ours] **Length and truncation.** All three soft-target arms lengthened student responses relative to `ref_student0` (232 mean tokens, 1.7% truncated) and increased truncation at the 512-token cap: `human` 259–290 tokens (5.5–6.8% cut off), `teacher` 268–285 tokens (4.1–8.6% cut off), and `onpolicy` 272–304 tokens (6.5–10.1% cut off). `ref_hardlabel` shrank answers to GSM8K's terse style (103–147 mean, 79–93 median tokens) yet still hit the cap on 3.9–12.1% of questions due to degenerate loops. Truncated responses are almost always wrong (0–9% accuracy), meaning the 512-token cap slightly penalizes `onpolicy` most. Source: `results/tables/results.md`, `results/figures/fig4_answer_length_truncation.png`.
- [Ours] **Is the gain just length?** Stratifying by length (`kd.stats.accuracy_by_length`), in the two main bands covering ~75–82% of answers (128–256 and 256–384 tokens), `onpolicy` leads `teacher` and `human` by 11–14 points in seeds 2 and 3 and matches `teacher` in seed 1 while beating `human` and `ref_student0` in all three seeds. Thus answer length alone does not explain the advantage.
- [Ours] **Contamination caveat.** Both Qwen3-4B (90.3%) and Qwen3-0.6B (62.0%) have strong zero-shot GSM8K accuracy, and we cannot rule out pre-training exposure to GSM8K (`wu2025contamination`). Because every arm starts from the exact same `Qwen3-0.6B` checkpoint and is evaluated on the same 1,319 test questions, contamination affects all arms equally and does not invalidate the relative ordering between arms, though it limits generalization claims to unseen math benchmarks.

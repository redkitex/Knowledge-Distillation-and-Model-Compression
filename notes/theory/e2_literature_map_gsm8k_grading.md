# Theory Note: e2-literature-map-gsm8k-grading

**Literature map, theoretical predictions and GSM8K answer grading**

Owner: E2 · Feeds: Part 7 (literature map, open points, predictions, and grading — slides 22–28); note sections on related work and evaluation protocol. The grading code is in `src/kd/answer_extraction.py` and `src/kd/evaluate.py`.

---

## Definitions

- **Three eras of distillation.**
  1. *Logit matching (classic KD):* matching the teacher's full probability distribution on a fixed dataset (`hinton2015distilling`, `furlanello2018born`).
  2. *Sequence-level KD:* generating full responses from the teacher once and fine-tuning the student on that cached text (`kim2016sequence`, `deepseek2025r1`).
  3. *On-policy KD:* having the student generate its own rollouts during training while the teacher scores every token live (`agarwal2024gkd`, `qwen2025qwen3`).
- **Confounded recipes.** Published distillation pipelines typically change several variables at once—training text source, loss target (hard labels vs. soft logits), divergence direction (forward vs. reverse KL), or training stages—making it hard to attribute gains to the text source alone.
- **Fidelity vs. accuracy.** *Fidelity* measures how closely the student mimics the teacher's behaviour (next-token probabilities or final-answer agreement), including the teacher's mistakes. *Task accuracy* measures how often the student gets the right answer on unseen test items (`stanton2021does`).
- **Headroom.** The accuracy gap between the frozen teacher and the untrained student on the target benchmark before any distillation takes place. Without verified headroom, on-policy distillation has nothing new to transfer (`li2026rethinking`).
- **Compatible thinking.** Alignment between the reasoning style and token distribution of the teacher and student. When both models belong to the same family and share a tokenizer, token-level feedback is less likely to clash with how the student writes (`li2026rethinking`).
- **Final-number grading (GSM8K).** Automated evaluation rule that extracts the last numeric value written by the model and compares it against the gold answer following the `####` marker (`cobbe2021gsm8k`).
- **Cut-off (truncated) answer.** A generation that hits the `max_new_tokens = 512` cap without emitting an end-of-sequence token. Cut-off answers rarely reach a final number and are almost always graded as wrong.

---

## Formula

**1. GSM8K answer extraction and exact-match grading** (`src/kd/answer_extraction.py`, `src/kd/evaluate.py`):

For a model response string $r$ and gold numeric answer $y$:

1. Strip formatting characters (`,` and `$`) from $r$.
2. Extract all numeric matches using the regex `-?\d+(?:\.\d+)?`.
3. Take the last match as the predicted answer $\hat{y}$ (or `None` if no number is found).
4. Mark the answer correct iff:

$$\text{correct}(\hat{y}, y) = \mathbb{1}\!\left[\,\hat{y} \neq \text{None} \;\land\; |\hat{y} - y| < 10^{-6}\,\right]$$

**2. Headroom gap:**

$$\Delta_{\text{headroom}} = \text{Acc}(\text{ref\_teacher}) - \text{Acc}(\text{ref\_student0})$$

**3. Theoretical ranking prediction across our four arms** (holding forward KL at $T=1$, 500 updates, and question order fixed):

$$\text{onpolicy} \;>\; \text{teacher} \;>\; \text{human} \;>\; \text{ref\_hardlabel}$$

- `onpolicy` 1st: directly addresses exposure bias by training on the student's own rollouts.
- `teacher` 2nd: matches the teacher's reasoning style, but still suffers from the off-policy gap.
- `human` 3rd: cleaned GSM8K solutions are short and stylistically mismatched with Qwen3-4B.
- `ref_hardlabel` 4th: same human text, but discards the teacher's soft probability distribution.

---

## What we rely on (Established)

We structure the literature around five core questions:

1. **Do soft targets help?**
   - [Established] Teacher probabilities carry *dark knowledge* beyond the ground-truth label (`hinton2015distilling`). A student with the same architecture as its teacher can even outperform the teacher when trained on soft targets (`furlanello2018born`).
2. **Can a student learn from teacher text alone?**
   - [Established] Sequence-level KD—generating teacher outputs once and fine-tuning on them—works effectively for sequence models (`kim2016sequence`) and scales up to large reasoning models such as DeepSeek-R1, which fine-tunes small students on ~800k teacher-written answers with text-only SFT (`deepseek2025r1`).
3. **Does training on the student's own text help?**
   - [Established] On-policy distillation (GKD, MiniLLM, Qwen3 Stage 2, Thinking Machines) outperforms off-policy baselines on several reasoning and generation tasks, though the optimal divergence depends on the task (`agarwal2024gkd`, `gu2024minillm`, `qwen2025qwen3`, `lu2025onpolicy`).
4. **Why could on-policy training help, and when does it work?**
   - [Established] *Exposure bias:* models trained only on expert prefixes never learn to recover from their own mistakes at test time (`bengio2015scheduled`). In imitation learning, off-policy error can grow quadratically with sequence length, whereas on-policy supervision reduces it to linear growth (`ross2011reduction`).
   - [Established] *Open conditions:* On-policy distillation only yields gains when teacher and student reason compatibly and the teacher knows something new (`li2026rethinking`). Recent survey guidance recommends an off-policy warm-up followed by on-policy distillation for stability (`song2026survey`).
5. **How do we measure distillation fairly?**
   - [Established] GSM8K is evaluated automatically by exact match on the final number (`cobbe2021gsm8k`). Benchmark scores are sample estimates that require confidence intervals and paired tests (`miller2024errorbars`). Fidelity to the teacher must be tracked separately from task accuracy (`stanton2021does`), and public math benchmarks may suffer from pre-training contamination (`wu2025contamination`).

---

## What we found (Ours)

- [Ours] **Verified headroom on the full test set ($n = 1{,}319$, greedy, 512 tokens):** `ref_teacher` (Qwen3-4B) scores **90.3%** (95% Wilson CI `[88.6, 91.8]`, 1,191/1,319 correct, mean 270.2 tokens, 1.9% cut off, 5,017 s / 1.394 GPU-h). `ref_student0` (untrained Qwen3-0.6B) scores **62.0%** (`[59.4, 64.6]`, 1.7% cut off). This confirms a **+28.3-point** paired headroom gap (`[+25.5, +30.9]`).
- [Ours] **Theoretical ranking confirmed across all three seeds:** Every single seed reproduced the exact predicted order `onpolicy` (mean **67.6%**, range 65.4–69.1%) > `teacher` (**62.1%**, 60.2–63.5%) > `human` (**57.7%**, 56.2–60.1%) > `ref_hardlabel` (**41.4%**, 40.1–42.8%).
- [Ours] **Direct on-policy worked without an off-policy warm-up:** Starting from an already instruction-tuned student (Qwen3-0.6B), `onpolicy` was the only arm to beat the untrained baseline in every seed (+3.4 to +7.1 points, closing roughly one-fifth of the teacher-student gap).
- [Ours] **Both accuracy and fidelity rose together:** Overall final-answer agreement with `ref_teacher` increased from 61.0% (untrained) to 65.0–68.8% (`onpolicy`). On the 128 questions that the teacher got wrong, `onpolicy` repeated the teacher's exact mistake 17.2–22.7% of the time (vs. 10.9% untrained), illustrating the fidelity–accuracy distinction of `stanton2021does`.
- [Ours] **Grading edge cases observed:** Cut-off answers at the 512-token cap rose from 1.7% (untrained) to 4–12% across trained arms and scored 0–9% accuracy, confirming that truncation directly penalises final-number extraction.

---

## Open questions

- **Last-number extraction noise:** `extract_last_number` can occasionally grab a trailing number from a sentence (e.g. *"by 5 pm"* or *"for 3 months"*) even when the model boxed the right answer earlier. Because the same parser is applied to every arm, it does not bias comparisons, but a `\boxed{}`-first parser would reduce false negatives.
- **Contamination:** Qwen3 models may have seen GSM8K during pre-training (`wu2025contamination`). Since all four arms start from the exact same `Qwen3-0.6B` checkpoint, the relative comparison between text sources remains valid, though absolute accuracies should be interpreted with caution.

---

### References

- Agarwal, R., Vieillard, N., Zhou, Y., Stanczyk, P., Ramos, S., Geist, M. & Bachem, O. (2024). On-Policy Distillation of Language Models: Learning from Self-Generated Mistakes. *ICLR 2024*.
- Bengio, S., Vinyals, O., Jaitly, N. & Shazeer, N. (2015). Scheduled Sampling for Sequence Prediction with Recurrent Neural Networks. *NeurIPS 2015*.
- Cobbe, K. et al. (2021). Training Verifiers to Solve Math Word Problems. *arXiv:2110.14168*.
- DeepSeek-AI (2025). DeepSeek-R1: Incentivizing Reasoning Capability in LLMs via Reinforcement Learning. *arXiv:2501.12948*.
- Furlanello, T., Lipton, Z. C., Tschannen, M., Itti, L. & Anandkumar, A. (2018). Born Again Neural Networks. *ICML 2018*.
- Gu, Y., Dong, L., Wei, F. & Huang, M. (2024). MiniLLM: Knowledge Distillation of Large Language Models. *ICLR 2024*.
- Hinton, G., Vinyals, O. & Dean, J. (2015). Distilling the Knowledge in a Neural Network. *arXiv:1503.02531*.
- Kim, Y. & Rush, A. M. (2016). Sequence-Level Knowledge Distillation. *EMNLP 2016*.
- Li, et al. (2026). Rethinking On-Policy Distillation of Large Language Models: Phenomenology, Mechanism, and Recipe. *arXiv:2604.13016*.
- Lu, K. & Thinking Machines Lab (2025). On-Policy Distillation. *Blog post*.
- Miller, E. (2024). Adding Error Bars to Evals: A Statistical Approach to Language Model Evaluations. *arXiv:2411.00640*.
- Qwen Team (2025). Qwen3 Technical Report. *arXiv:2505.09388*.
- Ross, S., Gordon, G. J. & Bagnell, J. A. (2011). A Reduction of Imitation Learning and Structured Prediction to No-Regret Online Learning. *AISTATS 2011*.
- Song, & Zheng (2026). A Survey of On-Policy Distillation for Large Language Models. *arXiv:2604.00626*.
- Stanton, S., Izmailov, P., Kirichenko, P., Alemi, A. A. & Wilson, A. G. (2021). Does Knowledge Distillation Really Work? *NeurIPS 2021*.
- Wu, M. et al. (2025). Reasoning or Memorization? Unreliable Results of Reinforcement Learning Due to Data Contamination. *arXiv:2507.10532*.
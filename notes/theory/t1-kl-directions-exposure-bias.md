# Theory Note: t1-kl-directions-exposure-bias

**Topic: KL directions, exposure bias, and on-policy vs off-policy distillation**
Owner: T1 · Reviewer: to be agreed · Feeds: slides part 3 "On- vs off-policy training, exposure bias", 6 min, and part 6 "Training loop and equal updates", 4 min; note sections "Theoretical background" and "Experimental design"

Tags: **[E]** established in the cited paper, **[O]** from our own runs or code, **[O, reading]** our interpretation.

---

## Definitions

- **State, prefix, action.** The prefix is the part of the answer that has already been written before the current position. A state is the prompt plus this prefix, and the next action is the next token. Off-policy and on-policy training differ only in who wrote the prefix: someone else, or the student itself. This is the imitation-learning view of decoding that GKD and the on-policy survey use (Agarwal et al., 2024, §1; Song & Zheng, 2026, §1).
- **Teacher forcing.** Training with the true previous token as input at every position. All fine-tuning on fixed text works this way, so our `human`, `teacher` and `ref_hardlabel` arms are all teacher-forced.
- **Off-policy training.** The student is trained on prefixes it did not write: human solutions or teacher answers. In our experiment these are `human`, `teacher` and `ref_hardlabel`.
- **On-policy training.** The student writes its own answers, and it is trained on exactly those prefixes, with the teacher's full next-token distribution as the target at every position. In our experiment this is `onpolicy`. On-policy is about where the training states come from, which is a different question from offline learning on a fixed collection. A stored student answer was on-policy when it was written but becomes stale once the student has been updated (Song & Zheng, 2026, §2.2). Our `onpolicy` arm writes fresh answers at every step, so it never trains on stale ones.
- **Exposure bias.** The mismatch between training on given prefixes and generating from the model's own prefixes at test time. An early mistake is fed back as input and can put the model in a part of the state space it never saw during training, so errors can grow along the sequence (Bengio et al., 2015, §1). Bengio et al. describe the problem but do not use the name; GKD attributes the name to Ranzato et al., 2015 and Bengio et al., 2015 (Agarwal et al., 2024, §5).
- **Horizon $T$.** The number of decisions in one episode. For us this is the answer length in tokens, at most 512. Not to be confused with the distillation temperature, which T2's note also writes as $T$.
- **Recoverability $u$.** In DAgger's analysis, the largest extra cost of taking one wrong action and then letting the expert continue. Small $u$ means the expert can get back on track after a learner mistake (Ross et al., 2011, §2.2, Theorem 2.2).
- **Student data fraction $\lambda$.** In GKD, the share of training sequences written by the student. $\lambda = 1$ is fully on-policy, $\lambda = 0$ is supervised KD on a fixed dataset (Agarwal et al., 2024, §3.1).
- **Forward KL.** $\mathrm{KL}(p_T \,\|\, p_S)$, where the teacher's probabilities weight the comparison. The student is penalised wherever the teacher puts probability that the student misses, so it learns to cover every token the teacher finds likely. This is called mass-covering. Against an empirical data distribution, forward KL is the same as maximum likelihood, which is what ordinary fine-tuning optimises (Agarwal et al., 2024, §2).
- **Reverse KL.** $\mathrm{KL}(p_S \,\|\, p_T)$, where the student's probabilities weight the comparison. The student is penalised wherever it puts probability that the teacher does not, so it concentrates on the teacher's most likely tokens. This is called mode-seeking (Agarwal et al., 2024, Figure A.16).
- **Generalized JSD.** A divergence that stays bounded and slides between forward and reverse KL with a coefficient $\beta$ (Agarwal et al., 2024, §2). We did not use it.

## Formula

**1. Compounding error, the imitation-learning bound** **[E]**

A policy that makes a mistake with probability $\epsilon$ on the expert's states can, over $T$ steps on its own states, cost up to order $T^2\epsilon$ more than the expert (Ross et al., 2011, §2.1, Theorem 2.1, a result of Ross & Bagnell, 2010):

$$J(\pi) \;\le\; J(\pi^*) + T^2\epsilon$$

DAgger instead collects the states the learner itself visits, asks the expert what to do there, and trains on them. Its guarantee grows linearly in $T$ (Ross et al., 2011, §3, Theorem 3.2):

$$J(\hat\pi) \;\le\; J(\pi^*) + u\,T\,\epsilon_N + O(1)$$

The linear bound needs $u$ to stay small, that is an expert that can recover from the learner's mistakes (Ross et al., 2011, §2.2). The survey repeats this condition for language models: querying the teacher on student states helps when the teacher can still guide after a student mistake and the student can reduce its error on those states (Song & Zheng, 2026, §2.2).

*Mapping to our setup* **[O, reading]**: the expert is Qwen3-4B, a mistake is a token the teacher would not have chosen, and $T$ is the answer length. The bounds are worst cases under a cost bounded per step. They explain why on-policy training should help, not how much it helps on 512-token math answers.

**2. GKD: one objective, two knobs** **[E]**

$$L_{\text{GKD}}(\theta) = (1-\lambda)\,\mathbb{E}_{(x,y)\sim(X,Y)}\, D\big(p_T \,\|\, p_S^{\theta}\big)(y \mid x) \;+\; \lambda\,\mathbb{E}_{x\sim X}\,\mathbb{E}_{y\sim p_S(\cdot \mid x)}\, D\big(p_T \,\|\, p_S^{\theta}\big)(y \mid x)$$

$D$ is a token-level divergence summed over the positions of $y$, and $\lambda$ is the student data fraction. Supervised KD and on-policy KD are the special cases with $D$ = forward KL and $\lambda = 0$ or $\lambda = 1$ (Agarwal et al., 2024, §3.1). Gradients do not flow through the student's sampling: once written, the student's answer is treated as data (Agarwal et al., 2024, §3.1, eq. 4).

*Our arms in this frame* **[O, design]**:

| Arm | Text $y$ | $\lambda$ | $D$ |
|---|---|---|---|
| `human` | cleaned GSM8K solutions | 0 | forward KL |
| `teacher` | Qwen3-4B answers, generated once, greedy | 0 | forward KL |
| `onpolicy` | the student's own answers, 4 new ones every step | 1 | forward KL |
| `ref_hardlabel` | cleaned GSM8K solutions | 0 | cross-entropy on the human token |

So the three soft-target arms sit at the same $D$ and differ only in where $y$ comes from. `ref_hardlabel` changes the target instead of the text, which is T2's comparison.

**3. Our per-token loss** **[O, code: `src/kd/losses.py`]**

$$\mathcal{L} \;=\; \frac{1}{|M|}\sum_{t\in M} \mathrm{KL}\big(p_T(\cdot \mid c_t)\,\big\|\,p_S(\cdot \mid c_t)\big)\cdot \tau^2,\qquad \tau = 1$$

$M$ is the set of all answer positions of the 4 sequences in one step, $c_t$ is the prompt plus the answer up to position $t$, and $\tau$ is the distillation temperature. The logits at position $t$ predict token $t+1$, so student and teacher logits are shifted by one before comparing. Prompt and padding positions are masked out. The formula is identical for `human`, `teacher` and `onpolicy`; only the source of $c_t$ changes. The derivation and the link to cross-entropy are in T2's note, Formula §4–5.

**4. KL directions** **[E + O, math]**

At one position, with $v$ running over the vocabulary:

$$\mathrm{KL}(p_T \,\|\, p_S) = \sum_v p_T(v)\,\log\frac{p_T(v)}{p_S(v)} \qquad\qquad \mathrm{KL}(p_S \,\|\, p_T) = \sum_v p_S(v)\,\log\frac{p_S(v)}{p_T(v)}$$

In forward KL every term is weighted by $p_T(v)$. A token the teacher finds likely but the student almost ignores makes $\log\frac{p_T}{p_S}$ large, so the student is pushed to cover all of the teacher's likely tokens. Tokens the teacher finds unlikely barely count, even if the student gives them a lot of probability. In reverse KL every term is weighted by $p_S(v)$, so it is the other way round: the student is punished for putting probability where the teacher does not, and teacher tokens it ignores cost little.

The trade-off for generation **[E]**: with forward KL a small student can spread probability onto tokens the teacher finds unlikely, which can give low-quality text under temperature sampling; reverse KL avoids this but gives less diverse answers. Which one works better depends on the task (Agarwal et al., 2024, §3.1). MiniLLM argues for reverse KL in text generation for the same reason (Gu et al., 2024, §2), but it optimises reverse KL over whole sequences with policy gradients, a different method from our token-level loss.

The link to hard labels **[O, math]**: replace the teacher by a one-hot distribution on the reference token $y^*$. Forward KL becomes

$$\mathrm{KL}(\delta_{y^*} \,\|\, p_S) = -\log p_S(y^*),$$

the cross-entropy of ordinary fine-tuning. Reverse KL against a one-hot target is infinite as soon as the student gives any probability to another token, because every such term contains $\log\frac{p_S(v)}{0}$. So only forward KL contains hard-label training as a special case.

**5. Why forward KL stays fixed** **[E + O, design]**

GKD treats the divergence and the text source as two separate choices (Agarwal et al., 2024, §3.1), and its experiments find that the best divergence depends on the task (Agarwal et al., 2024, §3.1). Changing both at once would make it impossible to say which one caused a difference, which is exactly the problem with comparing published recipes. We therefore keep forward KL, the classic distillation target, in all soft-target arms. Forward KL also keeps `ref_hardlabel` a clean comparison: by Formula 4, its cross-entropy is forward KL against a one-hot teacher, so `human` and `ref_hardlabel` differ only in soft versus hard targets. On GSM8K, GKD reports that forward KL performs well with student-generated text (Agarwal et al., 2024, §4.3), so this choice does not handicap the on-policy arm. The survey makes the same point in general form: changing where the prefixes come from does not require giving up the soft targets of classical KD (Song & Zheng, 2026, §2.2). Reverse KL on `onpolicy` was a stretch run and was not done.

**6. Cost of one step** **[O, measured]**

$$t_{\text{step}} = t_{\text{generate}} + t_{\text{teacher forward}} + t_{\text{student forward+backward}} + t_{\text{AdamW}}$$

Off-policy arms skip $t_{\text{generate}}$. Generation is sequential, one token at a time for up to 512 tokens and 4 answers, while scoring is one parallel forward pass. That is why generation dominates the on-policy step: 18.8–21.5 s of 21.5–23.9 s per step, 87–90%, against 1.4–2.4 s per step for the off-policy arms.

## What we rely on (Established)

1. **Training and inference see different prefixes.** During training the model gets the true previous token; at inference it gets its own. Early mistakes are fed back and can be amplified because the model may be in states it never saw in training (Bengio et al., 2015, §1).
2. **Training only on one's own samples with reference targets fails.** Bengio et al.'s "Always Sampling" captioning model, trained only on its own predictions, performed very poorly, which is why they mix in own tokens gradually (Bengio et al., 2015, §4.1). *Our reading:* the reference answer no longer fits a prefix the model wrote itself. Distillation removes this problem, because a teacher can give a target at any prefix. **[O, reading]**
3. **Off-policy imitation can compound quadratically; training on learner states is linear.** Order $T^2\epsilon$ for supervised imitation versus order $uT\epsilon$ for DAgger, given recoverability (Ross et al., 2011, §1–3).
4. **KD for language models is imitation learning with an interactive expert.** GKD trains the student on its own sequences with the teacher's token probabilities as expert labels, and the student gets token-specific feedback on its own erroneous tokens (Agarwal et al., 2024, §1, §3.1).
5. **On GSM8K, student-generated text beat fixed text.** With Flan-T5 and few-shot chain of thought, using only a fixed dataset or mixing it with student text consistently fell short of using only student text, and forward KL performed quite well (Agarwal et al., 2024, §4.3, Figure 7). This is the closest published result to our question. Differences: encoder-decoder T5 models, few-shot prompts, an external calculator, and a teacher at 27.9% accuracy.
6. **On-policy KD assumes a usable student.** GKD assumes the student can already write answers of adequate quality that the teacher can give feedback on, and starts from fine-tuned students (Agarwal et al., 2024, §3.1, Remark). Our student answers 62.0% correctly before training, so this condition holds. **[O]**
7. **The gain is conditional.** The survey keeps the DAgger argument but adds that teacher reliability after a student mistake and the student's ability to learn from that guidance are open questions, not guarantees (Song & Zheng, 2026, §2.2). An off-policy stage can prepare a student for later on-policy training, but an on-policy stage is not always necessary: DeepSeek-R1's students are strong from teacher traces alone (Song & Zheng, 2026, §8.4).
8. **Same-family teachers may add little.** On-policy distillation needs compatible thinking patterns, and the teacher must offer genuinely new capabilities. Same-family 1.5B and 7B teachers were nearly indistinguishable from the student's point of view (Li et al., 2026, abstract and §3). This matters for us because teacher and student are both Qwen3.
9. **The direction of the KL matters for generation.** Forward KL covers the teacher's whole distribution, reverse KL concentrates on its main modes; neither is better on every task (Agarwal et al., 2024, §3.1; Gu et al., 2024, §2).

**Limit of this evidence:** the compounding bound is a worst case and says nothing about effect size. GKD's GSM8K result uses different models, prompts and a much weaker teacher. None of the sources measures our exact setting: a 4B teacher and a 0.6B student from one family, 2,000 questions, 500 updates.

## What we found (Ours)

All numbers come from `results/` through `python -m kd.stats`, seeds 1, 2 and 3, all 1,319 test questions.

1. **The comparison was fair in the sense we designed.** In every seed, all four arms saw identical question hashes at all 500 steps, with no skipped steps and 0 out-of-memory retries. Source: `results/runs/*/train_log.jsonl`, checked with `fairness_check` in `src/kd/stats.py`. **[O]**
2. **Equal updates did not mean equal compute or equal tokens.** On-policy training took 3.00–3.34 hours per run against 0.20–0.36 for the other arms: on average about 9 times more than teacher text, 11 times more than human text and 15 times more than hard labels. Answer tokens per run: 559k–566k on-policy, 521k teacher text, 190k human text. Source: `results/run_log.csv`, `run_info.json`. **[O]**
3. **Only the student's own text improved on the untrained student in every seed.** Against 62.0% before training: on-policy +3.4, +6.3 and +7.1 points, all intervals clear of 0; teacher text +1.5, −1.8 and +0.5, none significant; human text −5.8, −5.2 and −1.9, the first two significant. Source: `results/tables/paired_comparisons.csv`. **[O]**
4. **The lead over teacher text depends on the seed.** On-policy minus teacher text: +1.9 [−0.6, +4.4] in seed 1, +8.1 and +6.7 in seeds 2 and 3. Significant in 2 of 3 seeds. On-policy minus human text: +9.2, +11.5 and +9.0, significant in all three. **[O]**
5. **Training noise is of the same size as some effects.** On-policy accuracy moves from 65.4 to 69.1% across seeds. Two on-policy students from different seeds give different correctness on 261–274 of the 1,319 questions, although their totals differ by only a few points. The bootstrap intervals do not include this noise, so every seed is shown. Source: `predictions.jsonl` of each run. **[O]**
6. **Reading.** The pattern fits the exposure-bias argument: the one arm that trains on its own prefixes is the one that improves. It does not prove it. On-policy also used about ten times the compute, saw about three times more answer tokens than human text, and the learning rate was tuned on the on-policy arm and the test set; see E3's limitations. The small absolute gains are in line with points 6–8 above: the student is already good, and a same-family teacher has limited new information to give. **[O, reading]**
7. **Not measured.** We did not measure exposure bias directly, for example by comparing the teacher's KL on student prefixes with its KL on teacher prefixes before and after training. MiniLLM proposes such a measure, ExAccErr (Gu et al., 2024, §3.3 and Appendix B.5). This would be the natural next check. We also did not run the on-policy arm with reverse KL, so whether reverse KL would help it more is open.

---

### References

- Agarwal, R., Vieillard, N., Zhou, Y., Stanczyk, P., Ramos, S., Geist, M. & Bachem, O. (2024). On-Policy Distillation of Language Models: Learning from Self-Generated Mistakes. *ICLR 2024*. arXiv:2306.13649.
- Bengio, S., Vinyals, O., Jaitly, N. & Shazeer, N. (2015). Scheduled Sampling for Sequence Prediction with Recurrent Neural Networks. *NeurIPS 2015*. arXiv:1506.03099.
- Gu, Y., Dong, L., Wei, F. & Huang, M. (2024). MiniLLM: Knowledge Distillation of Large Language Models. *ICLR 2024*. arXiv:2306.08543.
- Li, Y., Zuo, Y., He, B. et al. (2026). Rethinking On-Policy Distillation of Large Language Models: Phenomenology, Mechanism, and Recipe. arXiv:2604.13016.
- Ross, S., Gordon, G. J. & Bagnell, J. A. (2011). A Reduction of Imitation Learning and Structured Prediction to No-Regret Online Learning. *AISTATS 2011*, PMLR 15:627–635.
- Song, M. & Zheng, M. (2026). A Survey of On-Policy Distillation for Large Language Models. arXiv:2604.00626, read in version 5 of 21 Oct 2026.
- Ross & Bagnell (2010) and Ranzato et al. (2015) are named only as the origin of results quoted by Ross et al. and Agarwal et al.; they are not in `references.bib`.

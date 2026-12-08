# Demonstrations, Rule Exposure, and Outcome Prediction in Chess Variants

**Working draft.** Results and text reflect the saved evidence as of December 7, 2026. The release checklist records the remaining experiments and audit. The companion [results report](../PROJECT_RESULTS.md) records data lineage and the full numerical appendix.

## Abstract

**Provisional abstract, pending final freeze.** We study whether transformers use example games to predict outcomes under hidden chess-variant rules. The benchmark estimates player-to-move win/draw/loss distributions under a fixed rollout policy. On nine rules included in training, three-seed models trained through eight demonstrations improve from 0.9634 to 0.8939 NLL for Qwen and from 0.9633 to 0.9025 for Scratch as context increases from zero to eight games. Under four-rule training, both models improve on nine held-out rules while trailing a material baseline. Temperature fitting on labeled held-out-rule validation data reduces the Scratch relevant-over-foreign advantage from 0.02434 to 0.00310. Outcome inversion has little effect, while trajectory shuffling affects Qwen more strongly under the measured intervention. These results support demonstration sensitivity after rule exposure and leave open reliable learning of unseen rules.

## 1 Introduction

A sequence model can change its prediction after observing examples without updating its weights. In many tasks, however, the examples reveal the rules that generated a sequence only indirectly. We study this distinction using chess variants in which movement, capture, board structure, or winning conditions change while much of the board representation stays familiar. A model receives complete games and a query position without an explicit rule identifier, then predicts the win, draw, and loss probabilities induced by a fixed rollout policy.

We separate two questions. First, can demonstrations improve prediction when the model has already trained on the relevant rule? Second, do those improvements transfer to rules held out of training or to new combinations of rules? Our evaluation compares relevant examples with examples from different rules, reverses demonstration outcomes, and perturbs move order. These controls probe what kinds of information matter without assuming access to the model's internal algorithm.

We find that demonstrations improve prediction after rule exposure for both a pretrained model adapted with LoRA and a transformer trained from scratch. On nine rules exposed during training, three-seed K≤8 models improve from 0.9634 to 0.8939 NLL for Qwen and from 0.9633 to 0.9025 for Scratch between zero and eight demonstrations. Gains on nine gradient-held-out rules are smaller for Qwen and larger for Scratch, yet both trail a material baseline on that group. A calibration diagnostic substantially reduces Scratch's apparent relevant-over-foreign advantage. Outcome reversal has little effect under the tested interventions, while full trajectory shuffling affects Qwen more than Scratch. A separate rule-composition panel yields promising single-seed results that require replication.

On the same-prompt R256 panel, the seed-42 models trained through K=8 close 37.6% (Qwen) and 31.8% (Scratch) of estimated K=0 excess NLL at K=8, relative to the Miller–Madow floor. These are single-seed results. Transfer-validation temperature scaling reduces Scratch's raw relevant-over-foreign advantage by 87% as a point estimate. Numbered trajectory controls preserve Qwen's shuffle sensitivity, while Scratch's numbered-shuffle confidence intervals include zero. The single-seed composition comparisons remain exploratory. [R256 and format results](../runs_v2/long_study/RIGOR_REPORT.md)

## 2 Related work

In-context learning research studies how sequence models use examples to solve tasks in a forward pass, including large language model few-shot learning and controlled function-learning settings (Brown et al., 2020; Garg et al., 2022; Akyürek et al., 2023). Here, demonstrations are complete trajectories generated under latent transition and termination rules, and the query is a new state evaluated under a specified playing policy.

Prior work has studied chess prediction under fixed rules and the representations that emerge from move sequences, including search-free chess models and Othello sequence models (Ruoss et al., 2024; Li et al., 2023). Our primary outcome is the change in a proper probabilistic score when examples come from the query rule or another rule. This measures prediction and intervention sensitivity; it does not by itself establish an internal representation of the rules. The broader literature on game-playing systems also includes models trained through self-play and search (Silver et al., 2018; Schrittwieser et al., 2020).

The earlier [methods and related work draft](05_PAPER_METHOD_AND_RELATED_WORK.md) provides a starting point, although its proposed compact-tokenizer μP architecture and hyperparameters do not describe the main long-study Scratch model.

## 3 Benchmark and protocol

### 3.1 Tasks and targets

Each variant specifies legal transitions and terminal outcomes. We generate independent continuations from a query state using `terminal_aware_v1`, which chooses uniformly among legal immediate wins when available and otherwise uniformly among legal moves. The target is the empirical distribution of terminal win, draw, and loss outcomes from the perspective of the player to move. For R continuations, the target for class c is \(y_c = R^{-1}\sum_r \mathbf{1}\{o_r=c\}\). The resulting distribution describes this policy, not optimal play.

The `snap_v3` dataset contains 49,598 training, 1,765 validation, and 1,773 test roots. Each has 32 completed continuations and no unresolved outcomes. Roots originate from 24,839, 885, and 887 source families, respectively. Demonstration sources are separate from query sources, and source families are disjoint across splits. The test cohort has 510 roots from four familiar variants, 1,139 from nine comparison variants, and 124 Standard roots. The four-rule curriculum trains on diagonal rook, straight bishop, weakened queen, and extended pawn. The nine-rule group is held out from this curriculum and included in the all-rule curriculum. An independent R256 subset has 448 roots from 224 families. A separate compositional panel contains 384 roots across 192 families and three rule pairs. [Dataset and protocol evidence](../PROJECT_RESULTS.md#benchmark)

### 3.2 Models and evaluation

The principal models are Qwen2.5-7B-Instruct with attention LoRA and a three-class head, with 731,651 trainable parameters, and a 494,150,147-parameter Qwen2-style transformer trained from scratch. Both use the long-study SAN prompt pipeline. Each prompt contains K complete demonstrations and the query state, without explicit rule names or query labels. We compare four-rule and all-rule training curricula, and training contexts through K=4 or K=8. Test checkpoints are chosen using validation performance before test scoring.

We report soft-target negative log-likelihood in nats, averaged within rule and then across rules. For a predicted class distribution \(p\), the per-query score is \(-\sum_c y_c \log p_c\). Context gain is NLL at K=0 minus NLL with relevant examples; relevance advantage is NLL with foreign examples minus NLL with relevant examples. Frozen evaluation uses five example draws where K>0. Paired intervals resample source families within rule, with seed and example-draw resampling where specified. Intervals condition on the sampled rollout labels and the included training runs. For new all-rule K≤8 experiments, primary paired estimates use seeds 123 and 456 with the same training layout and runtime. Aggregates including archived seed 42 are mixed-runtime sensitivity analyses because its batch geometry and software stack differ. The Material baseline uses board material features. [Frozen evaluation and baseline details](../PROJECT_RESULTS.md#long-study)

### 3.3 Controls and reproducibility

Foreign demonstrations are sampled from other rules with a 10% token-length tolerance. Outcome inversion swaps demonstration wins and losses while keeping draws fixed. Full-shuffle and limited-swap interventions perturb move order. The format audit evaluates both numbered and unnumbered trajectories; shuffled moves may be illegal and are an intervention on sequence order rather than a valid game. Independent R256 labels permit a higher-precision same-prompt sensitivity analysis. On the nine-rule R256 panel, the Miller–Madow entropy estimate is 0.75370 and the Grassberger cross-check is 0.75611. These are estimated target entropy floors for that cohort, so direct comparisons must use the same roots and labels.

Canonical frozen inference uses unpadded batch size 1, CUDA BF16, and the FP32 classification head. In the earlier pilot, changing from padded inference to canonical inference changed predicted probabilities by up to 0.077508. A Scratch replay exposed a separate compatibility issue in which an older loader ignored the saved RoPE base. Restoring the base reduced the maximum discrepancy on 84 archived K=0 prompts from 0.77383 to 0.00167. The exact checkpoint and runtime lineage of each Scratch result remains under audit. [Statistical and replay audit](../runs_v2/long_study/RIGOR_REPORT.md) · [Evaluation and context-length audit](../runs_v2/long_study/SYSTEMS_REPORT.md)

## 4 Results

### 4.1 Exploratory one-demonstration pilot

The earlier three-seed Qwen experiment used one demonstration. On familiar rules, NLL rose from 1.0691 at K=0 to 1.1038 with a relevant game, a paired gain of −0.0347 [−0.0587, −0.0160]. On the matched held-out cohort the change was 1.0750 to 1.0886, with a paired gain of −0.0135 [−0.0718, 0.0234]. This pilot motivated the longer training and context experiments. The pilot's data and rule panel differ from the long study. [Pilot results and independent labels](../PROJECT_RESULTS.md#original-k1-study)

### 4.2 Held-out transfer and calibration

After four-rule training, the nine held-out rules yielded K=0 to K=4 NLL of 1.1067 to 1.0990 for Qwen and 1.1958 to 1.1344 for Scratch; Material scored 1.0218. Paired gains were 0.00775 [0.00036, 0.01485] and 0.06132 [0.04674, 0.08191], respectively. The seven-rule slice on which Qwen beats Material was chosen after inspection; the primary nine-rule group retains antichess and knight army.

Visible state features can reveal aspects of the task even with K=0. A family-disjoint logistic probe attained 34.54% macro recall across 14 settings, compared with 7.14% uniform guessing. The calibration audit further shows that raw gains under shift require care. Scratch's relevant-over-foreign advantage decreased from 0.02434 to 0.00310 after a shared temperature was fitted on labeled held-out-rule validation families, an 87% point-estimate reduction. This diagnostic uses transfer-rule labels and does not establish an unsupervised transfer improvement or causally decompose confidence from rule information. [Paired and calibration analyses](../runs_v2/long_study/RIGOR_REPORT.md#paired-results)

### 4.3 In-context prediction after exposure and context scaling

For all-rule models trained through K=8, the three-seed nine-rule NLL at K=0/4/8 was 0.9634/0.8986/0.8939 for Qwen and 0.9633/0.9093/0.9025 for Scratch. For seeds 123 and 456, paired gains from K=0 to K=8 were 0.0701 [0.0591, 0.0824] and 0.0594 [0.0471, 0.0742]. Gains from K=4 to K=8 were 0.0052 [0.0028, 0.0077] and 0.0071 [0.0036, 0.0107]. Three seeds offer limited information about seed variability.

The K≤8 curriculum used about 139M tokens versus 87.6M for K≤4 in the new runs. The full K≤4 replication and fixed-token comparison remain open. On the same-prompt R256 cohort, Scratch scored 0.9471/0.8955/0.8872 and Qwen scored 0.9507/0.8816/0.8763 at K=0/4/8. Qwen closes 37.78% of estimated K=0 excess NLL at K=8 relative to the 0.7537 floor. [Replication and intervals](../PROJECT_RESULTS.md#phase-3-multi-seed-replication-and-controls) [Published Qwen R256 scores](../results/published/paper-closure/qwen_k8_r256.json)

### 4.4 Intervention controls

At K=8 in the two newer K≤8 seeds, foreign examples increased nine-rule NLL by 0.1037 [0.0764, 0.1325] for Qwen and 0.0939 [0.0692, 0.1222] for Scratch relative to relevant examples. The outcome inversion contrast was close to zero. Full shuffle increased NLL by 0.0946 [0.0748, 0.1160] for Qwen and 0.0072 [0.0008, 0.0149] for Scratch in this analysis. These are unnumbered full-test estimates, separate from the smaller numbered-format panel.

On the numbered-format panel, Qwen retained a clear full-shuffle penalty, while Scratch's numbered-shuffle intervals crossed zero. Single-swap contrasts crossed zero in the selected panel. Outcome blindness could arise when trajectories already identify the task sufficiently for the training objective, but the present intervention does not establish Bayes optimality or identify a unique mechanism. [Controls and format audit](../runs_v2/long_study/RIGOR_REPORT.md#numbered-and-unnumbered-trajectory-controls)

### 4.5 Unseen rule compositions

On the separate 384-root compositional panel, Material macro NLL was 1.1354 [1.1043, 1.1676]. For seed-42 models, Qwen K≤4 scored 1.0264/1.0104/1.0300 and Scratch K≤4 1.0457/0.9791/0.9874 at K=0/4/8. Qwen K≤8 scored 1.0129/1.0048/1.0176, and Scratch K≤8 scored 1.0253/0.9869/0.9915. Each model beats Material at K=0, and K=8 loses some aggregate point improvement relative to K=4. The frozen test uses five draws and all four models passed the determinism check. These are single-seed results. The saved per-composition scores are available. Multi-seed comparisons and calibration remain open. [Composition panel and controls](../PROJECT_RESULTS.md#phase-5-composition-and-scoped-polarity)

## 5 Discussion and limitations

Demonstrations help prediction for rules represented during training, and foreign-context controls show that the choice of games matters. This supports context sensitivity consistent with task recognition after exposure. The results do not establish a unique internal mechanism or general rule learning from unseen games. On the full nine-rule held-out group, the four-rule models remain behind Material, and calibration analysis shows that confidence changes account for a substantial part of the observed Scratch advantage under the fitted diagnostic.

The rollout policy is a fixed stochastic policy, so the targets depend on it and do not represent optimal play. Dataset labels have finite Monte Carlo uncertainty, and some visible board features reveal rule information. The all-rule exposure comparison changes training data and token budget together. Seed counts are small, the seed-42 runtime differs from the new runs, and current composition comparisons condition on one seed. Shuffled trajectories may be illegal. Outcome inversion does not by itself test whether a model can learn novel outcome semantics.

Future work can train on varied outcome polarity, finish the causal per-demo supervision run, evaluate explicit K=0-only controls, compare adapter capacity and training budget, and evaluate stronger rollout policies.

## References

- Brown, T. et al. (2020). Language Models are Few-Shot Learners. [NeurIPS](https://arxiv.org/abs/2005.14165).
- Garg, S., Tsipras, D., Liang, P., and Valiant, G. (2022). What Can Transformers Learn In-Context? A Case Study of Simple Function Classes. [NeurIPS](https://arxiv.org/abs/2208.01066).
- Akyürek, E. et al. (2023). What Learning Algorithm Is In-Context Learning? Investigations With Linear Models. [ICLR](https://arxiv.org/abs/2211.15661).
- Ruoss, A. et al. (2024). Grandmaster-Level Chess Without Search. [arXiv](https://arxiv.org/abs/2402.04494).
- Li, K. et al. (2023). Emergent World Representations: Exploring a Sequence Model Trained on a Synthetic Task. [ICLR](https://arxiv.org/abs/2210.13382).
- Silver, D. et al. (2018). A General Reinforcement Learning Algorithm That Masters Chess, Shogi, and Go through Self-Play. [Science](https://doi.org/10.1126/science.aar6404).
- Schrittwieser, J. et al. (2020). Mastering Atari, Go, Chess and Shogi by Planning with a Learned Model. [Nature](https://doi.org/10.1038/s41586-020-03051-4).
- Miller, G. A. (1955). Note on the Bias of Information Estimates. In *Information Theory in Psychology: Problems and Methods*, pp. 95–100. [Bibliographic record](https://cran.ma.imperial.ac.uk/web/packages/entropy/refman/entropy.html).
- Grassberger, P. (2003). Entropy Estimates from Insufficient Samplings. [arXiv](https://arxiv.org/abs/physics/0307138).
- Hu, E. J. et al. (2022). LoRA: Low-Rank Adaptation of Large Language Models. [ICLR](https://arxiv.org/abs/2106.09685).
- Yang, A. et al. (2024). Qwen2.5 Technical Report. [arXiv](https://arxiv.org/abs/2412.15115).
- Guo, C., Pleiss, G., Sun, Y., and Weinberger, K. Q. (2017). On Calibration of Modern Neural Networks. [ICML](https://proceedings.mlr.press/v70/guo17a.html).

## Tables and figures pending freeze

The reproducible build currently generates two figures and two CSV tables from the committed aggregates. The remaining figures and tables depend on the release checklist. [Artifact build instructions](../results/published/paper-closure/)

## Release checklist

The requested release boundary requires a completed Scratch RoPE lineage audit and any affected rescoring; K≤4 selection and frozen evaluation for seeds 123 and 456 on both architectures; evaluation of the preserved K≤8 step 6,000/6,500 checkpoints against fixed K≤4 budgets; and composition evaluations on both new seeds with per-pair and calibration breakdowns. Diagnose the interrupted host jobs before restarting the queue. Generate the four tables and six figures from frozen, cohort-matched outputs, reconcile captions and seed counts, then finalize the abstract and tag the release. The causal-supervision and K=0-only training runs are optional under the latest handoff. Budget continuation, rsLoRA training, vocabulary-pruning training, polarity training, and new rollout generation are deferred.

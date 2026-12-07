# In-Context Learning of Unfamiliar Chess Variants

CS 182 final project research and presentation handoff · December 6, 2026 · repository through `242fd33`

[Phase 1 research audit](runs_v2/long_study/RIGOR_REPORT.md) adds paired intervals, fixed-prompt R256 estimates, calibration, and the format-control experiment. The [Phase 2 systems report](runs_v2/long_study/SYSTEMS_REPORT.md) covers the trainer and evaluation changes.

[What we’re presenting](#what-were-presenting) · [Benchmark](#benchmark) · [Long study](#long-study) · [Original K=1 study](#original-k1-study) · [Development and legacy work](#development-and-legacy-work) · [Evidence and reproduction](#evidence-and-reproduction) · [Full results appendix](#full-results-appendix)

## What we’re presenting

We built a benchmark that asks whether a frozen transformer can use complete example games to improve its win/draw/loss predictions when the rules are hidden. The most useful comparison is between models trained on four variants and models trained on all thirteen. The original one-demo experiment was negative. The longer runs show that demonstrations can help models recognize rules they saw during training, while reliable transfer to rules left out of training remains open.

| Result to show | Number to put on the slide | What we can say |
|---|---|---|
| Original Qwen pilot, three seeds | Familiar NLL **1.0691 → 1.1038** with one game. Held-out **1.0750 → 1.0886**. | One game hurt on familiar rules. The held-out effect and relevant-vs-foreign advantages were unresolved. |
| Long runs, four-rule training, three seeds each | Held-out K=0 → K=4 **1.1067 → 1.0990** Qwen and **1.1958 → 1.1344** scratch. Material baseline **1.0218**. | The scratch model gained more from context and still finished behind both Qwen and the baseline. Neither model beat the baseline on transfer. |
| Long runs, all-rule training, one seed each | On the same nine variants, K=0 → K=4 **0.9660 → 0.9000** Qwen and **0.9775 → 0.9112** scratch. Matched foreign K=4 gives **0.9989 / 1.0051**. | Both models predict better with relevant games after training exposure to those rules. The foreign-game comparison shows that the choice of game matters. |
| Longer contexts, one seed each | With training up to K=8, K=4 / 8 / 16 gives **0.8982 / 0.8944 / 0.8968** Qwen and **0.9092 / 0.9029 / 0.9063** scratch on the nine exposed variants. | Both gained modestly through K=8 and lost some of the gain at K=16. Training up to K=8 also increased the token budget. |

### Proposed slide order and what to show

The previous LaTeX draft in the project chat covered the original one-demo experiment. The outline below incorporates the merged long study. A finalized slide deck or submission was not verified.

| Slide | Content and visual | Speaker point |
|---|---|---|
| 1. Can a model infer game rules from examples? | One query plus a short excerpt from a diagonal-rook or antichess game. Label the excerpt as an illustration of a full-game input. | The board can look familiar even when the legal moves or winning condition change. |
| 2. How we define the prediction | Diagram with simulator and fixed policy → 32 continuations per query → empirical W/D/L, alongside K full games and query → frozen model → predicted W/D/L. | The output is the distribution under the chosen playing policy. State explicitly that the target uses the player to move. |
| 3. How we test context | Visual of the same query paired with no demos, relevant demos, matched foreign demos, inverted outcomes and shuffled trajectories. Show four familiar and nine held-out rules. | Foreign games control for the amount of text. Shuffling is a sensitivity test that can produce illegal trajectories. |
| 4. The original result | Paired gain with confidence intervals and a line for zero. Use the published K=1 context and relevance plots. | The one-shot result motivated a larger training study. The R256 sensitivity check retained the familiar-rule deterioration. |
| 5. What changed in the long runs | K=0 through K=4 NLL for Qwen, scratch and material baseline, with separate panels for familiar and held-out rules. | Four-rule Qwen beats the material baseline on familiar rules. Both four-rule models trail it on held-out rules. |
| 6. Demonstrations after rule exposure | All-rule K=0 / relevant K=4 / foreign K=4 bars on the same nine variants. Add antichess as a concrete example. | Both architectures benefit when the relevant rule was present during training. The all-rule comparison has one seed per architecture. |
| 7. How many games help? | K=4, 8, 16 lines for both all-rule architectures, with training through K=4 vs. K=8. | The gains level off by K=8 in these runs. K=16 tests length extrapolation. |
| 8. What we learned | Three takeaways and one limitation. Put per-rule results, high-R scores, seed spread, calibration, legacy work and hardware in backup. | The benchmark measures use of examples after training exposure and leaves open whether models can reliably infer genuinely unfamiliar rules. |

**Suggested closing line.** We can detect when a model uses game examples to improve fixed-policy outcome predictions. In our runs, that worked best for rules the model had already seen during training. The stronger test is whether examples can close the gap on rules left out of training, where material alone still wins.

**Figures on hand.** The [published K=1 context-gain figure](figures/test_context_gain.svg), [matched-context relevance figure](figures/test_relevance_gain.svg), [calibration plot](figures/test_calibration_ensemble.svg), [policy-diversity plot](figures/policy_outcome_diversity.svg) and [H100 memory plot](figures/h100_context_memory.svg) have source captions in [the figure index](figures/README.md). Build slides 5–7 from the long-study tables below and the saved evaluation JSONs. The local [tiny reproduction figures](runs_v2_tiny/paper_figures/) show the mechanics of the pipeline on a toy cohort. The [paper methods draft](docs_v2/05_PAPER_METHOD_AND_RELATED_WORK.md) provides background and equations, with the actual long-study manifests governing claims about architecture and settings.

## Benchmark

- **Target.** From exactly the same query state, run independently seeded continuations under `terminal_aware_v1`. The policy chooses uniformly among legal immediate wins when present and otherwise uniformly among legal moves. Count terminal wins, draws and losses from the player-to-move perspective and divide by R. Extend the same streams for unfinished games. Keep unresolved counts and bounds where applicable. Converting unresolved games to draws changes the target.
- **Model input.** K complete demonstration games with their outcomes, followed by the complete query state and prediction marker. In the long study, demos include their initial board and move sequence. The query shows board geometry, side to move, castling, en passant and visible blocked squares. Rule descriptions, rule IDs, query move history, and query labels are excluded. Board features can still give hints at K=0. Context overflow rejects an episode without shortening the games or removing the query.
- **Splits.** Separate demonstration games from query-source games and keep source families disjoint across train, validation and test. Adjacent positions from one family are correlated. Deduplication and state-similarity audits constrain leakage. The standard warmup control stands on its own. Familiar continuation sees diagonal rook, straight bishop, weakened queen and extended pawn. The long-study transfer group contains short knight, mobile king, piece capture, forward pawn capture, dark-square immunity, blocked squares, long board, knight army and antichess. The earlier benchmark used **extended initial pawn** in place of **long board**.
- **Scoring.** Report soft-target negative log-likelihood in nats, averaged within each rule and then equally across rules. Vector Brier measures squared distance to the empirical probability vector. Categorical Brier evaluates the expected one-hot score. Accuracy compares argmax classes. Calibration and equal-material slices help diagnose shortcuts. Context gain is `NLL(K=0) − NLL(relevant K)`. Relevance advantage is `NLL(foreign K) − NLL(relevant K)`.
- **Controls and uncertainty.** Foreign demos come from other variants with a 10% token-length tolerance. Outcome inversion swaps W/L and leaves draws unchanged. The trajectory intervention reorders moves. Use five context draws in frozen test evaluation. Bootstrap source families within fixed rules and account for draws and model seeds where available. The intervals condition on sampled labels. Independent R256 labels give a separate sensitivity check.

[Current rule specifications](docs_v2/01_VARIANT_SPECS_AND_AUDITS.md) · [Earlier rule specifications](docs/RULES.md) · [Splits and leakage checks](docs_v2/02_SPLITS_AND_LEAKAGE_AUDIT.md) · [Evaluation specification](docs_v2/04_EVALUATION_AND_BASELINES_SPEC.md)

## Long study

### Data, training and coverage

- The final evaluation binds `snap_v3`, master seed `2026112501`, rules `research_rules_v2_royal_conversion`, split-data hash `04cccaeab8d005b2ca8128d75e96c9e41dde55005076e78439cb892f95548870`. The base and two new training waves total **49,598 train / 1,765 validation / 1,773 test roots** from **24,839 / 885 / 887** source families. The audited demo counts are **3,583 / 896 / 896**. The final test has **510** roots from the four familiar variants, **1,139** from the nine comparison variants and **124** standard. The final split records use **R=32**, with zero unresolved. The saved labels and per-rule evaluator metadata both confirm R=32.
- Track 1 is pinned Qwen2.5-7B-Instruct with a BF16 backbone, attention LoRA and W/D/L head. It has **731,651 trainable / 7,616,348,163 total** parameters. Track 2 is a **494,150,147-parameter Qwen2-style model initialized from scratch**. Both use the long-study SAN prompt pipeline. The separately implemented compact-tokenizer μP-RoPE ladder was verified in pilots and is a different architecture from the long-study scratch model.
- Six standard warmups ran 1,000 steps on `snap_v2`. Best validation-panel NLL for seeds 42 / 123 / 456 was **1.01109 / 1.01690 / 1.01238** for Qwen and **1.06147 / 1.08136 / 1.08398** for scratch. Their best steps were **900 / 1,000 / 1,000** and **400 / 900 / 600**, respectively.
- Ten main runs completed **10,000 updates, 80,000 episodes each** on `snap_v3`. Batch size 1 and accumulation 8 give eight episodes per update. Main learning rates were **1e-4** Qwen and **3e-4** scratch. Familiar runs saw about **14.1k** unique roots per seed. All-rule runs saw about **38k**. Full validation selected frozen checkpoints before their test scores. The K=8 and K=16 test passes reused the corresponding checkpoint hashes across evaluation settings.
- The long-study report records H100 80 GB execution. Preflight reached **3,128.84 tok/s and 17,806 MB reserved** for Qwen and **4,889.25 tok/s and 10,030 MB reserved** for scratch. The original eight slots used about **86.1M–87.4M tokens** each, and the two K=8 training runs each used **138.46M tokens**. Those figures are workload totals, so the context-training comparison also changes how many tokens the model sees.
- Frozen inference used canonical unpadded batch size 1. Test evaluation covered all **1,773 roots** jointly, including matched foreign contexts. Across the K=8 and K=16 extensions, maximum prompt lengths were **9,833** and **17,687** tokens against a **32,768** cap. All demos fit.

[Long-study summary](runs_v2/long_study/RESULTS_SUMMARY.md) · [Training artifacts](runs_v2/long_study/main/) · [Frozen evaluations](runs_v2/long_study/eval/) · [Local snapshot audit](data_v2_2026112501/snapshots/snap_v3/dataset_audit.json)

### Three-seed result and material baseline

| Test group | Model | K=0 | K=1 | K=2 | K=4 NLL [95% interval] | K=4 vector Brier | Accuracy | ECE |
|---|---|---:|---:|---:|---|---:|---:|---:|
| Familiar | Qwen | 0.9619 | 0.9584 | 0.9532 | 0.9533 [0.9285, 0.9768] | 0.0544 | 0.678 | 0.0074 |
| Familiar | Scratch | 1.0125 | 1.0121 | 1.0095 | 1.0099 [0.9864, 1.0308] | 0.0886 | 0.498 | 0.0088 |
| Familiar | Material | 0.9823 | 0.9823 | 0.9823 | 0.9823 | 0.0692 | 0.680 | 0.0534 |
| Held-out | Qwen | 1.1067 | 1.1077 | 1.1000 | 1.0990 [1.0661, 1.1311] | 0.2018 | 0.564 | 0.0897 |
| Held-out | Scratch | 1.1958 | 1.1699 | 1.1595 | 1.1344 [1.1013, 1.1659] | 0.2203 | 0.476 | 0.0769 |
| Held-out | Material | 1.0218 | 1.0218 | 1.0218 | 1.0218 | 0.1652 | 0.586 | 0.0314 |
| Standard | Qwen | 0.9203 | 0.9285 | 0.9283 | 0.9259 [0.8705, 0.9760] | 0.0491 | 0.773 | 0.0214 |
| Standard | Scratch | 0.9681 | 0.9690 | 0.9687 | 0.9688 [0.9132, 1.0112] | 0.0766 | 0.594 | 0.0135 |
| Standard | Material | 0.9426 | 0.9426 | 0.9426 | 0.9426 | 0.0577 | 0.790 | 0.0736 |

Familiar Qwen's equal-material K=4 NLL was **0.9839**, compared with **0.9908** for scratch and **1.0013** for the baseline. On genuinely held-out rules it was **1.0980 / 1.1522 / 1.0242**, in the same order. The CIs above are marginal score intervals. A paired effect needs its own interval. Three seeds give limited information about across-seed variance.

[Qwen aggregate](runs_v2/long_study/eval/eval_agg_qwen_familiar_3seeds.json) · [Scratch aggregate](runs_v2/long_study/eval/eval_agg_scratch_familiar_3seeds.json) · [Baselines](runs_v2/long_study/eval/baselines_test.json)

### Controls, exposure and context length

| Checkpoint and test group | K=0 | Clean K=4 | Foreign K=4 | Inverted outcome K=4 | Shuffled trajectory K=4 |
|---|---:|---:|---:|---:|---:|
| Four-rule Qwen, three seeds, familiar four | 0.9619 | 0.9533 | 0.9707 | 0.9530 | 0.9565 |
| All-rule Qwen, seed 42, nine exposed variants | 0.9660 | 0.9000 | 0.9989 | 0.8998 | 0.9557 |
| All-rule scratch, seed 42, nine exposed variants | 0.9775 | 0.9112 | 1.0051 | 0.9112 | 0.9146 |

Antichess clean K=0 → K=4 improves **1.0173 → 0.7646** in all-rule Qwen and **1.0477 → 0.7603** in all-rule scratch, with material at **1.4996**. Mobile king improves **0.8258 → 0.6224** and **0.9375 → 0.6662**. Foreign demos consistently hurt the two all-rule models on the group score. Shuffling moves hurts Qwen substantially and scratch only slightly in this comparison. Outcome inversion barely changes either score. On genuine held-out rules, four-rule scratch also improves with foreign games (1.1958 at K=0, 1.1588 foreign K=4, 1.1344 relevant K=4). The extra gain from relevant games still leaves it behind the material baseline. The all-rule pattern supports a role for demonstration content after training exposure, with stronger trajectory-order sensitivity in Qwen under this intervention. It does not identify an internal model circuit.

| Training variant set and model, seed 42 | Train max K | K=0 | K=4 | K=8 | K=16 | Foreign K=16 | R256 K=8 | R256 K=16 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| All, Qwen | 4 | 0.9660 | 0.9000 | 0.8998 | 0.8998 | 1.0036 | 0.8812 | 0.8811 |
| All, scratch | 4 | 0.9775 | 0.9112 | 0.9089 | 0.9113 | 0.9707 | 0.8931 | 0.8923 |
| All, Qwen | 8 | 0.9627 | 0.8982 | 0.8944 | 0.8968 | 1.0012 | 0.8760 | 0.8785 |
| All, scratch | 8 | 0.9665 | 0.9092 | 0.9029 | 0.9063 | 0.9857 | 0.8867 | 0.8877 |

This context table uses the nine-variant comparison group, which all four models saw during training. For the seed-42 four-rule Qwen, the familiar four were **0.9573 / 0.9480 / 0.9509 / 0.9539** at K=0/4/8/16. Standard was best without context in that run. The extension tested five slots and did not repeat all three familiar seeds at K=8 or K=16. The group averages level off and individual variants can move in either direction.

**High-R check.** Pick 16 test families per rule by family hash before consulting outcomes. The subset contains **448 roots / 224 families**, with **114,688** R256 continuations and zero unresolved. K=4 NLL on familiar / nine-variant / standard groups is **1.0094 / 1.0885 / 0.8951** for seed-42 four-rule Qwen, **1.0473 / 0.8817 / 0.9425** for all-rule Qwen and **1.0601 / 0.8974 / 0.9538** for all-rule scratch. The seed-42 four-rule Qwen vector Brier values are **0.0235 / 0.1973 / 0.0409**. Comparisons with the full R32 scores change the cohort as well as label precision. The appendix gives the R256 scores on their own cohort.

[Long-study result details](runs_v2/long_study/RESULTS_SUMMARY.md) · [R256 selection manifest, local](data_v2_2026112501/r256_subset/r256_subset_manifest_eval.json)

## Original K=1 study

The earlier fixed-policy experiment is the one described in the pre-long-study LaTeX draft. It used **614 R32 roots** split 206 train / 197 validation / 211 test, **19,648** terminating continuations and **1,000** full demonstration games after evaluation-only additions. The primary models use three Qwen LoRA seeds, 30 standard warmup updates then 200 updates on the four familiar rules, with K=0/1 and validation-only checkpoint selection. One additional model received gradients from all thirteen variants. The simulator, data, rollout and H100 gates passed. The scratch pilot failed its positive-gain gate, so the test seal explicitly marks this study exploratory.

| Group | Matched roots / families | K=0 | Relevant K=1 | Foreign K=1 | Material | Relevant gain [95% interval] | Relevance advantage [95% interval] |
|---|---:|---:|---:|---:|---:|---|---|
| Familiar | 61 / 31 | 1.069144 | 1.103794 | 1.106581 | 1.054037 | −0.034650 [−0.058684, −0.015994] | 0.002787 [−0.003923, 0.009566] |
| Held-out | 129 / 66 | 1.075007 | 1.088554 | 1.095761 | 1.062355 | −0.013547 [−0.071814, 0.023449] | 0.007207 [−0.001399, 0.015828] |
| Standard | 16 / 8 | 1.077991 | 1.101167 | 1.102852 | 1.068850 | −0.023176 [−0.058242, 0.005585] | 0.001686 [−0.013996, 0.016943] |

- **Coverage and seeds.** Five test roots failed complete length matching. They stayed in the 211-root K=0/relevant-only coverage cohort. Held-out coverage gain was **−0.00549**, with a 95% interval of **[−0.0665, 0.0289]**. On the matched held-out cohort the three seed gains (42 / 123 / 456) were **+0.0167 / −0.0755 / +0.0182**. Seed 123 drives the sign of the average. Every familiar seed had a negative gain.
- **Baselines and interventions.** Material regression used 73 exposed training roots with standard warmup included and beat relevant Qwen K=1 in all three groups. Relevant vector Brier was **0.131821 / 0.222578 / 0.096765**, versus **0.109869 / 0.215263 / 0.081892** at K=0. All six corruption intervals span zero. The seven baseline rows and all per-rule scores are retained in the tables.
- **Independent labels.** 56 test roots from 28 families received **14,336** fresh R256 continuations. The mean label-vector L1 difference from R32 was **0.158343**, with maximum per-class change **0.218750**. On the 53 matched high-R roots, familiar gain was **−0.028122 [−0.064999, −0.000892]**, held-out **−0.005289 [−0.073070, 0.039464]**, standard **−0.031940 [−0.063034, −0.007157]**. Relevant R256 NLL was **1.074874 / 1.078401 / 1.107879**.
- **All-rule reference.** Relevant K=1 NLL on familiar / nine-variant / standard groups was **1.078241 / 0.990916 / 1.069621**, compared with **1.092461 / 1.054465 / 1.062617** from seed 42 in the four-rule model. Exposure and available distinct training roots change together.
- **Numerical correction.** Padded BF16 inference produced batch-dependent probabilities. The final test was rescored using the exact saved inputs individually without padding. The greatest padded-to-canonical probability change was **0.077508**. Validation retained the original checkpoint-selection procedure. This was an analysis amendment after the first test pass. The original outputs are diagnostics.
- **Compute.** Best main validation NLL was **1.081595 / 1.100553 / 1.090572** for seeds 42 / 123 / 456 and **1.020528** for the all-rule reference. Familiar optimization/validation loops took **200.26 / 206.98 / 337.50 seconds** and the reference **271.72 seconds**. The 32,768-token H100 synthetic stress test recorded **30.088 GiB allocated / 38.791 GiB reserved**. These were hardware-fit probes. The final prediction audit and **51 tests** passed.

[Full exploratory analysis](docs/EXPLORATORY_STUDY.md) · [Cluster results](docs/CLUSTER_RESULTS.md) · [Final snapshot](results/published/final-test-v2/) · [Per-rule results](tables/test_per_rule.csv) · [Baselines](tables/test_baselines.csv) · [Paired gains](tables/test_paired_gains.csv)

## Development and legacy work

| Stage | What was built or learned | Where the evidence lives |
|---|---|---|
| Original material-label project | Simulator, data generation, chess-only / movement / all-variant training, demo quality, reevaluation, model scaling, compositional rules, intervention experiments and a policy/value prototype. Material-derived targets were predictable from query material. Some simulators also needed corrections. | [Archived code and results](archive/legacy_material_labels/) and [the v2 post-mortem](docs_v2/00_PROTOCOL_AND_DECISIONS.md) |
| Early uniform-policy fixed W/D/L | 84 roots, 336 R4 continuations. 189 were unresolved at 320 plies. Replaying the same seeds to 1,280 resolved all 336. The early `piece_capture` result was superseded after correction. A separate R2 terminal-aware probe replayed the same small set of positions under a different policy. | [Early CPU results](archive/development_stage0/RESULTS.md) |
| Scratch feasibility pilot | Tiny transformer trained 30 updates. Familiar macro NLL moved from **0.193117 → 0.195448** with a game. Held-out moved **0.523898 → 0.521857**, almost the same result with foreign input (**0.522149**). Eight roots lacked matched contexts. The pilot failed its context-gain gate. | [Scratch pilot and conditions](archive/development_stage0/RESULTS.md#scratch-pipeline-pilot-and-frozen-evaluation) |
| Corrected short Qwen study | Repaired capture conversion and reran its affected data and all-rule reference. Kept the valid earlier warmup and four-rule checkpoints. Audited repeats and cohorts. The H100 availability issue came from execution visibility. Eight H100 cards were visible in the authorized host environment. | [Development decisions](docs/DECISIONS.md), [artifact lineage](docs/ARTIFACT_STATUS.md) and [validated-core snapshot](results/published/validated-core-v2/) |
| Resumable larger-corpus branch | Frozen request for ≤10,752 R32 roots. The feasibility benchmark admitted 77 roots from 42 families with 2,464 complete continuations in **83.32s**. Board-copy labeling reproduced all trajectories in a **58.29s** benchmark with a different timing scope. The full branch admitted **9,922 roots / 4,967 families** before labels, split 6,604 / 1,652 / 1,666. The published early validation panel has **448 roots / 224 families**, 14,336 complete R32 traces and **389.72s** measured after cohort readiness. The panel reproduces streams intended for the parent corpus. Its full-corpus equivalence check was still pending in the published snapshot. This branch and long-study `snap_v3` have different manifests and counts. | [Generator design and admission statistics](docs/LARGE_DATASET.md), [benchmark snapshot](results/published/large-data-generator-v1/), [early panel](results/published/large-validation-panel-v1/) |
| Long-study CPU diagnostics | Three policies × 14 settings, 2,520 sample games. Reported horizon rates were **18.4% / 7.4% / 0.1%** for uniform / terminal-aware / depth-1 search at the diagnostic cap. Decisive rates were **17.2% / 58.8% / 21.6%**, with measured wall times of **125.5 / 116.1 / 296.3 seconds** for the benchmark. On terminal-aware game formatting, Qwen SAN averaged **504.1 tokens** versus **718.5** for UCI. A separate compact tokenizer audit surfaced 225 unsupported promotion moves at that stage. | [CPU and tokenizer diagnostics](docs_v2/02_STAGE0_DIAGNOSTICS.md), [raw diagnostics](runs_v2/stage0/) |
| Simulator, architecture and reproduction checks | Specifications cover 17 settings including three compositions. Standard and antichess underwent differential testing, with independent reference/property checks for variants. The small μP-RoPE track verified tokenizer, segment attention isolation, soft-target loss, width coordinate checks and tiny end-to-end training. There was also a real Qwen CUDA smoke/reload test. The earlier v2 guide records **70 passed** and a **22.54s** tiny H100 reproduction. The later long-study-specific suite records **29 passed**. These are separate test records. | [Simulator audits](docs_v2/01_VARIANT_SPECS_AND_AUDITS.md), [μP architecture](docs_v2/03_TRACK2_ARCHITECTURE.md), [Qwen profiling](docs_v2/03_QWEN_CUDA_PROFILE.md), [verification guide](README_v2.md), [long-study verification](runs_v2/long_study/RESULTS_SUMMARY.md) |

### What the legacy results actually were

These are historical scores against the earlier targets. They explain the redesign and belong in backup if the project history comes up.

- Three-seed early material-label comparisons showed near-ceiling scores on several rule types. In the early all-variant condition, piece capture went **7.0% → 47.8%** and antichess **7.4% → 46.1%** from K=0 to K=4. The corresponding chess-only / move-only conditions stayed at 7.0% and 7.4%. A later material baseline record reached **100%** against its material-derived labels. The two benchmark definitions explain why these are separate records. [Early table](archive/legacy_material_labels/runs/analysis/comprehensive_table.tex) · [Material baseline](archive/legacy_material_labels/runs/results/eval_baselines.json)
- The balanced 13-variant scaling table reports **K=0 / K=4 / K=8** overall accuracy of **89.9 / 55.8 / 50.7%** (Tiny, 1.3M), **90.9 / 56.2 / 48.2%** (Small, 7.4M), **90.9 / 59.5 / 51.1%** (Medium, 22.9M), and **90.9 / 63.8 / 54.6%** (Large, 205.8M). Frozen prompted Qwen-7B was **33.8 / 33.4%** at K=0/4. The later ~680M XL run was **89.6 / 46.0 / 41.8%** at K=0/4/8, below the Large run at those K values. [Balanced table](archive/legacy_material_labels/runs/analysis/mup_scaling_table.tex) · [XL records](archive/legacy_material_labels/runs/results/eval_xlarge_mup_all_variants.json)
- The historical four-point scaling fit uses held-out K=1 and K=2 accuracies, with fitted exponents **0.0701** and **0.0774** and projected 1B accuracies **76.8%** and **74.1%**. The 1B numbers are fit extrapolations. Separate experiments compared μP with standard parametrization and logged inverted/scrambled/all-draw demonstrations. On the three compositional settings, Large averaged **51.9% / 45.1%** at K=0/4 and Medium **54.9% / 53.6%**. [Fit values](archive/legacy_material_labels/runs/analysis/scaling_law_fit.json) · [μP vs. standard](archive/legacy_material_labels/runs/analysis/mup_vs_sp_comparison.png) · [Interventions, Large](archive/legacy_material_labels/runs/results/causal_intervention_large.json) · [Interventions, Medium](archive/legacy_material_labels/runs/results/causal_intervention_medium.json) · [Composition, Large](archive/legacy_material_labels/runs/results/eval_large_compositional.json) · [Composition, Medium](archive/legacy_material_labels/runs/results/eval_medium_compositional.json)
- On their archived nine-variant evaluation, Qwen LoRA averaged **66.1% / 64.4% / 65.9%** accuracy at K=0/4/8. The policy-value prototype averaged value MSE **0.7088 / 0.6709 / 0.6539** at the same K values. The project moved away from that design after identifying target leakage and dropped the AlphaZero framing. The raw prototype rows retain value sign accuracy and legal-move rate. [Qwen LoRA rows](archive/legacy_material_labels/runs/results/eval_qwen_7b_finetuned.json) · [Policy-value rows](archive/legacy_material_labels/runs/results/eval_alphazero_mse.json)

### Questions the current results leave open

- Can more varied training rules or an explicit zero-context-trained comparison improve truly held-out transfer? Our K=0 result tests the same context-trained model with an empty context.
- How much of the K=8 effect comes from context training versus processing more tokens? The longer-context slots have one seed and a larger token budget.
- Do the exposure results replicate across seeds and balanced data budgets? The all-rule runs have one seed per configuration. They cover more distinct roots as well as more rules.
- How much does pretraining account for Qwen's behavior? The scratch track avoids pretrained weights, and the exposure and tokenization details differ across the archived experiments.
- The new benchmark defines compositional rules and has implementation audits. The full long-study test covers only thirteen single-rule variants and standard. A controlled composition study, a multi-size W/D/L scaling curve, alternate-policy demonstrations and a fully powered confirmatory replication remain open.

## Active execution log (December 7, 2026)

The Phase 1 rigor audit and Phase 2 systems work are documented above and in the linked reports. The remaining handoff stages are being executed; these are **interim status records**, not experiment outcomes.

### Phase 3: multi-seed replication and controls

The pre-specified P0 wave contains all-rule Qwen and Scratch runs at K≤4 and K≤8, seeds 123 and 456, on `snap_v3`. All eight training jobs have completed 10,000 updates. Their recorded training summaries are below. “Best online validation NLL” is the training-time panel metric; it is **not** the full-validation-selected checkpoint score or a frozen test result.

| Architecture | Train K | Seed | Tokens | Episodes | Unique roots | Unique families | Best online validation NLL (step) | Wall hours |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Qwen | ≤4 | 123 | 87,555,468 | 80,000 | 37,948 | 22,326 | 0.95440 (9,000) | 4.05 |
| Qwen | ≤4 | 456 | 87,576,972 | 80,000 | 38,090 | 22,354 | 0.95148 (7,500) | 4.09 |
| Qwen | ≤8 | 123 | 138,889,456 | 80,000 | 38,116 | 22,378 | 0.95449 (8,000) | 5.61 |
| Qwen | ≤8 | 456 | 139,739,864 | 80,000 | 37,912 | 22,340 | 0.95111 (10,000) | 5.59 |
| Scratch | ≤4 | 123 | 87,555,468 | 80,000 | 37,948 | 22,326 | 0.96285 (9,500) | 2.14 |
| Scratch | ≤4 | 456 | 87,576,972 | 80,000 | 38,090 | 22,354 | 0.96838 (9,500) | 2.58 |
| Scratch | ≤8 | 123 | 138,889,456 | 80,000 | 38,116 | 22,378 | 0.95967 (10,000) | 2.58 |
| Scratch | ≤8 | 456 | 139,739,864 | 80,000 | 37,912 | 22,340 | 0.96513 (10,000) | 2.54 |

The first four full-validation selectors completed the K≤8 selections. Their macro scores below average all thirteen single-rule validation variants; each selector used canonical unpadded BF16 inference and five demo draws. These are **validation** scores, not frozen test results.

| Architecture | Seed | Selected step | Full-validation macro NLL | Macro vector Brier |
| --- | ---: | ---: | ---: | ---: |
| Qwen | 123 | 8,000 | 0.953930 | 0.104102 |
| Qwen | 456 | 10,000 | 0.952566 | 0.103275 |
| Scratch | 123 | 10,000 | 0.957929 | 0.105967 |
| Scratch | 456 | 10,000 | 0.963105 | 0.109142 |

The two K≤4 selection sweeps for each architecture evaluate all 20 candidates with K=0/1/2/4. The initial selectors exited without writing manifests, so the sweeps were relaunched with constrained compiler workers. Scratch K≤4 seeds 123 and 456 have completed validation selection: seed123 chose step10,000 (macro NLL 0.961748, vector Brier 0.108218); seed456 chose step9,500 (0.966487, 0.110896). Both frozen test evaluations are running. The two Qwen K≤4 selector jobs remain active. Qwen K≤8 frozen test evaluations are complete and their aggregate is recorded below. Remaining Qwen K≤4 selections/test scores and token-matched K≤4/K≤8 comparison are pending. Artifacts are under `/mnt/archive/cs182-chess-research/phase3/`.

Two P0 frozen test outputs have completed for **Scratch, K≤8**, seeds 123 and 456. Each covers all 1,773 test roots at each clean K, uses five draws and 1,000 root-cluster bootstrap replicates, and passes the determinism check (maximum repeated-prediction difference 0). Intervals below are family-bootstrap intervals for each one-seed run; they are not a multi-seed aggregate.

| Test group | Seed | K=0 NLL [95% interval] | K=4 NLL [95% interval] | K=8 NLL [95% interval] |
| --- | ---: | --- | --- | --- |
| Four familiar rules | 123 | 1.0166 [0.9940, 1.0405] | 1.0189 [0.9930, 1.0420] | 1.0112 [0.9861, 1.0335] |
| Four familiar rules | 456 | 1.0128 [0.9905, 1.0351] | 1.0150 [0.9899, 1.0362] | 1.0103 [0.9875, 1.0319] |
| Nine-rule transfer group | 123 | 0.9614 [0.9387, 0.9849] | 0.9042 [0.8836, 0.9243] | 0.8969 [0.8746, 0.9180] |
| Nine-rule transfer group | 456 | 0.9619 [0.9406, 0.9834] | 0.9145 [0.8945, 0.9332] | 0.9076 [0.8867, 0.9278] |
| Standard control | 123 | 0.9635 [0.9148, 1.0099] | 0.9751 [0.9190, 1.0189] | 0.9809 [0.9297, 1.0304] |
| Standard control | 456 | 0.9646 [0.9163, 1.0103] | 0.9751 [0.9192, 1.0195] | 0.9786 [0.9283, 1.0262] |

Across Qwen K≤8 seeds 42/123/456, hierarchical family-bootstrap nine-rule NLL is **0.9634 → 0.8986 → 0.8939** at K=0/4/8, with intervals [0.9413, 0.9856], [0.8779, 0.9183], [0.8719, 0.9156]. Familiar NLL is 1.0131/1.0048/1.0018; standard is 0.9680/0.9666/0.9692. Foreign contexts score 1.0042/0.9964 at K=4/8, while outcome inversion matches clean (0.8986/0.8939) and shuffled trajectories score 0.9710/0.9897. The K=8 context gain is robust across seeds, sensitive to foreign-rule contexts, and strongly sensitive to trajectory order. As with Scratch, seed42 used a different training batch/runtime layout, so the all-three aggregation is a mixed-stack replication. Full aggregate: [three-seed Qwen K≤8 results](/mnt/archive/cs182-chess-research/phase3/aggregate_qwen_k8_3seeds.json).

Paired hierarchical bootstraps over seed, demo draw, and source family confirm these Qwen nine-rule contrasts. Seeds 123/456 gain 0.0649 [0.0540, 0.0769] from K=0→4, 0.0701 [0.0591, 0.0824] from K=0→8, and 0.0052 [0.0028, 0.0077] from K=4→8. Including seed42 as a mixed-runtime sensitivity gives 0.0647 [0.0540, 0.0765], 0.0695 [0.0585, 0.0817], and 0.0047 [0.0024, 0.0072]. K=8 foreign-context disadvantage is 0.1037 [0.0764, 0.1325] for seeds123/456, while inversion is null (−0.00005 [−0.00039, 0.00031]); shuffled trajectories weaken K=8 by 0.0946 [0.0748, 0.1160]. The two newer seeds agree on the substantive pattern. Paired bootstrap values are from 4,000 draws and complement the aggregate marginal intervals.

Across all three Scratch K≤8 seeds (42, 123, 456), a hierarchical family-bootstrap aggregation gives nine-rule NLL **0.9633 → 0.9093 → 0.9025** for K=0/4/8, with 95% intervals [0.9417, 0.9852], [0.8889, 0.9282], [0.8806, 0.9231]. Foreign controls are 1.0082/0.9939 and shuffled trajectories 0.9173/0.9108 at K=4/8; outcome inversion matches clean scores (0.9093/0.9024). The familiar group is 1.0154/1.0182/1.0128; standard is 0.9654/0.9752/0.9808. All 1,773 roots have full clean coverage. This aggregate conditions its family intervals on the three saved seeds and five fixed context draws; seed 42 used the older 1×8 training layout, while seeds 123/456 used 4×2, so treat it as a replication across training layouts and runtimes. The two newer seeds independently reproduce the same qualitative transfer and control pattern. Full aggregate: [three-seed Scratch K≤8 results](/mnt/archive/cs182-chess-research/phase3/aggregate_scratch_k8_3seeds.json); per-seed records: [seed 123](/mnt/archive/cs182-chess-research/phase3/p0_scratch_k8_s123/test_eval.json) and [seed 456](/mnt/archive/cs182-chess-research/phase3/p0_scratch_k8_s456/test_eval.json).

A separate paired hierarchical bootstrap across seeds, demo draws and source families confirms the nine-rule gains. In seeds 123/456 only, K=0→4 improves NLL by **0.0523** [0.0402, 0.0665], K=0→8 by **0.0594** [0.0471, 0.0742], and K=4→8 by **0.0071** [0.0036, 0.0107]. Adding archived seed 42 as a mixed-runtime sensitivity gives **0.0539** [0.0421, 0.0678], **0.0608** [0.0488, 0.0750], and **0.0069** [0.0037, 0.0103]. At K=8, foreign-context disadvantage is **0.0939** [0.0692, 0.1222] for seeds 123/456; outcome inversion effect is effectively zero (−0.00001 [−0.00009, 0.00005]). The inversion result means these scores do not establish that the model reads outcome labels; shuffled trajectories weaken but do not remove the context gain. These paired intervals are a separate analysis from the marginal intervals above.

The same three runs also score on the independent fixed-prompt R256 subset. On the nine-rule comparison panel (32 roots per rule), macro NLL is **0.9471 → 0.8955 → 0.8872** at K=0/4/8. Paired gains are 0.0516 [0.0393, 0.0649] at K=4, 0.0599 [0.0471, 0.0739] at K=8, and 0.0083 [0.0034, 0.0136] from K=4 to K=8. Foreign-context disadvantage at K=8 is 0.0845 [0.0600, 0.1156]; outcome inversion remains null (−0.000007 [−0.000094, 0.000076]); shuffled trajectories reduce the gain by 0.0072 [0.0008, 0.0149]. This reuses archived high-R labels and exactly matching prompt hashes, without re-running inference or changing prompts. Per-rule and additional contrasts: [fixed-prompt R256 bootstrap CSV](results/long-study-phase3/scratch_k8_r256_same_prompts.csv).

To preserve archive headroom without changing the planned analysis, already-written K≤8 candidate checkpoints below step 6,000 were removed after recording each file hash in [`storage_pruned_early_k8_candidates.json`](/mnt/archive/cs182-chess-research/phase3/storage_pruned_early_k8_candidates.json). The selection protocol uses 8,000–10,000; token matching retains 6,000 and 6,500. Rolling checkpoints, milestone checkpoints and all K≤4 candidates were retained. This recovered 31.6 GB. The six-seed explicit K=0 P1 control has started: all three Qwen seeds (42, 123, 456) are training in parallel from their matched warmups at K=0; the three Scratch P1 seeds remain queued.

### Phase 4: controlled ablations

The causal per-demo W/D/L loss is implemented behind `--causal-demo-supervision` in [demo_supervision.py](chess_icl_v2/models/demo_supervision.py) and the trainer. It masks each demo's outcome until after its prediction point, averages the K+1 outcome losses within an episode, logs query-only NLL, and binds the objective into resume validation. CPU coverage passed. A matched Scratch K≤4 seed-123 Phase 4 training run is now active, using the same warmup, data and batch geometry as P0, with fixed 2,500-step checkpoints; its test comparison is pending.

The Qwen all-linear rank-16 rsLoRA mode and extension path are implemented. The exact archived Slot 6 checkpoint and tokenizer hashes were reconstructed in the original Torch 2.15 / Transformers 5.24 / PEFT 0.22 runtime, and the saved optimizer is at step 10,000 with learning rate 1e-5. The budget-only extension and rsLoRA training comparisons have **not** started. The isolated Scratch vocabulary-pruning path retains 309 of 152,064 Qwen BPE rows, with exact tokenization parity across 179,073 archived test prompts and zero OOVs in the audited support. A synthetic warmup conversion preserved CPU logits; no real pruned-vocabulary model has been trained or evaluated.

### Phase 5: composition and scoped polarity

The compositional benchmark contains 384 R32 roots across three rule compositions, 12,288 simulator continuations and zero audited radius-two violations. Its frozen evaluation panel contains 15,744 prompts from 192 game families, with a saved Material baseline: macro NLL **1.1354** [1.1043, 1.1676], with composition-specific scores 0.9929 (diagonal-rook + piece-capture), 0.9454 (mobile-king + dark-square immunity), and 1.4680 (short-knight + antichess). Slot 6 (Qwen, K≤4 training) has scored all 384 roots with a passed determinism check. Its compositional macro NLL is **1.0264 / 1.0104 / 1.0300** at K=0/4/8, with intervals [0.9822, 1.0703], [0.9739, 1.0470], [0.9928, 1.0641]. The K=4 point gain is not stable at K=8; foreign-context NLL worsens to 1.0660/1.1111 and shuffled trajectories score 1.0209/1.0555 at K=4/8. Model NLL beats Material by 0.1090 [0.0723, 0.1432], 0.1250 [0.0832, 0.1638], and 0.1054 [0.0670, 0.1416] at K=0/4/8. Slot 7 (Scratch, K≤4 training) also passed determinism and covers all roots: NLL **1.0457 / 0.9791 / 0.9874**, with intervals [1.0014, 1.0900], [0.9400, 1.0180], [0.9463, 1.0257]. Foreign context scores 1.0802/1.0680, while outcome inversion and trajectory shuffle leave K=4/8 scores essentially unchanged. Model beats Material by 0.0897 [0.0561, 0.1200], 0.1564 [0.1139, 0.1961], and 0.1480 [0.1051, 0.1885]. Slot 9 (Scratch, K≤8 training) also passed determinism and covers all roots. Its NLL is **1.0253 / 0.9869 / 0.9915** at K=0/4/8, with foreign contexts 1.0855/1.0787 and outcome inversion 0.9869/0.9915 at K=4/8. Model NLL beats Material by 0.1101 [0.0697, 0.1515], 0.1485 [0.1038, 0.1894], and 0.1439 [0.0992, 0.1869]. Across Scratch runs, shuffling leaves NLL nearly unchanged; on Qwen it weakens some K=8 performance. K≤4 Qwen and Scratch and K≤8 Scratch are single-seed results; no reliable adaptation claim is established. Slot 8 (Qwen, K≤8 training) passed determinism over all 384 roots: NLL 1.0129 [0.9684, 1.0578] / 1.0048 [0.9666, 1.0416] / 1.0176 [0.9787, 1.0530] at K=0/4/8. Foreign contexts score 1.0585/1.0870; outcome inversion 1.0043/1.0179; shuffling 1.0492/1.0801. Model beats Material by 0.1225 [0.0878, 0.1568], 0.1307 [0.0891, 0.1693], and 0.1178 [0.0771, 0.1564]. Across the four single-seed slots, K=4 improves the aggregate point score but K=8 reverses some gains; mobile-king degrades at long context in both Qwen configurations. Full artifacts: [Slot 6 predictions](/mnt/archive/cs182-chess-research/phase5/predictions/slot6.json), [Slot 6 score](/mnt/archive/cs182-chess-research/phase5/scores/slot6.json), [Slot 7 predictions](/mnt/archive/cs182-chess-research/phase5/predictions/slot7.json), [Slot 7 score](/mnt/archive/cs182-chess-research/phase5/scores/slot7.json), [Slot 9 predictions](/mnt/archive/cs182-chess-research/phase5/predictions/slot9.json), [Slot 9 score](/mnt/archive/cs182-chess-research/phase5/scores/slot9.json), [Slot 8 predictions](/mnt/archive/cs182-chess-research/phase5/predictions/slot8.json), and [Slot 8 score](/mnt/archive/cs182-chess-research/phase5/scores/slot8.json).

The optional polarity-adaptation stretch remains unimplemented and unevaluated. It must flip W/L consistently for demos and query targets, test outcome-label conditioning, and compare held-out antichess against the sign-flipped standard-chess oracle. Until that run is complete, no polarity-adaptation or antichess-mechanics claim should be made.

### Remaining presentation work

This file contains the current results and proposed eight-slide narrative. A final update is still needed after P0/P1 replication, Phase 4 ablations, compositional inference and the scoped polarity analysis produce verified outputs. There is no finalized slide deck or submission manuscript in this checkout.

## Evidence and reproduction

| Need | Start here |
|---|---|
| Paper structure and methods | [Methods and background draft](docs_v2/05_PAPER_METHOD_AND_RELATED_WORK.md) and [protocol decisions](docs_v2/00_PROTOCOL_AND_DECISIONS.md). Use the long-study training and evaluation records for final architecture names and run settings. |
| Current long-study code | [Dataset builder](scripts_v2/build_long_study_data.py), [training](scripts_v2/train_long_study.py), [launcher](scripts_v2/launch_long_study.py), [evaluation and baseline CLI](scripts_v2/eval_long_study.py), [scratch model](chess_icl_v2/models/scratch_qwen2.py) and [tests](tests_v2/). |
| Long-study audit, replay and exact inputs | [Training records and logs](runs_v2/long_study/), [freeze/selection manifests and summaries](runs_v2/long_study/eval/), [local snapshot files](data_v2_2026112501/snapshots/snap_v3/), and [local R256 shards](data_v2_2026112501/r256_subset/). Compact records are versioned. Raw weights and datasets are local or ignored. |
| Earlier full test results | [CSV and LaTeX index](tables/README.md), [full analysis JSON](results/published/final-test-v2/final_analysis.json), [high-R analysis](results/published/final-test-v2/high_r_analysis.json), [raw-artifact hash index](results/published/final-test-v2/raw_artifact_manifest.json), [protocol and reproduction guide](docs/REPRODUCING.md). The snapshot documents a separate raw ZIP. The ZIP was not present in this checkout. |
| Earlier implementation | [Archived exploratory code and configs](archive/updated_research_v2/) and [artifact status](docs/ARTIFACT_STATUS.md). Earlier instructions may use paths predating the archive move. |
| Demo the pipeline | [Tiny reproduction script](scripts_v2/run_tiny_repro.py) and [verification instructions](README_v2.md). The local [repro manifest](runs_v2_tiny/repro_manifest.json) records the measured run. |
| Project history | Git commits `e6aa1fe` (legacy tracks), `f999e7e` (fixed W/D/L and H100 stages), `8cc3ad6` (frozen K=1 and independent labels), `750595d` and `f171b72` (larger generation and early validation), `1bb8342` (long study), `05e822a` (K=8/16 extension), `242fd33` (merge). |

## Full results appendix

The tables below transcribe the saved evaluation files. Group labels have the same meaning as above. In all-rule rows, **nine-variant** means the nine variants outside the four-rule curriculum. Those rules were seen by the all-rule models. Numbers are rounded for reading. The original JSONs retain all precision, per-rule CIs, side-to-move calibration, equal-material slices, rollout-noise estimates, exclusions and provenance.

### All long-study runs and frozen selections

Online panel NLL and frozen full-validation NLL use different evaluation scopes. Wall time is taken from the training run record.

| Slot | Arch | Exposure | Seed | Train max K | Unique roots | Tokens | Hours | Peak MB | Panel NLL @ step | Frozen step | Full val NLL | Full val Brier |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| [0](runs_v2/long_study/eval/val_select_slot0_qwen_s42.json) | qwen | familiar | 42 | 4 | 14,139 | 86,082,946 | 4.66 | 17,036 | 0.93162 @ 10,000 | 10000 | 0.94082 | 0.05485 |
| [1](runs_v2/long_study/eval/val_select_slot1_qwen_s123.json) | qwen | familiar | 123 | 4 | 14,141 | 86,402,011 | 5.39 | 17,068 | 0.94568 @ 9,500 | 10000 | 0.95091 | 0.06133 |
| [2](runs_v2/long_study/eval/val_select_slot2_qwen_s456.json) | qwen | familiar | 456 | 4 | 14,142 | 86,465,952 | 5.60 | 16,997 | 0.94257 @ 9,500 | 9500 | 0.95066 | 0.06187 |
| [3](runs_v2/long_study/eval/val_select_slot3_scratch_s42.json) | scratch | familiar | 42 | 4 | 14,139 | 86,082,946 | 4.17 | 9,462 | 1.01149 @ 8,500 | 8500 | 1.00133 | 0.09365 |
| [4](runs_v2/long_study/eval/val_select_slot4_scratch_s123.json) | scratch | familiar | 123 | 4 | 14,141 | 86,402,011 | 4.14 | 9,463 | 1.01214 @ 10,000 | 10000 | 0.99697 | 0.09154 |
| [5](runs_v2/long_study/eval/val_select_slot5_scratch_s456.json) | scratch | familiar | 456 | 4 | 14,142 | 86,465,952 | 4.64 | 9,459 | 1.01285 @ 10,000 | 10000 | 0.99917 | 0.09217 |
| [6](runs_v2/long_study/eval/val_select_slot6_qwen_s42.json) | qwen | all rules | 42 | 4 | 37,950 | 87,428,102 | 5.49 | 17,267 | 0.95031 @ 8,500 | 9000 | 0.95213 | 0.10294 |
| [7](runs_v2/long_study/eval/val_select_slot7_scratch_s42.json) | scratch | all rules | 42 | 4 | 37,950 | 87,428,102 | 4.96 | 9,462 | 0.96845 @ 10,000 | 10000 | 0.96688 | 0.11108 |
| [8](runs_v2/long_study/eval/val_select_slot8_qwen_k8_s42.json) | qwen | all rules | 42 | 8 | 37,993 | 138,462,971 | 5.48 | 19,058 | 0.95321 @ 10,000 | 10000 | 0.95327 | 0.10379 |
| [9](runs_v2/long_study/eval/val_select_slot9_scratch_k8_s42.json) | scratch | all rules | 42 | 8 | 37,993 | 138,462,971 | 3.91 | 9,466 | 0.96509 @ 10,000 | 9000 | 0.96312 | 0.10928 |

### Long-study clean NLL by slot, group and K

A dash marks a missing evaluation. K=0/4 comes from the original K≤4 evaluation when one exists.

| Slot | Test group | K=0 | K=1 | K=2 | K=4 | K=8 | K=16 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 0 | Familiar | 0.9573 | 0.9537 | 0.9480 | 0.9480 | 0.9509 | 0.9539 |
| 0 | Nine-variant | 1.1207 | 1.1196 | 1.1153 | 1.1167 | 1.1295 | 1.1338 |
| 0 | Standard | 0.9189 | 0.9238 | 0.9256 | 0.9226 | 0.9262 | 0.9273 |
| 1 | Familiar | 0.9593 | 0.9560 | 0.9511 | 0.9520 | — | — |
| 1 | Nine-variant | 1.1021 | 1.1008 | 1.0931 | 1.0955 | — | — |
| 1 | Standard | 0.9180 | 0.9295 | 0.9288 | 0.9277 | — | — |
| 2 | Familiar | 0.9692 | 0.9654 | 0.9604 | 0.9598 | — | — |
| 2 | Nine-variant | 1.0974 | 1.1028 | 1.0917 | 1.0849 | — | — |
| 2 | Standard | 0.9240 | 0.9321 | 0.9306 | 0.9272 | — | — |
| 3 | Familiar | 1.0170 | 1.0163 | 1.0134 | 1.0129 | — | — |
| 3 | Nine-variant | 1.1824 | 1.1452 | 1.1284 | 1.1010 | — | — |
| 3 | Standard | 0.9739 | 0.9733 | 0.9734 | 0.9697 | — | — |
| 4 | Familiar | 1.0116 | 1.0085 | 1.0064 | 1.0058 | — | — |
| 4 | Nine-variant | 1.1786 | 1.1440 | 1.1370 | 1.1250 | — | — |
| 4 | Standard | 0.9652 | 0.9649 | 0.9640 | 0.9655 | — | — |
| 5 | Familiar | 1.0089 | 1.0115 | 1.0089 | 1.0110 | — | — |
| 5 | Nine-variant | 1.2262 | 1.2204 | 1.2131 | 1.1773 | — | — |
| 5 | Standard | 0.9651 | 0.9688 | 0.9689 | 0.9713 | — | — |
| 6 | Familiar | 1.0165 | 1.0090 | 1.0048 | 1.0039 | 1.0004 | 1.0028 |
| 6 | Nine-variant | 0.9660 | 0.9140 | 0.9057 | 0.9000 | 0.8998 | 0.8998 |
| 6 | Standard | 0.9668 | 0.9686 | 0.9672 | 0.9641 | 0.9644 | 0.9629 |
| 7 | Familiar | 1.0180 | 1.0157 | 1.0157 | 1.0145 | 1.0154 | 1.0184 |
| 7 | Nine-variant | 0.9775 | 0.9266 | 0.9161 | 0.9112 | 0.9089 | 0.9113 |
| 7 | Standard | 0.9651 | 0.9773 | 0.9794 | 0.9797 | 0.9942 | 1.0038 |
| 8 | Familiar | 1.0106 | — | — | 1.0047 | 1.0022 | 1.0034 |
| 8 | Nine-variant | 0.9627 | — | — | 0.8982 | 0.8944 | 0.8968 |
| 8 | Standard | 0.9692 | — | — | 0.9671 | 0.9710 | 0.9672 |
| 9 | Familiar | 1.0169 | — | — | 1.0207 | 1.0170 | 1.0184 |
| 9 | Nine-variant | 0.9665 | — | — | 0.9092 | 0.9029 | 0.9063 |
| 9 | Standard | 0.9683 | — | — | 0.9756 | 0.9828 | 0.9829 |

### Long-study controls and secondary metrics across the headline checkpoints

Slot 0 is seed-42 four-rule Qwen. Slots 6 and 7 are all-rule models trained through K=4. Slots 8 and 9 are all-rule models trained through K=8. The reported band is the marginal score interval for clean NLL.

| Model or slot | Group | K | Clean | 95% band | Foreign | Invert W/L | Shuffle moves | Vec Brier | Cat Brier | Acc. | ECE | Equal material NLL |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| qwen (3 seeds) | Familiar | 4 | 0.9533 | [0.9285, 0.9768] | 0.9707 | 0.9530 | 0.9565 | 0.0544 | 0.4679 | 0.6782 | 0.0074 | 0.9839 |
| qwen (3 seeds) | Nine-variant | 4 | 1.0990 | [1.0661, 1.1311] | 1.1067 | 1.0997 | 1.1048 | 0.2018 | 0.5915 | 0.5644 | 0.0897 | 1.0980 |
| qwen (3 seeds) | Standard | 4 | 0.9259 | [0.8705, 0.9760] | 0.9289 | 0.9264 | 0.9266 | 0.0491 | 0.3874 | 0.7726 | 0.0214 | 0.9075 |
| scratch (3 seeds) | Familiar | 4 | 1.0099 | [0.9864, 1.0308] | 1.0119 | 1.0098 | 1.0109 | 0.0886 | 0.5568 | 0.4982 | 0.0088 | 0.9908 |
| scratch (3 seeds) | Nine-variant | 4 | 1.1344 | [1.1013, 1.1659] | 1.1588 | 1.1352 | 1.1354 | 0.2203 | 0.6400 | 0.4761 | 0.0769 | 1.1522 |
| scratch (3 seeds) | Standard | 4 | 0.9688 | [0.9132, 1.0112] | 0.9714 | 0.9687 | 0.9704 | 0.0766 | 0.4827 | 0.5941 | 0.0135 | 0.9180 |
| 0 | Familiar | 4 | 0.9480 | [0.9226, 0.9716] | 0.9646 | 0.9478 | 0.9514 | 0.0504 | 0.4586 | 0.6967 | 0.0073 | 0.9788 |
| 0 | Nine-variant | 4 | 1.1167 | [1.0803, 1.1538] | 1.1276 | 1.1173 | 1.1239 | 0.2084 | 0.6013 | 0.5611 | 0.0945 | 1.1076 |
| 0 | Standard | 4 | 0.9226 | [0.8668, 0.9735] | 0.9277 | 0.9237 | 0.9260 | 0.0475 | 0.3852 | 0.7839 | 0.0366 | 0.9001 |
| 0 | Familiar | 8 | 0.9509 | [0.9272, 0.9752] | 0.9703 | 0.9516 | 0.9550 | 0.0522 | 0.4663 | 0.6923 | 0.0105 | 0.9789 |
| 0 | Nine-variant | 8 | 1.1295 | [1.0928, 1.1667] | 1.1293 | 1.1308 | 1.1345 | 0.2160 | 0.6138 | 0.5527 | 0.0966 | 1.1239 |
| 0 | Standard | 8 | 0.9262 | [0.8717, 0.9814] | 0.9309 | 0.9263 | 0.9291 | 0.0500 | 0.3934 | 0.7581 | 0.0337 | 0.9062 |
| 0 | Familiar | 16 | 0.9539 | [0.9262, 0.9774] | 0.9701 | 0.9533 | 0.9576 | 0.0544 | 0.4701 | 0.6801 | 0.0054 | 0.9796 |
| 0 | Nine-variant | 16 | 1.1338 | [1.0963, 1.1710] | 1.1302 | 1.1369 | 1.1343 | 0.2192 | 0.6182 | 0.5442 | 0.0988 | 1.1302 |
| 0 | Standard | 16 | 0.9273 | [0.8697, 0.9824] | 0.9273 | 0.9272 | 0.9292 | 0.0507 | 0.3982 | 0.7419 | 0.0216 | 0.9000 |
| 6 | Familiar | 4 | 1.0039 | [0.9793, 1.0256] | 1.0353 | 1.0039 | 1.0717 | 0.0848 | 0.5468 | 0.5099 | 0.0177 | 0.9877 |
| 6 | Nine-variant | 4 | 0.9000 | [0.8794, 0.9196] | 0.9989 | 0.8998 | 0.9557 | 0.1009 | 0.4835 | 0.5776 | 0.0114 | 0.8992 |
| 6 | Standard | 4 | 0.9641 | [0.9088, 1.0075] | 1.0005 | 0.9644 | 1.0623 | 0.0735 | 0.4693 | 0.5774 | 0.0189 | 0.9160 |
| 6 | Familiar | 8 | 1.0004 | [0.9778, 1.0215] | 1.0447 | 1.0009 | 1.0997 | 0.0830 | 0.5466 | 0.5161 | 0.0142 | 0.9852 |
| 6 | Nine-variant | 8 | 0.8998 | [0.8775, 0.9215] | 1.0058 | 0.8999 | 0.9730 | 0.1000 | 0.4814 | 0.5827 | 0.0130 | 0.8989 |
| 6 | Standard | 8 | 0.9644 | [0.9156, 1.0134] | 1.0138 | 0.9650 | 1.1110 | 0.0735 | 0.4704 | 0.6274 | 0.0194 | 0.9170 |
| 6 | Familiar | 16 | 1.0028 | [0.9797, 1.0233] | 1.0449 | 1.0030 | 1.1037 | 0.0843 | 0.5477 | 0.4984 | 0.0227 | 0.9888 |
| 6 | Nine-variant | 16 | 0.8998 | [0.8774, 0.9199] | 1.0036 | 0.8997 | 0.9802 | 0.1000 | 0.4815 | 0.5847 | 0.0108 | 0.8989 |
| 6 | Standard | 16 | 0.9629 | [0.9065, 1.0096] | 1.0224 | 0.9630 | 1.1131 | 0.0727 | 0.4688 | 0.6210 | 0.0116 | 0.9139 |
| 7 | Familiar | 4 | 1.0145 | [0.9897, 1.0358] | 1.0323 | 1.0144 | 1.0213 | 0.0913 | 0.5585 | 0.4849 | 0.0330 | 0.9950 |
| 7 | Nine-variant | 4 | 0.9112 | [0.8906, 0.9296] | 1.0051 | 0.9112 | 0.9146 | 0.1068 | 0.4957 | 0.5774 | 0.0065 | 0.9091 |
| 7 | Standard | 4 | 0.9797 | [0.9210, 1.0261] | 1.0020 | 0.9797 | 0.9913 | 0.0841 | 0.4879 | 0.5839 | 0.0322 | 0.9252 |
| 7 | Familiar | 8 | 1.0154 | [0.9907, 1.0372] | 1.0357 | 1.0154 | 1.0239 | 0.0922 | 0.5631 | 0.4864 | 0.0292 | 0.9983 |
| 7 | Nine-variant | 8 | 0.9089 | [0.8878, 0.9297] | 0.9885 | 0.9089 | 0.9139 | 0.1054 | 0.4946 | 0.5786 | 0.0100 | 0.9050 |
| 7 | Standard | 8 | 0.9942 | [0.9410, 1.0452] | 1.0129 | 0.9943 | 1.0119 | 0.0927 | 0.5093 | 0.5500 | 0.0423 | 0.9438 |
| 7 | Familiar | 16 | 1.0184 | [0.9960, 1.0387] | 1.0362 | 1.0184 | 1.0266 | 0.0944 | 0.5744 | 0.4754 | 0.0267 | 1.0044 |
| 7 | Nine-variant | 16 | 0.9113 | [0.8900, 0.9312] | 0.9707 | 0.9113 | 0.9182 | 0.1067 | 0.4975 | 0.5752 | 0.0167 | 0.9083 |
| 7 | Standard | 16 | 1.0038 | [0.9406, 1.0557] | 1.0197 | 1.0039 | 1.0199 | 0.1000 | 0.5302 | 0.5210 | 0.0567 | 0.9516 |
| 8 | Familiar | 4 | 1.0047 | [0.9798, 1.0268] | 1.0417 | 1.0048 | 1.1070 | 0.0854 | 0.5469 | 0.4894 | 0.0281 | 0.9902 |
| 8 | Nine-variant | 4 | 0.8982 | [0.8773, 0.9180] | 1.0010 | 0.8980 | 0.9738 | 0.1000 | 0.4799 | 0.5868 | 0.0152 | 0.8976 |
| 8 | Standard | 4 | 0.9671 | [0.9108, 1.0114] | 1.0089 | 0.9675 | 1.1072 | 0.0753 | 0.4738 | 0.6145 | 0.0180 | 0.9193 |
| 8 | Familiar | 8 | 1.0022 | [0.9785, 1.0231] | 1.0487 | 1.0025 | 1.1483 | 0.0842 | 0.5469 | 0.5114 | 0.0169 | 0.9894 |
| 8 | Nine-variant | 8 | 0.8944 | [0.8725, 0.9158] | 0.9945 | 0.8945 | 0.9928 | 0.0982 | 0.4766 | 0.5937 | 0.0205 | 0.8943 |
| 8 | Standard | 8 | 0.9710 | [0.9226, 1.0217] | 1.0247 | 0.9717 | 1.1763 | 0.0768 | 0.4775 | 0.6113 | 0.0185 | 0.9221 |
| 8 | Familiar | 16 | 1.0034 | [0.9803, 1.0244] | 1.0533 | 1.0033 | 1.1780 | 0.0851 | 0.5514 | 0.4846 | 0.0234 | 0.9921 |
| 8 | Nine-variant | 16 | 0.8968 | [0.8745, 0.9178] | 1.0012 | 0.8968 | 1.0159 | 0.0991 | 0.4777 | 0.5933 | 0.0193 | 0.8952 |
| 8 | Standard | 16 | 0.9672 | [0.9117, 1.0139] | 1.0363 | 0.9677 | 1.2057 | 0.0748 | 0.4778 | 0.6226 | 0.0238 | 0.9192 |
| 9 | Familiar | 4 | 1.0207 | [0.9954, 1.0422] | 1.0351 | 1.0207 | 1.0274 | 0.0945 | 0.5662 | 0.4753 | 0.0168 | 0.9973 |
| 9 | Nine-variant | 4 | 0.9092 | [0.8884, 0.9283] | 1.0045 | 0.9092 | 0.9148 | 0.1062 | 0.4954 | 0.5544 | 0.0076 | 0.9086 |
| 9 | Standard | 4 | 0.9756 | [0.9182, 1.0204] | 0.9989 | 0.9756 | 0.9891 | 0.0810 | 0.4896 | 0.5306 | 0.0280 | 0.9194 |
| 9 | Familiar | 8 | 1.0170 | [0.9943, 1.0381] | 1.0346 | 1.0170 | 1.0220 | 0.0931 | 0.5699 | 0.4768 | 0.0115 | 0.9975 |
| 9 | Nine-variant | 8 | 0.9029 | [0.8808, 0.9237] | 0.9894 | 0.9029 | 0.9100 | 0.1029 | 0.4922 | 0.5524 | 0.0122 | 0.9017 |
| 9 | Standard | 8 | 0.9828 | [0.9331, 1.0319] | 1.0066 | 0.9828 | 1.0005 | 0.0852 | 0.5051 | 0.5258 | 0.0186 | 0.9291 |
| 9 | Familiar | 16 | 1.0184 | [0.9972, 1.0375] | 1.0357 | 1.0185 | 1.0258 | 0.0940 | 0.5798 | 0.4752 | 0.0129 | 1.0030 |
| 9 | Nine-variant | 16 | 0.9063 | [0.8850, 0.9269] | 0.9857 | 0.9063 | 0.9136 | 0.1039 | 0.4944 | 0.5578 | 0.0078 | 0.9073 |
| 9 | Standard | 16 | 0.9829 | [0.9234, 1.0300] | 1.0202 | 0.9829 | 1.0013 | 0.0856 | 0.5154 | 0.5145 | 0.0191 | 0.9315 |

### Long-study R256 clean NLL by slot and test group

These archived long-study R256 values are independently re-drawn prompt evaluations, not exact same-prompt replays of the original R32 evaluation. Use the fixed-prompt R256 paired estimates in the [Phase 1 rigor report](runs_v2/long_study/RIGOR_REPORT.md) for same-prompt sensitivity claims.

| Slot | Test group | K=0 | K=1 | K=2 | K=4 | K=8 | K=16 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 0 | Familiar | 1.0205 | 1.0127 | 1.0108 | 1.0094 | 1.0125 | 1.0163 |
| 0 | Nine-variant | 1.1005 | 1.0955 | 1.0896 | 1.0885 | 1.1046 | 1.1090 |
| 0 | Standard | 0.8969 | 0.8955 | 0.8976 | 0.8951 | 0.9028 | 0.9060 |
| 1 | Familiar | 1.0187 | 1.0167 | 1.0126 | 1.0121 | — | — |
| 1 | Nine-variant | 1.0910 | 1.0853 | 1.0745 | 1.0771 | — | — |
| 1 | Standard | 0.8898 | 0.8995 | 0.9040 | 0.9033 | — | — |
| 2 | Familiar | 1.0275 | 1.0248 | 1.0196 | 1.0186 | — | — |
| 2 | Nine-variant | 1.0898 | 1.0830 | 1.0779 | 1.0693 | — | — |
| 2 | Standard | 0.9040 | 0.9014 | 0.9032 | 0.9010 | — | — |
| 3 | Familiar | 1.0530 | 1.0540 | 1.0570 | 1.0560 | — | — |
| 3 | Nine-variant | 1.1770 | 1.1344 | 1.1244 | 1.0992 | — | — |
| 3 | Standard | 0.9484 | 0.9478 | 0.9498 | 0.9468 | — | — |
| 4 | Familiar | 1.0521 | 1.0478 | 1.0484 | 1.0460 | — | — |
| 4 | Nine-variant | 1.1676 | 1.1373 | 1.1266 | 1.1130 | — | — |
| 4 | Standard | 0.9424 | 0.9434 | 0.9438 | 0.9459 | — | — |
| 5 | Familiar | 1.0537 | 1.0516 | 1.0540 | 1.0526 | — | — |
| 5 | Nine-variant | 1.2160 | 1.2103 | 1.2018 | 1.1641 | — | — |
| 5 | Standard | 0.9442 | 0.9461 | 0.9484 | 0.9492 | — | — |
| 6 | Familiar | 1.0530 | 1.0507 | 1.0490 | 1.0473 | 1.0457 | 1.0465 |
| 6 | Nine-variant | 0.9496 | 0.9031 | 0.8917 | 0.8817 | 0.8812 | 0.8811 |
| 6 | Standard | 0.9449 | 0.9442 | 0.9464 | 0.9425 | 0.9452 | 0.9448 |
| 7 | Familiar | 1.0614 | 1.0606 | 1.0629 | 1.0601 | 1.0557 | 1.0503 |
| 7 | Nine-variant | 0.9600 | 0.9155 | 0.9052 | 0.8974 | 0.8931 | 0.8923 |
| 7 | Standard | 0.9441 | 0.9500 | 0.9546 | 0.9538 | 0.9711 | 0.9873 |
| 8 | Familiar | 1.0543 | — | — | 1.0518 | 1.0508 | 1.0470 |
| 8 | Nine-variant | 0.9496 | — | — | 0.8796 | 0.8760 | 0.8785 |
| 8 | Standard | 0.9467 | — | — | 0.9432 | 0.9483 | 0.9476 |
| 9 | Familiar | 1.0634 | — | — | 1.0676 | 1.0605 | 1.0580 |
| 9 | Nine-variant | 0.9486 | — | — | 0.8931 | 0.8867 | 0.8877 |
| 9 | Standard | 0.9474 | — | — | 0.9549 | 0.9681 | 0.9646 |

### Long-study clean baseline NLL

The material baseline uses query piece counts. The training prior, demo majority, length histogram and board nearest-neighbor variants use the inputs described in the evaluation specification.

| Baseline | Group | K=0 | K=1 | K=2 | K=4 | K=8 | K=16 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| uniform | Familiar | 1.0986 | 1.0986 | 1.0986 | 1.0986 | 1.0986 | 1.0986 |
| uniform | Nine-variant | 1.0986 | 1.0986 | 1.0986 | 1.0986 | 1.0986 | 1.0986 |
| uniform | Standard | 1.0986 | 1.0986 | 1.0986 | 1.0986 | 1.0986 | 1.0986 |
| training_prior | Familiar | 1.0953 | 1.0953 | 1.0953 | 1.0953 | 1.0953 | 1.0953 |
| training_prior | Nine-variant | 1.0992 | 1.0992 | 1.0992 | 1.0992 | 1.0992 | 1.0992 |
| training_prior | Standard | 1.0996 | 1.0996 | 1.0996 | 1.0996 | 1.0996 | 1.0996 |
| demo_majority | Familiar | 1.0953 | 1.1364 | 1.1545 | 1.1597 | 1.1453 | 1.1196 |
| demo_majority | Nine-variant | 1.0992 | 1.1200 | 1.1223 | 1.1173 | 1.0877 | 1.0571 |
| demo_majority | Standard | 1.0996 | 1.1506 | 1.1863 | 1.1863 | 1.1720 | 1.1528 |
| length_histogram | Familiar | 1.0952 | 1.1027 | 1.1059 | 1.0932 | 1.0926 | 1.0861 |
| length_histogram | Nine-variant | 1.0993 | 1.0839 | 1.0671 | 1.0560 | 1.0301 | 1.0048 |
| length_histogram | Standard | 1.0997 | 1.1212 | 1.1230 | 1.1144 | 1.1169 | 1.1260 |
| query_material | Familiar | 0.9823 | 0.9823 | 0.9823 | 0.9823 | 0.9823 | 0.9823 |
| query_material | Nine-variant | 1.0218 | 1.0218 | 1.0218 | 1.0218 | 1.0218 | 1.0218 |
| query_material | Standard | 0.9426 | 0.9426 | 0.9426 | 0.9426 | 0.9426 | 0.9426 |
| board_knn_trajectories | Familiar | 1.0953 | 1.7491 | 1.7050 | 1.6719 | 1.6328 | 1.6369 |
| board_knn_trajectories | Nine-variant | 1.0992 | 1.7000 | 1.5385 | 1.4317 | 1.3507 | 1.3002 |
| board_knn_trajectories | Standard | 1.0996 | 1.7878 | 1.7532 | 1.6873 | 1.6249 | 1.5878 |
| board_knn_final | Familiar | 1.0953 | 1.1391 | 1.1587 | 1.1609 | 1.1422 | 1.1301 |
| board_knn_final | Nine-variant | 1.0992 | 1.1207 | 1.1200 | 1.1084 | 1.0705 | 1.0258 |
| board_knn_final | Standard | 1.0996 | 1.1545 | 1.1909 | 1.1872 | 1.1606 | 1.1717 |

### Long-study per-rule cohort and clean NLL

K=4 model columns use the three-seed four-rule aggregates or the seed-42 all-rule runs trained through K=4. K=8 model columns use the all-rule runs trained through K=8.

| Rule | Group | Train | Val | Test | 4-rule Qwen K4 | 4-rule scratch K4 | Material | All Qwen K4 | All scratch K4 | All Qwen K8 | All scratch K8 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| diagonal rook | Familiar | 3,536 | 127 | 128 | 0.9480 | 1.0356 | 0.9727 | 1.0287 | 1.0422 | 1.0207 | 1.0461 |
| extended pawn | Familiar | 3,548 | 127 | 128 | 0.9413 | 0.9710 | 0.9595 | 0.9675 | 0.9741 | 0.9801 | 0.9840 |
| straight bishop | Familiar | 3,584 | 128 | 128 | 0.9292 | 1.0137 | 0.9786 | 0.9850 | 1.0096 | 0.9789 | 1.0120 |
| weakened queen | Familiar | 3,526 | 126 | 126 | 0.9946 | 1.0192 | 1.0184 | 1.0344 | 1.0319 | 1.0289 | 1.0261 |
| antichess | Nine-variant | 3,584 | 128 | 128 | 1.8803 | 1.3484 | 1.4996 | 0.7646 | 0.7603 | 0.7640 | 0.7598 |
| blocked squares | Nine-variant | 3,567 | 128 | 128 | 0.9843 | 1.0112 | 0.9636 | 0.8779 | 0.8866 | 0.8753 | 0.8891 |
| dark square immunity | Nine-variant | 3,454 | 119 | 128 | 0.8862 | 0.9258 | 0.9086 | 0.8677 | 0.8683 | 0.8486 | 0.8383 |
| forward pawn capture | Nine-variant | 3,546 | 126 | 128 | 0.9855 | 1.0269 | 0.9919 | 1.0255 | 1.0305 | 1.0232 | 1.0291 |
| knight army | Nine-variant | 3,507 | 126 | 124 | 1.4773 | 2.0279 | 1.0180 | 0.9361 | 0.9408 | 0.9337 | 0.9386 |
| long board | Nine-variant | 3,492 | 126 | 121 | 0.9082 | 0.9772 | 0.9284 | 0.9777 | 0.9872 | 0.9814 | 0.9826 |
| mobile king | Nine-variant | 3,584 | 128 | 126 | 0.8086 | 0.8478 | 0.9190 | 0.6224 | 0.6662 | 0.6069 | 0.6387 |
| piece capture | Nine-variant | 3,558 | 126 | 128 | 1.0400 | 1.0358 | 1.0238 | 1.0285 | 1.0363 | 1.0183 | 1.0320 |
| short knight | Nine-variant | 3,579 | 128 | 128 | 0.9207 | 1.0091 | 0.9433 | 0.9995 | 1.0246 | 0.9983 | 1.0177 |
| standard | Standard | 3,533 | 122 | 124 | 0.9259 | 0.9688 | 0.9426 | 0.9641 | 0.9797 | 0.9710 | 0.9828 |

### Original K=1 supplementary results

These seven baselines use the original matched R32 cohort and relevant K=1.

| Baseline | Familiar | Held-out | Standard |
| --- | --- | --- | --- |
| demo_frequency | 1.134578 | 1.129651 | 1.152086 |
| demo_majority | 1.134578 | 1.129651 | 1.152086 |
| knn_demo_states | 1.428764 | 1.413973 | 1.474023 |
| length_histogram | 1.101572 | 1.123976 | 1.148659 |
| query_material | 1.054037 | 1.062355 | 1.068850 |
| training_frequency | 1.097150 | 1.127126 | 1.135227 |
| training_majority | 1.130638 | 1.168924 | 1.175101 |

Reported corruption differences use `NLL(corrupted) − NLL(relevant)`.

| Original K=1 test group | Inverted outcome difference [95% interval] | Shuffled trajectory difference [95% interval] |
| --- | --- | --- |
| Familiar | −0.004863 [−0.013737, 0.004738] | 0.000551 [−0.002604, 0.003746] |
| Held-out | 0.003962 [−0.009186, 0.017785] | 0.001416 [−0.001745, 0.004610] |
| Standard | 0.005137 [−0.009376, 0.020831] | −0.000750 [−0.005358, 0.004611] |

Original-study supplemental exports include [all-rule exposure by condition](tables/all_rule_reference.csv), [full-cohort and matched-cohort metrics](tables/test_metrics.csv), [every rule and condition](tables/test_per_rule.csv), [paired gains](tables/test_paired_gains.csv) and [measured generation cost by rule](tables/generation_cost.csv). The [legacy run archive](archive/legacy_material_labels/runs/results/) retains three-seed chess-only, movement and all-variant runs, all sizes, both composition runs, intervention grids and the Qwen and policy/value follow-ups.

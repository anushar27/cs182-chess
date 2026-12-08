# CS 182 Chess Variant ICL — Session Writeup

December 7, 2026 · Research, implementation, results, and presentation handoff

The strongest result from this session is that **both Qwen and Scratch used relevant demonstrations to improve win/draw/loss predictions on rules they had seen during training**. The K≤8 replication shows a large gain from zero to four demos and a smaller gain from four to eight. The four-rule models improved with demonstrations on the nine held-out rules, but Material still beat both models on that full group. The unseen rule-pair experiment is complete and gives a more mixed picture.

[Full project report and numerical appendix](../PROJECT_RESULTS.md) · [Statistical audit](../runs_v2/long_study/RIGOR_REPORT.md) · [Systems report](../runs_v2/long_study/SYSTEMS_REPORT.md)

## Starting point

We predict the win/draw/loss distribution for the player to move under a fixed simulator policy. The model gets K full example games and a query board with no explicit rule name. The main snapshot, `snap_v3`, contains **49,598 training, 1,765 validation, and 1,773 test roots**, with 32 continuations per root and zero unresolved outcomes. Query and demonstration sources are separate. Related query positions are grouped by source family for splitting and uncertainty estimates. The models are Qwen2.5-7B-Instruct with LoRA and a W/D/L head, and a 494M Qwen2-style model trained from scratch. Lower rule-macro negative log-likelihood (NLL) is better. [Benchmark, models, and scoring](../PROJECT_RESULTS.md#benchmark)

| Earlier result we carried forward | Main numbers |
|---|---|
| Original three-seed Qwen pilot, one demo | Familiar NLL **1.0691 → 1.1038**. Held-out **1.0750 → 1.0886**, with uncertainty on the held-out effect. |
| Four-rule long study, nine held-out rules | K=0 → 4 **1.1067 → 1.0990** for Qwen and **1.1958 → 1.1344** for Scratch. Material **1.0218**. |
| All-rule long study, on those same nine rules after exposure | Seed 42 K=0 → 4 **0.9660 → 0.9000** for Qwen and **0.9775 → 0.9112** for Scratch. Matched foreign demos score **0.9989 / 1.0051**. |
| Original K≤8 checkpoints | K=4 / 8 / 16 **0.8982 / 0.8944 / 0.8968** for Qwen and **0.9092 / 0.9029 / 0.9063** for Scratch. K=16 results come from one seed per model. |

The full project report also tracks the legacy material-label experiments, the simulator corrections, the early fixed-policy and Scratch pilots, the larger corpus and leakage audits, and tiny reproduction runs. [Development history](../PROJECT_RESULTS.md#development-and-legacy-work) · [All slots, groups, rules, and control scores](../PROJECT_RESULTS.md#full-results-appendix)

## Phase 1 — Statistical and control checks

- **Paired inference.** We paired the same queries and demo draws, with family resampling within rule and seed resampling where available. On the nine held-out rules, four-rule Qwen gained **0.00775** nats at K=4 [0.00036, 0.01485] and Scratch gained **0.06132** [0.04674, 0.08191]. Their K=4 disadvantage against Material was **0.07719** and **0.11263**, respectively. The favorable seven-rule Qwen slice was post hoc. Antichess and knight army remain in the primary average.
- **Higher-precision labels.** We rescored saved predictions against independent R256 targets for exactly the same inputs. The older high-R evaluator had redrawn demos. The nine-rule entropy floor was **0.75370** by Miller–Madow and **0.75611** by Grassberger. Both four-rule models still gained from context and trailed Material on this panel. The audit records raw NLL, estimated excess NLL, and the fraction of excess closed.
- **Query cues at K=0.** A family-disjoint logistic probe predicts the rule with **34.54% macro recall** from visible query features across 14 settings, versus **7.14%** uniform recall. Adding source ply from metadata gives **38.68%**. Scratch context gain concentrated in rules with higher probe recall. The strata contain different mixes of rules.
- **Calibration under transfer.** Scratch's foreign-context gain fell from **0.03697 to 0.00505** after a diagnostic temperature fit on separate labeled transfer validation families. The relevant-over-foreign advantage fell from **0.02434 to 0.00310**. A fit on exposed rules worsened held-out NLL. The diagnostic is consistent with changes in confidence contributing to the raw context gain.
- **Outcome and trajectory controls.** Swapping win/loss labels barely changed scores. Qwen retained a substantial full-shuffle penalty with move numbers added to both conditions on the audited **112-root** panel. Scratch's numbered-shuffle intervals crossed zero, as did the single-swap contrasts. Full shuffles can break legality, so these tests measure sensitivity to the sequence intervention.
- **Replay correction.** We fixed the Scratch loader's interpretation of archived RoPE config across Transformers versions. On 84 archived K=0 prompts the maximum probability discrepancy decreased from **0.77383 to 0.00167** with the saved RoPE base restored.

[Phase 1 results, per-rule tables, confidence intervals, and replay commands](../runs_v2/long_study/RIGOR_REPORT.md)

## Phase 2 — Training and evaluation throughput

We added length grouping within each eight-episode update, configurable microbatching, real-token throughput metrics, and resume compatibility. Checkpoint selection and frozen evaluation use the same unpadded forward with native CUDA BF16 and the FP32 head. The largest archived K=16 prompt had 17,687 tokens across the control conditions. We replayed the longest clean Scratch K=16 input, matched its hash, and kept all 16 demos within the 32,768-position limit.

| Model | K≤4 measured real tokens/s | K≤8 measured real tokens/s | Layout used for replication |
|---|---:|---:|---|
| Scratch | 8,421 → 22,623 (2.69×) | 15,040 → 28,271 (1.88×) | 4 episodes × 2 accumulation |
| Qwen | 6,317 → 6,013 (0.95×) | 8,134 → 6,012 (0.74×) | 1 episode × 8 accumulation |

The measurements compare 1×8 with 4×2 on the local H100 software stack. The earlier test record shows **36 CPU tests** and a separate passing CUDA frozen-evaluation test. [Memory, padding, verification, and benchmark commands](../runs_v2/long_study/SYSTEMS_REPORT.md)

## Phase 3 — Replication and zero-demo controls

**Eight new P0 runs finished 10,000 updates each.** The matrix covered Qwen and Scratch, K≤4 and K≤8 training, and seeds 123 and 456. Each run used 80,000 episodes. K≤4 used roughly 87.6M tokens per seed, while K≤8 used 138.9M–139.7M. The exposure to long prompts and the token budget differ. A separate fixed-budget comparison remains open. [Training records and validation selections](../PROJECT_RESULTS.md#phase-3-multi-seed-replication-and-controls)

All four new K≤8 checkpoints were selected on validation and evaluated on the full 1,773-root test set. The three-seed aggregation combines the two newer runs with archived seed 42. The input hashes, targets, families, and prediction keys matched across seeds. Seed 42 used an older runtime and training layout, so the primary paired contrasts below use seeds 123 and 456.

| Nine exposed rules, K≤8 training | Qwen | Scratch |
|---|---:|---:|
| Three-seed clean NLL at K=0 / 4 / 8 | **0.9634 / 0.8986 / 0.8939** | **0.9633 / 0.9093 / 0.9025** |
| Three-seed foreign NLL at K=4 / 8 | 1.0042 / 0.9964 | 1.0082 / 0.9939 |
| Three-seed shuffled NLL at K=4 / 8 | 0.9710 / 0.9897 | 0.9173 / 0.9108 |
| K=0 → 4 gain, seeds 123/456 | 0.0649 [0.0540, 0.0769] | 0.0523 [0.0402, 0.0665] |
| K=0 → 8 gain, seeds 123/456 | 0.0701 [0.0591, 0.0824] | 0.0594 [0.0471, 0.0742] |
| K=4 → 8 gain, seeds 123/456 | 0.0052 [0.0028, 0.0077] | 0.0071 [0.0036, 0.0107] |
| K=8 foreign disadvantage, seeds 123/456 | 0.1037 [0.0764, 0.1325] | 0.0939 [0.0692, 0.1222] |

Outcome inversion was near zero for both. At K=8, the shuffle penalty for the two newer seeds was **0.0946** for Qwen and **0.0072** for Scratch. The independent same-prompt Scratch R256 rescore gave **0.9471 / 0.8955 / 0.8872**, with a K=4 → 8 gain of **0.0083** [0.0034, 0.0136]. [Three-seed aggregates and paired bootstrap](../PROJECT_RESULTS.md#phase-3-multi-seed-replication-and-controls) · [Local Scratch R256 CSV](../results/long-study-phase3/scratch_k8_r256_same_prompts.csv)

**K≤4 selections and test status.** Scratch seed 123 selected step **10,000** (validation NLL **0.961748**, vector Brier **0.108218**). Seed 456 selected step **9,500** (**0.966487**, **0.110896**). The initial selection sweeps exited without manifests and were relaunched with fewer compiler workers. We launched both Scratch frozen tests and created the Qwen selectors' missing output directories. At the final session check there were no Scratch K≤4 test files or Qwen K≤4 selection manifests.

**P1 and storage.** Qwen K=0-only controls launched from matched warmups for seeds 42/123/456 and last reported **4,240 / 4,220 / 4,240** of 10,000 updates. Scratch K=0-only controls remain pending. We recovered about **31.6 GB** by recording hashes and pruning K≤8 candidates below step 6,000. The step 6,000 and 6,500 candidates for token matching and the later selection candidates were kept.

## Phase 4 — Modeling and supervision ablations

| Work | What was completed | What remains |
|---|---|---|
| Causal demo supervision | Added optional per-demo W/D/L loss. Each demo's outcome is masked until after its prediction, episode loss averages K+1 predictions, and the trainer logs query-only NLL and tracks the objective for resume. CPU coverage passed earlier in the session. The matched Scratch K≤4 seed 123 run resumed from step 5,315 and last reported **7,190 / 10,000**. | Finish training and use the same frozen prompts for the comparison with matched P0 Scratch. |
| Qwen budget extension and rsLoRA | Implemented the continuation path and full-linear rank-16 rsLoRA with alpha 32. Reconstructed Slot 6's exact archived checkpoint and tokenizer in its original software environment. The restored optimizer was at step 10,000 and LR 1e-5. | Run the budget-only continuation and rsLoRA comparison. |
| Scratch vocabulary pruning | Implemented an opt-in 309-row remap of the 152,064-row vocabulary, hash checks through training and evaluation, and a checkpoint slicer. Audit matched **179,073** archived prompt hashes with zero OOVs. A synthetic checkpoint conversion preserved CPU logits. | Train and evaluate a real pruned model. |

At the session check, the last Phase 3/4 training heartbeats were from about **13:56 Curaçao time**. The earlier training and evaluation processes were no longer visible on this host. No final outputs from those jobs appeared in the archive, and the exit causes remain unverified. The progress steps above are heartbeat readings. Resume from the actual saved checkpoints. [Ablation records and implementation links](../PROJECT_RESULTS.md#phase-4-controlled-ablations)

## Phase 5 — Unseen rule combinations

We completed the disjoint-family R32 cohort and scored all four saved all-rule slots. The panel has **384 roots across 192 families**, 128 roots per composition, **12,288 completed continuations**, zero unresolved labels, and **15,744 frozen prompts** per model. It uses clean, matched foreign, inverted outcome, and shuffled demos, with five draws where applicable. The compositions were diagonal rook + piece capture, mobile king + dark-square immunity, and short knight + antichess. Each slot passed the determinism check.

| Slot | Clean NLL at K=0 / 4 / 8 | Foreign NLL at K=4 / 8 |
|---|---:|---:|
| 6 · Qwen K≤4 | 1.0264 / **1.0104** / 1.0300 | 1.0660 / 1.1111 |
| 7 · Scratch K≤4 | 1.0457 / **0.9791** / 0.9874 | 1.0802 / 1.0680 |
| 8 · Qwen K≤8 | 1.0129 / **1.0048** / 1.0176 | 1.0585 / 1.0870 |
| 9 · Scratch K≤8 | 1.0253 / **0.9869** / 0.9915 | 1.0855 / 1.0787 |

Material scored **1.1354** [1.1043, 1.1676]. All four models beat it even at K=0. K=4 gave the best clean point score for each slot, and increasing to K=8 gave back some or all of that gain. The four slots use one seed each, so the composition scores are exploratory. The optional polarity adaptation experiment and sign-flipped Standard oracle remain open. [Composition controls, intervals, and prediction artifacts](../PROJECT_RESULTS.md#phase-5-composition-and-scoped-polarity)

## What we’re presenting

1. **Question.** Can full example games improve W/D/L predictions when the game rules are hidden?
2. **Benchmark.** Show one query and an example trajectory, then explain the fixed policy, soft rollout targets, and family splits.
3. **Controls.** Compare no demos, relevant demos, matched foreign demos, outcome inversion, and trajectory shuffling.
4. **Original result.** The three-seed one-demo pilot hurt familiar-rule prediction and motivated the longer study.
5. **Held-out rules.** Plot Qwen, Scratch, and Material from the four-rule curriculum. Show the complete nine-rule macro comparison.
6. **After rule exposure.** Show the replicated K≤8 training results and paired intervals. The effect of relevant examples is strongest from zero to four demos.
7. **Longer contexts and composition.** Show the small four-to-eight gain on exposed single rules, the seed-42 K=16 drop, and the separate unseen pair results.
8. **Takeaway.** Relevant examples help after rule exposure. Transfer across wholly held-out rules remains the harder result to establish. Put per-rule effects, calibration, R256, and format controls in backup.

The paper methods draft, figures, and slide outline are available. A finalized paper and slide deck are still pending. [Presentation outline and figure index](../PROJECT_RESULTS.md#what-were-presenting) · [Paper methods draft](../docs_v2/05_PAPER_METHOD_AND_RELATED_WORK.md)

## Git and evidence

The work is on `main`. The research pipeline was merged in `242fd33`. The session added the statistical and systems work in `b6b7ea8`, the Qwen replication and composition results in `d5ad45b`, the causal run record in `f5d243c`, the K=0 control record in `f3e5444`, and Scratch K≤4 selections in `4a81e3e` and `d777bf4`. Those commits were synced with `origin/main`. We used research agents for targeted diagnostics, implementation, and result checks.

The Git checkout contains code, reports, and compact records. Raw weights and many generated results are stored locally in `results/long-study-*` and on the research archive under `the research archive (phases 3–5)`. The links in the project report identify individual files. [Artifact and reproduction index](../PROJECT_RESULTS.md#evidence-and-reproduction)

**Remaining work.** Recover the incomplete K≤4 and Phase 3/4 jobs, run the token-matched comparison and Scratch K=0 controls, finish the three Phase 4 comparisons, and update the paper and deck with the resulting evidence. The polarity experiment is optional.

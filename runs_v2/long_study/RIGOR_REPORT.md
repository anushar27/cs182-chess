# Phase 1 research audit

This audit uses `snap_v3` at split SHA-256 `04cccaeab8d005b2ca8128d75e96c9e41dde55005076e78439cb892f95548870`. The full test has **1,773 roots from 887 families**, each labeled with 32 complete rollouts. The higher-precision subset has **448 roots from 224 families**, each with 256 complete rollouts. The models remained frozen. The four-rule models evaluate gradient-held-out transfer on the nine-variant group. The all-rule models evaluate recognition on those same nine rules after training exposure.

## Statistical protocol

The paired analysis subtracts losses on identical source families and roots and pairs seed and draw IDs across conditions. It resamples seeds with replacement where available, demo draws, and source families within each fixed rule. It retains every root in a selected family and recomputes each replicate's within-rule mean before averaging rules equally. The percentile 95% intervals are pointwise and exploratory. A single-seed interval incorporates sample and demonstration variation conditional on that fitted model. The bootstrap conditions on rollout labels. For interpretation, positive context gain means clean demos beat K=0, positive relevance advantage means clean beats foreign, and positive intervention delta means corruption hurts.

The R256 calculation relabels the **same saved full-test prompts and predictions** for the selected roots. The original high-R evaluator filtered to selected roots before drawing demos, so it could assign different demos to a root. The new calculation changes only the labels when comparing R32 and R256 on those roots. Miller–Madow adds `(observed classes − 1)/(2R)` to the plug-in Shannon entropy. The analysis cross-checks with Grassberger's 2003 estimator. Excess NLL is a finite-sample estimate of KL divergence to the rollout distribution. A percentage of excess closed is relative to the K=0 excess for the same model, rule cohort and targets. Estimates and percentages can be noisy where K=0 is close to the floor. [Grassberger, 2003](https://arxiv.org/abs/physics/0307138)

The seven-rule transfer slice excludes antichess and knight army based on the existing results. Treat it as a descriptive sensitivity analysis. The classification probe can show that some observable features carry rule information. The experiment does not establish that every observed move sequence uniquely identifies the rule, or that $H(\mathrm{rule}\mid\mathrm{moves})=0$. A small mean outcome-inversion effect is consistent with using cues other than the outcome token. It does not establish that every prediction ignores outcomes or that the training objective is Bayes-optimal.

## Paired results

All scores and differences are in nats. Each K=4 contrast uses the same test roots and five context draws.

| Training group and model | Nine-variant context gain | Nine-variant relevance advantage | Material NLL minus clean model NLL |
| --- | --- | --- | --- |
| Four-rule Qwen, three seeds | +0.00775 [0.00036, 0.01485] | +0.00773 [0.00144, 0.01412] | −0.07719 [−0.10632, −0.05102] |
| Four-rule scratch, three seeds | +0.06132 [0.04674, 0.08191] | +0.02434 [0.01708, 0.03146] | −0.11263 [−0.15825, −0.07332] |
| All-rule Qwen, slot 6 | +0.06597 [0.05628, 0.07663] | +0.09891 [0.08689, 0.11193] | +0.12182 [0.10786, 0.13526] |
| All-rule scratch, slot 7 | +0.06625 [0.05479, 0.07916] | +0.09393 [0.07866, 0.11096] | +0.11060 [0.09759, 0.12357] |

Both four-rule models gain from context and still trail Material overall. Four-rule Qwen beats Material on five held-out variants by point estimate. It scores **0.9334 vs. 0.9541** on the seven-rule post-hoc slice, paired advantage **+0.02074 [0.00727, 0.03352]**. Antichess and knight army remain in the primary macro. Qwen loses to Material there with NLLs **1.8803 vs. 1.4996** and **1.4773 vs. 1.0180**. Scratch scores **2.0279** on knight army, even though the rule has the largest gain from context in that model. Familiar Qwen beats Material by **+0.02905 [0.01866, 0.04023]**. In a same-seed comparison on the four familiar rules and standard, the all-rule curriculum increases Qwen K=4 NLL by **0.05597 [0.04364, 0.06907]** and **0.04155 [0.02004, 0.06505]**, respectively. The exposure and training-budget-by-rule explanations remain confounded.

On the nine exposed variants, the original K=4 shuffle raises all-rule NLL by **0.05567 [0.04957, 0.06172]** for Qwen and **0.00342 [0.00149, 0.00543]** for scratch. The W/L inversion effects are **−0.00016 [−0.00054, 0.00019]** and **+0.00002 [−0.00004, 0.00008]**. The shuffle checks below address move-number formatting specifically.

For slots trained up to K=8, increasing test context from K=4 to K=8 gains **0.00375 [0.00145, 0.00591]** Qwen and **0.00636 [0.00328, 0.00983]** scratch. Going from K=8 to K=16 loses **0.00240 [0.00097, 0.00386]** and **0.00348 [0.00116, 0.00581]**. These intervals are conditional on seed 42. Seen context lengths and training-token budget differ across slots. Group and per-rule paired results, 9,000 rows (research storage: `results/long-study-rigor/paired_nll.csv`) · [Analysis manifest](../../results/published/paper-closure/evidence/results/long-study-rigor/paired_analysis_manifest.json)

[Per-rule paired effect figure](../../results/published/paper-closure/evidence/results/long-study-rigor/heldout_rule_effects.svg)

### Same-prompt R256 check

On the nine-variant R256 panel, the Miller–Madow floor is **0.75370** and Grassberger is **0.75611**. The four-rule K=4 gains remain positive on this subset for Qwen **+0.01563 [0.00371, 0.02782]** and scratch **+0.06009 [0.04255, 0.08312]**. Both trail Material even with the higher-precision labels.

| All-rule slot | K=0 raw / excess NLL | K=4 raw / excess NLL | K=8 raw / excess NLL | K=16 raw / excess NLL | K=0 excess closed at K=8 |
| --- | --- | --- | --- | --- | --- |
| 6, Qwen trained through 4 | 0.94964 / 0.19595 | 0.88221 / 0.12852 | 0.88112 / 0.12743 | 0.88232 / 0.12862 | 35.0% |
| 7, scratch trained through 4 | 0.95998 / 0.20629 | 0.89910 / 0.14540 | 0.89279 / 0.13909 | 0.89310 / 0.13940 | 32.6% |
| 8, Qwen trained through 8 | 0.94960 / 0.19590 | 0.87966 / 0.12597 | 0.87594 / 0.12225 | 0.87832 / 0.12462 | 37.6% |
| 9, scratch trained through 8 | 0.94863 / 0.19494 | 0.89601 / 0.14232 | 0.88665 / 0.13296 | 0.88753 / 0.13384 | 31.8% |

These percentages compare different baselines and must be read with the absolute losses. The original and corrected R256 prompt-selection procedures gave identical ordered K=4, K=8 and K=16 demonstration assignments for only **30 of 2,240 root–draw pairs** at each K. The floor table preserves the original re-drawn summary beside each same-prompt result. [Entropy, excess NLL and prior R256 comparison, 972 rows](../../results/published/paper-closure/evidence/results/long-study-rigor/entropy_excess_nll.csv)

### K=0 identifiability and target divergence

The family-disjoint logistic-regression probe achieves **34.54% macro recall** from visible query features across 14 settings, compared with **7.14%** for uniform guessing. Adding source ply improves recall to **38.68%**. Source ply is available in dataset metadata and absent from the model prompt. Four of the nine held-out variants cross the 50% validation-recall threshold for the visible probe, with 508 test roots in that stratum and 631 in the other. Four-rule scratch context gain is **+0.13209 [0.09722, 0.18149]** in the higher-recall stratum and **+0.00470 [0.00019, 0.00945]** in the lower. Four-rule Qwen gains **+0.01259 [−0.00364, 0.02721]** and **+0.00387 [−0.00096, 0.00859]**. These subsets have different mixes of rules, so the stratification does not estimate the causal effect of identifiability.

Empirical R32 KL from targets to Material is **1.0413** for antichess, **0.4391** for mobile king, **0.1487** for diagonal rook and **0.1117** for short knight. A Standard-only material model gives **1.3474 / 0.4004 / 0.1252 / 0.0812**, respectively. The marginal Jensen–Shannon divergence to Standard is **0.10826 / 0.08382 / 0.00013 / 0.00007** in the same order. The closest available cross-rule comparison uses this Standard-trained proxy and reports marginal Jensen–Shannon divergence separately. Snap_v3 lacks Standard W/D/L targets for exactly these same variant roots. The earlier Stage 0 common-root analysis uses a different collection, a smaller R and an all-rule mixture reference. [Per-rule divergence and probe results](../../results/published/paper-closure/evidence/results/long-study-rigor/identifiability_rules.csv) · [Recall strata with paired intervals](../../results/published/paper-closure/evidence/results/long-study-rigor/identifiability_model_strata.csv) · [Per-model, per-rule intervals](../../results/published/paper-closure/evidence/results/long-study-rigor/identifiability_model_rule_gains.csv) · [Probe provenance and confusion matrices](../../results/published/paper-closure/evidence/results/long-study-rigor/identifiability_metadata.json)

### Scratch confidence and foreign demos

For each of the three four-rule Scratch seeds, temperature was fit by soft-target NLL on a deterministic, family-disjoint validation panel of **335 roots**. All 335 had valid foreign matches on all five draws. The primary deployment fit uses the four exposed rules plus standard. A separate diagnostic fits on validation families of the nine transfer rules to test whether calibration under target shift explains the result. This latter fit uses labeled validation data from the transfer rules. It leaves test untouched and does not establish an unsupervised transfer improvement. The shared temperature weights validation rules and conditions equally. A separate fit per condition checks sensitivity to that choice.

| Calibration on the nine held-out test rules | K=0 NLL | Foreign K=4 | Relevant K=4 | Foreign gain [95% interval] | Relevance advantage [95% interval] |
| --- | --- | --- | --- | --- | --- |
| Raw | 1.19576 | 1.15879 | 1.13445 | +0.03697 [0.02271, 0.05538] | +0.02434 [0.01731, 0.03145] |
| Shared T, exposed-only validation | 1.23730 | 1.19359 | 1.16506 | +0.04371 [0.02583, 0.06688] | +0.02854 [0.02065, 0.03629] |
| Shared T, transfer validation | 1.06698 | 1.06193 | 1.05883 | +0.00505 [0.00282, 0.00704] | +0.00310 [0.00152, 0.00502] |
| Per-condition T, transfer validation | 1.06742 | 1.06180 | 1.05696 | +0.00562 [0.00410, 0.00715] | +0.00484 [0.00260, 0.00727] |

Raw predictive entropy rises from **0.8903 → 0.9059 → 0.9152** and rule-macro soft ECE falls **0.1510 → 0.1356 → 0.1308** from K=0 to foreign to relevant. On knight army, the mean L2 norm of centered logits estimated from saved probabilities falls **3.185 → 2.927 → 2.647**. The transferred shared-temperature fit attenuates **86%** of foreign gain and **87%** of total context gain by point estimate. The bootstrap CI for the removed foreign gain is **[0.01763, 0.05024]**. Clean retains a **0.00310-nat** advantage over foreign after this diagnostic. Exposed-only temperature tuning sharpens the distributions and worsens held-out NLL. Together these results are consistent with much of the raw gain arising from confidence differences under shift. The diagnostic does not partition confidence and rule information causally. Intervals resample test seeds, draws and families conditional on the fitted temperatures.

Replay found a checkpoint compatibility issue in the host environment. Transformers 4.44.2 ignores the nested `rope_parameters.rope_theta` field emitted by the archived Transformers 5.24 config and silently uses 10,000. The loader now supplies the saved value of 1,000,000 in the legacy field as well. Across **84 archived K=0 inputs**, the corrected Scratch replay preserved input hashes and reduced the maximum probability discrepancy from **0.77383** to **0.00167**. The initial incompatible validation runs are excluded from the audit. [Calibration metrics by scope](../../results/published/paper-closure/evidence/results/long-study-rigor/calibration_macro.csv) · [Per-rule metrics and temperatures](../../results/published/paper-closure/evidence/results/long-study-rigor/calibration_by_rule.csv) · [Paired calibration contrasts](../../results/published/paper-closure/evidence/results/long-study-rigor/calibration_paired.csv) · [Validation slot 3](../../results/published/paper-closure/evidence/results/long-study-rigor/calibration_val_slot3.json) · [Validation slot 4](../../results/published/paper-closure/evidence/results/long-study-rigor/calibration_val_slot4.json) · [Validation slot 5](../../results/published/paper-closure/evidence/results/long-study-rigor/calibration_val_slot5.json)

### Numbered and unnumbered trajectory controls

The frozen syntax diagnostic uses **112 test roots from 56 families**, four hashed families per rule, with all five archived demonstration draws at K=4 and K=8. It scores six conditions on each slot. Clean unnumbered SAN and the archived unnumbered shuffle are reproduced from the saved input hashes. Numbered clean and numbered shuffle add PGN-style move numbers to those exact two sequences, so their paired difference adjusts for introducing numbers into both. The single-swap conditions swap one unlike move pair in each eligible demo. The within-turn swap uses adjacent opposite-color slots. The cross-turn swap moves between adjacent turns at the same color, so it also changes displacement and whether the move's side is preserved. Both single-swap conditions change 1.30% of move slots at K=4 and 1.27% at K=8, versus 98.98% under the full shuffle.

The diagnostic controls the move-number surface convention. It does not make corrupted move sequences legal, preserve all local token statistics, or demonstrate internal tracking of game state. The paired family-and-draw intervals condition on the selected checkpoint and the one model seed per slot. Frozen format panel (research storage: `results/long-study-rigor/format_control_panel.json.gz`)

The table uses the nine exposed variants (72 roots, 36 families) from the format panel. Positive shuffle penalties mean higher NLL than the clean condition in the same format.

| Slot and architecture | K | Raw shuffle penalty [95% interval] | Numbered shuffle penalty [95% interval] | Numbering × shuffle [95% interval] | Max archived replay probability difference |
| --- | --- | --- | --- | --- | --- |
| 6, Qwen | 4 | +0.05204 [0.03334, 0.07407] | +0.06414 [0.04078, 0.08637] | +0.01210 [-0.00074, 0.02489] | 0.02220 |
| 6, Qwen | 8 | +0.07702 [0.05229, 0.10374] | +0.07805 [0.05136, 0.10453] | +0.00103 [-0.01073, 0.01297] | 0.02220 |
| 7, Scratch | 4 | +0.00059 [-0.00521, 0.00643] | +0.00265 [-0.00250, 0.00756] | +0.00206 [-0.00357, 0.00877] | 0.00913 |
| 7, Scratch | 8 | +0.00524 [-0.00047, 0.01149] | +0.00314 [-0.00231, 0.00821] | -0.00210 [-0.00790, 0.00386] | 0.00913 |
| 8, Qwen | 4 | +0.07214 [0.05106, 0.09453] | +0.05872 [0.03553, 0.08214] | -0.01342 [-0.02543, -0.00259] | 0.02543 |
| 8, Qwen | 8 | +0.10701 [0.07909, 0.13607] | +0.08368 [0.05881, 0.10899] | -0.02332 [-0.03529, -0.01139] | 0.02543 |
| 9, Scratch | 4 | +0.00429 [-0.00433, 0.01461] | +0.00371 [-0.00371, 0.01120] | -0.00058 [-0.00768, 0.00676] | 0.01432 |
| 9, Scratch | 8 | +0.00595 [0.00099, 0.01109] | +0.00445 [-0.00055, 0.00986] | -0.00149 [-0.00663, 0.00421] | 0.01432 |

Both Qwen checkpoints kept a clear shuffle penalty when move numbers were present. Numbering attenuated the penalty for slot 8, by 0.01342 nats at K=4 and 0.02332 at K=8, while slot 6 had no resolved numbering-by-shuffle interaction. On both Scratch slots, the numbered-shuffle intervals span zero. All single-swap contrasts in this group span zero. The raw and clean input hashes matched the archive exactly, and uncached same-backend repeats agreed. Archive-vs-current probability replay differs by up to 0.02543 across slots, so every reported control contrast compares conditions rescored on the same backend. Move numbering alone cannot account for Qwen’s shuffle sensitivity on this panel. [All format contrasts](../../results/published/paper-closure/evidence/results/long-study-rigor/format_contrasts.csv) · Slot 6 predictions (research storage: `results/long-study-rigor/format_slot6.json.gz`) · Slot 7 predictions (research storage: `results/long-study-rigor/format_slot7.json.gz`) · Slot 8 predictions (research storage: `results/long-study-rigor/format_slot8.json.gz`) · Slot 9 predictions (research storage: `results/long-study-rigor/format_slot9.json.gz`)

## Checkpoint and token-budget availability

| Slot | Training condition | Original frozen step and token count | Last full resumable states | Candidates with weights |
| --- | --- | --- | --- | --- |
| 6 | All-rule Qwen, K≤4 | 9,000 · 78,632,098 | 9,750 and 10,000 | 500 through 10,000 by 500 |
| 7 | All-rule scratch, K≤4 | 10,000 · 87,428,102 | 9,750 and 10,000 | 500 through 10,000 by 500 |
| 8 | All-rule Qwen, K≤8 | 10,000 · 138,462,971 | 9,750 and 10,000 | 500 through 10,000 by 500 |
| 9 | All-rule scratch, K≤8 | 9,000 · 124,655,773 | 9,750 and 10,000 | 500 through 10,000 by 500 |

Each slot also has weights-only milestones at steps 0, 200, 1,000, 2,500, 5,000 and 10,000. Candidate files contain weights, with optimizer/scheduler, RNG and sampler state present in the two rolling checkpoints. The K≤8 trace reaches **87,318,055** tokens at step **6,300**, 0.126% under the 87,428,102-token K≤4 budget at step 10,000, with no saved weights or resumable state at 6,300. The nearest saved candidate is **6,500** at **90,110,492** tokens, 3.07% over. Step **6,000** at **83,138,915** tokens is 4.91% under. Evaluating those two candidates against the K≤4 **step 10,000** checkpoints would bracket the target budget. The original Qwen validation-selected steps have different token budgets. Exact retrospective matching would require replay or a new budget-controlled continuation. The scratch checkpoint configuration uses RoPE theta **1,000,000**. [Complete checkpoint inventory](../../results/published/paper-closure/evidence/results/long-study-rigor/checkpoint_inventory.csv) · [Scratch configuration](../../chess_icl_v2/models/scratch_qwen2.py)

## Reproduction

Execute from the repository root in an environment with NumPy, SciPy, scikit-learn, python-chess, PyTorch, Transformers and PEFT. Frozen inference uses the pinned Qwen tokenizer/checkpoint and independent, unpadded batch-one CUDA BF16 forwards. New inference used the available host environment, including PyTorch 2.4.0+cu118 and Transformers 4.44.2, which differs from the archived environment. All 30 long-study data, model, training and evaluation tests passed, including the nested-RoPE regression test. The test run used a private 128 MiB shared-memory mount because the host-wide mount was full. Set `TORCHINDUCTOR_COMPILE_THREADS=1` if the host's shared-memory filesystem has no space for Inductor's worker semaphores. These diagnostics use eager inference.

```bash
OPENBLAS_NUM_THREADS=1 python scripts_v2/analyze_long_study_rigor.py
OPENBLAS_NUM_THREADS=1 python -m scripts_v2.analyze_long_study_identifiability

# Run these on available GPUs, with separate GPUs for concurrent slots.
python -m scripts_v2.audit_long_study_calibration --slot 3 --gpu 0
python -m scripts_v2.audit_long_study_calibration --slot 4 --gpu 1
python -m scripts_v2.audit_long_study_calibration --slot 5 --gpu 2
python -m scripts_v2.audit_long_study_calibration
python -m scripts_v2.eval_long_study_format_controls --prepare
python -m scripts_v2.eval_long_study_format_controls --slot 6 --gpu 3
python -m scripts_v2.eval_long_study_format_controls --slot 7 --gpu 4
python -m scripts_v2.eval_long_study_format_controls --slot 8 --gpu 5
python -m scripts_v2.eval_long_study_format_controls --slot 9 --gpu 6
python -m scripts_v2.eval_long_study_format_controls --export-summary
```

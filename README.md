# Demonstrations, Rule Exposure, and Outcome Prediction in Chess Variants

![Four chess games lined up after move 18, with the last move highlighted: Standard, Diagonal Rook, Short Knight, and Antichess.](figures/readme/game-lineup.webp)

*Four recorded simulator games after move 18. Gold squares mark the last move. [Game sources](figures/readme/README.md#game-lineup)*

Can example games improve win/draw/loss predictions when the rules are hidden?
We measure predictions against empirical simulator rollouts under a fixed policy.
Relevant demonstrations improve predictions after rule exposure. On nine rules
held out from training, the Material baseline still leads both four-rule models.

[Paper draft](docs_v2/PAPER_DRAFT.md) · [Full results and presentation](PROJECT_RESULTS.md) ·
[Published artifacts](results/published/paper-closure/)

[Quickstart](#quickstart) · [Rebuild figures and tables](#rebuild-figures-and-tables) ·
[Full experiment workflow](#reproduce-the-experiments) · [Release audit](docs/PAPER_RELEASE_AUDIT.md)

## Results

### Relevant games help after rule exposure

![Qwen and Scratch loss versus demonstration count. Relevant games lower loss for both models. Foreign games score worse, and shuffling moves hurts Qwen more than Scratch.](figures/readme/exposure.png)

*Three seeds per architecture on nine rules seen during training. Both models improve most from zero to four relevant games. [Vector figure](figures/paper_closure/fig3_exposure_controls.pdf)*

Lower rule-macro negative log-likelihood (NLL) is better. Gains are NLL reductions.
The paired intervals shown for K≤8 training use the two seeds trained on the
same runtime stack (123 and 456). The means include archived seed 42.

| Evaluation | Seeds per model | Qwen | Scratch | Reference |
|---|---:|---|---|---|
| Nine held-out rules, K=0 → 4 | 3 | 1.1067 → 1.0990 | 1.1958 → 1.1344 | Material 1.0218 |
| Exposed nine rules, K≤8 training, K=0 / 4 / 8 | 3 | 0.9634 / 0.8986 / 0.8939 | 0.9633 / 0.9093 / 0.9025 | R32 test |
| Exposed rules, K=4 → 8 gain [95% interval] | 2 | 0.0052 [0.0028, 0.0077] | 0.0071 [0.0036, 0.0107] | Paired |
| Same prompts with R256 labels, K=0 / 4 / 8 | 3 | 0.9507 / 0.8816 / 0.8763 | 0.9471 / 0.8955 / 0.8872 | Estimated entropy 0.7537 |
| Unseen compositions, K≤8 training, K=0 / 4 / 8 | 1 | 1.0129 / 1.0048 / 1.0176 | 1.0253 / 0.9869 / 0.9915 | Material 1.1354 |

Scratch's relevant-over-foreign gain on held-out rules fell from 0.02434 to
0.00310 nats after diagnostic temperature fitting on separate labeled transfer
validation data. Three-seed K≤4 frozen results, token-matched comparisons and
composition replication remain open. The [paper artifact index](results/published/paper-closure/)
lists the remaining release checks.

<details>
<summary>See how the models score on unseen rule combinations</summary>

![Clean and foreign context scores for Qwen and Scratch on unseen rule combinations. Clean loss is lowest at four demos for all four model slots.](figures/readme/compositions.png)

*One seed per slot, across three rule combinations. All four slots score best at four relevant games. [Vector figure](figures/paper_closure/fig5_compositions.pdf)*

</details>

## Repository map

| Path | Contents |
|---|---|
| [chess_icl_v2/](chess_icl_v2/) | Variant simulator, data contracts, models, inference and scoring |
| [scripts_v2/](scripts_v2/) · [tests_v2/](tests_v2/) | Data, training, evaluation, analysis and verification |
| [docs_v2/](docs_v2/) · [figures/](figures/) · [tables/](tables/) | Paper draft, protocol, figures and tables |
| [runs_v2/long_study/](runs_v2/long_study/) · [results/published/](results/published/) | Checkpoint selections, run records, audits and frozen score summaries |
| [archive/](archive/) · [docs/](docs/) | Historical implementations, the one-demo study and development records |

The main comparison uses pretrained Qwen2.5-7B with LoRA and a separate
494M Qwen2-style model trained from scratch. The smaller μP prototype powers the
tiny reproduction.

## Quickstart

Use Python 3.10 or later. The archived long study ran on Python 3.12.7 with
PyTorch 2.15.0+cu132 on an NVIDIA H100. Choose a PyTorch build for your platform.
From the repository root:

```sh
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

Run the independent CPU smoke reproduction in a fresh destination. It builds a
toy dataset, trains the tiny prototype, evaluates controls, and renders figures.

```sh
OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 python scripts_v2/run_tiny_repro.py \
  --gpu -1 --data-dir results/tiny-data --runs-dir results/tiny-run
```

Run the full verification suite with:

```sh
OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 python -m pytest tests_v2 -q
```

## Rebuild figures and tables

Run from the repository root after installation:

```sh
python scripts_v2/build_paper_closure.py
```

This builds the exposed-rule and composition figures and their CSV tables in
`build/paper_closure/` using the frozen inputs committed to Git. The
[artifact index](results/published/paper-closure/) lists the source files and the
archive inputs for higher-rollout rescoring.

## Reproduce the experiments

Exact paper reproduction requires the archived admission manifests, source
cohorts, and checkpoint weights. The commands below show the supported entry
points. Use a separate run directory per architecture, curriculum, and seed.
See the [long-study protocol](docs_v2/00_PROTOCOL_AND_DECISIONS.md), [saved training
records](runs_v2/long_study/), and [Phase 2 batching measurements](runs_v2/long_study/SYSTEMS_REPORT.md)
for the original settings.

```sh
export PYTHONPATH=.
DATA=results/reproduction
python scripts_v2/build_long_study_data.py --mode freeze_snapshot \
  --source-dir "$DATA/corpus" --output-dir "$DATA/corpus" --snapshot-dir "$DATA/snap_v3"
python scripts_v2/build_long_study_data.py --mode r256_subset \
  --source-dir "$DATA/snap_v3" --output-dir "$DATA/r256"
python scripts_v2/build_compositional_long_study.py \
  --snapshot "$DATA/snap_v3" --output "$DATA/compositions"
```

Choose `qwen` or `scratch` for ARCH and `familiar` or `all_rules` for
EXPOSURE. Use the corresponding standard warmup weights. For offline Qwen
loading, cache the pinned model revision referenced by the trainer and set
`HF_HUB_OFFLINE=1` and `TRANSFORMERS_OFFLINE=1`.

```sh
ARCH=qwen
EXPOSURE=familiar
RUN="$DATA/$ARCH-$EXPOSURE"
python scripts_v2/train_long_study.py --arch "$ARCH" --phase warmup \
  --exposure standard --seed 42 --max-steps 1000 \
  --snapshot-dir "$DATA/snap_v3" --output-dir "$RUN/warmup"
python scripts_v2/train_long_study.py --arch "$ARCH" --phase main \
  --exposure "$EXPOSURE" --seed 42 --max-steps 10000 \
  --snapshot-dir "$DATA/snap_v3" --output-dir "$RUN/main" \
  --init-weights-dir "$RUN/warmup/best_weights" --k-values 0 1 2 4
python scripts_v2/eval_long_study.py select-checkpoint --arch "$ARCH" \
  --data-dir "$DATA/snap_v3" --checkpoints-dir "$RUN/main/candidates" \
  --k-values 0 1 2 4 --output-manifest "$RUN/selection.json"
python scripts_v2/eval_long_study.py evaluate --arch "$ARCH" \
  --manifest "$RUN/selection.json" --data-dir "$DATA/snap_v3" \
  --split test --output-file "$RUN/test.json"
```

Evaluation uses canonical unpadded BF16 inference and reports matched foreign,
inverted outcome and shuffled contexts. The numbered-shuffle runs and paired
statistics are documented in the [Phase 1 audit](runs_v2/long_study/RIGOR_REPORT.md).
Git includes code, compact results and audits. Raw data, model weights and per-root predictions require
the research archive or generation.

## Citation

```bibtex
@unpublished{chessVariantICL2026,
  title = {Demonstrations, Rule Exposure, and Outcome Prediction in Chess Variants},
  author = {AUTHOR LIST PENDING},
  year = {2026},
  note = {CS 182 research project}
}
```

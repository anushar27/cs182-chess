# Phase 2 long-study training and evaluation

Fresh trainer and launcher jobs default to **4 episodes per microbatch × 2 microbatches per optimizer update**, with right padding to 512-token buckets. The trainer sorts by actual encoded length **within each eight-episode update**. It retains the sampler draw order in the trace. Both layouts see the same inputs at every optimizer update, including the sequence-length and rule mix. BF16 arithmetic and stochastic operations can still yield different weights across layouts. A saved job retains its recorded batch and accumulation settings when resumed.

Every row contains one complete query episode with its own demonstration context. RoPE positions begin at the same position as they do in single-episode inference. Causal attention prevents a real token from attending to trailing pad slots. The classifier gathers the last real token from each row. Soft cross-entropy averages over episodes, with equal weight for each episode across the entire update. Real input tokens and allocated tensor slots are logged separately. Eager execution uses the native causal attention path for right-padded training. [Trainer](../../scripts_v2/train_long_study.py) · [Launcher](../../scripts_v2/launch_long_study.py)

## Frozen evaluation and RoPE

Validation checkpoint selection and frozen test evaluation use the same canonical forward, one unpadded episode at a time with native CUDA BF16 and the FP32 classifier head. The evaluator records its device and precision in new manifests and outputs. Training-panel scores likewise use one unpadded episode at a time.

The Scratch checkpoints use a **1,000,000 RoPE base** and support **32,768 positions**. Across all five saved slots, the raw K=16 prediction records have maxima of **17,666** clean, **17,687** foreign, **17,666** inverted-outcome and **17,669** shuffled tokens. The global K=8 maximum is **9,833** tokens. The earlier summary understated both maxima. The archived records show zero dropped demos.

Replaying the longest clean Scratch K=16 prompt using the frozen slot 7 checkpoint retained all 16 demos, matched the exact archived input hash and gave finite, normalized probabilities. The replay used draw 3 of root `mobile_king_test_mobile_king_src_test_39_ply128`, with input SHA-256 `b2dc1069e79f6dc57438e7cb03f8e87768c848bc74a0ebb13adf152268dd58f5`. The same-runtime direct and canonical forwards agreed bit-for-bit. The largest probability difference against the older archived runtime was 0.000547 on this prompt. The replay establishes inference feasibility at this length. The observed K=16 quality change still has multiple possible explanations. [Frozen evaluation](../../scripts_v2/eval_long_study.py) · [Scratch model and RoPE configuration](../../chess_icl_v2/models/scratch_qwen2.py)

## H100 benchmark

The benchmark uses real snap_v3 episodes under all-rule exposure and compares the same seed-42 warmup weights, sampled episodes, learning rate and real token counts across training layouts. Architecture-specific workloads run on the same H100 across layouts. The timer includes episode preparation, forward, backward and the optimizer update, with CUDA synchronized at the end of the update. It excludes model startup, final checkpoint writing, and the six or eight warmup updates per run. Peak memory is PyTorch peak allocated memory, converted from MiB to GiB in the table. This benchmark measures short-run systems performance. It uses PyTorch 2.4.0+cu118 and Transformers 4.44.2 on the available host.

| Curriculum | Model | Microbatch × accumulation | Real tokens/s | Relative to matched baseline | Peak allocated GiB | Padding share |
| --- | --- | --- | --- | --- | --- | --- |
| K≤4 | Qwen | 1 × 8 | 6,317 | 1.000× | 16.97 | 0.0% |
| K≤4 | Qwen | 4 × 2 | 6,013 | 0.952× | 23.70 | 44.5% |
| K≤4 | Scratch | 1 × 8 | 8,421 | 1.000× | 9.71 | 0.0% |
| K≤4 | Scratch | 4 × 2 | 22,623 | 2.687× | 10.88 | 44.5% |
| K≤8 | Qwen | 1 × 8 | 8,134 | 1.000× | 18.94 | 0.0% |
| K≤8 | Qwen | 4 × 2 | 6,012 | 0.739× | 31.66 | 41.3% |
| K≤8 | Qwen | 8 × 1 | 3,959 | 0.487× | 48.57 | 61.1% |
| K≤8 | Scratch | 1 × 8 | 15,040 | 1.000× | 9.69 | 0.0% |
| K≤8 | Scratch | 4 × 2 | 28,271 | 1.880× | 13.55 | 41.3% |
| K≤8 | Scratch | 8 × 1 | 21,838 | 1.452× | 17.37 | 61.1% |
| K≤8 repeat | Qwen | 1 × 8 | 7,796 | 1.000× | 18.94 | 0.0% |
| K≤8 repeat | Qwen | 2 × 4 | 7,438 | 0.954× | 23.21 | 25.6% |

Qwen K≤4 (research storage: `results/long-study-phase2/benchmark-k4/qwen/benchmark.json`) · Scratch K≤4 (research storage: `results/long-study-phase2/benchmark-k4/scratch/benchmark.json`) · Qwen K≤8 (research storage: `results/long-study-phase2/benchmark/qwen/benchmark.json`) · Scratch K≤8 (research storage: `results/long-study-phase2/benchmark/scratch/benchmark.json`) · Qwen K≤8 repeat (research storage: `results/long-study-phase2/benchmark-k8-qwen-pairs/qwen/benchmark.json`)

## Batch layout for the next wave

**Scratch:** 4 × 2 was the fastest measured layout in both curricula. Use the new default or pass `--batch-size 4 --grad-accum 2 --length-bucket-multiple 512`.

**Qwen:** 1 × 8 had the highest measured throughput on this software stack in each comparison. Set `--batch-size 1 --grad-accum 8` for the Qwen jobs if using this host environment. Wider batches spent more of their work on padding. The K≤8 repeat narrows the gap at 2 × 4 but still favors 1 × 8 in this short measurement. The global fresh-job default remains 4 × 2 as specified in Phase 2.

The 4 × 2 and 8 × 1 layouts fit on the H100 in these tests. Capacity measurements cover the sampled episodes and can change with the input lengths. The data filesystem reported roughly 31–43 GiB free during profiling. A full Scratch run at the current 20-candidate cadence would use roughly 37 GiB for candidates alone, before milestones and optimizer states. The replication wave was not launched.

## Verification and reproduction

The long-study test suite passed **36 CPU tests**. The CUDA-only frozen-evaluation test passed separately. The integration tests cover old and new checkpoint resumes, unequal-length losses and classifier gradients, and launcher geometry. The archived input and token-count checks use the raw prediction records rather than the older summary.

For a repeat, run these from the repo in the training environment. Each architecture/output-directory pair needs a fresh destination. Substituting another H100 device index changes the benchmark hardware and is recorded in each report.

```bash
python scripts_v2/benchmark_long_study_batching.py --arch qwen --gpu 2 --out-dir results/phase2-repeat-k8
python scripts_v2/benchmark_long_study_batching.py --arch scratch --gpu 3 --out-dir results/phase2-repeat-k8
python scripts_v2/benchmark_long_study_batching.py --arch qwen --gpu 0 --steps 24 --warmup 6 --batch-sizes 1 4 --k-values 0 1 2 4 --out-dir results/phase2-repeat-k4
python scripts_v2/benchmark_long_study_batching.py --arch scratch --gpu 4 --steps 24 --warmup 6 --batch-sizes 1 4 --k-values 0 1 2 4 --out-dir results/phase2-repeat-k4
python scripts_v2/benchmark_long_study_batching.py --arch qwen --gpu 7 --steps 24 --warmup 6 --batch-sizes 1 2 --out-dir results/phase2-repeat-k8-qwen-pairs
```

# Paper artifacts for GitHub

This snapshot packages the available results for review. The paper freeze awaits
the Scratch RoPE lineage audit, the full K≤4 replication, the fixed-token checkpoint
comparison, and multi-seed composition scores and calibration. The prior job
exit cause remains unverified. The host's root filesystem and shared-memory
mount are effectively full. No optional training was resumed for this upload.

- [Qwen K≤8 same-prompt R256 result](qwen_k8_r256.json) reports per-seed and mean
  NLL for the nine-rule panel. It aligns all 448 high-R roots with the original test
  split and checks the prompt hashes across seeds. The fraction of excess NLL
  closed uses the Miller–Madow floor estimated on that same nine-rule panel.
- [Figure manifest](../../../figures/paper_closure/manifest.json) lists the
  figures that can be rebuilt now. The deposited macro extracts let a checkout
  regenerate those PDFs without access to the cluster.

From the repo root, with dependencies installed:

```sh
python scripts_v2/build_paper_closure.py
```

The rescore requires the local prediction and label archives. From a checkout
with access to them, set RESEARCH_ARCHIVE to the archive directory and run:

```sh
python -m scripts_v2.rescore_qwen_r256 \
  --snapshot data_v2_2026112501/snapshots/snap_v3 \
  --r256 data_v2_2026112501/r256_subset \
  --predictions runs_v2/long_study/eval/eval_test_k8_slot8.json \
    "$RESEARCH_ARCHIVE"/phase3/p0_qwen_k8_s123/test_eval.json \
    "$RESEARCH_ARCHIVE"/phase3/p0_qwen_k8_s456/test_eval.json
```

Large checkpoints, datasets and raw predictions stay in research storage.
See the [artifact index](../../../PROJECT_RESULTS.md#evidence-and-reproduction)
for the full study's locations.

[Composition breakdown](composition_breakdown.json) preserves the frozen
single-seed per-composition NLL and calibration scores for slots 6–9, with
source hashes. A temperature fit would require a separate labeled calibration
cohort. The test results were left as scored by the original evaluation.

## Verification on the research host

The first v2 suite run reported 142 passed, five failed, and one skipped.
After explicitly saving adapters as safetensors, the targeted Qwen pipeline
tests both passed. Shared-memory exhaustion prevented multiprocessing checks
from completing. The μP width test also reproduced a logit-update ratio of
1.2588 against its 1.25 threshold. The paper's 494M Scratch model is a separate
architecture from the μP prototype. A full passing release suite remains open.

# Paper release cleanup audit

## Phase 1 inventory

The base commit is `5778e1c`. Local and remote `main` matched before the
cleanup branch was created. The base tracked 571 files and 371,211,261 bytes.
The host checkout occupied approximately 449 GiB outside Git, primarily local
research data. The Git database occupied 146 MiB. No weight files or archive
bundles appeared in the tracked extension scan. The largest items are evidence,
including test summaries, traces and the Stage 0 sample set. No history was
rewritten.

| Bytes | Largest tracked files in the base commit |
|---:|---|
| 18,844,120 | `runs_v2/long_study/eval/baselines_test.json` |
| 13,989,953 | `runs_v2/long_study/eval/baselines_test_k8.json` |
| 12,984,591 | `runs_v2/long_study/eval/eval_summary_slot0.json` |
| 12,984,034 | `runs_v2/long_study/eval/eval_summary_slot6.json` |
| 12,983,214 | `runs_v2/long_study/eval/eval_summary_slot1.json` |
| 12,980,232 | `runs_v2/long_study/eval/eval_summary_slot2.json` |
| 12,975,696 | `runs_v2/long_study/eval/eval_summary_slot7.json` |
| 12,971,216 | `runs_v2/long_study/eval/eval_summary_slot5.json` |
| 12,968,386 | `runs_v2/long_study/eval/eval_summary_slot4.json` |
| 12,964,453 | `runs_v2/long_study/eval/eval_summary_slot3.json` |
| 11,088,894 | `runs_v2/stage0/sample_games.jsonl` |
| 10,722,486 | `runs_v2/long_study/main/slot9_scratch_all_rules_k8_seed42/train_trace.jsonl` |
| 10,722,070 | `runs_v2/long_study/main/slot5_scratch_familiar_seed456/train_trace.jsonl` |
| 10,721,939 | `runs_v2/long_study/main/slot4_scratch_familiar_seed123/train_trace.jsonl` |
| 10,721,937 | `runs_v2/long_study/main/slot3_scratch_familiar_seed42/train_trace.jsonl` |
| 10,720,094 | `runs_v2/long_study/main/slot8_qwen_all_rules_k8_seed42/train_trace.jsonl` |
| 10,719,681 | `runs_v2/long_study/main/slot2_qwen_familiar_seed456/train_trace.jsonl` |
| 10,718,572 | `runs_v2/long_study/main/slot0_qwen_familiar_seed42/train_trace.jsonl` |
| 10,718,291 | `runs_v2/long_study/main/slot1_qwen_familiar_seed123/train_trace.jsonl` |
| 10,715,316 | `runs_v2/long_study/main/slot7_scratch_all_rules_seed42/train_trace.jsonl` |
| 10,713,721 | `runs_v2/long_study/main/slot6_qwen_all_rules_seed42/train_trace.jsonl` |
| 10,020,639 | `runs_v2/long_study/eval/eval_agg_qwen_familiar_3seeds.json` |
| 10,018,899 | `runs_v2/long_study/eval/eval_agg_scratch_familiar_3seeds.json` |
| 9,138,031 | `runs_v2/long_study/eval/baselines_test_k16.json` |
| 8,848,481 | `runs_v2/long_study/eval/eval_summary_k8_slot0.json` |

## Cleanup plan and changes

- Consolidate the public entry point in `README.md` and retain `README_v2.md`
  as a redirect for existing links.
- Move `SESSION_WRITEUP.md` to `archive/SESSION_WRITEUP.md` and update links.
- Update artifact references in `PROJECT_RESULTS.md` and the Phase 1 and
  Phase 2 reports. Copy selected compact artifacts byte for byte and record
  hashes in the [evidence manifest](../results/published/paper-closure/evidence/manifest.json).
- Tighten ignore rules for local output, weights and credentials. Keep
  prior published logs, training traces, heartbeat receipts and Stage 0
  samples pending a decision on their archival scope.
- Keep frozen artifacts and import paths in place. No tracked files were
  deleted beyond the documented rename. No local datasets or weights were
  deleted. The checkout increases by about 5.2 MB of portable evidence and
  release tooling. The Git history and existing stored data are preserved.

The active benchmark uses R32. The current 494M Scratch model and the earlier
μP prototype are separate implementations. The historical methods draft
explains the prototype and is indexed as historical. Token-pattern scans found
no matching tracked credential. The active Python pipeline contains no literal
paths rooted at the machine-specific directories scanned. Historical receipts
remain provenance records.

## Verification

| Check | Result |
|---|---|
| `python scripts_v2/check_release_links.py` | All scoped inline relative links and heading anchors resolve against the Git index. |
| `python scripts_v2/build_paper_closure.py --output build/release-audit/paper-a` and a second build with a different output directory | Two PDFs, two CSVs and two manifests. `diff -rq` returned no differences. |
| `python scripts_v2/run_tiny_repro.py --gpu -1 --data-dir build/release-audit/tiny-data --runs-dir build/release-audit/tiny-run` | End-to-end CPU run completed in 22.61 seconds. Eight figure files and three LaTeX files generated. |
| `git diff --cached --check` | Clean. The attributes file preserves original evidence bytes. |
| `python -m pytest tests_v2 -q -p no:cacheprovider --tb=short` | 143 passed, 4 failed, 1 skipped. Three data-generation tests could not allocate shared memory. The μP prototype's logit-width ratio was 1.25876 against a threshold of 1.25. The full suite gate remains open. |
| SHA-256 comparison of the evidence copies against the manifest | All 19 copied artifacts matched. |

## Remaining release gates

Rerun the full suite on a host with available shared memory and check the μP
coordinate test against its pinned runtime. Finish the Scratch RoPE lineage
audit, K≤4 replication, fixed-token comparison, and composition replication
before tagging the paper. Confirm the license and citation authors, and add
public artifact and paper links once available.

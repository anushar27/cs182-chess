# Archived approaches and development records

The active project is the fixed-policy W/D/L pipeline described in the root
[README](../README.md). This archive preserves history; it is not an alternate
source of labels or current research claims.

## legacy_material_labels/

Original `chess_icl` package, original training/evaluation and cluster scripts,
legacy configuration files/tests/dependencies, old figures and results, and the
original README from commit `e6aa1fece489ac23552e51dbed67985fc60c9f5a`.
These experiments used material/centipawn-derived labels and other targets that
were replaced by empirical fixed-policy outcomes. Their reported accuracy and
scaling results must not be reused as W/D/L-policy results.

## development_stage0/

Historical CPU/uniform-policy report, its report-generation script, proposed
unexecuted large-run configurations, and the superseded control-matching protocol.
The report explicitly identifies superseded capture-rule results. These files
remain for the research decision trail; active commands live in `scripts/v2_*`
and active protocol/configuration files live in `configs/`.

## updated_research_v2/

Earlier exploratory `chess_icl_v2` flat-module codebase, `scripts/v2_*`,
`tests/test_v2_*`, `configs/`, `cluster/`, `README_V2.md`, and `pyproject.toml`
from `origin/main` (`f171b72`, prior to merging `sebastian/research-pipeline`).
Preserved for reference while the active v2 long-study codebase lives at top
level under `chess_icl_v2/`, `scripts_v2/`, `tests_v2/`, `docs_v2/`,
`runs_v2/`, and `README_v2.md`.

Raw rollout traces, checkpoints and live experiment logs are not added to Git.
Their authoritative status and hashes are documented in
[ARTIFACT_STATUS.md](../docs/ARTIFACT_STATUS.md) and completed snapshots in
[results/published](../results/published/). Consult historical Git revisions when
reproducing an archived script's original filesystem layout.

Historical project status is recorded in the [session writeup](SESSION_WRITEUP.md).
See the [root README](../README.md) for the active paper pipeline.

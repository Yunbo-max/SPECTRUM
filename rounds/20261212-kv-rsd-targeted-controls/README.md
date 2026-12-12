# KV-RSD targeted controls: code delivery and CPU validation

Date: 12 December 2026. Base repository revision:
`0b1b827c94ff958c7d71120e29df9477e77c0b66`.

The owner requested the new experiment code first and the paper revision after
results. This delivery implements the focused controls and CPU analysis tools.
The current paper, historical configurations and numerical records are unchanged.

- [Chinese guide and commands](../../docs/KV_RSD_TARGETED_CONTROLS_ZH.md)
- [Common-parent 7B protocol](../../configs/kv_rsd_fork/README.md)
- [Machine-readable CPU validation](cpu_validation.json)
- [Frozen sample compatibility](frozen_manifest_compatibility.json)

## Implemented experiments and analysis

| Addition | Definition and entry point |
|---|---|
| Direct Scalar + Learned | `parameterization: per_module_scalar` directly optimizes one alpha per selected K/V linear module, including bias. It shares the reference fit/guard/probe protocol with vector gains and skips covariance/eigenbasis construction. |
| Common-parent comparison | `scripts/run_kv_rsd_fork.py` prepares Native, Reference + Learned and Direct Scalar + Learned from one supplied native 7B checkpoint for one SFT round. All parent/data/source/config identities are bound. |
| Actual-KL matching | An explicit fourth branch attenuates the higher-KL selected operator toward identity. It binds the source operator and selected KL, measures the folded path and repeats final fit/guard/KL checks. Failed matches stop before generation and SFT. |
| Operator diagnostics | `scripts/analyze_kv_rsd_audit.py operators` reports selected gains, identity distance, within-module anisotropy, fit/guard changes, actual probe KL, selection/fallback and recorded calibration costs. |
| Structural counts and sampling | The same script's `census` command computes three-proxy eight-cell counts, task-paired bootstrap, candidate-budget decomposition and weighted fixed-sample manifests. |
| Program audit export | `scripts/export_kv_rsd_program_audit.py` retrieves the fixed classes and complete opposite correct pools, checks original labels and hashes, and emits blind forms plus separate private keys. It does not execute the source programs. |

Historical Isotropic + Learned keeps its vector-fit-then-mean definition. The new
scalar parameterization is a separate control. Other historical generator and
gain settings retain their original definitions.

The 7B comparison requires the actual parent round. An available native R10 can
be used for a new R10-to-R11 fork if the historical `latest` retention policy
removed R9. The plan command itself only hashes inputs and writes configuration.
Fresh model work uses the explicit `run --execute` command on the execution host.

## CPU software validation: 249 passed

The following final combined command completed with **249 passed, 0 failed,
0 skipped** in 19.20 seconds on CPU:

```bash
env OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 .venv/bin/python -m pytest \
  tests/test_learned_gains.py \
  tests/test_gain_pipeline.py \
  tests/test_direct_scalar_and_kl_match.py \
  tests/test_kv_rsd_fork.py \
  tests/test_kv_rsd_audit.py \
  tests/test_kv_rsd_base_reuse.py \
  tests/test_pipeline.py \
  tests/test_generation.py \
  tests/test_spectral.py \
  tests/test_full_completion_targets.py \
  tests/test_calibration.py \
  tests/test_continual_gains.py -q
```

The CPU environment used PyTorch 2.7.1+cpu, Transformers 4.51.3, PEFT 0.15.2,
Accelerate 1.6.0 and pytest 8.4.2. Tests use small local synthetic models and
fixtures, without pretrained-model downloads. All three new CLI help commands
also completed successfully.

The checks cover direct-scalar gradients and finite differences, the absence of
covariance/eigendecomposition in that branch, existing vector/isotropic behavior,
native weight and module restoration, actual folded KL, nonmonotonic matching,
source/cached-input checks, guard failure, and stopping unsuccessful matches.
Pipeline coverage includes common-base reuse, tamper rejection and resuming an
arm's own partial base after another arm has become a possible donor. Continual
gain memory explicitly rejects the new round-local scalar parameterization.

The audit checks cover selected/candidate separation, missing fields, scalar
anisotropy, resource attempts, optional matching costs, eight-cell counts, zero
task contributions, finite candidate budgets, exact inclusion weights, source
retrieval, separate label joins, blinded exports and nonexecution of programs.

## Analysis of existing published metrics

The new generic `census` CLI was run on the committed 7B R10 Plain and Learned
full metrics. It reproduced the previously frozen analysis:

- 40 sampled tasks, with all task-manifest fields and row order identical.
- 135 focal classes, with all class hashes, task/arm assignments, probabilities,
  weights, source paths and row order identical.
- The only manifest change was descriptive source-availability text:
  `program_source_status: awaiting_original_jsonl`.
- Three-proxy eight-cell counts and task-bootstrap intervals were identical.
- All 18 metric-by-budget rows matched the previous three-component decomposition
  and total coverage difference within `1e-12`.

The exact existing input hashes and resulting audit-file hashes are recorded in
`cpu_validation.json`. No source program was rerun and no historical correctness
label was changed. The fixed sample still needs the original program JSONL files
for semantic annotation; the exporter supplies the local retrieval workflow.

## Execution status

| Work | Status |
|---|---|
| Code and command-line entry points | Implemented |
| Focused CPU software checks | 249 passed |
| Published-metric CPU analysis | Executed; frozen analysis reproduced |
| New 7B scalar/vector/native fitting, generation and SFT | Not run in this delivery |
| New measured-KL fourth branch | Implemented; waits for real selected operators |
| Historical raw operator/program recovery | Local tools supplied; original files still required |
| Human semantic labels | Not assigned |
| Paper revision | Deferred until the new results are reviewed |

The CPU checks establish implementation behavior on the tested fixtures and
consistency with existing records. Scientific effects, GPU memory use and real
run duration will be measured by the new experiments.

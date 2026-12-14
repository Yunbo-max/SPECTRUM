# KV mechanism study • 14 December 2026

[Protocol and execution](../../docs/KV_MECHANISM_R0_ZH.md) · [CPU results](transitions.json)

Historical 7B seed 43, 20 saved task-metric files at revision b2d7584.
No model reconstruction, generation, label changes, or new benchmark execution.
Each row reports Learned minus Plain and a pointwise paired task bootstrap interval.

| AST quantity | Tasks | Estimate | 95% interval |
|---|---:|---:|---:|
| Shared classes per adjacent pair | 500 | +0.137 | +0.052 to +0.223 |
| Newly observed relative to previous round | 500 | +1.257 | +1.036 to +1.489 |
| No longer observed in next round | 500 | +1.125 | +0.947 to +1.307 |
| Difference in net change | 500 | +0.132 | +0.061 to +0.205 |
| Fraction reobserved, percentage points | 373 | −4.83 | −5.67 to −3.98 |
| Correct pair collision, R1–R10 average, pp | 366 | −3.10 | −3.86 to −2.38 |
| Correct pair collision, R10 only, pp | 366 | −0.49 | −2.55 to +1.52 |

The wider pool contains more shared structures in absolute terms and a smaller
fraction observed again. Finite samples, class frequencies and the size of the
source pool all affect overlap. The net change telescopes to the endpoint gap
minus the starting gap, divided by nine. It is not independent confirmation of
the endpoint. These exploratory intervals condition on one training trajectory
per arm. AST identity is a syntax proxy. No claims about forgetting or new
algorithms follow from absence in 64 samples.

## Software check

Ran `OMP_NUM_THREADS=1 python -m pytest -q` in the original detached checkout
and the updated checkout. The baseline had 784 passes and eight failures.
The update had 792 passes and the same eight failures (four continual-gain
pilot contract cases, two verifier configuration cases in crossfamily and
preflight, two formal transfer cases missing EvalPlus metadata). The new
CPU checks include a tiny randomly initialized Qwen2 attention grid. The
runtime used CPU Torch 2.15 and Transformers 4.54.1, outside the pinned GPU
training stack. No GPU throughput, trained model or new evaluation is reported.
The transition JSON reproduced byte for byte on a second invocation.

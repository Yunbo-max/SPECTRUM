# Common-parent 7B single-round comparison

This runner prepares three new experiments from **one actual saved native
checkpoint**: Native (Plain), Reference + Learned vector gains, and directly
optimized **one scalar per selected K/V module**. Each uses one ordinary SFT
round. The scalar is optimized directly; it is not the mean of fitted vector
gains. All three use the same prepared MBPP291/50/30/500 split, generation
settings, LoRA recipe, seed and local pipeline round number.

Supply an existing saved Learned native model and its actual round explicitly.
The historical 7B recipe uses `checkpoint_retention: latest`, so its R9 weights
may have been removed after R10 completed. In that case, use the existing R10
checkpoint with **`--parent-round 10`** for an independent **R10→R11** mechanism
fork. R9 does not need to be reconstructed or rerun. If R9 was separately
preserved, `--parent-round 9` instead gives the R9→R10 fork.

`round_1` is the new pipeline's local directory; the fork receipt records the
actual parent-to-child transition. Historical Plain R10 has a different
parent and is not this trial's Native arm. Historical outputs cannot be imported
as new arms.

## CPU-only preparation and inspection

Use the existing complete parent checkpoint and prepared data. These commands
hash files and prepare configs without importing the model stack or executing
generated programs:

```bash
python scripts/run_kv_rsd_fork.py plan \
  --parent-checkpoint /actual/saved/learned/round_10/model \
  --parent-round 10 \
  --data-root /actual/prepared/mbpp \
  --output-root /new/kv-rsd-r10-fork
python scripts/run_kv_rsd_fork.py status --output-root /new/kv-rsd-r10-fork
```

Both the checkpoint path and `--parent-round` are required; planning does not download or reconstruct a
missing model. A plan pins weight shards/tokenizer/config, source, data hashes,
all arm configs and bindings. `plan --reuse-plan` accepts only an identical plan.
Do not edit generated YAML files; create a new study plan for changed inputs.
The original run keeps its original source and output directory.

## Explicit future model execution

The following commands require the real execution host and model resources.
They are not part of CPU preparation or software testing:

```bash
python scripts/run_kv_rsd_fork.py run --output-root /new/kv-rsd-r10-fork \
  --arm native --execute
python scripts/run_kv_rsd_fork.py run --output-root /new/kv-rsd-r10-fork \
  --arm vector --execute
python scripts/run_kv_rsd_fork.py run --output-root /new/kv-rsd-r10-fork \
  --arm scalar --execute
```

`--all --execute` explicitly runs these three arms serially and stops on the
first failure. It never runs a fourth arm or starts a queue. `--resume` resumes
an incomplete compatible arm, or verifies and reuses a completed arm. No other
historical-run reuse is supported. An OS file lock prevents two foreground
executions from writing the same fork.

The pipeline may reuse another arm's sealed common-base evaluation only after
checking the parent, data, source, runtime, decoder and file hashes. Its reuse
receipt distinguishes copied results from newly executed work; base timings are
not counted again. All new post-SFT evaluations remain separate. The wrapper
checks actual task/sample `batch_seed` summaries and Vector/Scalar native-probe
and encoded-input hashes. Calibration cannot change the generation random stream:
the existing generator resets its seed for each task/sample batch and does not
include the method name. This is common randomization, not a claim that divergent
policies draw identical tokens.

The arms share sample counts, SFT epochs and token caps. Actual output lengths,
supervised tokens, calibration costs and walltimes must be reported from their
receipts; this recipe does not enforce identical realized token cost.

## Optional measured-KL comparison

After both learned arms have actual accepted calibration receipts:

```bash
python scripts/run_kv_rsd_fork.py matched-plan --output-root /new/kv-rsd-r10-fork
python scripts/run_kv_rsd_fork.py run --output-root /new/kv-rsd-r10-fork \
  --arm matched --execute
```

Planning checks the same native parent, fit/guard split, exact native probe
tokens and encoded inputs. The smaller **actual deployed probe KL** is the
target; only the larger-KL arm gets a fourth config. The existing solver scales
that operator toward identity and rechecks fit, guard and actual folded-path KL.
The plan binds the larger-KL arm's exact per-module operator fingerprints and
selected KL. A recomputed candidate must reproduce this starting operator and KL
before it can be scaled. A changed candidate stops the matched arm.
Matching must succeed before that arm trains. Identity fallbacks, missing logs
or target KL at or below `1e-4` cannot define this comparison with its default
absolute matching tolerance of `1e-5`. Nearly equal KLs
need no additional arm. Sharing a 0.02 ceiling alone does not match actual KL.

The resulting contrast explains one parent transition. It does not establish
ten-round scalar performance or independent-training-seed robustness.

# Local Spectrum run audit — 2026-12-02

This note records a read-only inspection of local run artifacts. It does not claim a scientific result.

## `qwen05_math_gpqa_20261112`

- The results directory contains 368 partial output files (about 3.8 MB) under the base math evaluation shard folder.
- The run log records a CUDA illegal memory access during generation. The run did not complete, and no combined evaluation metrics file was found.
- The run manifest identifies a one-sample base evaluation configuration. These partial outputs are not sufficient to support a benchmark claim.

## `qualification/learned-gains-wsl-20261106`

- Calibration completed.
- SFT was not executed; benchmark evaluation was not executed; scientific effectiveness is marked `not_evaluated`.

## Publication handling

- Raw run outputs, private randomization, datasets, and model weights are excluded from this note.
- This status note is a candidate for public Git review. It does not replace or modify prior results.
- The inspected run artifacts are Git-ignored under `runs/` and were not pushed.

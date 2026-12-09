# Pinned external dependencies

SOLO's model code needs only Python + PyTorch. Compiling, checking and timing schedules (stage-2 data collection,
evaluation, SOLO@M) and extracting program annotations need the Tiramisu toolchain at these exact versions:

| Component | Version | Used for |
|---|---|---|
| TiraLib | [Tiramisu-Compiler/TiraLib@60b4a62](https://github.com/Tiramisu-Compiler/TiraLib/commit/60b4a62eeeeced0e951980cf1658a402db36c5e5) | legality checks, code generation, timing (PolyBench-OMP harness), annotation extraction |
| Tiramisu + LOOPer | [Tiramisu-Compiler/tiramisu@ef8659c](https://github.com/Tiramisu-Compiler/tiramisu/commit/ef8659c6dbd7b31e7d93e06df2a83d2b4bf31478) | the compiler TiraLib drives; LOOPer is its autoscheduler (the expert) |
| Python | 3.11 (tested) | |
| PyTorch | 2.6 + CUDA 12.4 (tested; CPU works for inference) | |

Why the Tiramisu version matters beyond timing: the model's program representation reads the annotation field
`simplified_expression_representation`, which Tiramisu computes when it extracts annotations. Other builds can order
operands differently and give the model a different input for the same program (docs/PITFALLS.md).

Measurement policy (pinned in `solo/measure/performance.py`, independent of the TiraLib version): PolyBench-OMP
harness, OpenMP `static,1` scheduling, threads bound one per core (`close`), 5 fresh-process runs, representative time =
mean of the middle three (`solo/evaluation/metrics.py`). Paper machine: dual-socket Intel Xeon E5-2680 v4, 28 threads.

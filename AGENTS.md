# AGENTS.md: guide for AI agents (and humans) working on SOLO

Read this first. It tells you what the project is, where everything is, the invariants you must not break, and how
to do common tasks. Deeper context: `docs/PITFALLS.md` (read before touching data or scoring), `docs/PROVENANCE.md`
(where each part came from and how it was verified), `internal/registry/` (which run produced which paper number).

## What this is
SOLO generates a loop schedule for a Tiramisu program in one decode. Training: stage 1 clones LOOPer's
execution-guided search (the *expert*); stage 2 fine-tunes on the stage-1 model's own measured candidates with three
terms (anchor = imitate the fastest measured candidate; ranking = order the beam score by measured runtime among
legal candidates; legality = lift legal candidates above illegal ones). Deployment: SOLO@0 (single shot, no compiler
call) or SOLO@M (decode 30, legality-check in rank order, time the first M legal, keep the fastest).
Paper: `SOLO_paper.tex` (in the research workspace); headline numbers in `tests/expected_paper_numbers.json`.

## Map
```
solo/representation/  program -> model input. build.py is the entry point.
solo/model.py         Vector2TextTransformer (encoder over per-node program vectors, decoder over schedule tokens)
solo/schedules.py     schedule string formats: LM ("comp00.Unroll(L-1,8)+...") <-> tokens <-> TiraLib
solo/data.py, io.py   vocab, datasets, loaders
solo/train/           sft.py (stage 1) | collect_candidates.py -> build_targets/build_candidates/build_illegal (stage-2 data) | self_improve.py (stage 2)
solo/infer/           predict.py (beam search; beam 1 = SOLO@0) | ranked.py (beam K with scores, for SOLO@M)
solo/measure/         performance.py (compile + time), feasibility.py (legality); --local or Slurm
solo/evaluation/      metrics.py (THE scoring rules) | policies.py (single_shot, filter_m, best_of_k)
solo/pipeline.py      training end to end: stage 1 (--stage1 train) -> stage-2 data -> stage 2 -> predict
                      (--from_checkpoint for inference only)
configs/              data.yaml (paths; data_root) | model.yaml | stage1_cloning.yaml | stage2_self_improve.yaml
checkpoints/          stage1/ | stage2/seed0..6 (the paper's 7 seeds) | autoencoder/
results/              frozen measurements behind the paper (gzipped JSON; schema in internal/export_results.py)
paper/                make_all.py (numbers + figure data) | execguided.py | feasibility.py | plots/
tests/                reproduction tests (run them after any change)
internal/             lab-only: relay/cluster tooling, LOOPer instrumentation, autoencoder training, audit tools,
                      experiment registry, archive index (excluded from the public export)
```

## Invariants (do not break without the author's say-so)
1. **One scoring implementation**: `solo/evaluation/metrics.py`. Representative time = PolyBench trimmed mean (drop
   min/max of 5 runs) under the official harness, else min; glitch guard (t = 0 or > 500x faster than untransformed
   -> rejected). Untimed picks fall back to the untransformed program only when rejected; timed policies also when
   slower. Aggregate per seed, then average; +- = population std over seeds.
2. **150 PolyBench programs**; deriche (5 sizes) cannot be represented -> SOLO deploys it untransformed, always.
3. **Expert** = LOOPer's highest-ranked runnable schedule (10% window, by LOOPer's timing), re-timed under the
   official harness, untransformed if slower. Its times are in the `schedules_json` files; never re-derive it from a
   new LOOPer run.
4. **Inputs must match the timed sources**: representation, name mapping and `raw_data_zip_files` must describe the
   same program version; annotations must come from the pinned Tiramisu build (DEPENDENCIES.md).
5. **Do not edit `results/` or `checkpoints/`**; they are the paper's evidence. Write new outputs under `runs/`.
6. `pytest` must pass. If a change moves a paper number on purpose, update `tests/expected_paper_numbers.json` in the
   same commit and say why.

## Commands
```bash
pytest                                     # fast reproduction tests (~1 min; needs data_root)
python paper/make_all.py                   # all paper numbers -> paper/out/numbers.json
python -m solo.pipeline --out runs/s0 --seed 0                         # stage 2 from checkpoints/stage1, 1 GPU, ~1 h
python -m solo.pipeline --out runs/full --stage1 train --seed 0        # stage 1 (~70 min) then stage 2
python -m solo.pipeline --out runs/p0 --from_checkpoint checkpoints/stage2/seed0 --eval_sets benchmarks
python -m solo.measure.performance --exp_dir runs/s0 --eval_set benchmarks --beam_size 1 --local
python -m solo.representation.build --generators gens.zip --out repr.pkl --mapping map.json
```
Data: `configs/data.yaml` -> `data_root` = the data release (lab copy: `/workspace/solo_data`, built by `internal/make_data_release.py` from `/workspace/verbose-enigma`). Cluster evaluation in the lab goes
through the relay (`internal/relay/AGENT_GUIDE.md`): agents cannot call Slurm directly.

## Task recipes
- **Reproduce a paper number**: find it in `internal/registry/paper_numbers.yaml` (run folder, script, metric); run
  `paper/make_all.py`; compare with `tests/expected_paper_numbers.json`.
- **Evaluate a new model**: train with `solo.pipeline`; predict on `perfSet2k` (synthetic held-out, 2,133 programs,
  low variance: use it for decisions) and `benchmarks` (PolyBench, 150 programs: report it); time with
  `solo.measure.performance`; score with `solo.evaluation.metrics` (never ad hoc). Use >= 3 seeds; the seed noise floor
  is ~0.35% on perfSet2k and ~1.3% on PolyBench.
- **New benchmarks / new machine / new expert**: `docs/EXTENDING.md`.
- **Ablation**: copy `configs/stage2_self_improve.yaml`, change one key, run 3 seeds, compare on perfSet2k against
  the 7-seed reference (0.9328 / 101.6 rejected, invalid-only).

## Status and open threads (Dec 2026)
- Camera-ready numbers final (see `internal/wrapup/CAMERA_READY_CHANGES.md`).
- Stage-2 retraining reproduces the paper's seed-0 model bit-for-bit on an A100. Stage 1 retrained from scratch
  gives the same training curve to ~1e-4 but not the same weights (an earlier software stack): PolyBench 0.842x
  vs 0.853x (`docs/PROVENANCE.md`). Training is deterministic for a fixed GPU and software stack.
- Known limitations / next steps: rejected predictions (~20 of 150 on PolyBench; dependence-aware decoding is the
  natural fix); selection gap (the beam holds much faster schedules than the one emitted first); one expert, one
  compiler, one benchmark suite.

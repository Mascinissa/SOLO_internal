# AGENTS.md: guide for AI agents (and humans) working on SOLO

Read this first. It tells you what the project is, where everything is, the invariants you must not break, and how
to do common tasks. Deeper context: `docs/PITFALLS.md` (read before touching data or scoring), `docs/PROVENANCE.md`
(where each part came from and how it was verified), `docs/GLOSSARY.md` (paper term -> code name),
`internal/registry/` (which run produced which paper number).

## What this is
SOLO generates a loop schedule for a Tiramisu program in one decode. Training: stage 1, behavioral cloning of LOOPer's
execution-guided search (the *expert*); stage 2, self-improvement on the stage-1 model's own measured candidates with
three terms: the anchor term (imitate the anchor target, the fastest measured schedule), the ranking term (order the
selection score of the legal set by measured speed) and the legality term (lift the legal set above the rejected
set). Deployment: SOLO@0 (single shot, no compiler call) or SOLO@M (decode 30, legality-check in rank order, time the
first M legal, keep the fastest).
Paper: `SOLO_paper.tex` (in the research workspace); headline numbers in `tests/expected_paper_numbers.json`.

## Glossary
`docs/GLOSSARY.md` maps every paper term (anchor target, legal / rejected set, lambda's, SOLO@M, ...) to its name in
the code and to the older names you will meet in data files and research runs. Read it before searching the code.

## Map
```
solo/representation/  program -> model input. build.py is the entry point.
solo/model.py         Vector2TextTransformer (encoder over per-node program vectors, decoder over schedule tokens)
solo/schedules.py     schedule string formats: LM ("comp00.Unroll(L-1,8)+...") <-> tokens <-> TiraLib
solo/data.py, io.py   vocab, datasets, loaders
solo/train/           behavioral_cloning.py (stage 1) | measure_candidates.py -> build_anchor_targets/build_legal_set/build_rejected_set (stage-2 data) | self_improvement.py (stage 2)
solo/infer/           predict.py (beam search; beam 1 = SOLO@0) | ranked.py (beam K with scores, for SOLO@M)
solo/measure/         performance.py (compile + time), feasibility.py (legality); --local or Slurm
solo/evaluation/      metrics.py (THE scoring rules) | policies.py (single_shot, solo_at_m, best_of_k)
solo/pipeline.py      training end to end: stage 1 (--stage1 train) -> stage-2 data -> stage 2 -> predict
                      (--from_checkpoint for inference only)
configs/              data.yaml (paths; data_root) | model.yaml | stage1_behavioral_cloning.yaml | stage2_self_improvement.yaml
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
python -m solo.pipeline --out runs/p0 --from_checkpoint checkpoints/stage2/seed0 --eval_sets polybench
python -m solo.measure.performance --exp_dir runs/s0 --eval_set polybench --beam_size 1 --local
python -m solo.representation.build --generators gens.zip --out repr.pkl --mapping map.json
```
Setup (nothing in this repo depends on a particular machine): `pip install -r requirements.txt`; unpack the data
release into `solo-data/` (README "Data"); for timing, install TiraLib + Tiramisu at the pinned versions
(DEPENDENCIES.md) and set `tools.*` in `configs/data.yaml`. If you cannot reach Slurm or the toolchain from where you
run (e.g. a container), ask a human to start the evaluation relay and submit through it
(`internal/relay/AGENT_GUIDE.md`).

## Task recipes
- **Reproduce a paper number**: find it in `internal/registry/paper_numbers.yaml` (run folder, script, metric); run
  `paper/make_all.py`; compare with `tests/expected_paper_numbers.json`.
- **Evaluate a new model**: train with `solo.pipeline`; predict on `synthetic_heldout` (the synthetic held-out set, 2,133 programs scored,
  low variance: use it for decisions) and `polybench` (PolyBench, 150 programs: report it); time with
  `solo.measure.performance`; score with `solo.evaluation.metrics` (never ad hoc). Use >= 3 seeds; the seed noise floor
  is ~0.35% on synthetic_heldout and ~1.3% on PolyBench.
- **New benchmarks / new machine / new expert**: `docs/EXTENDING.md`.
- **Ablation**: copy `configs/stage2_self_improvement.yaml`, change one key, run 3 seeds, compare on synthetic_heldout against
  the 7-seed reference (0.9328 / 101.6 rejected, invalid-only).

## Status and open threads (Dec 2026)
- Camera-ready numbers final (see `internal/wrapup/CAMERA_READY_CHANGES.md`).
- Stage-2 retraining reproduces the paper's seed-0 model bit-for-bit on an A100. Stage 1 retrained from scratch
  gives the same training curve to ~1e-4 but not the same weights (an earlier software stack): PolyBench 0.842x
  vs 0.853x (`docs/PROVENANCE.md`). Training is deterministic for a fixed GPU and software stack.
- Known limitations / next steps: rejected predictions (~20 of 150 on PolyBench; dependence-aware decoding is the
  natural fix); selection gap (the beam holds much faster schedules than the one emitted first); one expert, one
  compiler, one benchmark suite.

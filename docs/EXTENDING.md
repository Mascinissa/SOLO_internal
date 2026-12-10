# Extending SOLO

The method needs three things from its environment: programs it can represent, an expert's schedules (with their
runtimes) to clone, and a compiler that can check and time candidate schedules once, offline. Each extension below
swaps one of them. Read `docs/PITFALLS.md` first.

## Schedule new programs (no retraining)
1. Write Tiramisu generators (`<prog>/<prog>_generator.cpp`, plus `<prog>_init.h` for PolyBench-style timing), zip them.
2. Build the model input and name mapping:
   `python -m solo.representation.build --generators gens.zip --out representations.pkl --mapping mapping.json`
   (extract annotations with the pinned Tiramisu build, DEPENDENCIES.md).
3. Add an evaluation set to `configs/data.yaml` (`custom_eval_sets.<name>`: `program_representation_pkl`, and a
   `schedules_json` with `mapping_dict` from step 2; its expert entries can be empty if there is no expert).
4. Predict: `python -m solo.pipeline --out runs/x --from_checkpoint checkpoints/stage2/seed0 --eval_sets <name>`.
5. Optional: time them with `solo.measure.performance --local` (add the zip to `data.raw_data_zip_files`).
Programs the representation cannot encode (e.g. PolyBench deriche) are skipped: deploy them untransformed.

## Retrain on a new machine or compiler version
Only the measurements change; the model code does not.
1. Re-time the expert's schedules and the untransformed programs (`solo.measure.performance` on the expert list),
   so the training targets reflect the new machine.
2. Retrain stage 1 on the re-ranked expert lists: `python -m solo.pipeline --out runs/new --only stage1`
   (skip if the expert's best schedule per program did not change).
3. Re-collect the stage-2 candidates of that stage-1 model (`solo.train.measure_candidates`, RUN = `runs/new/stage1`),
   with a fresh TiraStore cache tag, and point `configs/data.yaml: measurements` at the new files.
4. Run stage 2 from it: `python -m solo.pipeline --out runs/new --stage1 train` (stage 1 is skipped, already done).

## Use a different expert (another autoscheduler)
Stage 1 needs, per training program, the expert's schedules ranked by runtime (`schedules_json`:
`top_schedules_per_program`, `initial_execution_times`, `mapping_dict`; build it with the logic of
`extract_top_schedules.py` in the internal repo). The schedule language must be expressible in SOLO's tokens
(`solo/schedules.py`: interchange, reversal, skewing, parallelization, 2D/3D tiling, unrolling, fusion). A new
transformation means new tokens, a new vocabulary and retraining from stage 1.

## Change the recipe
- Loss weights and schedule: `configs/stage2_self_improvement.yaml` (the comments map each key to the paper's symbols).
  `legality_weight` is the feasibility/speed dial (0 = no legality term).
- Deployment policies (SOLO@M variants): `solo/evaluation/policies.py`; evaluate offline on ranked, measured beams
  (`solo.infer.ranked` + `solo.measure.performance`) before spending compiler time online.
- Scoring: only in `solo/evaluation/metrics.py`; if you change a rule on purpose, regenerate
  `tests/expected_paper_numbers.json` and say so.

## Things that did not work (so you do not repeat them)
Pairwise preference optimization (DPO) collapses to the empty schedule; a learned reranker over the beam does not
transfer out of distribution; the main recipe on LOOPer's offline exploration pool instead of the model's own
measured candidates ("main recipe on the offline pool", Table 2) loses 6.3% and raises rejections by 85%; more self-improvement rounds help the synthetic set but not PolyBench.
Details and numbers: paper §5.7.

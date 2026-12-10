# SOLO Wrap-Up — Master Plan

Goal: before leaving (a few weeks), (1) make the paper's important numbers camera-ready-accurate,
(2) release clean public code on GitHub, (3) leave an internal handoff.
Not an artifact evaluation — we fix what matters, not every detail.

Legend: `[ ]` todo · `[~]` in progress · `[x]` done · `[-]` dropped (with a reason).

---

## Principles
- **Don't change the paper's framing.** The expert, the metric, and the setup stay as described. We only
  make sure the numbers match what the paper says they are.
- **Fix in proportion to importance.** Headline numbers (abstract/intro, Table 1, Figs 1–3) must be exact.
  Secondary numbers: fix if cheap, otherwise leave as is or soften the wording.
- **One scoring implementation.** Our past bugs all came from duplicated scoring code; the final numbers
  and the public code use a single metrics module.

---

## Step 1 — Numbers audit (week 1)
- [x] 1.1 List the paper's numbers with their source (file/script, harness, #programs, #seeds) in
  `NUMBERS_LEDGER.md`, and mark each: OK / recompute from existing data / re-measure / soften.
- [x] 1.2 Quick sanity check of the expert: are the 62/150 empty expert schedules genuine (search found
  nothing better), or crashes replaced by empty? (Only matters if there are crashes.) → **Passed**: 15 none found, 18 LOOPer's own best ≤1.00×, 29 re-timed slower than t0. No lost wins.
- [x] 1.3 Known issues to settle (all settled; see `wrapup/NUMBERS_LEDGER.md` and `wrapup/CAMERA_READY_CHANGES.md`):
  - [ ] **150 vs 145**: the 5 missing programs are deriche (our pipeline fails on it; its expert time
        exists). Fix deriche in our pipeline if feasible, otherwise use measured-only data + footnote.
  - [ ] **Fig. 2 execution-guided curve** is currently an interpolation → re-time LOOPer's best-so-far
        schedules (~520) on the cluster to make it exact.
  - [ ] **Polybench numbers from before the harness switch** (likely: offline variant 0.92, reranker 0.88,
        rounds, maybe stage-1 0.841, second machine, Pluto/gcc/Pearl) → re-evaluate existing predictions
        where cheap; otherwise keep or soften.
  - [ ] **Table 2 ablations**: confirm which metric the deltas use; recompute from existing reports if needed.
  - [ ] **Seed counts** (Table 1 = 7 seeds, figures = 5): mention in captions, or recompute figures on 7.

## Step 2 — Fixes & re-runs (week 2)
- [x] 2.1 Canonical metrics module (representative time, fallback, baselines) + tests against known values.
- [x] 2.2 Apply the fixes from Step 1 (deriche, exec-guided re-timing, re-evals). Start cluster jobs early.
- [x] 2.3 One script per table/figure that regenerates it from frozen results through the metrics module.
- [x] 2.4 `CAMERA_READY_CHANGES.md`: every number that moves (old → new) and any caption tweak.

## Step 3 — Code: one core, two repos (decided 2026-12-09)
Layout: a single core package `solo/` (representation, model, training, inference, evaluation, TiraLib backend)
shared by both versions; the internal repo is the source of truth and a small export script produces the public one.
- [ ] 3.1 Inventory + design the core from `legality_decoupled_single_pass` (+ candidate collection, evaluation, paper scripts).
- [ ] 3.2 Build the core: clean modules, one config system, the scoring module from `wrapup/final_pass`, TiraLib backend
      (no relay/Slurm/lab paths). Pin TiraLib / Tiramisu / LOOPer versions.
- [ ] 3.3 Tests: smoke test (tiny train/predict), scoring tests that reproduce the paper's numbers from frozen results.
- [ ] 3.4 Internal repo (private GitHub, or tarball if too large): core + autoencoders, LOOPer instrumentation,
      relay/cluster eval, scaling frontier, ablation configs, wrap-up audit tools; `AGENTS.md` (map, invariants,
      commands, task recipes); machine-readable experiment/artifact registry; indexed `archive/` + negative results.
- [ ] 3.5 Public repo (private GitHub now, public after publication): exported core + `paper/` scripts + released
      artifacts (cloning + 7 final checkpoints, PolyBench inputs, stage-2 measurements, eval results). Apache-2.0.
- [ ] 3.6 Fresh-clone test of the public repo: reproduce paper numbers from released results; one-seed train → predict.
- Later (optional): artifact-evaluation package = container + pinned env + short guide on top of the public repo.

## Step 4 — Documentation (week 3–4)
- [ ] 4.1 Public: `README.md` (overview, quick start), `REPRODUCE.md` (pipeline + expected numbers, which
      steps need a cluster), `EXTENDING.md` (new compiler / expert / benchmarks).
- [ ] 4.2 Internal handoff: `HANDOFF.md` (where things live, relay/cluster usage, caches, LOOPer
      instrumentation, open items) + `PITFALLS.md` (lessons learned).

## Step 5 — Close-out
- [x] 5.1 Camera-ready changes handed over / applied (2026-12-07; figures to upload in wrapup/paper_edits/camera_ready_assets/).
- [ ] 5.2 Tag the release; archive the internal tree read-only with the handoff docs.

---

## Open decisions
| # | Question | Leaning |
|---|---|---|
| Q1 | Deriche: fix the pipeline or footnote? | fix if ≤ ~2 days |
| Q2 | Figures on 7 seeds or captions stating 5? | decide after the ledger |
| Q3 | Where to host checkpoints/data | GitHub release / Zenodo |
| Q4 | License | — |

## Progress log
- 2026-11-19 — Plan created. 145-vs-150 gap = the 5 deriche sizes; 62/150 expert schedules are empty (to check).

- 2026-11-22: Step 1.1/1.2 done → `wrapup/NUMBERS_LEDGER.md`. Main new finding: stale PolyBench model inputs for 60/145 programs (X1). Proposed one re-prediction + re-eval campaign; awaiting answers on the 6 sources without provenance.
- 2026-11-22 (later): Ledger v2 after the author's answers. `pearl_eval` discarded; the 60-program stale-input claim is withdrawn (it came from there). Independently confirmed only for gramschmidt (official eval logs). Must-do: stage-1 re-eval, Fig 2 exec-guided re-time; text fixes: Pluto 8→7, reranker 0.88→0.83, offline 0.92/13→0.90/14. Open: gramschmidt scope, Table 2 offline-variant row.
- 2026-11-22 (evening): Submitted the stage-1 re-eval (relay d1d57b51) and the Fig 2 exec-guided re-timing (relay 15e95b0c, 730 schedules). Deriche convention fixed (SOLO = t0 everywhere, 150 programs). New: Table 1 cost-model 0.710 uses non-official deriche times → 0.721 official. gemver fine; gramschmidt costs SOLO ≤1.8% (options a/b/c in ledger A3).
- 2026-12-02: Step 1 complete. Settled: deriche convention (150), gemver/gramschmidt v3 inputs, stage-1 official harness, Fig 2 exec-guided from the expert's own search, Fig 3 stays on the later run, cost-model 0.721, offline-variant row from `tr` (−6.0% / −11%), "about 60 executions", Figs 1/5 on 7 seeds. Next: Step 2 final scoring pass.
- 2026-12-02: Step 2 scripts done (`wrapup/final_pass/`: solo_metrics.py, sources.py, table1_s51.py, fig1–5.py, run_all.sh). `run_all.sh paper` reproduces the submitted paper's numbers exactly (except the documented ones); `run_all.sh final` regenerates all numbers and figures. Fig 3 cost corrected back to ~16 min (summary_per_run.csv had lost 3 XLARGE reruns). Pearl's 17 kernels = the rectangular ones (reproduces 2.47). Next: draft the .tex diff for author review.
- 2026-12-06: Fig 4 regenerated with the published code (notebook cell 0 in paper_figures/fig4_feasibility/Untitled.ipynb, saved as wrapup/final_pass/plot_fig4_published.py); the .py next to it is an older style. Other figures' notebooks match their scripts. Handoff pitfall: published figure code can live in notebooks.
- 2026-12-07: Paper edits applied to SOLO_paper.tex (39 edits; submitted version backed up as wrapup/paper_edits/SOLO_paper.submitted.tex). Step 2 complete. Next: Step 3 public repo.
- 2026-12-09: Step 3 redefined (one core, internal + public repos, AE later). Decisions: private GitHub for both (public after publication), Apache-2.0, pin TiraLib/LOOPer.
- 2026-12-10: Stage 1 made first-class in solo_repo (commit 2c7a2a6). Original stage-1 run = old_experiments_copied/baseline_repro_claudeExp71v33_20260620_154841 (its best_model.pt = checkpoints/stage1; it also produced the 3 stage-2 measurement files). Retrained from scratch on A100: same curve (±1e-4), same best epoch/val, different weights; PolyBench 0.842 vs 0.853 (6/150 both; gap = 3mm_XLARGE). End to end (retrained stage 1 + stage 2 s0): perfSet2k 0.9435 / 75 rej (paper seeds 0.928-0.936, partial same-env correction 0.934-0.942); PolyBench 0.959 / 19 rej (paper 1.001-1.040; gap = jacobi2d_LARGE, gesummv L/XL). Relay 6f2dbf95, d3bcd607, f5b4f9cb. collect_candidates convert fixed to the original notebook's 10% rule.
- 2026-12-10: collect_candidates verified on 500 random training programs (relay 8e0d1799): BS5 500/500, expert 487/500; the 13 differ only by schedules with no cached measurement, executed fresh (31). The temp expert file = top 5 of topScheds_1000000-1136591 re-timed via the shared TiraStore cache; not needed.
- 2026-12-10: Data release built (/workspace/solo_data; archives /workspace/solo-data-core.tar.gz 206 MB, solo-data-sources.tar.gz 96 MB). Public dry run (make_public + unpack archives): md5 all OK, 5/5 tests, pipeline CPU inference runs. Next: push to the two private GitHub repos + attach archives to a release.
- 2026-12-10: Naming/docs/relay/self-containment pass (solo_repo commit above): paper names throughout (AST-verified), module docstrings, docs/GLOSSARY.md, generic relay (tested end to end), no personal paths in core; data archives rebuilt with new names; /workspace/solo_public regenerated. Found: decoder length norm (5+|y|)/6 vs |y| in paper/training (documented, not changed); my earlier §5 numbering was off by one (fixed in repo; CAMERA_READY_CHANGES.md labels still use it).
- 2026-12-10: Table 2 / §5.7 / second machine folded into results/ (commit above); paper/ablations.py; 25 new tested numbers. Found: reranker +3% uses legacy metric (invalid-only: -2.3..-5.6%); reranker 0.83 and offline variant 0.90 use old harness + expert without t0 fallback (0.81 / 0.87 with it); round 2 base approximated. Pending author decision.
- 2026-12-10: reranker / offline variant PolyBench picks re-timed under the official harness: paper 0.83 -> 0.86, 0.90 -> 0.89 (14); repo commit 8542e0b; public repo regenerated.
- 2026-12-10: §5.7 PolyBench done properly on 150 programs with camera-ready inputs: offline variant 0.90 / 12 (paper), reranker 0.87 / 26 (paper; B2 scorer rebuilt, validated 300/300). Repo + public regenerated.
- 2026-12-10: Final pre-push pass: both repos clean (one author, trailers, no file > 9 MB, no junk); public export now sanitizes machine paths in results/ comments and checkpoint configs (weights and numbers unchanged); fresh clones of both pass tests, paper numbers + figures, quick start; public repo == export of the internal clone. Ready to push.

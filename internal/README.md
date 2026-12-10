# internal/ (lab only; excluded from the public export)

| Path | What | Notes |
|---|---|---|
| `registry/paper_numbers.yaml` | every paper number -> run folders, results file, script, metric | start here to trace or reproduce a number |
| `wrapup/` | the Dec-2026 numbers audit: `NUMBERS_LEDGER.md` (evidence per number), `CAMERA_READY_CHANGES.md` (what changed in the paper and why), `WRAPUP_MASTER_PLAN.md`, and the audit scripts (`final_pass/`, `fig2_expertrun/`, `rebuild_repr/`, `frontier_v3/`) | the audit scripts read the research workspace directly; the public versions are `paper/` + `results/` |
| `make_data_release.py` | builds the data release (`data_root`, lab copy `/workspace/solo_data`) from the research workspace, and with `--archive` the two upload archives (`solo-data-core.tar.gz`, `solo-data-sources.tar.gz`) | MANIFEST.tsv maps release names to original names + md5 |
| `export_results.py` | rebuilds `results/` from the research workspace | rerun only if the underlying evaluations change |
| `relay/` | Slurm evaluation relay: agents in the GPU container submit performance / feasibility evaluations to a runner on the login node (`AGENT_GUIDE.md`) | the runner must be started by a human on the login node |
| `looper_timing/` | LOOPer instrumentation (per-step search logging, top-k execution) and the timing campaigns behind Fig 3 / the cost-model curve | C++ changes live in the Tiramisu tree (see its README); rebuild with `rebuild_autoscheduler.sh` |
| `autoencoders/` | training code for the computation and program autoencoders (the representation's encoder; checkpoint in `checkpoints/autoencoder/`) | pretrained on 1.5M synthetic programs |
| `frontier/` | the SOLO@M / decode-width campaign tooling (`run_campaign.py`, `check_integrity.py`) | data now in `results/frontier/` |
| `extract_top_schedules.py` | builds expert schedule lists (`topScheds_*.json`) from LOOPer exploration zips: 10% window, LOOPer rank, comp-level name mapping, autoUnrollLevel/autoSkewFactors | the expert definition lives here |

## Research workspace (not copied; 13 GB): `/workspace/verbose-enigma`
| Where | What |
|---|---|
| `Arch1-SemTokens/experiments/foldin_l1_s0..s6` | the paper's final models (copied to `checkpoints/stage2/`) and their evaluations |
| `Arch1-SemTokens/experiments/scaling_frontier_l1_s*` | SOLO@M decodes at 13 widths (in `results/frontier/`) |
| `Arch1-SemTokens/ablation_experiments/` | Table 2 ablations (`ablation_results_invalid_only.md`, `ablation_internal_notes.md`) |
| `Arch1-SemTokens/experiments/{calib_*,iter_calib*,onepass_*,mt_*,rw_stage1*,dpo_*,ctrl_*,relabel_*}` | the development history of stage 2 (calibration variants, multi-target, reward-weighted, DPO, signal controls) |
| `Arch1-SemTokens/old_experiments_copied/` | earlier routes: offline-only (`ablation_offline_only`), reranker, self-improvement rounds, offline-variant candidates |
| `Arch1-SemTokens/experimentations_report.md`, `EXPERIMENT_LOG.md`, `WRITEUP.md` | narrative history, including negative results |
| `/workspace/final_writeups/PROJECT_HISTORY_AND_FINDINGS.md` | project history and milestone table (offline route -> on-policy -> single pass) |
| `data/` | all datasets (38 GB): LOOPerSet splits, expert lists, stage-2 measurements, PolyBench sources and annotations |
| `looper_timing/results_full`, `results_official` | instrumented LOOPer campaigns (raw) |
| `general_utils/` | relay and helpers |

# internal/ (lab only; excluded from the public export)

| Path | What | Notes |
|---|---|---|
| `registry/paper_numbers.yaml` | every paper number -> run folders, results file, script, metric | start here to trace or reproduce a number |
| `wrapup/` | the Dec-2026 numbers audit: `NUMBERS_LEDGER.md` (evidence per number), `CAMERA_READY_CHANGES.md` (what changed in the paper and why), `WRAPUP_MASTER_PLAN.md`, and the audit scripts (`final_pass/`, `fig2_expertrun/`, `rebuild_repr/`, `frontier_v3/`) | the audit scripts read the research workspace directly; the public versions are `paper/` + `results/` |
| `make_data_release.py` | builds the data release (`data_root`, i.e. `solo-data/`) from the research workspace, and with `--archive` the two upload archives (`solo-data-core.tar.gz`, `solo-data-sources.tar.gz`) | MANIFEST.tsv maps release names to original names + md5 |
| `export_ablation_results.py` | rebuilds `results/synthetic_heldout/`, `results/polybench_old_harness/` (Table 2, §5.7) from the research workspace | rerun only if those evaluations change |
| `export_results.py` | rebuilds `results/` from the research workspace | rerun only if the underlying evaluations change |
| `relay/` | Slurm evaluation relay: agents in the GPU container submit performance / feasibility evaluations to a runner on the login node (`AGENT_GUIDE.md`) | the runner must be started by a human on the login node |
| `looper_timing/` | LOOPer instrumentation (per-step search logging, top-k execution) and the timing campaigns behind Fig 3 / the cost-model curve | C++ changes live in the Tiramisu tree (see its README); rebuild with `rebuild_autoscheduler.sh` |
| `autoencoders/` | training code for the computation and program autoencoders (the representation's encoder; checkpoint in `checkpoints/autoencoder/`) | pretrained on 1.5M synthetic programs |
| `frontier/` | the SOLO@M / decode-width campaign tooling (`run_campaign.py`, `check_integrity.py`) | data now in `results/frontier/` |
| `extract_top_schedules.py` | builds expert schedule lists (`topScheds_*.json`) from LOOPer exploration zips: 10% window, LOOPer rank, comp-level name mapping, autoUnrollLevel/autoSkewFactors | the expert definition lives here |

## The research workspace (not part of this repo)
The project was developed in a container whose `/workspace` held the folders below; the scripts in `internal/`
(registry, audit, LOOPer timing, frontier, `export_results.py`, `make_data_release.py`) were run there and keep those
absolute paths, as records of what was run. Personal paths in them (`/scratch/mm12191/...`, `/home/mm12191/...`) were
the author's cluster directories and will not exist for you. To rerun such a script, unpack the research archive (if
you were given one) so that its folders sit under one root, and point the script's `/workspace/...` paths there.
Everything outside `internal/` needs none of this: only the data release.

| Folder under `/workspace` | What |
|---|---|
| `verbose-enigma/Arch1-SemTokens/experiments/` (`E` in the registry) | every run: `foldin_l1_s0..s6` = the paper's models (`checkpoints/stage2/`) and their evaluations; `scaling_frontier_l1_s*` = SOLO@M decodes (`results/frontier/`); `wrapup_*` = the Dec-2026 camera-ready re-evaluations; `{calib_*,iter_calib*,onepass_*,mt_*,rw_stage1*,dpo_*,ctrl_*,relabel_*}` = the development history of stage 2 |
| `verbose-enigma/Arch1-SemTokens/ablation_experiments/` | Table 2 ablations (`ablation_results_invalid_only.md`, `ablation_internal_notes.md`) |
| `verbose-enigma/Arch1-SemTokens/old_experiments_copied/` | the stage-1 run (`baseline_repro_claudeExp71v33_20260620_154841`), offline-only route (`ablation_offline_only`, incl. the offline variant `tr_s0..s2`), reranker, self-improvement rounds |
| `verbose-enigma/Arch1-SemTokens/{experimentations_report,EXPERIMENT_LOG,WRITEUP}.md` | narrative history, including negative results |
| `verbose-enigma/data/` | all datasets (38 GB): LOOPerSet exploration zips, expert lists, stage-2 measurements, PolyBench sources and annotations (the data release is the subset SOLO reads; `MANIFEST.tsv` maps names) |
| `verbose-enigma/looper_timing/`, `looper_timing/` | instrumented LOOPer campaigns (Fig 3, cost-model numbers) |
| `verbose-enigma/general_utils/slurm_eval_relay/` | the relay as it ran during the project (`internal/relay/` is its cleaned-up version) |
| `wrapup/` | the Dec-2026 audit workspace (scripts copied to `internal/wrapup/`) |
| `paper_figures/`, `new_experiment_writeups/`, `final_writeups/` | figure sources, experiment write-ups (e.g. the second-machine report), project history |

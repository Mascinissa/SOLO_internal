# Glossary: the paper's terms and their names in the code

Code, configs and pipeline steps use the paper's names (§ = section of the paper). The exceptions are the JSON keys
inside the data files and the names used during the research (old runs, file names in `MANIFEST.tsv`), listed on
the right so you can recognize them.

| Paper (§) | Code | Notes / inherited names |
|---|---|---|
| expert, y*(x): LOOPer's execution-guided search (§4.2) | `data.schedules_json`, `expert/*.json` in the data release | `topScheds_*.json` in the research workspace |
| program representation (§4.3) | `solo/representation/`, `representations/*.pkl` | `progRepr_*.pkl` |
| stage 1, behavioral cloning (§4.4) | `solo/train/behavioral_cloning.py`, `configs/stage1_behavioral_cloning.yaml`, `checkpoints/stage1/` | "SFT", `sft_baseline` |
| selection score s(y\|x) = log p / \|y\|^α | `length_exponent` (α) | decoder uses `((5+\|y\|)/6)^α` (docs/PITFALLS.md) |
| measuring the model's own candidates (§4.5) | `solo/train/measure_candidates.py`; data `stage2_measurements` | "on-policy", `BS5`/`BS15`/`BSinit`, `onPolicy_*.json` |
| t0(x), untransformed program; empty schedule ∅ | `untransformed_runtimes`; the empty string `""` | "init", "initial time" |
| anchor target y+(x) | `build_anchor_targets.py`, `anchor_targets.json` | `relabel_runtime_v1.json` |
| legal set L(x) with rewards r(x,y) | `build_legal_set.py`, `legal_set.json` (`"cands"`) | "calib", `calib_v1.json` |
| rejected set R(x) | `build_rejected_set.py`, `legal_and_rejected_sets.json` (`"illegal_cands"`) | "illegal", "hard negatives", `calib_v1_legality_hardSFT.json` |
| stage 2, self-improvement (§4.5) | `solo/train/self_improvement.py`, `configs/stage2_self_improvement.yaml`, `checkpoints/stage2/seed0..6` | runs `foldin_l1_s0..s6` |
| λ_anc, η, λ_rank, λ_leg, β, c, ramp | `anchor_weight`, `anchor_empty_weight`, `rank_weight`, `legality_weight`, `target_exponent`, `opportunity_cap`, `rank_ramp_epochs` | `calib_rank_weight`, `legality_w`, `reward_sharpness`, `opp_cap`, `calib_rank_warmup_epochs` |
| \|L(x)\|, \|R(x)\| caps | `max_legal`, `max_rejected` | `calib_maxc`, `calib_maxi` |
| offline variant (§4.6) | not in this repo (Table 2 row; run folders `tr_s0..s2` in the research workspace) | "target refresh" |
| SOLO@0, single shot | `solo/infer/predict.py` (beam 1), `policies.single_shot` | `BS1` in file names |
| SOLO@M (§4.6): decode 30, legality-check in rank order, time the first M legal, keep the fastest | `solo/infer/ranked.py`, `policies.solo_at_m` | "FilterM", "frontier" |
| synthetic held-out set (2k programs) | eval set `synthetic_heldout` | `perfSet2k` |
| PolyBench (150 programs) | eval set `polybench` | `benchmarks` |
| rejected prediction | `success == false` in a measurement, or the glitch guard (`metrics.usable_time`) | "illegal", "invalid" |

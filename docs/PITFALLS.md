# Pitfalls: things that went wrong, or nearly did

Each item cost real time during the project or the 2026 wrap-up. Read before changing data, scoring or tooling.

## Data and program representation
1. **The Tiramisu build changes the model's input.** The representation reads the annotation field
   `simplified_expression_representation`, which Tiramisu computes at extraction time. A different build orders
   operands differently (jacobi1d: `(a+b)+c` vs `a+(b+c)`), so the same program gets a different input. With the
   wrong build, 10 of 30 PolyBench kernels came out "changed", and the model's speedup moved by up to -6% on one seed.
   Extract annotations with the pinned build (DEPENDENCIES.md), or reuse shipped annotations/representations.
2. **Benchmark sources must match the representation.** gemver and gramschmidt were fixed after the PolyBench inputs
   were built; gramschmidt's computations were also renamed, so the comp-level name mapping went stale and 3 of 5
   sizes failed in every seed ("computation 'nrm_comp' is not in the current tree"). When a benchmark's source
   changes, rebuild its representation AND its name mapping (`solo.representation.build`), and check the
   evaluator's sources (`raw_data_zip_files`) are the same files.
3. **deriche cannot be represented** (its access patterns / scale are unsupported). SOLO deploys the untransformed
   program on its 5 sizes; report over 150 programs, not 145.
4. **Embeddings must be computed in eval mode** (the computation autoencoder has dropout). In train mode they differ by
   up to 0.18 from the shipped ones.

## Scoring
5. **Use `solo/evaluation/metrics.py` and nothing else.** Past bugs all came from duplicated scoring code: `min` vs the
   PolyBench trimmed mean, stale baselines, an inline fallback that differed between figures.
6. **Two fallback rules, used deliberately.** Untimed picks (SOLO@0, cost-model top-1): a rejected pick deploys the
   untransformed program, a slow legal pick counts at its time. Timed policies (SOLO@M, LOOPer top-M, execution-guided):
   keep the untransformed program if every timed candidate is slower. Mixing them changes numbers by several percent.
7. **The expert is a definition, not a run.** It is LOOPer's highest-ranked schedule (within 10% of its best, by
   LOOPer's own timing) that the toolchain can run, re-timed under the official harness, or the untransformed program
   if that is slower. LOOPer's own timings are ~24% optimistic. A *second* run of LOOPer's search does not reproduce
   the expert (timing noise changes its path: only 6/134 programs ended on the same schedule); use the expert's own
   search log (`results/execguided_expert_search.json.gz`) for anything "along the search".
8. **Seeds:** aggregate per seed first, then average; the reported +- is the population std over seeds; win/tie/loss
   counts are per-seed counts averaged, with a +-5% tie band.

## Tooling
9. **Same-second temp-dir collision** in the evaluators: two evaluations of the same experiment directory started in
   the same second shared `performance_dist_tmp_<timestamp>` and silently mixed results. Fixed here (pid suffix); old
   results produced in parallel should be checked.
10. **TiraStore cache** is keyed by program source + schedule. Switching TiraLib/Tiramisu versions or the machine needs
    a new cache DB or `tirastore_source_project` tag, or old timings are silently reused.
11. **CPU vs GPU inference** differ on ~5% of beam-1 picks (GPU uses bf16 autocast; near-ties flip). Compare like with
    like.
12. **Configs and summaries drift.** The paper runs' configs were overwritten after training (recovered from logs);
    a summary CSV had lost three successful long reruns (search time 13 vs 16 min). Keep the raw logs; recompute from
    them.
13. **Figure code may live in notebooks.** The published Fig 4 came from a notebook cell, not the script next to it
    (`paper/plots/fig4.py` is the notebook version).
14. **Container disk:** the research container's `/`, `/tmp` are 16 MB. Write everything under the work filesystem.

## Names and formulas
15. **Length normalization differs between training and decoding.** Stage 2 and the rejected-set builder score a
    candidate as `log p(y|x) / |y|^alpha`, the paper's selection score. The beam search (`solo/infer/predict.py`,
    `ranked.py`) normalizes with `((5 + |y|) / 6)^alpha` (the GNMT form), same alpha = 0.6. Both rank short and long
    schedules similarly but not identically; all paper results were produced this way. Changing either side can change
    the predictions (most for wide beams, e.g. SOLO@M), so treat it as part of the method.
16. **Inherited names live on in data files and old runs.** Code and configs use the paper's names
    (docs/GLOSSARY.md), but the JSON keys inside the data files keep their original names (`expert_top5`, `BS5_predictions`,
    `cands`, `illegal_cands`, `top_schedules_per_program`), and the research workspace's runs use the old evaluation
    set names: `benchmarks` = `polybench`, `perfSet2k` = `synthetic_heldout` (e.g. `eval_predictions_benchmarks_BS1.json`).
    `BS<k>` in a file name is the beam size: `BS1` = SOLO@0, `BS30` = the SOLO@M decode width.

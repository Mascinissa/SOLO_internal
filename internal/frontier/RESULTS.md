# Deployment-Policy & Compiler-Budget Frontier — Experiment Report

**What this is.** A measurement campaign on our final single-shot schedule-prediction model that quantifies,
*offline*, how different **deployment policies** trade **executed speedup** against **compiler/execution
budget** on Polybench. The single-shot model emits one schedule per program (beam‑1, greedy). But its beam
already *contains* schedules much faster than the one it emits first — so if a deployment can afford to
compile and/or run a few candidates per program, how much faster does it get, and what is the smartest way
to spend that budget? This document answers that with names, curves, and cost accounting you can lift
directly into the paper.

This report is self-contained: every number is in the tables below. All results are **5-seed** means
(model seeds s0–s4) ± population standard deviation, on all **145** Polybench programs, measured with the
**official PolyBench-OMP harness** and its timing statistic, under the project's official **fallback-on-
invalid-only** convention (see §2).

---

## 0. TL;DR / headline numbers

- **The selection gap is large.** Single-shot (greedy) executed geomean vs. the LOOPer expert is
  **1.006×** (parity); executing the fastest of the model's top‑30 beams (our ceiling, **Oracle‑30**)
  reaches **1.231×**. The model *generates* schedules ~22 points better than it *selects* single-shot. The
  bottleneck is selection, not generation.
- **Recommended deployment methodology: "FilterM" = generate → legality-filter → execute top‑M legal →
  return fastest.** Executions (timed runs) are the expensive resource; legality checks (compiles) are
  cheap and let you avoid wasting an execution on an illegal schedule.
- **Steep, cheap early gains.** ~**4 executions** already gets you to **~1.11×** (+11% over the expert);
  the elbow of the curve is at **3–5 executions**. Reaching the Oracle‑30 ceiling (1.23×) needs ~**20
  executions** — 4× more budget for the last ~+0.12.
- **Two independent dials.** For FilterM, **decode width W controls the illegal rate** (wider = fewer
  illegals, and decoding is nearly free) while **the number of executions M controls the geomean**. Treat
  them separately: decode wide, execute few.
- **Don't widen the beam for single-shot.** The top‑1 of a wide beam executes *worse* than greedy and
  drops **below the expert** (~0.98–0.99× vs 1.006×). For a 1‑shot deployment, use greedy — optionally
  with a legality fallback ("SafeGreedy"), which improves on greedy (1.006→**1.035×**) while cutting
  illegals from ~22 to ~3.

---

## 1. Motivation: the selection gap

Our deployed model is a single-shot predictor: for a program it runs beam search and emits the top‑1
schedule (greedy). We already knew from oracle diagnostics that the model's *beam* contains schedules
faster than its top‑1 pick — i.e., the deficit relative to an autotuner is largely a **selection** problem.

This experiment makes that precise and turns it into a **deployment recipe**: if at deployment time we are
allowed a budget of compilations and/or executions per program, which policy converts the model's
generative headroom into executed speedup most efficiently, and what does each policy cost?

---

## 2. Experimental setup

**Model.** The final decoupled single-pass model (the "winning recipe": SFT → one fine-tune with anchor +
legal-only ranking calibration + decoupled legality term). We use **5 independently-seeded** copies of the
model (seeds s0–s4) and report the **mean ± population standard deviation** across the five. (Polybench is
high-variance, so treat the ± as a sense of spread, not a tight confidence interval.)

**Benchmark.** **Polybench**, all **145 programs** (held-out; never used to train or select the recipe),
measured with the **official PolyBench-OMP harness**.

**The metric.** For a program, let `t0` be the initial (un-transformed / do-nothing) execution time, `t*`
the LOOPer **expert** schedule's time, and `t_pred` the executed time of the schedule the policy deploys.
Every measured time is the harness's **representative time**: the official PolyBench statistic — take the
canonical 5 timed runs, drop the min and max, and average the middle three (a trimmed mean; falls back to
the min when fewer than 3 runs exist). The headline metric is the **executed geometric-mean speedup vs.
the expert, with fallback on invalid only**:

- If the deployed schedule is **illegal** (the compiler rejects it), it is scored at the initial time
  (`t_pred := t0`): legality is caught at compile time for free, so a real deployment keeps the original
  program.
- A **legal-but-slower-than-initial** pick counts at its **measured (slower) time** — no safety net.
  Detecting slowness requires executing, which a blind deployment doesn't do; clipping such picks at `t0`
  would grant every compared system a free oracle run and mask the true cost of mispicks. (The legacy
  clipped variant — fallback on invalid **or slower** — is available via `scaling_analyze_official.py
  --fallback invalid-or-slower`; the pre-switch report is `RESULTS.md.invSlower.bak`.)
- Per-program speedup = `t* / t_pred`; the reported number is the **geometric mean** across the 145
  programs. `> 1.0` means we beat the expert on average.

We co-report:
- **Illegal count** = number of programs for which the policy found **no legal schedule at all** within its
  budget (these are the fallback-to-`t0` programs; labeled "Failed/Illegal (No Fallback)" elsewhere).
- **Speedup vs. initial** (`t0 / t_pred`, geomean) — the *absolute* speedup over the un-transformed
  program, for context.

A small measurement-glitch guard (used throughout) discards any candidate whose representative speedup vs.
initial exceeds 500× or whose time is 0 — these are timing artifacts, not real schedules.

**The measurement campaign.** For each of the 5 model seeds we decoded the model at **13 beam widths**
`B ∈ {1, 2, 3, 4, 5, 6, 7, 8, 10, 15, 20, 25, 30}` and compiled + executed **every** candidate of every
decode. We decoded each beam width **independently** (beam search at different widths does not simply nest).
For each `(program, beam width, rank)` we recorded: the schedule string, its **rank**, the model's
**selection score** (the length-normalized sequence log-probability that beam search ranks by), its
**legality** (does it compile?), and its **execution time**; and per program the initial time and the
expert schedule + time. This one campaign lets us simulate every deployment policy below offline.

**Validation.** (i) The campaign's greedy single-shot number reproduces the model's known single-shot
Polybench result — the deployed-model report gives **1.005×/22.4** under this convention on the same
harness, matching the campaign's greedy point to within ~0.001 (per-seed illegal counts match exactly).
(ii) We re-decoded 20 programs and confirmed the recorded ranks/scores are deterministic and that sorting
by the recorded score reproduces the beam order. (iii) Consistency checks across the derived curves hold
exactly (e.g., "best of all 30 candidates" computed two different ways agree). (iv) Every `(seed, beam)`
cell was checked for measurement integrity — see §8.

---

## 3. Cost model: two currencies

The experiment separates two very different costs:

- **Legality check = one compilation.** Tells you whether a schedule is legal. **Cheap.** Crucially, an
  **illegal** schedule is detected *here* and **never reaches execution** — it only costs a compile.
- **Execution = one timed run** (the harness takes the canonical 5 repetitions and reduces them to a
  representative time). **Expensive.** Only **legal** schedules are executed.

So the natural budget axis is **number of executions (runs)**. Legality checks are a secondary, much
cheaper budget. A good policy spends executions only on candidates that can actually pay off (legal ones),
using cheap compiles to filter.

---

## 4. Deployment policies (names & definitions)

We use these names consistently (single-shot policies spend ≈1 execution; multi-execution policies spend a
budget of runs):

**Single-shot (≈1 execution):**
- **Greedy** — beam‑1 greedy decode; deploy the top‑1 schedule. This is the currently deployed model.
- **SafeGreedy** — deploy greedy **if it is legal**; otherwise fall back to the first legal candidate of a
  wider (width‑B) decode. "Greedy with a legality safety net."
- **FirstLegal** — decode width B and deploy the **first legal** candidate in rank order (ignores whether
  greedy specifically was legal). A pure legality-recovery policy.

**Multi-execution (budget = M executions):**
- **FilterM** *(legality-filtered best-of-M)* — decode a candidate list, legality-check candidates in rank
  order (cheap), **execute the top-M legal** ones (expensive), and deploy the **fastest**. *This is the
  recommended methodology.*
- **BlindBestK** — execute the **top-K candidates** of one decode with **no** legality pre-filter, deploy
  the fastest. The naive baseline (it wastes budget on illegal candidates).

**Diagnostics / reference:**
- **WideTop1** — deploy the **top‑1 of a width‑B beam**. Used to show that widening the beam *hurts* the
  single-shot pick.
- **BeamRunAll** — decode width B, execute **all legal** candidates, deploy the fastest. This is exactly
  FilterM with M chosen implicitly by the decode width (runs ≈ the number of legal candidates ≈ 0.7·B), so
  we use it interchangeably with FilterM for the width-indexed frontier.
- **Oracle‑30** — the best achievable by executing **all** of the model's top‑30 candidates and taking the
  fastest legal one. Our empirical **ceiling** (1.231×). (We only decoded up to width 30; the true
  best-of-∞ is at least this and unknown — hence "Oracle‑30", not "Oracle‑∞".)

*Note on the fallback convention for measured policies:* under fallback-on-invalid-only, a multi-execution
policy is scored at the time of the fastest legal candidate it executed, even if that is slower than `t0`.
In practice this is nearly irrelevant for M ≥ 2: the best of several legal candidates is almost never
slower than the initial program (the frontier moves by ≲0.01 vs. the clipped convention from ~2 executions
up); the convention mainly affects the single-shot anchors.

---

## 5. Two ways to index the budget ("flavors")

Two natural but distinct ways to parameterize "how much we spend"; we report both, because they anchor
differently and each answers a different question.

- **Flavor 2 — budget = decode width B (independent decodes).** For each B we take the model's *own* beam‑B
  decode and apply a policy to it. The B=1 point is exactly greedy single-shot, so these curves **anchor at
  the true deployed model (1.006×)**. This is the deployment-realistic view ("decode B candidates, then
  act"). *We treat Flavor 2 as primary.*
- **Flavor 1 — one rich decode, execute deeper.** Decode once at width 30, then simulate executing the
  top‑K (or first‑M-legal) of that single ranked list. The K=1 point is the beam‑30 *rank‑0* schedule,
  **not** greedy — see §6.2. Useful as an "amortize one wide decode" view.

**Why the two anchors differ (important for reading the tables).** The greedy top‑1 (beam‑1) and the
rank‑0 of a wide beam are *different schedules* for ~45% of programs: beam search at width 30 finds
sequences with a higher length-normalized model score than the greedy path, and — as §6.2 shows — those
higher-scored schedules execute *worse*. The greedy schedule is still *present somewhere* in the beam‑30
list for the large majority of programs (just not at rank 0). So Flavor‑1 curves start low (beam‑30 rank‑0 =
**0.988×**) and climb; Flavor‑2 curves start at greedy (**1.006×**).

---

## 6. Results

### 6.1 The selection gap and the Oracle‑30 ceiling

| policy | executed geomean vs expert | illegal / 145 |
|---|---|---|
| Greedy (single-shot, deployed) | **1.006×** | 22.4 |
| Oracle‑30 (fastest of all 30 beams) | **1.231×** | 3.4 |

The model's top‑30 beams contain, per program, schedules that in aggregate beat the expert by **~23%**,
versus parity for the single-shot pick. Closing this gap is what the multi-execution policies below do.

### 6.2 Single-shot: greedy is the best top‑1 (the WideTop1 negative result)

Deploying the **top‑1 of a width‑B beam** (WideTop1), as a function of B:

| B | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 | 10 | 15 | 20 | 25 | 30 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| geomean | **1.006** | 0.991 | 0.986 | 0.982 | 0.983 | 0.985 | 0.986 | 0.983 | 0.984 | 0.985 | 0.985 | 0.987 | 0.988 |
| illegal | 22.4 | 18.6 | 15.4 | 13.8 | 13.8 | 13.8 | 13.6 | 13.6 | 13.6 | 13.6 | 13.6 | 13.6 | 13.6 |

The top‑1 of any wider beam executes **below greedy and below the expert** (~0.98–0.99× vs 1.006×).
Mechanism: beam search maximizes the model's **length-normalized score**, which is imperfectly correlated
with runtime — the model's genuine argmax is a (usually shorter) schedule that scores higher but runs
slower than the myopic greedy path. **Takeaway: for single-shot, use greedy; do not widen the beam.**

Note this is a *single-shot* phenomenon; it does **not** carry over to multi-execution policies (§6.7),
because those take the fastest of several candidates and are unaffected by the top‑1 being slow.

### 6.3 Single-shot policies compared (≈1 execution)

All three cost ≈1 execution; they differ in how they handle greedy's illegal cases. Values below are at a
wide decode (B=30); SafeGreedy plateaus at ≈1.035–1.036 from B≈6 up.

| policy (wide decode) | geomean | illegal | note |
|---|---|---|---|
| Greedy | 1.0061 | 22.4 | deployed model |
| **SafeGreedy** (greedy, else first legal of a wide decode) | **1.0345** | **3.4** | Pareto-dominates greedy |
| FirstLegal (first legal of a wide decode) | 1.0159 | 3.4 | recovers legality; between greedy and SafeGreedy |

- **SafeGreedy** keeps greedy for the ~123 programs where greedy is legal, and only for the ~22 illegal-
  greedy programs falls back to the first legal candidate of a wider decode. Result: **strictly better than
  greedy on both axes** — geomean 1.006→**1.035** and illegals **22→3** — at essentially one execution
  (plus a couple of cheap compiles for the illegal fraction). The recovered programs (which greedy scores
  at the fallback 1.0) contribute genuine speedup.
- **FirstLegal** ignores greedy and always deploys the first legal candidate of the width‑B decode. It also
  drives illegals to ~3 and lands at **1.016** — above greedy but clearly below SafeGreedy, because on the
  legal majority it deploys the (worse) wide-beam top‑1 instead of greedy. At narrow widths (B=2–3) it even
  dips just below the expert (~0.996–0.999).

**If you can afford exactly one execution, deploy SafeGreedy.**

### 6.4 The headline frontier: executed geomean vs. number of executions

This is the money curve — **FilterM / BeamRunAll**: decode, legality-filter, execute the legal candidates,
take the fastest. The x-axis is **mean actual executions (runs)** per program (the expensive budget);
"compiles" is the mean legality checks per program.

| decode B | mean **runs** | mean **compiles** | geomean vs expert (±sd) | illegal | speedup vs initial |
|---|---|---|---|---|---|
| 1 | 0.85 | 1.0 | 1.0061 ± 0.007 | 22.4 | 2.12× |
| 2 | 1.66 | 2.0 | 1.0368 ± 0.032 | 15.8 | 2.19× |
| 3 | 2.47 | 3.0 | 1.0628 ± 0.023 | 12.4 | 2.24× |
| 4 | 3.26 | 4.0 | 1.0944 ± 0.016 | 8.8 | 2.31× |
| 5 | 4.04 | 5.0 | 1.1104 ± 0.018 | 8.0 | 2.34× |
| 6 | 4.79 | 6.0 | 1.1243 ± 0.018 | 7.4 | 2.37× |
| 7 | 5.52 | 7.0 | 1.1312 ± 0.022 | 6.8 | 2.38× |
| 8 | 6.22 | 8.0 | 1.1405 ± 0.025 | 6.4 | 2.40× |
| 10 | 7.65 | 10.0 | 1.1621 ± 0.031 | 5.4 | 2.45× |
| 15 | 11.08 | 15.0 | 1.1977 ± 0.026 | 4.8 | 2.53× |
| 20 | 14.45 | 20.0 | 1.2098 ± 0.026 | 4.0 | 2.55× |
| 25 | 17.66 | 25.0 | 1.2250 ± 0.026 | 4.0 | 2.58× |
| 30 | 20.74 | 30.0 | 1.2312 ± 0.025 | 3.4 | 2.60× |

Read the *runs* column as the true budget: to reach best-of-B you compile all B candidates but only **run
the legal ones** (≈0.67–0.85·B; the legal fraction falls with depth as the deep beam gets more illegal).

**Marginal return per execution:**
- **~1–4 runs: steep** (~0.02–0.03 geomean per run) — you climb from ~1.01 to **1.11** (+11% over expert)
  by ~4 executions.
- **~4–8 runs: moderate** — 1.11 → 1.14.
- **~8–20 runs: shallow** (~0.007 per run) — 1.16 → 1.23, approaching Oracle‑30 with diminishing returns.

**The elbow is at ~3–5 executions.** A tight budget captures most of the win; the last ~+0.12 to the
ceiling costs 4× more executions. Illegals fall monotonically with budget (22→3), hitting the ~3–4 floor
by ~20.

### 6.5 FilterM dominates BlindBestK (legality filtering pays)

Same one wide decode; **FilterM** executes the first **M legal** candidates, **BlindBestK** executes the top
**K candidates** regardless of legality. At **matched execution budget**:

| budget | BlindBestK (blind top-K) | **FilterM (top-M legal)** |
|---|---|---|
| 5 executions | 1.1005 / **8.2** illegal | **1.1290 / 3.4** illegal |
| 10 executions | 1.1534 / **6.0** illegal | **1.1699 / 3.4** illegal |

FilterM wins on **both** axes for the same number of runs: it never spends an execution on an illegal
candidate, and by filtering it reaches legal candidates deeper in the list (so far fewer programs end up
with no legal pick). **Legality filtering is a free lunch: cheap compiles convert wasted executions into
useful ones.**

### 6.6 Cost accounting (runs vs. compiles), and the cheap legality-recovery end

Mean per-program cost of the two extreme policies at each budget:

| B | best-of-B geomean / ill | best-of-B **runs** | best-of-B **compiles** | FirstLegal geomean / ill | FirstLegal **runs** | FirstLegal **compiles** |
|---|---|---|---|---|---|---|
| 1 | 1.0061 / 22.4 | 0.85 | 1.0 | 1.0061 / 22.4 | 0.85 | 1.0 |
| 3 | 1.0628 / 12.4 | 2.47 | 3.0 | 0.9961 / 12.4 | 0.91 | 1.19 |
| 5 | 1.1104 / 8.0 | 4.04 | 5.0 | 1.0073 / 8.0 | 0.94 | 1.30 |
| 10 | 1.1621 / 5.4 | 7.65 | 10.0 | 1.0130 / 5.4 | 0.96 | 1.53 |
| 20 | 1.2098 / 4.0 | 14.45 | 20.0 | 1.0132 / 4.0 | 0.97 | 1.89 |
| 30 | 1.2312 / 3.4 | 20.74 | 30.0 | 1.0159 / 3.4 | 0.98 | 2.16 |

- **best-of-B** (capture the selection headroom): compiles = B, runs ≈ 0.67–0.85·B, geomean up to 1.23.
- **FirstLegal** (cheap legality recovery): **~1 run + ≤~2 compiles even at B=30** — most programs hit a
  legal candidate within the first ~2 ranks — and it drives illegals 22→3 while holding geomean ~1.01–1.02.

So the two ends of the design space are: *spend ~1 run to fix legality* (FirstLegal / SafeGreedy) vs.
*spend several runs to chase speed* (FilterM). The expensive currency (runs) is what buys geomean.

### 6.7 Decode width (W) vs. execution budget (M): two independent dials

For **FilterM** the candidate pool comes from a width‑W decode and we execute the first **M legal**. We
swept both. The clean result: **W controls the illegal rate; M controls the geomean; they are largely
independent.**

**FilterM executed geomean vs. expert** — rows = M (executions), columns = W (decode width):

```
      W2     W3     W4     W5     W6     W7     W8     W10    W15    W20    W25    W30
M=1  0.9987 0.9961 1.0025 1.0073 1.0132 1.0126 1.0106 1.0130 1.0136 1.0132 1.0159 1.0159
M=2  1.0368 1.0428 1.0635 1.0673 1.0706 1.0689 1.0665 1.0696 1.0749 1.0755 1.0786 1.0778
M=3    --   1.0628 1.0815 1.0883 1.0898 1.0890 1.0901 1.0898 1.0956 1.0967 1.0979 1.0972
M=4    --     --   1.0944 1.0970 1.1005 1.1004 1.1042 1.1071 1.1155 1.1132 1.1164 1.1139
M=5    --     --     --   1.1104 1.1111 1.1109 1.1143 1.1201 1.1288 1.1264 1.1300 1.1290
M=6    --     --     --     --   1.1243 1.1246 1.1254 1.1322 1.1408 1.1392 1.1402 1.1401
M=7    --     --     --     --     --   1.1312 1.1359 1.1419 1.1497 1.1482 1.1480 1.1478
M=8    --     --     --     --     --     --   1.1405 1.1496 1.1614 1.1619 1.1615 1.1604
M=10   --     --     --     --     --     --     --   1.1621 1.1759 1.1708 1.1739 1.1699
```

**FilterM illegal count** — rows = M, columns = W (**the row is identical for every M**):

```
      W2   W3   W4   W5   W6   W7   W8   W10  W15  W20  W25  W30
      15.8 12.4  8.8  8.0  7.4  6.8  6.4  5.4  4.8  4.0  4.0  3.4
```

How to read this:
1. **Illegals depend on W only, not M.** A program is illegal under FilterM iff its width‑W decode contains
   *no* legal candidate at all — executing more of them (larger M) can't help. Wider W → more candidates →
   fewer such programs (15.8 at W=2 down to 4.0 at W≥20, 3.4 at W=30).
2. **Geomean is set by M and is nearly flat in W** (variation ≤ ~0.01–0.02 within a row, mostly inside the
   ±0.02–0.03 seed noise). Widening the decode barely changes the achievable speedup at a fixed number of
   executions — *provided W is wide enough to supply M legal candidates* (a too-narrow W simply runs out of
   legal candidates and can't reach large M).
3. **The "narrow beam gives better schedules" effect (from §6.2) does not materially help best-of-M here.**
   Every row is flat-to-*increasing* in W (wider is equal-or-slightly-better; the peak of each row sits at
   wide W ≈ 15–25), so there is no narrow-W sweet spot. This is expected: best-of-M takes the fastest
   candidate regardless of its rank, so the WideTop1 problem does not hurt it — decode wide.

**Practical consequence.** Because decoding is cheap (GPU inference; you only pay for executions), **decode
wide** (W≈30) to minimize illegals, and choose **M** to hit your speed/budget point. Wide W costs ~nothing
and buys the low illegal rate; M buys the geomean.

---

## 7. Recommended deployment methodology (for the paper)

**Headline: FilterM — "generate → legality-filter → execute top‑M legal → return fastest."** Frame the
model as a **candidate generator** and deployment as a **selection problem solved with a small,
legality-aware execution budget**:

1. **Generate** a ranked candidate list with one (wide) beam decode — cheap (inference only).
2. **Legality-filter by compilation** — compile candidates in rank order; discard illegal ones. Cheap, and
   an illegal candidate never consumes an execution.
3. **Execute the top‑M legal candidates** — the expensive step, `M` = your budget — and deploy the fastest.

Why this is the right headline:
- It **converts the model's generative headroom into executed speedup** (single-shot ~1.01 → up to 1.23),
  which is the paper's core selection-gap story.
- It **spends the expensive budget only on legal candidates**, so it **dominates blind best-of-K** at
  matched executions (§6.5).
- It exposes **two clean, separable knobs**: **W (decode width) → illegal rate** (wide is nearly free), and
  **M (executions) → geomean** (§6.7).
- It **degrades gracefully to single-shot**: at M≈1, use **SafeGreedy** (greedy with a legality fallback) —
  which improves on greedy (1.006→1.035×) with ~7× fewer illegals.

**Suggested "money" figure:** executed geomean vs. **number of executions M**, with the single-shot point
(SafeGreedy/Greedy) and the **Oracle‑30** ceiling marked; annotate the elbow at ~4 executions (~1.11×) and
the diminishing tail to ~1.23× at ~20 executions. A second panel (or twin axis) can show the illegal count
falling 22→3 with decode width W to make the knob-separation explicit.

**Contrasts worth stating in the paper:**
- **FilterM ≻ BlindBestK** — legality-filter before executing; don't waste runs on illegal candidates.
- **Greedy ≻ WideTop1** — for single-shot, don't widen the beam (its argmax executes worse than greedy,
  below the expert).
- **SafeGreedy ≻ Greedy** — a legality safety net that *improves* geomean at ~1 execution.

---

## 8. Caveats & limitations

- **5 seeds, population std.** Polybench is high-variance; the ± is a spread over five model seeds, not a
  tight CI. Small geomean differences (≲0.02) between neighboring policies/points are within noise. The
  five seeds are close at single-shot (greedy 0.994–1.016×), with no dramatic outlier; the wider bands at
  small M (best-of-B ±0.02–0.03) come from a few high-variance kernels, not one bad seed.
- **Fallback convention.** All numbers use **fallback on invalid only** (legal-but-slower picks count at
  their measured time). This is the stricter convention for single-shot policies (greedy would read 1.031
  under the legacy invalid-or-slower clipping); multi-execution points move by ≲0.01 from ~2 executions
  up. The legacy view is reproducible via `--fallback invalid-or-slower` (previous report:
  `RESULTS.md.invSlower.bak`).
- **Oracle‑30, not Oracle‑∞.** Our ceiling is best-of-30 (1.231×) because we only decoded to width 30. The
  true ceiling is at least this and unknown; we have not measured how much headroom remains beyond 30.
- **Polybench only.** These curves are for the 145 held-out Polybench programs. The larger dev set
  (perfSet2k) would give tighter statistics but was out of scope for this campaign.
- **Compile ≠ zero cost.** We treat legality checks as "cheap" relative to timed runs, and report both
  counts, but a deployment with an unusually expensive compiler should weigh the *compiles* column too
  (FilterM compiles ≈ M/legal-fraction ≈ 1.4·M to run M legal candidates).
- **Measurement-integrity check.** The executed evaluation is distributed across many worker jobs; we
  verified for **every** `(seed, beam)` cell that the schedules in the results correspond exactly to the
  decoded predictions (no cross-contamination between concurrent evaluations). Cells that failed this check
  were re-measured before the numbers above were computed.
- **Determinism.** Decodes are deterministic given a seed; the campaign's greedy top‑1 matches the deployed
  single-shot evaluation to within seed noise (a single program's greedy top‑1 can differ from a different
  batching due to bf16 numerics; this does not affect the aggregate).

---

## 9. Appendix — full data tables (5-seed mean; ± = population std)

### 9.1 Flavor 2 (budget = decode width B), all policies

**BeamRunAll / FilterM (decode B, execute all legal, take fastest):**

| B | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 | 10 | 15 | 20 | 25 | 30 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| geomean | 1.0061 | 1.0368 | 1.0628 | 1.0944 | 1.1104 | 1.1243 | 1.1312 | 1.1405 | 1.1621 | 1.1977 | 1.2098 | 1.2250 | 1.2312 |
| ±sd | .007 | .032 | .023 | .016 | .018 | .018 | .022 | .025 | .031 | .026 | .026 | .026 | .025 |
| illegal | 22.4 | 15.8 | 12.4 | 8.8 | 8.0 | 7.4 | 6.8 | 6.4 | 5.4 | 4.8 | 4.0 | 4.0 | 3.4 |
| vs initial | 2.12 | 2.19 | 2.24 | 2.31 | 2.34 | 2.37 | 2.38 | 2.40 | 2.45 | 2.53 | 2.55 | 2.58 | 2.60 |
| mean runs | 0.85 | 1.66 | 2.47 | 3.26 | 4.04 | 4.79 | 5.52 | 6.22 | 7.65 | 11.08 | 14.45 | 17.66 | 20.74 |

**SafeGreedy (greedy if legal, else first legal of beam-B):**

| B | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 | 10 | 15 | 20 | 25 | 30 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| geomean | 1.0061 | 1.0102 | 1.0134 | 1.0267 | 1.0311 | 1.0349 | 1.0339 | 1.0348 | 1.0357 | 1.0358 | 1.0356 | 1.0356 | 1.0345 |
| illegal | 22.4 | 14.6 | 12.0 | 8.8 | 8.0 | 7.4 | 6.8 | 6.4 | 5.4 | 4.8 | 4.0 | 4.0 | 3.4 |

(SafeGreedy std ≈ ±0.015 throughout.)

**FirstLegal (first legal of beam-B):**

| B | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 | 10 | 15 | 20 | 25 | 30 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| geomean | 1.0061 | 0.9987 | 0.9961 | 1.0025 | 1.0073 | 1.0132 | 1.0126 | 1.0106 | 1.0130 | 1.0136 | 1.0132 | 1.0159 | 1.0159 |
| illegal | 22.4 | 15.8 | 12.4 | 8.8 | 8.0 | 7.4 | 6.8 | 6.4 | 5.4 | 4.8 | 4.0 | 4.0 | 3.4 |

**WideTop1 (top-1 of beam-B):**

| B | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 | 10 | 15 | 20 | 25 | 30 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| geomean | 1.0061 | 0.9909 | 0.9863 | 0.9824 | 0.9831 | 0.9854 | 0.9856 | 0.9829 | 0.9843 | 0.9849 | 0.9847 | 0.9873 | 0.9883 |
| illegal | 22.4 | 18.6 | 15.4 | 13.8 | 13.8 | 13.8 | 13.6 | 13.6 | 13.6 | 13.6 | 13.6 | 13.6 | 13.6 |

### 9.2 Flavor 1 (one beam-30 decode, execute deeper)

**BlindBestK (execute top-K of the beam-30 list, take fastest):**

| K | 1 | 2 | 3 | 5 | 10 | 15 | 20 | 25 | 30 |
|---|---|---|---|---|---|---|---|---|---|
| geomean | 0.9883 | 1.0445 | 1.0739 | 1.1005 | 1.1534 | 1.1850 | 1.2067 | 1.2214 | 1.2312 |
| ±sd | .020 | .026 | .017 | .014 | .023 | .023 | .026 | .022 | .025 |
| illegal | 13.6 | 10.0 | 9.4 | 8.2 | 6.0 | 5.2 | 4.2 | 4.0 | 3.4 |

**FilterM (execute first M legal of the beam-30 list, take fastest):**

| M | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 | 9 | 10 |
|---|---|---|---|---|---|---|---|---|---|---|
| geomean | 1.0159 | 1.0778 | 1.0972 | 1.1139 | 1.1290 | 1.1401 | 1.1478 | 1.1604 | 1.1667 | 1.1699 |
| ±sd | .022 | .021 | .018 | .017 | .013 | .013 | .015 | .018 | .018 | .018 |
| illegal (all 3.4) | 3.4 | 3.4 | 3.4 | 3.4 | 3.4 | 3.4 | 3.4 | 3.4 | 3.4 | 3.4 |

(Consistency checks: BlindBestK@K=30 = BeamRunAll@B=30 = Oracle‑30 = 1.2312; BlindBestK@K=1 =
WideTop1@B=30 = the beam‑30 rank‑0 anchor 0.9883.)

### 9.3 Reference points

| quantity | value |
|---|---|
| Greedy single-shot (deployed) | 1.0061× / 22.4 illegal / 2.12× vs initial |
| SafeGreedy (wide decode) | 1.0345× / 3.4 illegal (plateau ≈1.035–1.036 from B≈6) |
| FilterM @ ~4 executions | ~1.11× / ~8 illegal |
| FilterM @ ~7.5 executions | ~1.16× / ~5 illegal |
| Oracle‑30 (ceiling) | 1.2312× / 3.4 illegal / 2.60× vs initial |
| programs (Polybench) | 145 |
| model seeds | 5 (s0–s4; mean ± population std) |
| decode widths measured | 1,2,3,4,5,6,7,8,10,15,20,25,30 |

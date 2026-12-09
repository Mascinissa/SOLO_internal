"""Generate the scaling-frontier plots from a set of already-evaluated seed directories.

Usage:
  python plot_scaling.py --dirs <scaling_dir_seed0> <scaling_dir_seed1> ... [--eval-set benchmarks]
                         [--out scaling_plots]

Each <scaling_dir> must contain, for every decoded beam width B:
  beam_meta_<set>_BS<B>.json  and  performance_results_<set>_BS<B>.json
(produced by scaling_decode.py + the executed relay eval). See README.md.

Figures written to --out:
  fig1_frontier.png        executed geomean vs. #executions (headline "money" curve) + Oracle ceiling
  fig2_filter_vs_blind.png FilterM vs BlindBestK (geomean + illegal): legality-filtering pays
  fig3_two_dials.png       W drives illegals / M drives geomean (the two-knob decomposition)
  fig4_singleshot.png      single-shot policies vs beam width (greedy is the best top-1)
"""
import argparse, json, os, statistics as st, sys
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))  # import the sibling analysis module
from scaling_analyze_official import seed_curves, agg, cand_time, summarize  # official harness reduction + fallback convention

GREEN, BLUE, RED, GRAY, ORANGE = "#2a9d3a", "#1f5fd0", "#d02f2f", "#666666", "#e08a00"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dirs", nargs="+", required=True, help="one scaling dir per model seed")
    ap.add_argument("--eval-set", default="benchmarks")
    ap.add_argument("--out", default="scaling_plots")
    args = ap.parse_args()
    ES, OUT = args.eval_set, args.out
    os.makedirs(OUT, exist_ok=True)

    DIRS = args.dirs
    CURVES = [seed_curves(D, ES, 30) for D in DIRS]
    WIDTHS = CURVES[0]["have"]
    NSEED = len(DIRS)
    EXPERT = 1.0
    ORACLE = agg(CURVES, "best_of_width", [max(WIDTHS)])[max(WIDTHS)][0]  # best-of-widest = empirical ceiling

    def series(key, xs):
        a = agg(CURVES, key, xs)
        return [a[x][0] for x in xs], [a[x][1] for x in xs], [a[x][2] for x in xs]

    def cost_mean(field, xs):
        return [st.mean([c["cost"][x][field] for c in CURVES]) for x in xs]

    def filterM_mean(M, W):
        vals = []
        for D in DIRS:
            meta = json.load(open(os.path.join(D, f"beam_meta_{ES}_BS{W}.json")))
            res = json.load(open(os.path.join(D, f"performance_results_{ES}_BS{W}.json")))
            progs = [p for p in meta if meta[p]["expert_time"] and meta[p]["initial_time"]]
            experts = {p: meta[p]["expert_time"] for p in progs}
            initials = {p: meta[p]["initial_time"] for p in progs}
            t_preds = {}
            for p in progs:
                leg = []
                for b in sorted(meta[p]["beams"], key=lambda x: x["rank"]):
                    lg, t = cand_time(res.get(p, {}).get(b["schedule"], {}), initials[p])
                    if lg and t is not None:
                        leg.append(t)
                        if len(leg) >= M:
                            break
                t_preds[p] = min(leg) if leg else None
            # delegate to the analyzer's summarize so the fallback convention can never diverge
            vals.append(summarize(t_preds, experts, initials)["ve"])
        return st.mean(vals)

    title_tag = f"Polybench (145 progs, {NSEED}-seed)"

    # ---- Figure 1: headline frontier ----
    runs = cost_mean("exec_bestof", WIDTHS)
    geo, sd, _ = series("best_of_width", WIDTHS)
    fig, ax = plt.subplots(figsize=(7.6, 5.2))
    ax.axhline(EXPERT, ls=":", c=GRAY, lw=1.2, label="LOOPer expert (1.00×)")
    ax.axhline(ORACLE, ls="--", c=ORANGE, lw=1.4, label=f"Oracle-{max(WIDTHS)} ceiling ({ORACLE:.3f}×)")
    ax.errorbar(runs, geo, yerr=sd, marker="o", ms=5, lw=2, c=BLUE, capsize=3,
                label="FilterM (legality-filtered best-of-M)")
    ax.scatter([runs[0]], [geo[0]], s=90, c=RED, zorder=5, label="Greedy single-shot")
    sg, _, _ = series("hybrid_greedy_then_legal", [max(WIDTHS)])
    ax.scatter([runs[0]], [sg[0]], s=90, marker="D", c=GREEN, zorder=5, label="SafeGreedy (≈1 exec)")
    for B, x, y in zip(WIDTHS, runs, geo):
        if B in (3, 5, 10, 20, 30):
            ax.annotate(f"B={B}", (x, y), textcoords="offset points", xytext=(4, -12), fontsize=8, c=BLUE)
    ax.set_xlabel("mean executions (timed runs) per program")
    ax.set_ylabel("executed geomean speedup vs. expert")
    ax.set_title(f"Quality vs. execution budget — {title_tag}")
    ax.grid(alpha=0.3); ax.legend(loc="lower right", fontsize=8.5)
    fig.tight_layout(); fig.savefig(f"{OUT}/fig1_frontier.png", dpi=150); plt.close(fig)

    # ---- Figure 2: FilterM vs BlindBestK ----
    Ms = list(range(1, 11))
    fm_g, fm_sd, fm_il = series("filter_best_of_M", Ms)
    bk_g, bk_sd, bk_il = series("best_of_K", Ms)
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(11.5, 4.8))
    a1.axhline(EXPERT, ls=":", c=GRAY, lw=1.1)
    a1.errorbar(Ms, fm_g, yerr=fm_sd, marker="o", lw=2, c=BLUE, capsize=3, label="FilterM (execute top-M legal)")
    a1.errorbar(Ms, bk_g, yerr=bk_sd, marker="s", lw=2, c=RED, capsize=3, label="BlindBestK (execute top-K, no filter)")
    a1.set_xlabel("execution budget (M or K)"); a1.set_ylabel("executed geomean vs. expert")
    a1.set_title("Legality-filtering improves quality at matched budget")
    a1.grid(alpha=0.3); a1.legend(fontsize=9)
    a2.plot(Ms, fm_il, marker="o", lw=2, c=BLUE, label="FilterM")
    a2.plot(Ms, bk_il, marker="s", lw=2, c=RED, label="BlindBestK")
    a2.set_xlabel("execution budget (M or K)"); a2.set_ylabel("illegal programs (of 145)")
    a2.set_title("…and far fewer illegals"); a2.grid(alpha=0.3); a2.legend(fontsize=9)
    fig.tight_layout(); fig.savefig(f"{OUT}/fig2_filter_vs_blind.png", dpi=150); plt.close(fig)

    # ---- Figure 3: two independent dials ----
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(11.5, 4.8))
    for W, c in zip([5, 10, 30], [GREEN, BLUE, RED]):
        if W not in WIDTHS:
            continue
        Ms_w = [m for m in range(1, 11) if m <= W]
        a1.plot(Ms_w, [filterM_mean(m, W) for m in Ms_w], marker="o", lw=2, c=c, label=f"decode width W={W}")
    a1.axhline(EXPERT, ls=":", c=GRAY, lw=1.1)
    a1.set_xlabel("executions M"); a1.set_ylabel("executed geomean vs. expert")
    a1.set_title("Geomean set by M (flat in W when W is wide enough)"); a1.grid(alpha=0.3); a1.legend(fontsize=9)
    _, _, ill_w = series("best_of_width", WIDTHS)
    a2.plot(WIDTHS, ill_w, marker="o", lw=2, c=ORANGE)
    a2.set_xlabel("decode width W"); a2.set_ylabel("illegal programs (of 145)")
    a2.set_title("Illegals are set by W — independent of M"); a2.grid(alpha=0.3)
    fig.tight_layout(); fig.savefig(f"{OUT}/fig3_two_dials.png", dpi=150); plt.close(fig)

    # ---- Figure 4: single-shot policies ----
    t1_g, t1_sd, _ = series("top1_vs_width", WIDTHS)
    sg_g, sg_sd, _ = series("hybrid_greedy_then_legal", WIDTHS)
    fl_g, fl_sd, _ = series("legality_filter_width", WIDTHS)
    fig, ax = plt.subplots(figsize=(7.6, 5.2))
    ax.axhline(EXPERT, ls=":", c=GRAY, lw=1.1, label="expert (1.00×)")
    ax.axhline(t1_g[0], ls="--", c=RED, lw=1.2, label=f"Greedy (top-1 @ B=1) = {t1_g[0]:.3f}")
    ax.errorbar(WIDTHS, t1_g, yerr=t1_sd, marker="s", lw=2, c=GRAY, capsize=3, label="WideTop1 (top-1 of beam-B)")
    ax.errorbar(WIDTHS, sg_g, yerr=sg_sd, marker="D", lw=2, c=GREEN, capsize=3, label="SafeGreedy (greedy, else first legal)")
    ax.errorbar(WIDTHS, fl_g, yerr=fl_sd, marker="o", lw=2, c=BLUE, capsize=3, label="FirstLegal (first legal of beam-B)")
    ax.set_xlabel("beam / decode width B"); ax.set_ylabel("executed geomean vs. expert (single-shot deploy)")
    ax.set_title("Single-shot: greedy is the best top-1; widening the beam hurts")
    ax.grid(alpha=0.3); ax.legend(loc="lower right", fontsize=8.5)
    fig.tight_layout(); fig.savefig(f"{OUT}/fig4_singleshot.png", dpi=150); plt.close(fig)

    print(f"wrote {NSEED}-seed plots (Oracle-{max(WIDTHS)}={ORACLE:.4f}) to {OUT}/:",
          ", ".join(sorted(os.listdir(OUT))))


if __name__ == "__main__":
    main()

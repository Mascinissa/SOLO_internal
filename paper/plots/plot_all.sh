#!/usr/bin/env bash
# Render the paper's five figures from paper/out/*.csv (run `python paper/make_all.py` first).
# Output names match the paper's assets/ folder. Needs matplotlib.
set -euo pipefail
cd "$(dirname "$0")/.."; O=out
python3 plots/fig1.py $O/fig1_data.csv            # -> fig1_per_benchmark_speedup_perkernel.pdf
python3 plots/fig2.py $O/fig2_data.csv            # -> fig2_speedup_vs_executions.pdf
python3 plots/fig3.py $O/fig3_data.csv && for e in pdf png; do mv -f $O/fig3_pareto.$e $O/fig3_pareto_2.$e; done
python3 plots/fig4.py $O && for e in pdf png; do mv -f $O/fig4_feasibility_extended_plus.$e $O/fig4_feasibility_extended_plus-1.$e; done
python3 plots/fig5.py $O/fig5_data.csv            # -> fig5_pluto_comparison_perkernel.pdf
ls $O/*.pdf

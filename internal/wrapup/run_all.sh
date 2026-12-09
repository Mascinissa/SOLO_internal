#!/usr/bin/env bash
# Regenerate every camera-ready number and figure from frozen results.  Usage: bash run_all.sh [final|paper]
set -euo pipefail
VER=${1:-final}
cd "$(dirname "$0")"
PF=/workspace/paper_figures
OUT=out/$VER; mkdir -p $OUT/figs
python3 table1_s51.py $VER > $OUT/table1_s51.txt
python3 fig1.py $VER      > $OUT/fig1_examples.txt
python3 fig2.py $VER      > $OUT/fig2.txt
python3 fig4.py $VER      > $OUT/fig4.txt
python3 fig5.py $VER      > $OUT/fig5.txt
[ "$VER" = final ] && python3 fig3.py $VER > $OUT/fig3.txt
# plots (the paper's own plotting scripts, fed the regenerated CSVs; outputs named as in the paper's assets/)
cp $OUT/fig1_data.csv $OUT/fig2_data.csv $OUT/fig5_data.csv $OUT/figs/
[ -f $OUT/fig3_data.csv ] && cp $OUT/fig3_data.csv $OUT/figs/
python3 $PF/fig1_per_benchmark_speedup_v2/plot_fig_perkernel_from_csv.py $OUT/figs/fig1_data.csv
python3 $PF/fig2_speedup_vs_executions/plot_fig_from_csv.py $OUT/figs/fig2_data.csv
python3 $PF/fig5_pluto_comparison/plot_fig_perkernel_from_csv.py $OUT/figs/fig5_data.csv
if [ -f $OUT/figs/fig3_data.csv ]; then
  # copy of the paper's script with the expert line read from the data (the original hard-codes 2.633)
  sed -e 's/^EXPERT_VS_GCC = .*$/EXPERT_VS_GCC = None/' \
      -e 's/^# expert reference (= exec-guided LOOPer, full search)$/EXPERT_VS_GCC = float(next(r["gcc_speedup"] for r in rows if r["method"] == "exec"))/' \
      $PF/fig3_pareto/plot_fig_from_csv2.py > $OUT/figs/_plot_fig3.py
  python3 $OUT/figs/_plot_fig3.py $OUT/figs/fig3_data.csv && rm $OUT/figs/_plot_fig3.py
  for e in pdf png; do mv -f $OUT/figs/fig3_pareto.$e $OUT/figs/fig3_pareto_2.$e; done
fi
cp $OUT/fig4_data_extended.csv $OUT/fig4_perschedule_beam30.csv $OUT/figs/
# Fig 4: the published version's code lives in the figure folder's notebook (cell 0), not in the .py next to it;
# plot_fig4_published.py is that cell verbatim (reads ./fig4_*.csv)
(cd $OUT/figs && python3 ../../../plot_fig4_published.py)
for e in pdf png; do [ -f $OUT/figs/fig4_feasibility_extended_plus.$e ] && mv -f $OUT/figs/fig4_feasibility_extended_plus.$e $OUT/figs/fig4_feasibility_extended_plus-1.$e; done
ls $OUT/figs

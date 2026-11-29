# Usage (from this directory):
#   awk -f extract_xuancheng_generalization_data.awk ../xuancheng_dqn_generalization/summary.csv > data/xuancheng_dqn_generalization_test.dat
#   gnuplot plot_xuancheng_generalization_test.gp

data = 'data/xuancheng_dqn_generalization_test.dat'
set terminal pngcairo size 1600,950 enhanced font 'Arial,16'
set output 'xuancheng_dqn_generalization_test.png'
set datafile commentschars '#'
set grid ytics lc rgb '#d9d9d9'
set border lc rgb '#666666'
set tics out
set title 'Xuancheng DQN: test generalization performance'
set xlabel 'Test flow date'
set ylabel 'Average travel time (s; lower is better)'
set xtics nomirror
set key outside bottom center horizontal

plot data index 0 using 3:4:5:xtic(2) with yerrorlines pt 7 ps 1.2 lw 2 lc rgb '#0072B2' title 'multi-flow (mean ± std)', \
     data index 1 using 3:4:5:xtic(2) with yerrorlines pt 7 ps 1.2 lw 2 lc rgb '#D55E00' title 'single-flow (mean ± std)'

# Usage (from this directory):
#   awk -f extract_xuancheng_heldout0405_data.awk ../../data/output_data/tsc/batch/xuancheng_dqn_multiflow_heldout0405.log > data/xuancheng_dqn_multiflow_heldout0405.dat
#   gnuplot plot_xuancheng_heldout0405_convergence.gp

data = 'data/xuancheng_dqn_multiflow_heldout0405.dat'
set terminal pngcairo size 2000,1200 enhanced font 'Arial,14'
set output 'xuancheng_dqn_multiflow_heldout0405_convergence.png'
set datafile commentschars '#'
set grid xtics ytics lc rgb '#d9d9d9'
set key outside bottom center horizontal
set xlabel 'Training episode'
set xrange [0:*]
set tics out
set border lc rgb '#666666'

set multiplot layout 2,2 title 'Xuancheng DQN multi-flow: held-out 2023-04-05 test convergence'

set title 'Average travel time (lower is better)'
set ylabel 'Seconds'
plot data using 1:2 with lines lw 2 lc rgb '#0072B2' title 'travel time'

set title 'Mean reward (higher is better)'
set ylabel 'Reward'
plot data using 1:3 with lines lw 2 lc rgb '#009E73' title 'reward'

set title 'Mean queue (lower is better)'
set ylabel 'Vehicles'
plot data using 1:4 with lines lw 2 lc rgb '#E69F00' title 'queue'

set title 'Throughput (higher is better)'
set ylabel 'Vehicles'
plot data using 1:6 with lines lw 2 lc rgb '#CC79A7' title 'throughput'

unset multiplot

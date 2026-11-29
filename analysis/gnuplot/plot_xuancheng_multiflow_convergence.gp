# Usage (from this directory):
#   awk -f extract_xuancheng_multiflow_data.awk ../../data/output_data/tsc/batch/xuancheng_dqn_multiflow_0401h20_0402h03_0403_to_0405val.log > data/xuancheng_dqn_multiflow_convergence.dat
#   gnuplot plot_xuancheng_multiflow_convergence.gp

data = 'data/xuancheng_dqn_multiflow_convergence.dat'
set terminal pngcairo size 2000,1200 enhanced font 'Arial,14'
set output 'xuancheng_dqn_multiflow_convergence.png'
set datafile commentschars '#'
set grid xtics ytics lc rgb '#d9d9d9'
set key outside bottom center horizontal
set xlabel 'Training round for that flow'
set xrange [0:*]
set tics out
set border lc rgb '#666666'

set multiplot layout 2,2 title 'Xuancheng CityFlow DQN: multi-flow training convergence'

set title 'Apr-01 20:00 flow'
set ylabel 'Average travel time (s)'
plot data every 3::0 using 2:4 with linespoints pt 7 ps 0.55 lw 2 lc rgb '#0072B2' title 'travel time'

set title 'Apr-02 03:00 flow'
set ylabel 'Average travel time (s)'
plot data every 3::1 using 2:4 with linespoints pt 7 ps 0.55 lw 2 lc rgb '#E69F00' title 'travel time'

set title 'Apr-03 00:00 flow'
set ylabel 'Average travel time (s)'
plot data every 3::2 using 2:4 with linespoints pt 7 ps 0.55 lw 2 lc rgb '#009E73' title 'travel time'

set title 'All flows: Q-loss'
set ylabel 'Q-loss'
set xlabel 'Global training episode'
plot data using 1:5 with lines lw 1.5 lc rgb '#CC79A7' title 'q-loss'

unset multiplot

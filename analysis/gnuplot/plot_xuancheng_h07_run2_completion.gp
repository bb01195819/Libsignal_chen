# Usage from analysis/gnuplot:
#   awk -f extract_xuancheng_h07_run2_completion.awk \
#     ../../data/output_data/tsc/batch/xuancheng_0403_selected_top3_h07_run2_dqn_lane_max_reward_simseed0_200.log \
#     > data/xuancheng_h07_run2_completion.dat
#   gnuplot plot_xuancheng_h07_run2_completion.gp

data = 'data/xuancheng_h07_run2_completion.dat'

set terminal pngcairo size 2000,1200 enhanced font 'Arial,16'
set output 'xuancheng_h07_run2_completion_convergence.png'
set title "Xuancheng presumed h08 (uncertain) Completion Rate Convergence\nLane-max-reward DQN, CityFlow, simulator seed 0" font ',21'
set xlabel 'Training episode'
set ylabel 'Completion rate (%)'
set xrange [0:199]
set yrange [0:100]
set xtics 20
set ytics 10
set grid xtics ytics lc rgb '#dddddd' lw 1
set border lc rgb '#555555'
set tics out
set key top left opaque box lc rgb '#cccccc' spacing 1.2

plot data using 1:2 with lines lw 1 lc rgb '#9ecae1' title 'Train (per episode)', \
     data using 1:3 with lines lw 1 lc rgb '#fdd0a2' title 'Test (per episode)', \
     data using 1:4 with lines lw 3 lc rgb '#2171b5' title 'Train (10-episode moving average)', \
     data using 1:5 with lines lw 3 dt 2 lc rgb '#d95f0e' title 'Test (10-episode moving average)'

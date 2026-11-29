data = 'data/xuancheng_dqn_v2_test_travel_time.dat'

set terminal pngcairo size 1600,900 enhanced font 'Arial,14'
set output 'xuancheng_dqn_v2_test_convergence.png'

set title 'Xuancheng DQN Test Convergence'
set xlabel 'Training episode'
set ylabel 'Test average travel time (s)'

set datafile separator whitespace
set grid
set key top right
set xrange [0:*]
set yrange [0:*]
set tics out

plot data using 1:2 with linespoints \
    pt 7 ps 0.45 lw 1.5 lc rgb '#0072B2' \
    title 'Test travel time'
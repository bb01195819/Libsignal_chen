# Input data is created by refresh_hz4x4_1x1_data.sh.
# One image is produced for each simulator/network combination.
data = 'data/hz4x4_1x1/'
set terminal pngcairo size 2000,1100 enhanced font 'Arial,12'
set datafile commentschars '#'
set grid ytics
set key outside bottom horizontal
set style fill solid 0.85 border -1
set boxwidth 0.72
set xtics norotate

set output 'cityflow_hz4x4_final_metrics.png'
set multiplot layout 2,2 title 'CityFlow hz4x4: final results (lower is better except throughput)'
set title 'Travel time'; set ylabel 'seconds'; plot data.'cityflow_hz4x4_final.dat' using 2:xtic(1) with boxes title 'Travel time'
set title 'Mean queue'; set ylabel 'vehicles'; plot data.'cityflow_hz4x4_final.dat' using 4:xtic(1) with boxes title 'Queue'
set title 'Delay'; set ylabel 'seconds'; plot data.'cityflow_hz4x4_final.dat' using 5:xtic(1) with boxes title 'Delay'
set title 'Throughput'; set ylabel 'vehicles'; plot data.'cityflow_hz4x4_final.dat' using 6:xtic(1) with boxes title 'Throughput'
unset multiplot

set output 'cityflow_1x1_final_metrics.png'
set multiplot layout 2,2 title 'CityFlow 1x1 (Cologne): final results (lower is better except throughput)'
set title 'Travel time'; set ylabel 'seconds'; plot data.'cityflow_1x1_final.dat' using 2:xtic(1) with boxes title 'Travel time'
set title 'Mean queue'; set ylabel 'vehicles'; plot data.'cityflow_1x1_final.dat' using 4:xtic(1) with boxes title 'Queue'
set title 'Delay'; set ylabel 'seconds'; plot data.'cityflow_1x1_final.dat' using 5:xtic(1) with boxes title 'Delay'
set title 'Throughput'; set ylabel 'vehicles'; plot data.'cityflow_1x1_final.dat' using 6:xtic(1) with boxes title 'Throughput'
unset multiplot

set output 'sumo_hz4x4_final_metrics.png'
set multiplot layout 2,2 title 'SUMO hz4x4: final results (lower is better except throughput)'
set title 'Travel time'; set ylabel 'seconds'; plot data.'sumo_hz4x4_final.dat' using 2:xtic(1) with boxes title 'Travel time'
set title 'Mean queue'; set ylabel 'vehicles'; plot data.'sumo_hz4x4_final.dat' using 4:xtic(1) with boxes title 'Queue'
set title 'Delay'; set ylabel 'seconds'; plot data.'sumo_hz4x4_final.dat' using 5:xtic(1) with boxes title 'Delay'
set title 'Throughput'; set ylabel 'vehicles'; plot data.'sumo_hz4x4_final.dat' using 6:xtic(1) with boxes title 'Throughput'
unset multiplot

set output 'sumo_1x1_final_metrics.png'
set multiplot layout 2,2 title 'SUMO 1x1 (Cologne): final results (lower is better except throughput)'
set title 'Travel time'; set ylabel 'seconds'; plot data.'sumo_1x1_final.dat' using 2:xtic(1) with boxes title 'Travel time'
set title 'Mean queue'; set ylabel 'vehicles'; plot data.'sumo_1x1_final.dat' using 4:xtic(1) with boxes title 'Queue'
set title 'Delay'; set ylabel 'seconds'; plot data.'sumo_1x1_final.dat' using 5:xtic(1) with boxes title 'Delay'
set title 'Throughput'; set ylabel 'vehicles'; plot data.'sumo_1x1_final.dat' using 6:xtic(1) with boxes title 'Throughput'
unset multiplot

# Bezier smoothing makes the convergence trend readable while retaining all episodes as input.
set style data lines
set xlabel 'Training episode'; set ylabel 'Test average travel time (s)'
set xtics auto; set key outside bottom horizontal; set grid
set output 'cityflow_hz4x4_learning_curve.png'
set title 'CityFlow hz4x4: smoothed training convergence'
plot for [name in 'dqn mplight frap presslight colight'] data.'cityflow_hz4x4_learning.dat' using (strcol(3) eq name ? $1 : 1/0):2 smooth bezier lw 2 title name

set output 'cityflow_1x1_learning_curve.png'
set title 'CityFlow 1x1 (Cologne): smoothed training convergence'
plot for [name in 'dqn mplight frap presslight colight'] data.'cityflow_1x1_learning.dat' using (strcol(3) eq name ? $1 : 1/0):2 smooth bezier lw 2 title name

set output 'sumo_hz4x4_learning_curve.png'
set title 'SUMO hz4x4: smoothed training convergence'
plot for [name in 'dqn mplight frap presslight colight'] data.'sumo_hz4x4_learning.dat' using (strcol(3) eq name ? $1 : 1/0):2 smooth bezier lw 2 title name

set output 'sumo_1x1_learning_curve.png'
set title 'SUMO 1x1 (Cologne): smoothed training convergence'
plot for [name in 'dqn mplight frap presslight colight'] data.'sumo_1x1_learning.dat' using (strcol(3) eq name ? $1 : 1/0):2 smooth bezier lw 2 title name

# Raw curves are kept as separate files; existing smoothed images remain unchanged.
set output 'cityflow_hz4x4_learning_curve_raw.png'
set title 'CityFlow hz4x4: training convergence (raw)'
plot for [name in 'dqn mplight frap presslight colight'] data.'cityflow_hz4x4_learning.dat' using (strcol(3) eq name ? $1 : 1/0):2 with lines lw 2 title name

set output 'cityflow_1x1_learning_curve_raw.png'
set title 'CityFlow 1x1 (Cologne): training convergence (raw)'
plot for [name in 'dqn mplight frap presslight colight'] data.'cityflow_1x1_learning.dat' using (strcol(3) eq name ? $1 : 1/0):2 with lines lw 2 title name

set output 'sumo_hz4x4_learning_curve_raw.png'
set title 'SUMO hz4x4: training convergence (raw)'
plot for [name in 'dqn mplight frap presslight colight'] data.'sumo_hz4x4_learning.dat' using (strcol(3) eq name ? $1 : 1/0):2 with lines lw 2 title name

set output 'sumo_1x1_learning_curve_raw.png'
set title 'SUMO 1x1 (Cologne): training convergence (raw)'
plot for [name in 'dqn mplight frap presslight colight'] data.'sumo_1x1_learning.dat' using (strcol(3) eq name ? $1 : 1/0):2 with lines lw 2 title name

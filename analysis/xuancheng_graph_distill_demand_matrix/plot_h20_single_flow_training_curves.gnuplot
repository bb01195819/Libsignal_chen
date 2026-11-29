set datafile separator comma
set terminal svg size 1188,626 dynamic enhanced font "Arial,15"
set border 3 back lc rgb "#374151"
set grid ytics lc rgb "#d1d5db" lw 1
set tics textcolor rgb "#374151"
set key top right nobox textcolor rgb "#374151"
set xlabel "Training episode" textcolor rgb "#374151"
set xrange [0:199]
set xtics ("0" 0, "25" 25, "50" 50, "75" 75, "100" 100, "125" 125, "150" 150, "175" 175, "199" 199)
data = "h20_single_flow_training_metrics.csv"

set output "h20_single_flow_completion_rate.svg"
set title "Xuancheng Lane-Max Single-flow DQN — 4/3 h20 training completion" textcolor rgb "#111827"
set ylabel "Completion rate (%)" textcolor rgb "#374151"
set yrange [0:105]
plot data using 1:2 with lines lw 1 lc rgb "#93c5fd" title "Per episode", \
     data using 1:4 with lines lw 3 lc rgb "#2563eb" title "15-episode trailing mean"

set output "h20_single_flow_travel_time.svg"
set title "Xuancheng Lane-Max Single-flow DQN — 4/3 h20 training travel time" textcolor rgb "#111827"
set ylabel "Real average travel time (s)" textcolor rgb "#374151"
set autoscale y
plot data using 1:3 with lines lw 1 lc rgb "#fdba74" title "Per episode", \
     data using 1:5 with lines lw 3 lc rgb "#d97706" title "15-episode trailing mean"

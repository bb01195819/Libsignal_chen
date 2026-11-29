if (!exists("TERM_KIND")) TERM_KIND = "png"
if (!exists("OUTPUT_FILE")) OUTPUT_FILE = "ppo_reward_convergence.png"

if (TERM_KIND eq "svg") {
    set terminal svg size 1600,1050 enhanced font "DejaVu Sans,18" dynamic
} else {
    set terminal pngcairo size 1600,1050 enhanced font "DejaVu Sans,16"
}
set output OUTPUT_FILE

set multiplot layout 2,1 margins 0.10,0.97,0.09,0.96 spacing 0.08,0.12
set grid xtics ytics lc rgb "#d9d9d9" lw 1
set xrange [0:199]
set ylabel "Reward (higher is better)"
set key outside right center vertical

set title "4/3 h07 — high demand (35,284 vehicles)"
plot "ppo_h07_rewards.dat" using 1:2 with lines lc rgb "#9ecae1" lw 1 title "TRAIN raw", \
     "ppo_h07_rewards.dat" using 1:4 with lines lc rgb "#08519c" lw 3 title "TRAIN MA(10)", \
     "ppo_h07_rewards.dat" using 1:3 with lines lc rgb "#fcbba1" lw 1 title "TEST raw", \
     "ppo_h07_rewards.dat" using 1:5 with lines lc rgb "#a50f15" lw 3 title "TEST MA(10)"

set title "4/3 h20 — lower demand (12,797 vehicles)"
set xlabel "Episode"
plot "ppo_h20_rewards.dat" using 1:2 with lines lc rgb "#9ecae1" lw 1 title "TRAIN raw", \
     "ppo_h20_rewards.dat" using 1:4 with lines lc rgb "#08519c" lw 3 title "TRAIN MA(10)", \
     "ppo_h20_rewards.dat" using 1:3 with lines lc rgb "#fcbba1" lw 1 title "TEST raw", \
     "ppo_h20_rewards.dat" using 1:5 with lines lc rgb "#a50f15" lw 3 title "TEST MA(10)"

unset multiplot
unset output

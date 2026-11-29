set terminal svg size 1100,520 dynamic enhanced font "sans,13" background rgb "white"
set datafile separator "\t"
set style data histograms
set style histogram clustered gap 1
set style fill solid 0.85 border rgb "#333333"
set boxwidth 0.82
set grid ytics lc rgb "#dddddd" lw 1
set key outside top center horizontal
set xtics nomirror
set border 3

set output "analysis/xuancheng_matched_graph_comparison/completion_rate.svg"
set title "Xuancheng zero-shot completion rate"
set ylabel "Completion (%)"
set yrange [0:100]
plot "analysis/xuancheng_matched_graph_comparison/chart_data_wide.tsv" using 2:xtic(1) title "Matched graph" lc rgb "#2f6f9f", \
     "" using 3 title "Flat h20" lc rgb "#d59a27", \
     "" using 4 title "Multi-flow 24h" lc rgb "#808b55"

reset
set terminal svg size 1100,520 dynamic enhanced font "sans,13" background rgb "white"
set datafile separator "\t"
set style data histograms
set style histogram clustered gap 1
set style fill solid 0.85 border rgb "#333333"
set boxwidth 0.82
set grid ytics lc rgb "#dddddd" lw 1
set key outside top center horizontal
set xtics nomirror
set border 3
set output "analysis/xuancheng_matched_graph_comparison/travel_time.svg"
set title "Xuancheng zero-shot travel time"
set ylabel "Travel time (s; lower is better)"
set yrange [0:*]
plot "analysis/xuancheng_matched_graph_comparison/chart_data_wide.tsv" using 5:xtic(1) title "Matched graph" lc rgb "#2f6f9f", \
     "" using 6 title "Flat h20" lc rgb "#d59a27", \
     "" using 7 title "Multi-flow 24h" lc rgb "#808b55"

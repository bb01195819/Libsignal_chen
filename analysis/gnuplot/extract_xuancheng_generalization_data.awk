# Convert the generalization summary CSV into two gnuplot data blocks.
# Output columns: model date travel_time_mean travel_time_std
BEGIN { FS = "," }
NR == 1 { next }
$1 == "multiflow_0401_0402_0403" {
    multi[++multi_n] = $2 " " $4 " " $5
}
$1 == "single_0403_only" {
    single[++single_n] = $2 " " $4 " " $5
}
END {
    print "# model date travel_time_mean travel_time_std"
    for (i = 1; i <= multi_n; i++) print "multi-flow " multi[i]
    print ""
    for (i = 1; i <= single_n; i++) print "single-flow " single[i]
}

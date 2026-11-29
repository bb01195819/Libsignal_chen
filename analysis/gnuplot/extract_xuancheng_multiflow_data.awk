# Extract per-flow convergence metrics from a DQN multi-flow training log.
# Output columns: episode round flow travel_time q_loss queue delay throughput
BEGIN {
    print "# episode round flow travel_time q_loss queue delay throughput"
}

/Training episode [0-9]+ uses flow:/ {
    flow = "unknown"
    if ($0 ~ /flow_2023_04_01_hour20/) flow = "Apr-01 20:00"
    else if ($0 ~ /flow_2023_04_02_hour03/) flow = "Apr-02 03:00"
    else if ($0 ~ /flow_2023_04_03_first_hour/) flow = "Apr-03 00:00"
}

/step:[0-9]+\/[0-9]+, q_loss:/ {
    line = $0
    sub(/^.*q_loss:/, "", line); sub(/, rewards:.*$/, "", line); qloss = line + 0
    line = $0
    sub(/^.*queue:/, "", line); sub(/, delay:.*$/, "", line); queue = line + 0
    line = $0
    sub(/^.*delay:/, "", line); sub(/, throughput:.*$/, "", line); delay = line + 0
    line = $0
    sub(/^.*throughput:/, "", line); throughput = line + 0
}

/episode:[0-9]+\/[0-9]+, real avg travel time:/ {
    line = $0
    sub(/^.*episode:/, "", line); sub(/\/.*$/, "", line); episode = line + 0
    line = $0
    sub(/^.*real avg travel time:/, "", line); travel_time = line + 0
    # The log cycles through three flows; round makes each flow's x-axis contiguous.
    round = int(episode / 3)
    printf "%d %d \"%s\" %.10g %.10g %.10g %.10g %.10g\n", episode, round, flow, travel_time, qloss, queue, delay, throughput
}

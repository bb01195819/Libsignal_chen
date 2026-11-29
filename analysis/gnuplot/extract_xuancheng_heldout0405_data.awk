# Extract per-episode metrics from 2023-04-05 held-out test records.
# Output columns: episode travel_time reward queue delay throughput
BEGIN {
    print "# episode travel_time reward queue delay throughput"
}

/Test step:[0-9]+\/[0-9]+, travel time :/ {
    line = $0
    sub(/^.*Test step:/, "", line); sub(/\/.*$/, "", line); episode = line + 0

    line = $0
    sub(/^.*travel time :/, "", line); sub(/, rewards:.*$/, "", line); travel_time = line + 0
    line = $0
    sub(/^.*rewards:/, "", line); sub(/, queue:.*$/, "", line); reward = line + 0
    line = $0
    sub(/^.*queue:/, "", line); sub(/, delay:.*$/, "", line); queue = line + 0
    line = $0
    sub(/^.*delay:/, "", line); sub(/, throughput:.*$/, "", line); delay = line + 0
    line = $0
    sub(/^.*throughput:/, "", line); throughput = line + 0

    printf "%d %.10g %.10g %.10g %.10g %.10g\n", episode, travel_time, reward, queue, delay, throughput
}

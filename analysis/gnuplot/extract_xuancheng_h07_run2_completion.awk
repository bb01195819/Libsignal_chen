# Extract train/test completion rates from a LibSignal BRF-style console log.
# Output columns:
# episode train_completion_pct test_completion_pct train_ma10_pct test_ma10_pct

function completion_pct(line, value) {
    value = line
    sub(/^.*completion:[^ ]+[[:space:]]+\(/, "", value)
    sub(/%\).*$/, "", value)
    return value + 0
}

/step:3600\/3600/ && $0 !~ /Test step:/ && /completion:/ {
    train[train_count++] = completion_pct($0)
}

/Test step:[0-9]+\/200/ && /completion:/ {
    test[test_count++] = completion_pct($0)
}

END {
    count = train_count < test_count ? train_count : test_count
    print "# episode train_completion_pct test_completion_pct train_ma10_pct test_ma10_pct"
    for (i = 0; i < count; i++) {
        train_sum = 0
        test_sum = 0
        window_start = i - 9
        if (window_start < 0) window_start = 0
        window_size = i - window_start + 1
        for (j = window_start; j <= i; j++) {
            train_sum += train[j]
            test_sum += test[j]
        }
        printf "%d %.2f %.2f %.4f %.4f\n", \
            i, train[i], test[i], train_sum / window_size, test_sum / window_size
    }
}

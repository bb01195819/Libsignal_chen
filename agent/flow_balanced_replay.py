"""Bounded off-policy replay stratified by training flow."""
from collections import Counter, defaultdict, deque
import random


class FlowBalancedReplay:
    def __init__(self, capacity):
        if capacity <= 0:
            raise ValueError("Replay capacity must be positive")
        self.capacity = capacity
        self.groups = defaultdict(deque)
        self.drawn = Counter()
        self.flow = None
        self.serial = 0

    def begin(self, flow):
        if not flow:
            raise ValueError("Balanced replay requires a training flow")
        self.flow = flow
        self.drawn.clear()

    def __len__(self):
        return min(self.serial, self.capacity)

    def append(self, sample):
        if self.flow is None:
            raise RuntimeError("Missing training flow for replay")
        self.groups[self.flow].append((self.serial, sample))
        self.serial += 1
        if self.serial > self.capacity:
            victim = max(self.groups, key=lambda f: (len(self.groups[f]), -self.groups[f][0][0]))
            group = self.groups[victim]
            group.popleft()
            if not group:
                del self.groups[victim]

    def sample(self, count):
        if not 0 < count <= len(self):
            raise ValueError("Batch size must be positive and fit the replay buffer")
        quotas = Counter()
        eligible = list(self.groups)
        remaining = count
        while remaining:
            share = remaining // len(eligible)
            if share == 0:
                quotas.update(random.sample(eligible, remaining))
                break
            for flow in eligible:
                added = min(share, len(self.groups[flow]) - quotas[flow])
                quotas[flow] += added
                remaining -= added
            eligible = [f for f in eligible if quotas[f] < len(self.groups[f])]
        result = []
        for flow, quota in quotas.items():
            group = self.groups[flow]
            result.extend(group[i][1] for i in random.sample(range(len(group)), quota))
        random.shuffle(result)
        self.drawn.update(quotas)
        return result

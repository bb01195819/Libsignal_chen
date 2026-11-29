"""FIFO replay with reserved draws from queued-green intervals without discharge."""
import random


class ZeroDischargeReplay:
    def __init__(self, capacity):
        self.capacity = capacity
        self.entries = []
        self.cursor = 0
        self.event_slots = []
        self.positions = {}
        self.event = False
        self.begin_episode()

    def begin_episode(self):
        self.updates = self.drawn = self.events_drawn = 0

    def __len__(self):
        return len(self.entries)

    def append(self, transition):
        slot = self.cursor
        if slot in self.positions:
            pos = self.positions.pop(slot)
            last = self.event_slots.pop()
            if pos < len(self.event_slots):
                self.event_slots[pos] = last
                self.positions[last] = pos
        if len(self.entries) < self.capacity:
            self.entries.append(transition)
        else:
            self.entries[slot] = transition
        if self.event:
            self.positions[slot] = len(self.event_slots)
            self.event_slots.append(slot)
        self.cursor = (slot + 1) % self.capacity

    def sample(self, size):
        reserved = random.sample(self.event_slots, min(size // 4, len(self.event_slots)))
        excluded = set(reserved)
        # A random permutation prefix of length size always contains enough other slots.
        candidates = random.sample(range(len(self)), size)
        batch = reserved + [i for i in candidates if i not in excluded][:size-len(reserved)]
        random.shuffle(batch)
        self.updates += 1
        self.drawn += size
        self.events_drawn += sum(i in self.positions for i in batch)
        return [self.entries[i] for i in batch]

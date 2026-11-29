"""Atomic periodic checkpoints with current-run-only milestone retention.

The manager never discovers deletion targets from directory contents. Only
regular files it created during this process are eligible, and their recorded
identity must still match. Replaced files and symlinks are preserved.
"""

import json
import os
from pathlib import Path
import stat
import tempfile

import torch


def validate_schedule(save_every=0, keep_every=100):
    if isinstance(save_every, bool) or not isinstance(save_every, int) or save_every < 0:
        raise ValueError("save_every must be a nonnegative integer")
    if save_every:
        if isinstance(keep_every, bool) or not isinstance(keep_every, int) or keep_every < 1:
            raise ValueError("keep_every must be positive when periodic saving is enabled")
        if keep_every % save_every:
            raise ValueError("keep_every must be divisible by save_every")


def _identity(path):
    info = path.lstat()
    return info.st_dev, info.st_ino, info.st_size, info.st_mtime_ns, info.st_mode


def _atomic_write(path, write, replace=False):
    """Publish a complete same-filesystem temporary file, never a partial file."""
    path = Path(path)
    if path.is_symlink():
        raise ValueError("refusing to replace a symlink: {}".format(path))
    if path.exists() and (not replace or not path.is_file()):
        raise FileExistsError(path)
    descriptor, temporary = tempfile.mkstemp(prefix=".{}.".format(path.name), suffix=".tmp", dir=str(path.parent))
    temporary = Path(temporary)
    try:
        with os.fdopen(descriptor, "wb") as stream:
            write(stream)
            stream.flush()
            os.fsync(stream.fileno())
        if replace:
            # Replacement does not follow a symlink, but an unexpected one is
            # still a user-owned path and is not ours to replace.
            if path.is_symlink():
                raise ValueError("refusing to replace a symlink: {}".format(path))
            os.replace(str(temporary), str(path))
        else:
            # Exclusive publication: even a concurrent creator is preserved.
            os.link(str(temporary), str(path))
    finally:
        if temporary.exists():
            temporary.unlink()


def atomic_torch_save(payload, path, replace=False):
    _atomic_write(path, lambda stream: torch.save(payload, stream), replace=replace)


def _atomic_json(value, path, replace=False):
    encoded = (json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n").encode("utf-8")
    _atomic_write(path, lambda stream: stream.write(encoded), replace=replace)


class PeriodicCheckpoints:
    """Save every S epochs; at each K milestone retain only multiples of K.

    Between milestones all new periodic snapshots remain available. Permanent
    milestone snapshots, best.pt, unknown files and old runs are never pruned.
    ``output`` belongs to a newly created training run. Disabled schedules add
    no directories or index files, preserving the original default behavior.
    """

    def __init__(self, output, save_every=0, keep_every=100, emit=None):
        validate_schedule(save_every, keep_every)
        self.output = Path(output).resolve()
        self.save_every, self.keep_every = save_every, keep_every
        self.directory = self.output / "checkpoints"
        self.index_path = self.output / "checkpoint_index.json"
        self.emit = emit if emit is not None else lambda message: print(message, flush=True)
        self._owned = {}
        self._events = []
        self._index_identity = None
        self._directory_identity = None
        if save_every:
            # A preexisting directory may contain another run's artifacts.
            self.directory.mkdir(exist_ok=False)
            info = self.directory.lstat()
            self._directory_identity = (info.st_dev, info.st_ino)
            self._write_index()

    def schedule(self):
        return {"save_every": self.save_every, "keep_every": self.keep_every,
                "enabled": bool(self.save_every),
                "retention": "at each keep_every milestone, delete only this run's unchanged non-milestone periodic checkpoints",
                "best_checkpoint": "best.pt is independent and never pruned"}

    def snapshot(self):
        return {"schedule": self.schedule(),
                "retained_periodic": ["checkpoints/epoch_{:04d}.pt".format(epoch) for epoch in sorted(self._owned)],
                "events": list(self._events)}

    def _assert_directory(self):
        info = self.directory.lstat()
        if (not stat.S_ISDIR(info.st_mode)
                or (info.st_dev, info.st_ino) != self._directory_identity):
            raise RuntimeError("checkpoint directory was replaced; refusing to save or prune")

    def _write_index(self):
        if self._index_identity is not None:
            if not self.index_path.exists() or _identity(self.index_path) != self._index_identity:
                raise RuntimeError("checkpoint index was replaced; preserving the changed file")
        _atomic_json(self.snapshot(), self.index_path, replace=self._index_identity is not None)
        self._index_identity = _identity(self.index_path)

    def save(self, epoch, payload):
        if isinstance(epoch, bool) or not isinstance(epoch, int) or epoch < 1:
            raise ValueError("epoch must be a positive integer")
        if not self.save_every or epoch % self.save_every:
            return None
        self._assert_directory()
        path = self.directory / "epoch_{:04d}.pt".format(epoch)
        atomic_torch_save(payload, path)
        self._owned[epoch] = _identity(path)
        event = {"epoch": epoch, "saved": str(path.relative_to(self.output)),
                 "deleted": [], "preserved_changed_paths": []}
        self._events.append(event)
        self.emit("checkpoint saved: " + event["saved"])
        # The new milestone and its audit entry exist before any older file is
        # considered for deletion. A failed save can never trigger pruning.
        self._write_index()
        if epoch % self.keep_every == 0:
            for old_epoch in sorted(tuple(self._owned)):
                if old_epoch % self.keep_every == 0:
                    continue
                old_path = self.directory / "epoch_{:04d}.pt".format(old_epoch)
                relative = str(old_path.relative_to(self.output))
                self._assert_directory()
                try:
                    current = _identity(old_path)
                except FileNotFoundError:
                    current = None
                if (current != self._owned[old_epoch]
                        or current is None or not stat.S_ISREG(current[-1])):
                    event["preserved_changed_paths"].append(relative)
                    self.emit("checkpoint pruning skipped changed or missing path: " + relative)
                else:
                    old_path.unlink()
                    event["deleted"].append(relative)
                    self.emit("checkpoint deleted: " + relative)
                del self._owned[old_epoch]
            self._write_index()
        return event

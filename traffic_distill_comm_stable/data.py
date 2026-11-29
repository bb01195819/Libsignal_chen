"""V2 graph schema with an indexed, bounded-memory JSONL dataset."""

import hashlib
import json
import os
from pathlib import Path
from typing import Any, Dict, List

from torch.utils.data import Dataset

from traffic_distill_comm.data import (
    EDGE_FEATURES,
    FEATURE_LAYOUT,
    GRAPH_METADATA_KEYS,
    collate_graphs,
    validate_graph_record,
)


class GraphJSONLDataset(Dataset):
    """Validate once, retain offsets/metadata, and read graph lines on demand.

    V2 eagerly retains every parsed graph.  Whole-network snapshots can be
    very large (especially Manhattan), so the all-network run needs bounded
    resident memory.  This class keeps the exact V2 JSONL/schema contract and
    exposes lightweight ``records`` metadata for split checks and sampling.
    """

    def __init__(self, path: str, require_targets: bool = True):
        self.path = Path(path).expanduser().resolve()
        self.require_targets = bool(require_targets)
        self.offsets: List[int] = []
        self.records: List[Dict[str, Any]] = []
        self._stream = None
        self._stream_pid = None
        digest = hashlib.sha256()
        with self.path.open("rb") as source:
            line_number = 0
            while True:
                offset = source.tell()
                line = source.readline()
                if not line:
                    break
                digest.update(line)
                line_number += 1
                if not line.strip():
                    continue
                try:
                    record = json.loads(line)
                    validate_graph_record(record, require_targets=self.require_targets)
                except (ValueError, TypeError, KeyError, UnicodeDecodeError) as error:
                    raise ValueError("{}:{}: {}".format(self.path, line_number, error)) from error
                self.offsets.append(offset)
                self.records.append({key: record.get(key) for key in GRAPH_METADATA_KEYS})
        if not self.offsets:
            raise ValueError("dataset is empty: {}".format(self.path))
        stat = self.path.stat()
        self._indexed_size = stat.st_size
        self._indexed_mtime_ns = stat.st_mtime_ns
        self.size_bytes = stat.st_size
        self.sha256 = digest.hexdigest()

    def __len__(self) -> int:
        return len(self.offsets)

    def _open_stream(self):
        pid = os.getpid()
        if self._stream is None or self._stream_pid != pid:
            self.close()
            stat = self.path.stat()
            if stat.st_size != self._indexed_size or stat.st_mtime_ns != self._indexed_mtime_ns:
                raise RuntimeError("indexed graph JSONL changed after dataset construction: {}".format(self.path))
            self._stream = self.path.open("rb")
            self._stream_pid = pid
        return self._stream

    def __getitem__(self, index: int) -> Dict[str, Any]:
        if isinstance(index, bool) or not isinstance(index, int):
            raise TypeError("dataset index must be an integer")
        if index < 0:
            index += len(self)
        if not 0 <= index < len(self):
            raise IndexError(index)
        source = self._open_stream()
        source.seek(self.offsets[index])
        line = source.readline()
        try:
            record = json.loads(line)
        except (ValueError, TypeError, UnicodeDecodeError) as error:
            raise RuntimeError("indexed graph became unreadable at item {} in {}".format(index, self.path)) from error
        # ``collate_graphs`` validates the parsed record before tensorization;
        # repeating the full graph walk here is costly for 196-node snapshots.
        return record

    def close(self) -> None:
        stream = getattr(self, "_stream", None)
        if stream is not None:
            stream.close()
        self._stream = None
        self._stream_pid = None

    def __getstate__(self):
        state = dict(self.__dict__)
        state["_stream"] = None
        state["_stream_pid"] = None
        return state

    def __del__(self):
        self.close()

__all__ = [
    "EDGE_FEATURES",
    "FEATURE_LAYOUT",
    "GRAPH_METADATA_KEYS",
    "GraphJSONLDataset",
    "collate_graphs",
    "validate_graph_record",
]

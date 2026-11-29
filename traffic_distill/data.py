"""Validated, variable-size records for offline traffic-policy distillation.

One JSONL record is one intersection decision, including a short state history.
The history is ordered oldest to newest.  Padding is added by the collator, not
stored in the source records.  Metadata identifies data splits but never enters
the student model as an input feature.
"""

import json
from pathlib import Path
from typing import Any, Dict, List, Mapping, Sequence

import numpy as np
import torch
from torch.utils.data import Dataset

from . import FEATURE_SCHEMA


METADATA_KEYS = ("network_id", "flow_id", "episode_id", "intersection_id")
FEATURE_LAYOUT = {
    "version": 1,
    "states": {"shape": "[history, movements, 8]", "order": "oldest_to_newest",
               "channels": ["active", "queue_in_storage_ratio", "queue_out_storage_ratio",
                            "moving_in_storage_ratio", "moving_out_storage_ratio",
                            "occupancy_in_proxy", "occupancy_out_proxy", "downstream_signal"]},
    "movement_static": {"shape": "[movements, 4]",
                        "channels": ["length_in/100m", "length_out/100m", "speed_in/15mps", "speed_out/15mps"]},
    "phase_movements": {"shape": "[phases, movements]", "values": "binary"},
    "phase_mask": {"shape": "[phases]", "true_means": "legal_candidate"},
    "topology": {"shape": "[7]", "channels": ["mean_length_in/100m", "mean_speed_in/15mps",
                "in_lane_count/10", "movement_count/20", "mean_length_out/100m",
                "mean_speed_out/15mps", "out_lane_count/10"]},
    "context": {"shape": "[2]", "channels": ["current_phase_seconds/60", "action_interval_seconds/10"]},
    "phase_ids": {"shape": "[phases]", "meaning": "simulator_phase_ids"},
    "history_padding": "right",
    "metadata_is_model_input": False,
}


def _numeric_array(record: Mapping[str, Any], key: str) -> np.ndarray:
    if key not in record:
        raise ValueError("missing required field: {}".format(key))
    try:
        values = np.asarray(record[key], dtype=np.float32)
    except (TypeError, ValueError, OverflowError) as error:
        raise ValueError("{} must be a rectangular numeric array".format(key)) from error
    if not np.isfinite(values).all():
        raise ValueError("{} contains nonfinite values".format(key))
    return values


def validate_record(record: Mapping[str, Any], require_targets: bool = True) -> None:
    """Reject ambiguous shapes, action mappings, and unusable supervision."""
    if not isinstance(record, Mapping):
        raise ValueError("each record must be a JSON object")
    if record.get("feature_schema") != FEATURE_SCHEMA:
        raise ValueError("record feature_schema must be " + FEATURE_SCHEMA)
    if require_targets:
        for key in METADATA_KEYS:
            if not isinstance(record.get(key), str) or not record[key]:
                raise ValueError("{} must be a nonempty string".format(key))
        step = record.get("step")
        if isinstance(step, bool) or not isinstance(step, int) or step < 0:
            raise ValueError("step must be a nonnegative integer")

    states = _numeric_array(record, "states")
    if states.ndim != 3 or states.shape[2] != 8 or min(states.shape[:2]) < 1:
        raise ValueError("states must have shape [H >= 1, M >= 1, 8]")
    movements = states.shape[1]
    static = _numeric_array(record, "movement_static")
    if static.shape != (movements, 4):
        raise ValueError("movement_static must have shape [M, 4]")
    incidence = _numeric_array(record, "phase_movements")
    if incidence.ndim != 2 or incidence.shape[1] != movements or incidence.shape[0] < 1:
        raise ValueError("phase_movements must have shape [P >= 1, M]")
    if not np.isin(incidence, (0.0, 1.0)).all():
        raise ValueError("phase_movements must contain only 0 or 1")
    phases = incidence.shape[0]
    raw_mask = np.asarray(record.get("phase_mask"))
    if raw_mask.shape != (phases,) or raw_mask.dtype != np.bool_:
        raise ValueError("phase_mask must contain P JSON booleans")
    if not raw_mask.any():
        raise ValueError("each record needs at least one legal phase")
    # An all-red phase has an empty incidence row but is still a valid action
    # if the simulator/teacher exposes it. Never silently renumber its actions.
    for key, width in (("topology", 7), ("context", 2)):
        if _numeric_array(record, key).shape != (width,):
            raise ValueError("{} must have shape [{}]".format(key, width))
    phase_ids = record.get("phase_ids")
    if not isinstance(phase_ids, (list, tuple)) or len(phase_ids) != phases:
        raise ValueError("phase_ids must contain P simulator phase IDs")
    if any(isinstance(value, bool) or not isinstance(value, int) for value in phase_ids):
        raise ValueError("phase_ids must contain integers")
    if len(set(phase_ids)) != phases:
        raise ValueError("phase_ids must be unique within an intersection")
    if require_targets:
        # The loss module owns supervision validation, including Q calibration
        # and exact correspondence between teacher and candidate phase IDs.
        from .losses import build_teacher_target

        build_teacher_target(record)


class JSONLRecordDataset(Dataset):
    """Small, eager prototype dataset with errors tied to source line numbers."""

    def __init__(self, path: str, require_targets: bool = True):
        self.path = Path(path)
        self.records: List[Dict[str, Any]] = []
        with self.path.open("r", encoding="utf-8") as source:
            for line_number, line in enumerate(source, start=1):
                if not line.strip():
                    continue
                try:
                    record = json.loads(line)
                    validate_record(record, require_targets=require_targets)
                except (ValueError, TypeError, KeyError) as error:
                    raise ValueError("{}:{}: {}".format(self.path, line_number, error)) from error
                self.records.append(record)
        if not self.records:
            raise ValueError("dataset is empty: {}".format(self.path))

    def __len__(self) -> int:
        return len(self.records)

    def __getitem__(self, index: int) -> Dict[str, Any]:
        return self.records[index]


class IndexedJSONLRecordDataset(Dataset):
    """Disk-backed JSONL dataset for corpora too large to expand in RAM.

    The initial scan validates every row and retains only byte offsets plus the
    metadata needed for split checks and balanced sampling. Full records are
    parsed on demand by the single-process DataLoader.
    """

    def __init__(self, path: str, require_targets: bool = True):
        self.path = Path(path)
        self.require_targets = require_targets
        self.offsets: List[int] = []
        self.metadata: List[Dict[str, Any]] = []
        self._source = None
        with self.path.open("rb") as source:
            line_number = 0
            while True:
                offset = source.tell()
                line = source.readline()
                if not line:
                    break
                line_number += 1
                if not line.strip():
                    continue
                try:
                    record = json.loads(line)
                    validate_record(record, require_targets=require_targets)
                except (ValueError, TypeError, KeyError) as error:
                    raise ValueError("{}:{}: {}".format(self.path, line_number, error)) from error
                self.offsets.append(offset)
                self.metadata.append({key: record.get(key) for key in METADATA_KEYS + ("step",)})
        if not self.offsets:
            raise ValueError("dataset is empty: {}".format(self.path))

    def __len__(self) -> int:
        return len(self.offsets)

    def __getitem__(self, index: int) -> Dict[str, Any]:
        if self._source is None or self._source.closed:
            self._source = self.path.open("rb")
        self._source.seek(self.offsets[index])
        line = self._source.readline()
        if not line:
            raise RuntimeError("indexed JSONL changed after indexing: {}".format(self.path))
        return json.loads(line)

    def __del__(self):
        source = getattr(self, "_source", None)
        if source is not None and not source.closed:
            source.close()


def collate_records(
    records: Sequence[Mapping[str, Any]],
    temperature: float = 2.0,
    teacher_mode: str = "best",
    quality_temperature: float = 1.0,
    hard_margin: float = 0.05,
    require_targets: bool = True,
) -> Dict[str, Any]:
    """Pad independent H/M/P dimensions; True masks always identify real data."""
    if not records:
        raise ValueError("cannot collate an empty batch")
    for record in records:
        validate_record(record, require_targets=False)
    batch_size = len(records)
    histories = max(len(record["states"]) for record in records)
    movements = max(len(record["movement_static"]) for record in records)
    phases = max(len(record["phase_ids"]) for record in records)
    batch: Dict[str, Any] = {
        "states": torch.zeros(batch_size, histories, movements, 8),
        "movement_static": torch.zeros(batch_size, movements, 4),
        "phase_movements": torch.zeros(batch_size, phases, movements),
        "history_mask": torch.zeros(batch_size, histories, dtype=torch.bool),
        "movement_mask": torch.zeros(batch_size, movements, dtype=torch.bool),
        "phase_mask": torch.zeros(batch_size, phases, dtype=torch.bool),
        "phase_ids": torch.full((batch_size, phases), -1, dtype=torch.long),
        "topology": torch.zeros(batch_size, 7),
        "context": torch.zeros(batch_size, 2),
        "metadata": [],
    }
    if require_targets:
        from .losses import build_teacher_target

        batch["teacher_target"] = torch.zeros(batch_size, phases)
        batch["hard_target"] = torch.full((batch_size,), -100, dtype=torch.long)
        batch["action_only"] = torch.zeros(batch_size, dtype=torch.bool)
    for index, record in enumerate(records):
        h = len(record["states"])
        m = len(record["movement_static"])
        p = len(record["phase_ids"])
        batch["states"][index, :h, :m] = torch.as_tensor(record["states"], dtype=torch.float32)
        batch["movement_static"][index, :m] = torch.as_tensor(record["movement_static"], dtype=torch.float32)
        batch["phase_movements"][index, :p, :m] = torch.as_tensor(record["phase_movements"], dtype=torch.float32)
        batch["history_mask"][index, :h] = True
        batch["movement_mask"][index, :m] = True
        batch["phase_mask"][index, :p] = torch.as_tensor(record["phase_mask"], dtype=torch.bool)
        batch["phase_ids"][index, :p] = torch.as_tensor(record["phase_ids"], dtype=torch.long)
        batch["topology"][index] = torch.as_tensor(record["topology"], dtype=torch.float32)
        batch["context"][index] = torch.as_tensor(record["context"], dtype=torch.float32)
        batch["metadata"].append({key: record.get(key) for key in METADATA_KEYS + ("step",)})
        if require_targets:
            target, hard_target = build_teacher_target(
                record,
                temperature=temperature,
                mode=teacher_mode,
                quality_temperature=quality_temperature,
                hard_margin=hard_margin,
            )
            batch["teacher_target"][index, :p] = target
            batch["hard_target"][index] = hard_target
            teachers = record["teachers"]
            if teacher_mode == "best":
                chosen = max(teachers, key=lambda teacher: float(teacher["quality"]))
                batch["action_only"][index] = chosen["kind"] == "action"
            else:
                batch["action_only"][index] = all(teacher["kind"] == "action" for teacher in teachers)
    return batch

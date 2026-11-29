"""Whole-network snapshots for phase-to-phase communication distillation.

One JSONL line is one graph at one simulator decision. Nodes keep the copied
local observation schema. Directed edges refer to local node/phase indices;
the collator shifts only node indices when packing independent graphs.
"""

import json
from pathlib import Path
from typing import Any, Dict, List, Mapping, Sequence

import numpy as np
import torch
from torch.utils.data import Dataset

from . import FEATURE_SCHEMA
from .local_data import FEATURE_LAYOUT as LOCAL_FEATURE_LAYOUT
from .local_data import collate_records, validate_record


GRAPH_METADATA_KEYS = ("network_id", "flow_id", "episode_id", "step")
EDGE_FEATURES = [
    "source_release_fraction", "target_drain_fraction", "joint_fraction",
    "mean_length/100m", "mean_speed/15mps", "shared_lane_count/10",
    "occupancy_proxy", "queue_storage_ratio",
]
FEATURE_LAYOUT = {
    "version": 1,
    "sample_unit": "whole_network_snapshot",
    "local_observation": LOCAL_FEATURE_LAYOUT,
    "edge_index": {
        "shape": "[edges, 4]",
        "columns": ["source_node", "target_node", "source_phase", "target_phase"],
        "direction": "vehicles travel source -> target",
    },
    "edge_features": {"shape": "[edges, 8]", "channels": EDGE_FEATURES},
    "current_phase_mask": {"shape": "[nodes, phases]", "meaning": "candidate equals actual simulator phase"},
    "current_phase_known": {"shape": "[nodes]", "meaning": "actual simulator phase metadata supplied"},
    "phase_status_mapping": "actual_simulator_phase ID only maps to candidate equality, never a numeric embedding",
    "metadata_is_model_input": False,
}


def _merged_nodes(record: Mapping[str, Any]) -> List[Dict[str, Any]]:
    nodes = []
    for node in record["nodes"]:
        merged = dict(node)
        for key in GRAPH_METADATA_KEYS:
            if key in record:
                if key in node and node[key] != record[key]:
                    raise ValueError("node {} disagrees with graph snapshot".format(key))
                merged[key] = record[key]
        nodes.append(merged)
    return nodes


def _index(edge: Mapping[str, Any], key: str, upper: int) -> int:
    value = edge.get(key)
    if isinstance(value, bool) or not isinstance(value, int) or not 0 <= value < upper:
        raise ValueError("edge {} must be an integer in [0, {})".format(key, upper))
    return value


def validate_graph_record(record: Mapping[str, Any], require_targets: bool = True) -> None:
    """Reject cross-time nodes, broken indices and physically invalid links."""
    if not isinstance(record, Mapping):
        raise ValueError("each graph record must be a JSON object")
    if record.get("feature_schema") != FEATURE_SCHEMA:
        raise ValueError("graph feature_schema must be " + FEATURE_SCHEMA)
    for key in GRAPH_METADATA_KEYS[:-1]:
        if require_targets or key in record:
            if not isinstance(record.get(key), str) or not record[key]:
                raise ValueError("graph {} must be a nonempty string".format(key))
    if require_targets or "step" in record:
        step = record.get("step")
        if isinstance(step, bool) or not isinstance(step, int) or step < 0:
            raise ValueError("graph step must be a nonnegative integer")
    nodes = record.get("nodes")
    if not isinstance(nodes, (list, tuple)) or not nodes:
        raise ValueError("graph nodes must be a nonempty list")
    if any(not isinstance(node, Mapping) for node in nodes):
        raise ValueError("graph nodes must be JSON objects")
    merged = _merged_nodes(record)
    identities, simulator_times = [], []
    for node in merged:
        identity = node.get("intersection_id")
        if not isinstance(identity, str) or not identity:
            raise ValueError("each node needs a nonempty intersection_id")
        identities.append(identity)
        validate_record(node, require_targets=require_targets)
        metadata = node.get("metadata", {})
        if not isinstance(metadata, Mapping):
            raise ValueError("node metadata must be an object")
        if "actual_simulator_phase" in metadata:
            actual = metadata["actual_simulator_phase"]
            if isinstance(actual, bool) or not isinstance(actual, int):
                raise ValueError("metadata.actual_simulator_phase must be an integer")
        if "simulator_time" in metadata:
            simulator_times.append(metadata["simulator_time"])
    if len(set(identities)) != len(identities):
        raise ValueError("intersection_id must be unique within a graph")
    root_time = record.get("metadata", {})
    if not isinstance(root_time, Mapping):
        raise ValueError("graph metadata must be an object")
    if "simulator_time" in root_time:
        simulator_times.append(root_time["simulator_time"])
    if "simulator_time" in record:
        simulator_times.append(record["simulator_time"])
    for value in simulator_times:
        if isinstance(value, bool) or not isinstance(value, (int, float)) or not np.isfinite(value) or value < 0:
            raise ValueError("simulator_time must be a finite nonnegative number")
    if simulator_times and any(value != simulator_times[0] for value in simulator_times):
        raise ValueError("all nodes and graph must share the same simulator_time")
    # Inference can omit graph IDs. Any supplied node metadata must still
    # describe one snapshot, never a mixture of simulator runs or timesteps.
    for key in GRAPH_METADATA_KEYS:
        present = [node[key] for node in merged if key in node]
        if present and any(value != present[0] for value in present):
            raise ValueError("all nodes must share the same {}".format(key))
    edges = record.get("edges")
    if not isinstance(edges, (list, tuple)):
        raise ValueError("graph edges must be a list (possibly empty)")
    seen = set()
    for edge in edges:
        if not isinstance(edge, Mapping):
            raise ValueError("each edge must be a JSON object")
        source = _index(edge, "source", len(nodes))
        target = _index(edge, "target", len(nodes))
        if source == target:
            raise ValueError("communication edges must connect different intersections")
        source_phase = _index(edge, "source_phase", len(nodes[source]["phase_ids"]))
        target_phase = _index(edge, "target_phase", len(nodes[target]["phase_ids"]))
        identity = (source, target, source_phase, target_phase)
        if identity in seen:
            raise ValueError("duplicate phase-to-phase edge: {}".format(identity))
        seen.add(identity)
        try:
            features = np.asarray(edge.get("features"), dtype=np.float32)
        except (TypeError, ValueError, OverflowError) as error:
            raise ValueError("edge features must be eight finite numeric values") from error
        if features.shape != (8,) or not np.isfinite(features).all():
            raise ValueError("edge features must be eight finite numeric values")
        if ((features[:3] < 0) | (features[:3] > 1)).any():
            raise ValueError("edge release/drain/joint fractions must be in [0, 1]")
        if features[2] > min(features[0], features[1]) + 1e-6:
            raise ValueError("edge joint fraction cannot exceed release or drain fraction")
        if features[0] == features[1] == 0:
            raise ValueError("edge requires source release or target drain support")
        if (features[3:6] <= 0).any():
            raise ValueError("edge length, speed and shared-lane count must be positive")
        if not 0 <= features[6] <= 1 or features[7] < 0:
            raise ValueError("edge occupancy must be in [0, 1] and queue ratio nonnegative")
        if "lanes" in edge:
            lanes = edge["lanes"]
            if not isinstance(lanes, (list, tuple)) or any(not isinstance(lane, str) or not lane for lane in lanes):
                raise ValueError("edge lanes metadata must be a list of nonempty strings")


class GraphJSONLDataset(Dataset):
    """Eager prototype dataset; the sampling unit is an intact graph."""

    def __init__(self, path: str, require_targets: bool = True):
        self.path = Path(path)
        self.records: List[Dict[str, Any]] = []
        with self.path.open("r", encoding="utf-8") as source:
            for line_number, line in enumerate(source, start=1):
                if not line.strip():
                    continue
                try:
                    record = json.loads(line)
                    validate_graph_record(record, require_targets=require_targets)
                except (ValueError, TypeError, KeyError) as error:
                    raise ValueError("{}:{}: {}".format(self.path, line_number, error)) from error
                self.records.append(record)
        if not self.records:
            raise ValueError("dataset is empty: {}".format(self.path))

    def __len__(self) -> int:
        return len(self.records)

    def __getitem__(self, index: int) -> Dict[str, Any]:
        return self.records[index]


class IndexedGraphJSONLDataset(Dataset):
    """Validated, disk-backed graph dataset with low resident memory use."""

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
                    validate_graph_record(record, require_targets=require_targets)
                except (ValueError, TypeError, KeyError) as error:
                    raise ValueError("{}:{}: {}".format(self.path, line_number, error)) from error
                self.offsets.append(offset)
                self.metadata.append({key: record.get(key) for key in GRAPH_METADATA_KEYS})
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
            raise RuntimeError("indexed graph JSONL changed after indexing: {}".format(self.path))
        return json.loads(line)

    def __del__(self):
        source = getattr(self, "_source", None)
        if source is not None and not source.closed:
            source.close()


def collate_graphs(
    records: Sequence[Mapping[str, Any]], temperature: float = 2.0,
    teacher_mode: str = "best", quality_temperature: float = 1.0,
    hard_margin: float = 0.05, require_targets: bool = True,
) -> Dict[str, Any]:
    """Pack disconnected snapshots without creating cross-graph links."""
    if not records:
        raise ValueError("cannot collate an empty graph batch")
    nodes, edge_index, edge_features, graph_index, graph_metadata = [], [], [], [], []
    for graph, record in enumerate(records):
        validate_graph_record(record, require_targets=require_targets)
        offset = len(nodes)
        nodes.extend(_merged_nodes(record))
        graph_index.extend([graph] * len(record["nodes"]))
        graph_metadata.append({key: record.get(key) for key in GRAPH_METADATA_KEYS})
        for edge in record["edges"]:
            edge_index.append([edge["source"] + offset, edge["target"] + offset,
                               edge["source_phase"], edge["target_phase"]])
            edge_features.append(edge["features"])
    batch = collate_records(nodes, temperature=temperature, teacher_mode=teacher_mode,
                            quality_temperature=quality_temperature, hard_margin=hard_margin,
                            require_targets=require_targets)
    current_phase_mask = torch.zeros_like(batch["phase_mask"])
    current_phase_known = torch.zeros(len(nodes), dtype=torch.bool)
    for index, node in enumerate(nodes):
        metadata = node.get("metadata", {})
        if "actual_simulator_phase" in metadata:
            actual = metadata["actual_simulator_phase"]
            if isinstance(actual, bool) or not isinstance(actual, int):
                raise ValueError("metadata.actual_simulator_phase must be an integer")
            current_phase_known[index] = True
            for phase, phase_id in enumerate(node["phase_ids"]):
                current_phase_mask[index, phase] = phase_id == actual
    batch.update({
        "edge_index": torch.tensor(edge_index, dtype=torch.long).reshape(-1, 4),
        "edge_features": torch.tensor(edge_features, dtype=torch.float32).reshape(-1, 8),
        "graph_index": torch.tensor(graph_index, dtype=torch.long),
        "graph_metadata": graph_metadata,
        "current_phase_mask": current_phase_mask,
        "current_phase_known": current_phase_known,
    })
    return batch

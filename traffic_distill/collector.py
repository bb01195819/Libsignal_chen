"""Opt-in hooks for collecting aligned, same-state teacher demonstrations.

No simulator is created and no existing trainer is modified. The surrounding
rollout owns model loading, episode resets, deterministic teacher observations,
and execution of a chosen behavior policy. Validation-derived ``quality`` and
Q ``scale`` must be supplied by that experiment, never guessed from raw Q size.
"""

from copy import deepcopy
import json
import math
from numbers import Integral
import os
from pathlib import Path
import tempfile

import numpy as np


class AtomicJSONLWriter:
    """Publish a complete JSONL only after successful context-manager exit.

    Publication is an exclusive hard link on the same filesystem: existing
    destinations are never overwritten, including a concurrent creation race.
    An exception discards only this writer's own unpublished temporary file.
    """

    def __init__(self, path):
        self.path = Path(path)
        self._file = None
        self._temporary = None

    def __enter__(self):
        if self._file is not None:
            raise RuntimeError("Writer is already open")
        if self.path.exists():
            raise FileExistsError(self.path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        fd, temporary = tempfile.mkstemp(prefix=f".{self.path.name}.", suffix=".tmp",
                                         dir=str(self.path.parent))
        self._temporary = Path(temporary)
        self._file = os.fdopen(fd, "w", encoding="utf-8")
        return self

    def write(self, record):
        if self._file is None:
            raise RuntimeError("Use AtomicJSONLWriter inside a with block")
        encoded = json.dumps(record, ensure_ascii=False, allow_nan=False, separators=(",", ":"))
        self._file.write(encoded + "\n")

    def __exit__(self, exc_type, exc, traceback):
        try:
            if exc_type is None:
                self._file.flush()
                os.fsync(self._file.fileno())
            self._file.close()
            if exc_type is None:
                os.link(str(self._temporary), str(self.path))
        finally:
            if self._file is not None and not self._file.closed:
                self._file.close()
            if self._temporary is not None:
                self._temporary.unlink(missing_ok=True)
            self._file = None
            self._temporary = None
        return False


def _teacher_record(record, phase_ids, phase_mask):
    """Reject ambiguous action alignment before publishing demonstrations."""
    item = deepcopy(record)
    if not isinstance(item.get("id"), str) or not item["id"]:
        raise ValueError("Each teacher needs a nonempty string id")
    if item.get("phase_ids") != phase_ids:
        raise ValueError(f"Teacher {item['id']} phase_ids do not exactly match student action order")
    quality = float(item.get("quality", float("nan")))
    if not math.isfinite(quality):
        raise ValueError("Teacher quality must be finite; use a common held-out metric")
    item["quality"] = quality
    kind = item.get("kind")
    if kind in ("q", "policy"):
        values = np.asarray(item.get("values"), dtype=float)
        if values.shape != (len(phase_ids),) or not np.isfinite(values).all():
            raise ValueError("Teacher values need one finite value per aligned action")
        if kind == "q":
            scale = float(item.get("scale", float("nan")))
            if not math.isfinite(scale) or scale <= 0:
                raise ValueError("Q teachers need an explicit positive validation-calibrated scale")
            item["scale"] = scale
        elif np.any(values < 0) or values[np.asarray(phase_mask, dtype=bool)].sum() <= 0:
            raise ValueError("Policy teacher must assign positive probability mass to legal actions")
        item["values"] = values.tolist()
    elif kind == "action":
        action = item.get("action")
        if (isinstance(action, bool) or not isinstance(action, Integral) or
                not 0 <= action < len(phase_ids) or not phase_mask[action]):
            raise ValueError("Teacher action must be a legal aligned local action index")
        item["action"] = int(action)
    else:
        raise ValueError("Teacher kind must be q, policy, or action")
    return item


class DecisionCollector:
    """Capture all local states before querying teachers on the frozen world.

    ``teacher_query(iid, observation)`` returns a list of teacher records. It may
    call each teacher's own observation generator on the same simulator world;
    it must not step/reset the simulator. This makes labels counterfactual
    proposals on one state, not actions taken in unrelated teacher trajectories.
    The simulator time check catches advances; callers must also refrain from
    changing phases directly inside the callback.
    """

    def __init__(self, adapter, writer, *, network_id, flow_id, episode_id):
        self.adapter = adapter
        self.writer = writer
        self.identity = {}
        for key, value in (("network_id", network_id), ("flow_id", flow_id),
                           ("episode_id", episode_id)):
            if not isinstance(value, str) or not value:
                raise ValueError(f"{key} must be a nonempty string")
            self.identity[key] = value
        self._written = set()

    def capture(self, step, teacher_query, intersection_ids=None, phase_masks=None):
        ids = list(self.adapter.layouts if intersection_ids is None else intersection_ids)
        if not ids or len(set(ids)) != len(ids):
            raise ValueError("intersection_ids must be nonempty and unique")
        if any((iid, step) in self._written for iid in ids):
            raise ValueError("This episode/decision/intersection was already collected")
        counts = self.adapter.world.eng.get_lane_vehicle_count()
        queues = self.adapter.world.eng.get_lane_waiting_vehicle_count()
        clock = self.adapter._time()
        before_phases = {iid: inter._current_phase
                         for iid, inter in self.adapter.world.id2intersection.items()}
        observations = {
            iid: self.adapter.observe(iid, step, lane_count=counts,
                                      lane_waiting_count=queues,
                                      phase_mask=None if phase_masks is None else phase_masks[iid])
            for iid in ids
        }
        records = []
        for iid in ids:
            observation = observations[iid]
            teachers = teacher_query(iid, deepcopy(observation))
            if not isinstance(teachers, (list, tuple)) or not teachers:
                raise ValueError("teacher_query must return a nonempty list of teacher records")
            teachers = [_teacher_record(t, observation["phase_ids"], observation["phase_mask"])
                        for t in teachers]
            if len({t["id"] for t in teachers}) != len(teachers):
                raise ValueError("Teacher IDs must be unique for each state")
            if self.adapter._time() != clock:
                raise RuntimeError("Teacher callback advanced simulator; labels are not same-state")
            if any(inter._current_phase != before_phases[j]
                   for j, inter in self.adapter.world.id2intersection.items()):
                raise RuntimeError("Teacher callback changed signal phase; labels are not same-state")
            records.append(dict(observation, **self.identity,
                                intersection_id=iid, step=int(step), teachers=teachers))
        for record in records:
            self.writer.write(record)
            self._written.add((record["intersection_id"], step))
        return records


def query_q_teacher(agent, teacher_id, *, scale, quality, expected_phase_ids,
                    observation=None, phase=None, executed_action=None,
                    quality_source=None):
    """Read DQN/PressLight-family logits without epsilon sampling or gradients.

    ``observation`` and ``phase`` are the teacher's *own* generator inputs, not
    student movement features. If omitted, the current agent generators supply
    them; attached agents must share the collector's frozen World instance.
    Each Q teacher requires a fixed positive calibration scale, estimated on
    validation states for that teacher/scenario. Cross-teacher raw Q magnitudes
    are not a teacher-quality metric.

    A guarded policy can override Q argmax. It is explicitly rejected unless
    its actual final selected ``executed_action`` is supplied, in which case
    only that hard action is recorded. Do not pass the simulator's stale phase
    during a clearance transition as the final selected action.
    """
    import torch

    family = {cls.__name__ for cls in type(agent).__mro__}
    if not family.intersection({"DQNAgent", "PressLightAgent"}):
        raise TypeError("Built-in query supports LibSignal DQN/PressLight only; use a custom callback")
    inter = getattr(agent, "inter", None)
    if inter is None:
        inter = agent.world.id2intersection[agent.id]
    phase_ids = [int(x) for x in inter.phases]
    if list(expected_phase_ids) != phase_ids or agent.action_space.n != len(phase_ids):
        raise ValueError("Teacher's simulator phase IDs/action count do not match the observation")
    quality = float(quality)
    if not math.isfinite(quality):
        raise ValueError("Teacher quality must be finite")
    record = {"id": teacher_id, "quality": quality, "phase_ids": phase_ids}
    if quality_source is not None:
        record["quality_source"] = str(quality_source)
    guarded = any("guard" in name.lower() for name in family)
    if guarded and executed_action is None:
        raise ValueError("Guarded policy requires its final executed_action; raw Q is not its behavior")
    if executed_action is not None:
        action = np.asarray(executed_action)
        if action.size != 1:
            raise ValueError("executed_action must contain exactly one local action")
        scalar = action.item()
        if isinstance(scalar, bool) or not isinstance(scalar, Integral) or not 0 <= scalar < len(phase_ids):
            raise ValueError("executed_action must be an integer within the local action set")
        record.update(kind="action", action=int(scalar))
        return record
    scale = float(scale)
    if not math.isfinite(scale) or scale <= 0:
        raise ValueError("Q scale must be finite and positive")
    ob = np.asarray(agent.get_ob() if observation is None else observation, dtype=np.float32)
    if ob.ndim == 1:
        ob = ob[None, :]
    if ob.ndim != 2 or ob.shape[0] != 1:
        raise ValueError("A local teacher observation must have shape [1, features]")
    if agent.phase:
        current = np.asarray(agent.get_phase() if phase is None else phase)
        if current.size != 1:
            raise ValueError("A local teacher needs exactly one current phase")
        value = current.item()
        if not isinstance(value, Integral) or not 0 <= value < len(phase_ids):
            raise ValueError("Teacher current phase must be an integer local action index")
        if agent.one_hot:
            phase_feature = np.eye(len(phase_ids), dtype=np.float32)[[int(value)]]
        else:
            phase_feature = np.asarray([[value]], dtype=np.float32)
        ob = np.concatenate((ob, phase_feature), axis=1)
    if ob.shape[1] != agent.ob_length or not np.isfinite(ob).all():
        raise ValueError(f"Teacher input expected {agent.ob_length} finite features, got {ob.shape}")
    parameters = list(agent.model.parameters())
    device = parameters[0].device if parameters else torch.device("cpu")
    # Preserve mixed per-submodule train/eval states, not just the root flag.
    training_states = [(module, module.training) for module in agent.model.modules()]
    try:
        agent.model.eval()
        with torch.no_grad():
            values = agent.model(torch.as_tensor(ob, dtype=torch.float32, device=device), train=False)
            values = values.detach().cpu().numpy()
    finally:
        for module, training in training_states:
            module.training = training
    if values.shape != (1, len(phase_ids)) or not np.isfinite(values).all():
        raise ValueError("Teacher returned nonfinite or incorrectly shaped Q values")
    record.update(kind="q", values=values[0].astype(float).tolist(), scale=scale)
    return record

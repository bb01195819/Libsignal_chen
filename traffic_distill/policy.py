"""Load a locally trained student for an existing CityFlow decision loop."""

import torch

from . import FEATURE_SCHEMA
from .data import collate_records
from .model import ModelConfig, UniversalSignalStudent


class StudentPolicy:
    """Inference bridge; world.step still owns phase transitions/clearance.

    Call reset at every episode/flow boundary. observe() is stateful history;
    one call to act() is one simultaneous network decision. No teacher is
    required at deployment. Load trusted local checkpoints only (torch.load).
    """

    def __init__(self, model, adapter, device="cpu"):
        self.model = model.to(device).eval()
        self.adapter = adapter
        self.device = torch.device(device)

    @classmethod
    def from_checkpoint(cls, path, adapter, device="cpu"):
        checkpoint = torch.load(path, map_location="cpu")
        if checkpoint.get("feature_schema") != FEATURE_SCHEMA:
            raise ValueError("checkpoint has a different feature/normalization schema")
        model = UniversalSignalStudent(ModelConfig(**checkpoint["model_config"]))
        model.load_state_dict(checkpoint["model_state_dict"])
        return cls(model, adapter, device)

    def reset(self):
        self.adapter.reset()

    def act(self, intersection_ids, step, phase_masks=None):
        counts = self.adapter.world.eng.get_lane_vehicle_count()
        waiting = self.adapter.world.eng.get_lane_waiting_vehicle_count()
        records = [self.adapter.observe(
            iid, step, lane_count=counts, lane_waiting_count=waiting,
            phase_mask=None if phase_masks is None else phase_masks[iid],
        ) for iid in intersection_ids]
        batch = collate_records(records, require_targets=False)
        batch = {key: value.to(self.device) if isinstance(value, torch.Tensor) else value
                 for key, value in batch.items()}
        actions = self.model.act(batch).cpu().tolist()
        return dict(zip(intersection_ids, actions))

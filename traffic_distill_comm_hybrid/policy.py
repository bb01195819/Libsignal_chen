"""Teacher-free deterministic deployment for V5 hybrid checkpoints."""

from pathlib import Path

import torch

from traffic_distill_comm.data import collate_graphs

from . import FEATURE_SCHEMA, MODEL_VARIANT
from .model import CommunicationActor, CommunicationConfig


class HybridCommunicationPolicy:
    """Deploy only the actor; the training critic and DQN teachers are absent."""

    def __init__(self, actor, adapter, device="cpu"):
        self.device = torch.device(device)
        self.actor = actor.to(self.device).eval()
        self.adapter = adapter

    @classmethod
    def from_checkpoint(cls, path, adapter, device="cpu"):
        checkpoint = torch.load(
            Path(path), map_location="cpu", weights_only=False
        )
        if checkpoint.get("feature_schema") != FEATURE_SCHEMA:
            raise ValueError("expected a phase-communication graph checkpoint")
        if checkpoint.get("model_variant") != MODEL_VARIANT:
            raise ValueError("expected a {} checkpoint".format(MODEL_VARIANT))
        config = checkpoint.get("actor_model_config")
        state = checkpoint.get("actor_state_dict")
        if not isinstance(config, dict) or not isinstance(state, dict):
            raise ValueError("hybrid checkpoint is missing actor config or weights")
        actor = CommunicationActor(CommunicationConfig(**config))
        actor.load_state_dict(state, strict=True)
        if any(not torch.isfinite(value).all() for value in actor.state_dict().values()):
            raise ValueError("hybrid actor contains nonfinite weights")
        return cls(actor, adapter, device=device)

    def reset(self):
        self.adapter.reset()

    @torch.no_grad()
    def act(self, step, phase_masks=None):
        snapshot = self.adapter.observe_network(step, phase_masks=phase_masks)
        batch = collate_graphs([snapshot], require_targets=False)
        batch = {
            key: value.to(self.device) if torch.is_tensor(value) else value
            for key, value in batch.items()
        }
        self.actor.eval()
        logits = self.actor(batch)["logits"]
        selected = logits.argmax(-1).cpu().tolist()
        actions = {
            node["intersection_id"]: action
            for node, action in zip(snapshot["nodes"], selected)
        }
        for node, action in zip(snapshot["nodes"], selected):
            if not node["phase_mask"][action]:
                raise RuntimeError("masked actor selected an illegal action")
        return actions


__all__ = ["HybridCommunicationPolicy"]

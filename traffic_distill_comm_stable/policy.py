"""Deployment API that rejects raw or non-V4 communication checkpoints."""

import torch

from traffic_distill_comm.policy import CommunicationPolicy as V2CommunicationPolicy
from traffic_distill_comm.policy import attention_trace

from . import FEATURE_SCHEMA, MODEL_VARIANT
from .model import CommunicationConfig, CommunicationStudent


class CommunicationPolicy(V2CommunicationPolicy):
    """V2 inference with strict stable-checkpoint provenance checks."""

    @classmethod
    def from_checkpoint(cls, path, adapter, device="cpu"):
        checkpoint = torch.load(path, map_location="cpu")
        if checkpoint.get("feature_schema") != FEATURE_SCHEMA:
            raise ValueError("expected a phase-communication checkpoint")
        if checkpoint.get("model_variant") != MODEL_VARIANT:
            raise ValueError("expected a {} checkpoint".format(MODEL_VARIANT))
        if checkpoint.get("deployment_weights") != "exponential_moving_average":
            raise ValueError("stable deployment requires EMA model_state_dict weights")
        model = CommunicationStudent(CommunicationConfig(**checkpoint["model_config"]))
        model.load_state_dict(checkpoint["model_state_dict"], strict=True)
        return cls(model, adapter, device)

__all__ = ["CommunicationPolicy", "attention_trace"]

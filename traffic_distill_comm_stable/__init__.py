"""Stable-training variant of the V2 phase-communication student.

The observation schema and neural network are intentionally identical to
``traffic_distill_comm``.  This package changes the optimization, validation,
and checkpoint-selection recipe so existing V2 graph JSONL can be reused.
"""

from traffic_distill_comm import BASE_FEATURE_SCHEMA, FEATURE_SCHEMA

MODEL_VARIANT = "phase_comm_stable_v1"

__all__ = ["BASE_FEATURE_SCHEMA", "FEATURE_SCHEMA", "MODEL_VARIANT"]

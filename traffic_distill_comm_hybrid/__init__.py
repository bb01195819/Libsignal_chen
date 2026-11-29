"""V5 teacher-guided, outcome-aware phase-communication policy.

V5 keeps the V2/V4 actor parameterization and observation schema.  The new
parameters belong only to a centralized graph critic, so a validated V4 EMA
checkpoint can initialize the actor without silently dropping actor weights.
"""

from traffic_distill_comm_stable import (
    BASE_FEATURE_SCHEMA,
    FEATURE_SCHEMA,
    MODEL_VARIANT as PARENT_MODEL_VARIANT,
)


MODEL_VARIANT = "phase_comm_hybrid_v1"


__all__ = [
    "BASE_FEATURE_SCHEMA",
    "FEATURE_SCHEMA",
    "MODEL_VARIANT",
    "PARENT_MODEL_VARIANT",
]

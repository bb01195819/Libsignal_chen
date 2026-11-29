"""Independent pressure-guided, residual phase communication student.

Input schema intentionally matches the communication baseline: the extra
heuristic uses only existing observations, so demonstrations can be shared.
Checkpoints are architecture-specific, unlike the compatible JSONL inputs.
"""

BASE_FEATURE_SCHEMA = "unicorn_cityflow_proxy_v1"
FEATURE_SCHEMA = "unicorn_cityflow_phase_comm_v1"

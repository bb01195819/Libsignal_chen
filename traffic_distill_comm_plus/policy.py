"""Synchronous network inference and phase-level communication traces."""

from collections import defaultdict

import torch

from . import FEATURE_SCHEMA
from .data import collate_graphs
from .model import CommunicationConfig, CommunicationStudent


def attention_trace(snapshot, batch, output, top_k=3):
    """Describe LAST communication round, averaged across heads, for one graph.

    Weights are conditional model attention, not measured causal effects.
    They normalize per receiving phase within EACH channel, including a null
    alternative. top_k truncates the display and does not renormalize weights.
    """
    if isinstance(top_k, bool) or not isinstance(top_k, int) or top_k < 1:
        raise ValueError("top_k must be a positive integer")
    nodes = snapshot["nodes"]
    alpha_in = output["incoming_attention"].detach().cpu().mean(-1).tolist()
    alpha_out = output["outgoing_attention"].detach().cpu().mean(-1).tolist()
    null_in = output["incoming_null_attention"].detach().cpu().mean(-1)
    null_out = output["outgoing_null_attention"].detach().cpu().mean(-1)
    local_probs = output["local_logits"].softmax(-1).detach().cpu()
    final_probs = output["logits"].softmax(-1).detach().cpu()
    incoming, outgoing = defaultdict(list), defaultdict(list)
    for k, edge in enumerate(snapshot["edges"]):
        s, t, p, q = (edge[key] for key in ("source", "target", "source_phase", "target_phase"))
        shared = {"lanes": edge.get("lanes", []),
                  "source_release_fraction": edge["features"][0],
                  "target_drain_fraction": edge["features"][1],
                  "joint_fraction": edge["features"][2]}
        if alpha_in[k] > 0:
            incoming[t, q].append(dict(shared, intersection_id=nodes[s]["intersection_id"],
                                       phase_id=nodes[s]["phase_ids"][p], attention=alpha_in[k]))
        if alpha_out[k] > 0:
            outgoing[s, p].append(dict(shared, intersection_id=nodes[t]["intersection_id"],
                                       phase_id=nodes[t]["phase_ids"][q], attention=alpha_out[k]))
    rows = []
    for i, node in enumerate(nodes):
        for p, phase_id in enumerate(node["phase_ids"]):
            actual = node.get("metadata", {}).get("actual_simulator_phase")
            rows.append({
                "intersection_id": node["intersection_id"], "phase_id": phase_id,
                "legal": bool(node["phase_mask"][p]),
                "currently_active": None if actual is None else phase_id == actual,
                "initial_local_probability": float(local_probs[i, p]),
                "final_probability": float(final_probs[i, p]),
                "heuristic_logit_adjustment": float(output["heuristic_logits"][i, p].detach().cpu()),
                "incoming": sorted(incoming[i, p], key=lambda r: r["attention"], reverse=True)[:top_k],
                "outgoing": sorted(outgoing[i, p], key=lambda r: r["attention"], reverse=True)[:top_k],
                "incoming_null_attention": float(null_in[i, p]),
                "outgoing_null_attention": float(null_out[i, p]),
            })
    return {"interpretation": "Conditional attention, not causal effect; top-k excludes remaining mass. "
                              "A zero residual communication scale means attention does not affect the decision.",
            "heuristic_scale": float(output["heuristic_scale"].detach().cpu()),
            "communication_scales": output["communication_scales"].detach().cpu().tolist(),
            "round": "last", "phases": rows}


class CommunicationPolicy:
    """World.step owns actuation; communication reads a frozen network snapshot.

    This prototype computes messaging in one process. Distributed deployment
    would need to transport the same phase embeddings/intent/edge context and
    provide synchronized observations. No socket or network service is created.
    """

    def __init__(self, model, adapter, device="cpu"):
        self.model = model.to(device).eval()
        self.adapter = adapter
        self.device = torch.device(device)

    @classmethod
    def from_checkpoint(cls, path, adapter, device="cpu"):
        checkpoint = torch.load(path, map_location="cpu")
        if checkpoint.get("feature_schema") != FEATURE_SCHEMA:
            raise ValueError("expected a phase-communication checkpoint, not a local-only student")
        if "communication_scale" not in checkpoint.get("model_state_dict", {}):
            raise ValueError("expected an enhanced phase-communication checkpoint; baseline input data is compatible, weights are not")
        model = CommunicationStudent(CommunicationConfig(**checkpoint["model_config"]))
        model.load_state_dict(checkpoint["model_state_dict"])
        return cls(model, adapter, device)

    def reset(self):
        self.adapter.reset()

    @torch.no_grad()
    def act(self, step, phase_masks=None, return_attention=False, top_k=3):
        snapshot = self.adapter.observe_network(step, phase_masks=phase_masks)
        batch = collate_graphs([snapshot], require_targets=False)
        batch = {key: value.to(self.device) if isinstance(value, torch.Tensor) else value
                 for key, value in batch.items()}
        self.model.eval()
        output = self.model(batch, return_attention=return_attention)
        selected = output["logits"].argmax(-1).cpu().tolist()
        actions = {node["intersection_id"]: action for node, action in zip(snapshot["nodes"], selected)}
        if return_attention:
            return {"actions": actions, "communication": attention_trace(snapshot, batch, output, top_k)}
        return actions

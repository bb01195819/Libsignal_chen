"""Sparse directional phase-to-phase messaging over physical lane connections.

All nodes first encode their current/past observations, then exchange messages
synchronously. Candidate intents come from this student, never teacher labels
or unavailable future joint actions. Incoming and outgoing attention share an
edge list but learn separate directional functions.
"""

from dataclasses import asdict, dataclass
import math

import torch
from torch import nn

from .local_model import ModelConfig, UniversalSignalStudent


@dataclass
class CommunicationConfig(ModelConfig):
    communication_rounds: int = 1
    communication_enabled: bool = True
    heuristic_enabled: bool = True
    residual_communication: bool = True
    heuristic_initial_scale: float = 0.1
    spillback_weight: float = 0.5

    def __post_init__(self):
        super().__post_init__()
        if (isinstance(self.communication_rounds, bool)
                or not isinstance(self.communication_rounds, int)
                or self.communication_rounds < 1):
            raise ValueError("communication_rounds must be a positive integer")
        if not math.isfinite(self.heuristic_initial_scale) or abs(self.heuristic_initial_scale) >= 2:
            raise ValueError("heuristic_initial_scale must be finite and strictly between -2 and 2")
        if not math.isfinite(self.spillback_weight) or self.spillback_weight < 0:
            raise ValueError("spillback_weight must be nonnegative and finite")


def phase_pressure_prior(batch, spillback_weight=0.5):
    """Bounded queue/backpressure hint, NOT a theoretical max-pressure policy.

    Only the last real frame is read. All features already use lane storage
    normalization. Mean pooling limits phase-size bias; shared-lane turn
    duplication remains an observation limitation, not true per-turn demand.
    Legal centering removes the irrelevant common logit offset. No label or
    network/intersection identity is used. Empty service phases get raw zero.
    """
    if not math.isfinite(spillback_weight) or spillback_weight < 0:
        raise ValueError("spillback_weight must be nonnegative and finite")
    states = batch["states"]
    mask = batch["phase_mask"].bool()
    movement_mask = batch["movement_mask"].bool()
    frames = batch["history_mask"].sum(-1) - 1
    latest = states[torch.arange(len(states), device=states.device), frames]
    latest = latest.masked_fill(~movement_mask[..., None], 0)
    q_in, q_out = latest[..., 1], latest[..., 2]
    occupancy_out = latest[..., 6].clamp(0, 1)
    pressure = (q_in - q_out - spillback_weight * q_in * occupancy_out).clamp(-2, 2)
    incidence = batch["phase_movements"].to(states.dtype).masked_fill(~movement_mask[:, None], 0)
    incidence = incidence.masked_fill(~mask[..., None], 0)
    raw = (incidence * pressure[:, None]).sum(-1) / incidence.sum(-1).clamp_min(1)
    legal_mean = raw.masked_fill(~mask, 0).sum(-1, keepdim=True) / mask.sum(-1, keepdim=True).clamp_min(1)
    centered = (raw - legal_mean).masked_fill(~mask, 0)
    return centered / centered.abs().amax(-1, keepdim=True).clamp_min(1)


class DirectionalPhaseAttention(nn.Module):
    """O(E*d) grouped attention with a zero-value 'no message' alternative.

    Every receiver phase and head has a null key, avoiding NaN for isolated
    nodes and allowing the model to ignore neighbors. Returned edge weights
    sum to 1 together with the receiver's null weight, not by themselves.
    """

    def __init__(self, dimension, heads):
        super().__init__()
        self.heads, self.head_dim = heads, dimension // heads
        self.query = nn.Linear(dimension, dimension)
        self.key = nn.Linear(dimension, dimension)
        self.value = nn.Linear(dimension, dimension)
        self.edge_key = nn.Sequential(nn.Linear(8, dimension), nn.GELU(), nn.Linear(dimension, dimension))
        self.edge_value = nn.Sequential(nn.Linear(8, dimension), nn.GELU(), nn.Linear(dimension, dimension))
        self.null_key = nn.Parameter(torch.zeros(heads, self.head_dim))
        # bias=False preserves exactly zero message when no edge is available.
        self.output = nn.Linear(dimension, dimension, bias=False)

    def forward(self, tokens, sender, receiver, features, valid_edges, prior):
        n, d = tokens.shape
        q = self.query(tokens).reshape(n, self.heads, self.head_dim)
        k = self.key(tokens).reshape(n, self.heads, self.head_dim)
        v = self.value(tokens).reshape(n, self.heads, self.head_dim)
        null_score = (q * self.null_key[None]).sum(-1) / math.sqrt(self.head_dim)
        if sender.numel() == 0:
            return tokens.new_zeros(n, d), tokens.new_zeros(0, self.heads), torch.ones_like(null_score)
        edge_key = self.edge_key(features).reshape(-1, self.heads, self.head_dim)
        edge_value = self.edge_value(features).reshape(-1, self.heads, self.head_dim)
        scores = (q[receiver] * (k[sender] + edge_key)).sum(-1) / math.sqrt(self.head_dim)
        # A probability-normalized candidate intent reduces phase-count bias.
        # It is a differentiable local student proposal, not a selected action.
        scores = scores + prior[sender].clamp_min(1e-12).log()[:, None]
        scores = scores.masked_fill(~valid_edges[:, None], -torch.inf)
        indices = receiver[:, None].expand(-1, self.heads)
        # Max is only a stable softmax offset; detaching it avoids unnecessary
        # scatter-amax gradient tie behavior across PyTorch versions.
        maxima = null_score.detach().clone()
        maxima.scatter_reduce_(0, indices, scores.detach(), reduce="amax", include_self=True)
        exponent = (scores - maxima[receiver]).exp()
        null_exponent = (null_score - maxima).exp()
        denominator = null_exponent.scatter_add(0, indices, exponent)
        alpha = exponent / denominator[receiver]
        null_alpha = null_exponent / denominator
        values = (v[sender] + edge_value) * alpha[..., None]
        messages = tokens.new_zeros(n, self.heads, self.head_dim)
        messages.index_add_(0, receiver, values)
        return self.output(messages.reshape(n, d)), alpha, null_alpha


class CommunicationStudent(nn.Module):
    """One shared policy evaluated on complete, disjoint snapshot graphs.

    edge_index columns: [source_node, target_node, source_phase, target_phase].
    A physical source->target edge supports both information directions:
    upstream phase proposal -> downstream receiving phase (incoming), and
    downstream receiving context -> upstream releasing phase (outgoing).
    Outgoing weights describe recipient attention, not causal impact scores.
    """

    def __init__(self, config=None):
        super().__init__()
        self.config = config or CommunicationConfig()
        c = self.config
        backbone = {key: value for key, value in asdict(c).items()
                    if key in ModelConfig.__dataclass_fields__}
        # Initialize local weights before communication parameters so the
        # --no-communication ablation starts with the same local backbone.
        self.local = UniversalSignalStudent(ModelConfig(**backbone))
        self.intent = nn.Linear(4, c.d_model)
        self.incoming = DirectionalPhaseAttention(c.d_model, c.nhead)
        self.outgoing = DirectionalPhaseAttention(c.d_model, c.nhead)
        self.message_gate = nn.Sequential(nn.Linear(3 * c.d_model, 2 * c.d_model), nn.Sigmoid())
        self.message_norm = nn.LayerNorm(c.d_model)
        self.dropout = nn.Dropout(c.dropout)
        # Appended deterministic parameters preserve baseline RNG initialization.
        self.communication_scale = nn.Parameter(torch.zeros(c.communication_rounds))
        self.heuristic_scale = nn.Parameter(torch.tensor(math.atanh(c.heuristic_initial_scale / 2.0)))

    def config_dict(self):
        return asdict(self.config)

    @staticmethod
    def _validate_edges(batch, n, p):
        edges, features = batch["edge_index"], batch["edge_features"]
        if edges.ndim != 2 or edges.shape[1] != 4 or edges.dtype != torch.long:
            raise ValueError("edge_index must be a long tensor [E,4]")
        if features.shape != (len(edges), 8) or not torch.isfinite(features).all():
            raise ValueError("edge_features must be finite [E,8]")
        if batch["graph_index"].shape != (n,):
            raise ValueError("graph_index must map every node to a snapshot graph")
        if edges.numel():
            if ((edges < 0).any() or (edges[:, :2] >= n).any() or (edges[:, 2:] >= p).any()):
                raise ValueError("edge node/phase index out of bounds")
            source, target = edges[:, 0], edges[:, 1]
            if (source == target).any():
                raise ValueError("phase communication edges must connect distinct junctions")
            if (batch["graph_index"][source] != batch["graph_index"][target]).any():
                raise ValueError("communication edge crosses independent snapshot graphs")

    def forward(self, batch, return_attention=False):
        phase = self.local.encode_phases(batch)
        n, p, d = phase.shape
        self._validate_edges(batch, n, p)
        mask = batch["phase_mask"].bool()
        heuristic = phase_pressure_prior(batch, self.config.spillback_weight) if self.config.heuristic_enabled else phase.new_zeros(n, p)
        heuristic_scale = 2 * self.heuristic_scale.tanh() if self.config.heuristic_enabled else phase.new_zeros(())
        heuristic_logits = heuristic_scale * heuristic
        communication_scales = (self.communication_scale.tanh() if self.config.residual_communication
                                else phase.new_ones(self.config.communication_rounds))
        if not self.config.communication_enabled:
            communication_scales = torch.zeros_like(communication_scales)

        def score(value):
            return (self.local.score(value).squeeze(-1) + heuristic_logits).masked_fill(~mask, torch.finfo(value.dtype).min)

        diagnostics = {"heuristic_logits": heuristic_logits, "heuristic_scale": heuristic_scale,
                       "communication_scales": communication_scales}
        local_logits = score(phase)
        if not self.config.communication_enabled:
            result = dict(diagnostics, logits=local_logits, local_logits=local_logits)
            if return_attention:
                result.update(incoming_attention=phase.new_zeros(len(batch["edge_index"]), self.config.nhead),
                              outgoing_attention=phase.new_zeros(len(batch["edge_index"]), self.config.nhead),
                              incoming_null_attention=phase.new_ones(n, p, self.config.nhead),
                              outgoing_null_attention=phase.new_ones(n, p, self.config.nhead))
            return result
        edges = batch["edge_index"]
        source = edges[:, 0] * p + edges[:, 2]
        target = edges[:, 1] * p + edges[:, 3]
        valid = mask.reshape(-1)[source] & mask.reshape(-1)[target]
        frames = batch["history_mask"].sum(-1) - 1
        current = batch["states"][torch.arange(n, device=phase.device), frames, :, 0]
        current = current.masked_fill(~batch["movement_mask"].bool(), 0)
        incidence = batch["phase_movements"].to(phase.dtype).masked_fill(
            ~batch["movement_mask"].bool()[:, None], 0)
        incidence = incidence.masked_fill(~mask[..., None], 0)
        active_fraction = (incidence * current[:, None]).sum(-1) / incidence.sum(-1).clamp_min(1)
        exact_current = batch.get("current_phase_mask", torch.zeros_like(mask)).to(phase.dtype)
        known = batch.get("current_phase_known", torch.zeros(n, device=phase.device, dtype=torch.bool))
        known = known.to(phase.dtype)[:, None].expand(n, p)
        for round_index in range(self.config.communication_rounds):
            logits = score(phase)
            prior = logits.softmax(-1)
            intent = torch.stack((prior, active_fraction, exact_current, known), -1)
            tokens = (phase + self.intent(intent)).masked_fill(~mask[..., None], 0).reshape(n * p, d)
            incoming, alpha_in, null_in = self.incoming(tokens, source, target, batch["edge_features"], valid, prior.reshape(-1))
            outgoing, alpha_out, null_out = self.outgoing(tokens, target, source, batch["edge_features"], valid, prior.reshape(-1))
            # All messages use the same pre-update phase tensor, so iteration
            # order cannot leak other junctions' future actions.
            incoming, outgoing = incoming.reshape(n, p, d), outgoing.reshape(n, p, d)
            gate_in, gate_out = self.message_gate(torch.cat((phase, incoming, outgoing), -1)).chunk(2, -1)
            delta = gate_in * incoming + gate_out * outgoing
            if self.config.residual_communication:
                # Identity at initialization; the gate learns first, then the
                # message weights receive task gradients. Do not normalize
                # delta: that would amplify tiny/null-suppressed messages.
                updated = phase + communication_scales[round_index] * self.dropout(delta)
            else:
                updated = self.message_norm(phase + self.dropout(delta))
            has_neighbor = torch.zeros(n * p, dtype=torch.bool, device=phase.device)
            has_neighbor[source[valid]] = True
            has_neighbor[target[valid]] = True
            phase = torch.where(has_neighbor.reshape(n, p, 1), updated, phase)
            phase = phase.masked_fill(~mask[..., None], 0)
        logits = score(phase)
        result = dict(diagnostics, logits=logits, local_logits=local_logits)
        if return_attention:
            result.update(incoming_attention=alpha_in, outgoing_attention=alpha_out,
                          incoming_null_attention=null_in.reshape(n, p, self.config.nhead),
                          outgoing_null_attention=null_out.reshape(n, p, self.config.nhead))
        return result

    @torch.no_grad()
    def act(self, batch):
        was_training = self.training
        self.eval()
        try:
            return self(batch)["logits"].argmax(-1)
        finally:
            self.train(was_training)

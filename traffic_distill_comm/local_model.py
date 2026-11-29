"""Frozen-copy local backbone for the independent communication variant.

Copied from traffic_distill/model.py; exposes phase embeddings for messaging.
The original package is not imported or modified.
"""

import math
from dataclasses import asdict, dataclass
from typing import Dict

import torch
from torch import Tensor, nn


@dataclass
class ModelConfig:
    d_model: int = 64
    nhead: int = 4
    temporal_layers: int = 1
    spatial_layers: int = 2
    phase_layers: int = 1
    dropout: float = 0.1

    def __post_init__(self):
        if self.nhead < 1 or self.d_model < 2 or self.d_model % 2 or self.d_model % self.nhead:
            raise ValueError("d_model must be even and divisible by nhead")
        if min(self.temporal_layers, self.spatial_layers, self.phase_layers) < 1:
            raise ValueError("all layer counts must be positive")
        if not 0 <= self.dropout < 1:
            raise ValueError("dropout must be in [0, 1)")


def _encoder(config: ModelConfig, depth: int) -> nn.TransformerEncoder:
    layer = nn.TransformerEncoderLayer(
        config.d_model, config.nhead, dim_feedforward=4 * config.d_model,
        dropout=config.dropout, activation="gelu", batch_first=True,
        norm_first=True,
    )
    return nn.TransformerEncoder(
        layer, depth, norm=nn.LayerNorm(config.d_model), enable_nested_tensor=False,
    )


class UniversalSignalStudent(nn.Module):
    """Input IDs are metadata, never model features.

    Each sample is the past/current H frames at ONE intersection. Frames must
    stay inside one episode, use a consistent movement order and end at the
    decision instant. History is right-padded. No future states are required.

    The architecture is invariant to movement permutations (when incidence
    columns/static features move with them), and equivariant to phase row
    permutations. Neither movement count nor phase count is in model weights.
    Temporal positions encode observation age; there are no lane/phase IDs.
    """

    def __init__(self, config: ModelConfig = None):
        super().__init__()
        self.config = config or ModelConfig()
        c = self.config
        self.state_embedding = nn.Sequential(
            nn.Linear(8, c.d_model), nn.GELU(), nn.Linear(c.d_model, c.d_model),
        )
        self.geometry_embedding = nn.Linear(4, c.d_model)
        self.context_embedding = nn.Sequential(
            nn.Linear(9, c.d_model), nn.GELU(), nn.Linear(c.d_model, c.d_model),
        )
        self.temporal = _encoder(c, c.temporal_layers)
        self.spatial = _encoder(c, c.spatial_layers)
        # Active and inactive movement pools plus their counts distinguish
        # phase semantics without fixed-width phase IDs or flattening G[P,M].
        self.phase_embedding = nn.Sequential(
            nn.Linear(2 * c.d_model + 2, c.d_model), nn.GELU(),
            nn.Linear(c.d_model, c.d_model),
        )
        decoder = nn.TransformerDecoderLayer(
            c.d_model, c.nhead, dim_feedforward=4 * c.d_model,
            dropout=c.dropout, activation="gelu", batch_first=True,
            norm_first=True,
        )
        self.phase_decoder = nn.TransformerDecoder(
            decoder, c.phase_layers, norm=nn.LayerNorm(c.d_model),
        )
        self.score = nn.Sequential(
            nn.Linear(c.d_model, c.d_model), nn.GELU(), nn.Linear(c.d_model, 1),
        )

    def config_dict(self):
        return asdict(self.config)

    def _time_encoding(self, ages: Tensor, dtype: torch.dtype) -> Tensor:
        frequencies = torch.exp(
            torch.arange(0, self.config.d_model, 2, device=ages.device, dtype=dtype)
            * (-math.log(10000.0) / self.config.d_model)
        )
        angles = ages.to(dtype).unsqueeze(-1) * frequencies
        return torch.stack((angles.sin(), angles.cos()), dim=-1).flatten(-2)

    def encode_phases(self, batch: Dict[str, Tensor]) -> Tensor:
        state = batch["states"]
        if state.ndim != 4 or state.shape[-1] != 8:
            raise ValueError("states must have shape [batch, history, movements, 8]")
        b, h, m, _ = state.shape
        history_mask = batch["history_mask"].bool()
        movement_mask = batch["movement_mask"].bool()
        phase_mask = batch["phase_mask"].bool()
        if (not history_mask.any(-1).all() or not movement_mask.any(-1).all()
                or not phase_mask.any(-1).all()):
            raise ValueError("every sample needs a real frame, movement and legal phase")
        # Right padding is deliberate; holes would make the last-frame gather
        # ambiguous and could mix reset windows with a preceding episode.
        lengths = history_mask.sum(-1)
        expected = torch.arange(h, device=state.device)[None] < lengths[:, None]
        if not torch.equal(history_mask, expected):
            raise ValueError("history_mask must mark a right-padded contiguous history")
        valid_state = history_mask[:, :, None] & movement_mask[:, None, :]
        state = state.masked_fill(~valid_state[..., None], 0)
        static = batch["movement_static"].masked_fill(~movement_mask[..., None], 0)
        emb = self.state_embedding(state) + self.geometry_embedding(static)[:, None]
        ages = (lengths[:, None] - 1 - torch.arange(h, device=state.device)).clamp_min(0)
        emb = emb + self._time_encoding(ages, emb.dtype)[:, :, None]
        # Each movement shares the same temporal encoder. Padded movements
        # still have one unmasked (zero) frame, avoiding all-masked attention.
        sequence = emb.permute(0, 2, 1, 3).reshape(b * m, h, -1)
        temporal_mask = ~history_mask[:, None, :].expand(b, m, h).reshape(b * m, h)
        sequence = self.temporal(sequence, src_key_padding_mask=temporal_mask)
        last = (lengths - 1)[:, None].expand(b, m).reshape(b * m)
        movement = sequence[torch.arange(b * m, device=state.device), last].reshape(b, m, -1)
        context = self.context_embedding(torch.cat((batch["topology"], batch["context"]), -1))
        movement = self.spatial(
            movement + context[:, None], src_key_padding_mask=~movement_mask,
        ).masked_fill(~movement_mask[..., None], 0)

        incidence = batch["phase_movements"].to(movement.dtype)
        incidence = incidence.masked_fill(~movement_mask[:, None, :], 0)
        incidence = incidence.masked_fill(~phase_mask[:, :, None], 0)
        inactive = movement_mask[:, None, :].to(movement.dtype) * (1 - incidence)
        active_count = incidence.sum(-1, keepdim=True)
        inactive_count = inactive.sum(-1, keepdim=True)
        active_pool = torch.bmm(incidence, movement) / active_count.clamp_min(1)
        inactive_pool = torch.bmm(inactive, movement) / inactive_count.clamp_min(1)
        query = self.phase_embedding(torch.cat((
            active_pool, inactive_pool, active_count / 20.0, inactive_count / 20.0,
        ), -1)) + context[:, None]
        phase = self.phase_decoder(
            query, movement, tgt_key_padding_mask=~phase_mask,
            memory_key_padding_mask=~movement_mask,
        )
        return phase.masked_fill(~phase_mask[..., None], 0)

    def forward(self, batch: Dict[str, Tensor]) -> Dict[str, Tensor]:
        phase = self.encode_phases(batch)
        phase_mask = batch["phase_mask"].bool()
        logits = self.score(phase).squeeze(-1)
        logits = logits.masked_fill(~phase_mask, torch.finfo(logits.dtype).min)
        return {"logits": logits}

    @torch.no_grad()
    def act(self, batch: Dict[str, Tensor]) -> Tensor:
        """Return LOCAL action indices; execute via the world's phase mapping."""
        was_training = self.training
        self.eval()
        try:
            return self(batch)["logits"].argmax(-1)
        finally:
            self.train(was_training)

"""V4-compatible communication actor with a centralized graph critic.

The actor deliberately has exactly the same parameters and state-dict keys as
``traffic_distill_comm.model.CommunicationStudent``.  Its forward pass exposes
the phase latents which the original actor already computes; the critic pools
those latents rather than treating action logits as a state representation.

PPO collection and action re-evaluation use the actor in evaluation mode.  This
disables its Transformer/dropout noise while retaining gradients during
``evaluate_actions`` so old and current log probabilities have the same policy
semantics.
"""

from contextlib import contextmanager
from dataclasses import asdict
import math
from numbers import Real
from typing import Any, Dict, Mapping, Optional

import torch
from torch import nn
from torch.distributions import Categorical

from traffic_distill_comm.model import CommunicationConfig, CommunicationStudent

from . import FEATURE_SCHEMA, PARENT_MODEL_VARIANT


class CommunicationActor(CommunicationStudent):
    """The unchanged V2/V4 actor, additionally exposing its phase latents.

    No module or parameter is added here.  Consequently its state dict is
    strictly interchangeable with a V4 ``CommunicationStudent`` state dict.
    ``local_phase_latent`` is the local encoder output before graph messaging;
    it is the state representation consumed by the centralized critic.
    """

    def forward(self, batch: Mapping[str, Any], return_attention: bool = False) -> Dict[str, torch.Tensor]:
        local_phase = self.local.encode_phases(batch)
        phase = local_phase
        n, p, d = phase.shape
        self._validate_edges(batch, n, p)
        mask = batch["phase_mask"].bool()
        local_logits = self.local.score(phase).squeeze(-1).masked_fill(
            ~mask, torch.finfo(phase.dtype).min
        )
        if not self.config.communication_enabled:
            result = {
                "logits": local_logits,
                "local_logits": local_logits,
                "local_phase_latent": local_phase,
                "communicated_phase_latent": phase,
            }
            if return_attention:
                result.update(
                    incoming_attention=phase.new_zeros(
                        len(batch["edge_index"]), self.config.nhead
                    ),
                    outgoing_attention=phase.new_zeros(
                        len(batch["edge_index"]), self.config.nhead
                    ),
                    incoming_null_attention=phase.new_ones(
                        n, p, self.config.nhead
                    ),
                    outgoing_null_attention=phase.new_ones(
                        n, p, self.config.nhead
                    ),
                )
            return result

        edges = batch["edge_index"]
        source = edges[:, 0] * p + edges[:, 2]
        target = edges[:, 1] * p + edges[:, 3]
        valid = mask.reshape(-1)[source] & mask.reshape(-1)[target]
        frames = batch["history_mask"].sum(-1) - 1
        current = batch["states"][
            torch.arange(n, device=phase.device), frames, :, 0
        ]
        current = current.masked_fill(~batch["movement_mask"].bool(), 0)
        incidence = batch["phase_movements"].to(phase.dtype).masked_fill(
            ~batch["movement_mask"].bool()[:, None], 0
        )
        incidence = incidence.masked_fill(~mask[..., None], 0)
        active_fraction = (
            (incidence * current[:, None]).sum(-1)
            / incidence.sum(-1).clamp_min(1)
        )
        exact_current = batch.get(
            "current_phase_mask", torch.zeros_like(mask)
        ).to(phase.dtype)
        known = batch.get(
            "current_phase_known",
            torch.zeros(n, device=phase.device, dtype=torch.bool),
        )
        known = known.to(phase.dtype)[:, None].expand(n, p)
        for _ in range(self.config.communication_rounds):
            logits = self.local.score(phase).squeeze(-1).masked_fill(
                ~mask, torch.finfo(phase.dtype).min
            )
            prior = logits.softmax(-1)
            intent = torch.stack((prior, active_fraction, exact_current, known), -1)
            tokens = (phase + self.intent(intent)).masked_fill(
                ~mask[..., None], 0
            ).reshape(n * p, d)
            incoming, alpha_in, null_in = self.incoming(
                tokens,
                source,
                target,
                batch["edge_features"],
                valid,
                prior.reshape(-1),
            )
            outgoing, alpha_out, null_out = self.outgoing(
                tokens,
                target,
                source,
                batch["edge_features"],
                valid,
                prior.reshape(-1),
            )
            incoming = incoming.reshape(n, p, d)
            outgoing = outgoing.reshape(n, p, d)
            gate_in, gate_out = self.message_gate(
                torch.cat((phase, incoming, outgoing), -1)
            ).chunk(2, -1)
            delta = gate_in * incoming + gate_out * outgoing
            updated = self.message_norm(phase + self.dropout(delta))
            has_neighbor = torch.zeros(
                n * p, dtype=torch.bool, device=phase.device
            )
            has_neighbor[source[valid]] = True
            has_neighbor[target[valid]] = True
            phase = torch.where(has_neighbor.reshape(n, p, 1), updated, phase)
            phase = phase.masked_fill(~mask[..., None], 0)

        logits = self.local.score(phase).squeeze(-1).masked_fill(
            ~mask, torch.finfo(phase.dtype).min
        )
        result = {
            "logits": logits,
            "local_logits": local_logits,
            "local_phase_latent": local_phase,
            "communicated_phase_latent": phase,
        }
        if return_attention:
            result.update(
                incoming_attention=alpha_in,
                outgoing_attention=alpha_out,
                incoming_null_attention=null_in.reshape(
                    n, p, self.config.nhead
                ),
                outgoing_null_attention=null_out.reshape(
                    n, p, self.config.nhead
                ),
            )
        return result


class CentralizedGraphValueHead(nn.Module):
    """Permutation-invariant value head over a batch of complete graphs.

    Legal phase latents are averaged into one vector per node.  Node vectors are
    then mean- and max-pooled within each graph and concatenated before the MLP.
    There is one cooperative value per graph snapshot, independent of its node
    count.  Invalid/padded phase values are ignored, including nonfinite padding.
    """

    def __init__(self, d_model: int, hidden_dim: Optional[int] = None):
        super().__init__()
        if isinstance(d_model, bool) or not isinstance(d_model, int) or d_model < 1:
            raise ValueError("d_model must be a positive integer")
        if hidden_dim is None:
            hidden_dim = d_model
        if (
            isinstance(hidden_dim, bool)
            or not isinstance(hidden_dim, int)
            or hidden_dim < 1
        ):
            raise ValueError("hidden_dim must be a positive integer")
        self.d_model = d_model
        self.hidden_dim = hidden_dim
        self.network = nn.Sequential(
            nn.LayerNorm(2 * d_model),
            nn.Linear(2 * d_model, hidden_dim),
            nn.Tanh(),
            nn.Linear(hidden_dim, 1),
        )

    def pool(
        self,
        local_phase_latent: torch.Tensor,
        phase_mask: torch.Tensor,
        graph_index: torch.Tensor,
    ) -> Dict[str, torch.Tensor]:
        if (
            local_phase_latent.ndim != 3
            or local_phase_latent.shape[-1] != self.d_model
            or not torch.is_floating_point(local_phase_latent)
        ):
            raise ValueError(
                "local_phase_latent must be floating [nodes, phases, d_model]"
            )
        nodes, phases, _ = local_phase_latent.shape
        if nodes < 1:
            raise ValueError("the critic needs at least one node")
        if phase_mask.shape != (nodes, phases):
            raise ValueError("phase_mask must match the latent node/phase axes")
        if phase_mask.device != local_phase_latent.device:
            raise ValueError("phase_mask and local_phase_latent must share a device")
        mask = phase_mask.bool()
        if not mask.any(-1).all():
            raise ValueError("every node needs at least one legal phase")
        if not torch.isfinite(local_phase_latent[mask]).all():
            raise ValueError("legal local phase latents must be finite")
        if (
            graph_index.dtype != torch.long
            or graph_index.shape != (nodes,)
            or graph_index.device != local_phase_latent.device
            or (graph_index < 0).any()
        ):
            raise ValueError(
                "graph_index must be a nonnegative int64 graph ID per node on the same device"
            )
        graph_count = int(graph_index.max().item()) + 1
        expected = torch.arange(graph_count, device=graph_index.device)
        if not torch.equal(torch.unique(graph_index, sorted=True), expected):
            raise ValueError("graph_index IDs must be contiguous from zero")

        clean = local_phase_latent.masked_fill(~mask[..., None], 0)
        node_latent = clean.sum(1) / mask.sum(1, keepdim=True).to(
            local_phase_latent.dtype
        )
        graph_sum = local_phase_latent.new_zeros(graph_count, self.d_model)
        graph_sum.index_add_(0, graph_index, node_latent)
        counts = torch.bincount(graph_index, minlength=graph_count).to(
            local_phase_latent.dtype
        )
        graph_mean = graph_sum / counts[:, None]

        graph_max = local_phase_latent.new_full(
            (graph_count, self.d_model), -torch.inf
        )
        expanded_index = graph_index[:, None].expand(-1, self.d_model)
        graph_max.scatter_reduce_(
            0, expanded_index, node_latent, reduce="amax", include_self=True
        )
        if not torch.isfinite(graph_max).all():
            raise RuntimeError("graph pooling produced a missing or nonfinite graph")
        return {
            "node_latent": node_latent,
            "graph_latent": torch.cat((graph_mean, graph_max), -1),
        }

    def forward(
        self,
        local_phase_latent: torch.Tensor,
        phase_mask: torch.Tensor,
        graph_index: torch.Tensor,
        return_latents: bool = False,
    ):
        pooled = self.pool(local_phase_latent, phase_mask, graph_index)
        values = self.network(pooled["graph_latent"]).squeeze(-1)
        if not torch.isfinite(values).all():
            raise RuntimeError("centralized critic produced nonfinite values")
        if return_latents:
            return dict(pooled, values=values)
        return values


class CommunicationActorCritic(nn.Module):
    """Shared variable-phase actor plus one centralized cooperative critic."""

    def __init__(
        self,
        actor_config: Optional[CommunicationConfig] = None,
        value_hidden_dim: Optional[int] = None,
        critic_backprop_to_actor: bool = False,
    ):
        super().__init__()
        # Actor construction stays first so a matched seed preserves V4 actor
        # initialization; all newly initialized parameters belong to the critic.
        self.actor = CommunicationActor(actor_config or CommunicationConfig())
        self.value_head = CentralizedGraphValueHead(
            self.actor.config.d_model, value_hidden_dim
        )
        if not isinstance(critic_backprop_to_actor, bool):
            raise ValueError("critic_backprop_to_actor must be bool")
        self.critic_backprop_to_actor = critic_backprop_to_actor
        self.loaded_actor_provenance: Optional[Dict[str, Any]] = None

    def config_dict(self) -> Dict[str, Any]:
        return {
            "actor_config": asdict(self.actor.config),
            "value_hidden_dim": self.value_head.hidden_dim,
            "critic_backprop_to_actor": self.critic_backprop_to_actor,
        }

    def forward(
        self,
        batch: Mapping[str, Any],
        return_attention: bool = False,
        return_value_latents: bool = False,
    ) -> Dict[str, torch.Tensor]:
        result = dict(self.actor(batch, return_attention=return_attention))
        critic_input = result["local_phase_latent"]
        if not self.critic_backprop_to_actor:
            critic_input = critic_input.detach()
        critic = self.value_head(
            critic_input,
            batch["phase_mask"],
            batch["graph_index"],
            return_latents=return_value_latents,
        )
        if return_value_latents:
            result.update(critic)
        else:
            result["values"] = critic
        return result

    @staticmethod
    def _distribution(
        logits: torch.Tensor, phase_mask: torch.Tensor
    ) -> Categorical:
        if logits.ndim != 2 or phase_mask.shape != logits.shape:
            raise ValueError("logits and phase_mask must share [nodes, phases]")
        mask = phase_mask.bool()
        if not mask.any(-1).all() or not torch.isfinite(logits[mask]).all():
            raise ValueError("every node needs finite logits on a legal phase")
        return Categorical(logits=logits.masked_fill(~mask, -torch.inf))

    @staticmethod
    def _validate_actions(actions: torch.Tensor, phase_mask: torch.Tensor) -> None:
        if actions.dtype != torch.long or actions.shape != phase_mask.shape[:1]:
            raise ValueError("actions must be int64 with one local action per node")
        if actions.device != phase_mask.device:
            raise ValueError("actions and phase_mask must share a device")
        if (actions < 0).any() or (actions >= phase_mask.shape[1]).any():
            raise ValueError("actions contain an out-of-range local phase")
        if not phase_mask.bool().gather(1, actions[:, None]).all():
            raise ValueError("actions must select legal phases")

    @contextmanager
    def _actor_without_dropout(self):
        states = [(module, module.training) for module in self.actor.modules()]
        self.actor.eval()
        try:
            yield
        finally:
            # Preserve deliberately mixed per-submodule states, if any.
            for module, training in states:
                module.training = training

    def evaluate_actions(
        self, batch: Mapping[str, Any], actions: torch.Tensor
    ) -> Dict[str, torch.Tensor]:
        """Re-evaluate rollout actions with gradients and deterministic dropout semantics."""

        with self._actor_without_dropout():
            result = self.forward(batch)
        self._validate_actions(actions, batch["phase_mask"])
        distribution = self._distribution(result["logits"], batch["phase_mask"])
        result.update(
            actions=actions,
            log_probs=distribution.log_prob(actions),
            entropy=distribution.entropy(),
        )
        return result

    @torch.no_grad()
    def _select_actions(
        self, batch: Mapping[str, Any], deterministic: bool
    ) -> Dict[str, torch.Tensor]:
        with self._actor_without_dropout():
            result = self.forward(batch)
        distribution = self._distribution(result["logits"], batch["phase_mask"])
        actions = result["logits"].argmax(-1) if deterministic else distribution.sample()
        self._validate_actions(actions, batch["phase_mask"])
        result.update(
            actions=actions,
            log_probs=distribution.log_prob(actions),
            entropy=distribution.entropy(),
        )
        return result

    def sample_actions(self, batch: Mapping[str, Any]) -> Dict[str, torch.Tensor]:
        """Sample legal local actions from the masked categorical actor."""

        return self._select_actions(batch, deterministic=False)

    def greedy_actions(self, batch: Mapping[str, Any]) -> Dict[str, torch.Tensor]:
        """Select legal argmax actions for deployment/evaluation."""

        return self._select_actions(batch, deterministic=True)

    def act(
        self, batch: Mapping[str, Any], deterministic: bool = False
    ) -> Dict[str, torch.Tensor]:
        return (
            self.greedy_actions(batch)
            if deterministic
            else self.sample_actions(batch)
        )

    @classmethod
    def from_v4_checkpoint(
        cls,
        path,
        device: str = "cpu",
        value_hidden_dim: Optional[int] = None,
    ):
        """Initialize only the actor from a strictly validated V4 EMA checkpoint."""

        checkpoint = torch.load(path, map_location="cpu", weights_only=False)
        if not isinstance(checkpoint, Mapping):
            raise ValueError("V4 checkpoint must contain a mapping")
        if checkpoint.get("feature_schema") != FEATURE_SCHEMA:
            raise ValueError(
                "V4 actor checkpoint feature_schema must be " + FEATURE_SCHEMA
            )
        if checkpoint.get("model_variant") != PARENT_MODEL_VARIANT:
            raise ValueError(
                "V4 actor checkpoint model_variant must be "
                + PARENT_MODEL_VARIANT
            )
        if checkpoint.get("deployment_weights") != "exponential_moving_average":
            raise ValueError("V4 actor checkpoint must deploy EMA weights")

        raw_config = checkpoint.get("model_config")
        if not isinstance(raw_config, Mapping):
            raise ValueError("V4 actor checkpoint is missing model_config")
        expected_config_keys = set(CommunicationConfig.__dataclass_fields__)
        if set(raw_config) != expected_config_keys:
            missing = sorted(expected_config_keys - set(raw_config))
            extra = sorted(set(raw_config) - expected_config_keys)
            raise ValueError(
                "V4 actor model_config fields mismatch; missing={} extra={}".format(
                    missing, extra
                )
            )
        try:
            actor_config = CommunicationConfig(**dict(raw_config))
        except (TypeError, ValueError) as error:
            raise ValueError("invalid V4 actor model_config: {}".format(error)) from error

        run_config = checkpoint.get("run_config")
        if not isinstance(run_config, Mapping):
            raise ValueError("V4 actor checkpoint is missing run_config provenance")
        if run_config.get("model_variant") != PARENT_MODEL_VARIANT:
            raise ValueError("V4 run_config model_variant provenance mismatch")
        if run_config.get("feature_schema") != FEATURE_SCHEMA:
            raise ValueError("V4 run_config feature_schema provenance mismatch")
        if run_config.get("model_config") != dict(raw_config):
            raise ValueError("V4 run_config/model_config provenance mismatch")
        if run_config.get("deployment_weights") != "EMA":
            raise ValueError("V4 run_config must identify EMA deployment weights")

        model = cls(actor_config, value_hidden_dim=value_hidden_dim)
        state = checkpoint.get("model_state_dict")
        if not isinstance(state, Mapping):
            raise ValueError("V4 actor checkpoint is missing model_state_dict")
        _validate_actor_state_dict(state, model.actor.state_dict(), "model_state_dict")

        ema = checkpoint.get("ema_state_dict")
        if not isinstance(ema, Mapping) or not isinstance(ema.get("shadow"), Mapping):
            raise ValueError("V4 actor checkpoint is missing EMA shadow provenance")
        decay = ema.get("decay")
        if (
            isinstance(decay, bool)
            or not isinstance(decay, Real)
            or not math.isfinite(float(decay))
            or not 0 <= float(decay) < 1
        ):
            raise ValueError("V4 EMA decay provenance must be finite and in [0, 1)")
        shadow = ema["shadow"]
        _validate_actor_state_dict(shadow, model.actor.state_dict(), "EMA shadow")
        for name, value in state.items():
            if not torch.equal(value.detach().cpu(), shadow[name].detach().cpu()):
                raise ValueError(
                    "V4 model_state_dict is not the recorded EMA shadow at " + name
                )

        model.actor.load_state_dict(state, strict=True)
        model.loaded_actor_provenance = {
            "model_variant": checkpoint["model_variant"],
            "feature_schema": checkpoint["feature_schema"],
            "deployment_weights": checkpoint["deployment_weights"],
            "epoch": checkpoint.get("epoch"),
            "global_step": checkpoint.get("global_step"),
            "ema_decay": float(decay),
        }
        return model.to(torch.device(device))


def _validate_actor_state_dict(
    state: Mapping[str, Any],
    expected: Mapping[str, torch.Tensor],
    label: str,
) -> None:
    if set(state) != set(expected):
        missing = sorted(set(expected) - set(state))
        extra = sorted(set(state) - set(expected))
        raise ValueError(
            "V4 {} actor keys mismatch; missing={} extra={}".format(
                label, missing, extra
            )
        )
    for name, reference in expected.items():
        value = state[name]
        if not torch.is_tensor(value):
            raise ValueError("V4 {} entry {} is not a tensor".format(label, name))
        if value.shape != reference.shape:
            raise ValueError(
                "V4 {} shape mismatch for {}: expected {}, got {}".format(
                    label, name, tuple(reference.shape), tuple(value.shape)
                )
            )
        if value.dtype != reference.dtype:
            raise ValueError(
                "V4 {} dtype mismatch for {}: expected {}, got {}".format(
                    label, name, reference.dtype, value.dtype
                )
            )
        if (torch.is_floating_point(value) or torch.is_complex(value)) and not torch.isfinite(value).all():
            raise ValueError("V4 {} contains nonfinite tensor {}".format(label, name))


def load_v4_ema_actor_checkpoint(
    path,
    device: str = "cpu",
    value_hidden_dim: Optional[int] = None,
) -> CommunicationActorCritic:
    """Public function form of :meth:`CommunicationActorCritic.from_v4_checkpoint`."""

    return CommunicationActorCritic.from_v4_checkpoint(
        path, device=device, value_hidden_dim=value_hidden_dim
    )


__all__ = [
    "CentralizedGraphValueHead",
    "CommunicationActor",
    "CommunicationActorCritic",
    "CommunicationConfig",
    "load_v4_ema_actor_checkpoint",
]

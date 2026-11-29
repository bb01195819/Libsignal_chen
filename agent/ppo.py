"""Independent discrete PPO agent used by LibSignal's TSC trainer.

The repository originally contained an unfinished PPO skeleton: ``self.model``
was never created, ``AC_train`` was missing, and ``remember`` did not match the
trainer call signature. This implementation keeps the registered ``ppo`` entry
and supplies a conventional clipped PPO update for each intersection.
"""

from __future__ import annotations

import copy
import math
import os
from collections import deque

import gym
import numpy as np
import torch
from torch import nn
from torch.distributions import Categorical

from . import RLAgent
from agent import utils
from common.registry import Registry
from common.traffic_observation import PHASE_CHANNELS, phase_inputs
from generator.lane_vehicle import LaneVehicleGenerator
from generator.intersection_phase import IntersectionPhaseGenerator


class DiscreteActorCritic(nn.Module):
    def __init__(self, input_dim: int, action_dim: int, activation: str = "tanh"):
        super().__init__()
        activations = {"tanh": nn.Tanh, "relu": nn.ReLU}
        if activation not in activations:
            raise ValueError(f"Unsupported PPO activation: {activation}")
        activation_layer = activations[activation]
        self.backbone = nn.Sequential(
            nn.Linear(input_dim, 64), activation_layer(),
            nn.Linear(64, 64), activation_layer(),
        )
        self.policy = nn.Linear(64, action_dim)
        self.value = nn.Linear(64, 1)

    def forward(self, state):
        hidden = self.backbone(state)
        return self.policy(hidden), self.value(hidden).squeeze(-1)


@Registry.register_model("ppo")
class PPOAgent(RLAgent):
    """One independent PPO policy per controlled intersection."""

    def __init__(self, world, rank):
        super().__init__(world, world.intersection_ids[rank])
        self.world = world
        self.rank = rank
        self.sub_agents = 1

        trainer = Registry.mapping["trainer_mapping"]["setting"].param
        model = Registry.mapping["model_mapping"]["setting"].param
        self.buffer_size = int(trainer["buffer_size"])
        self.update_interval = int(model.get("update_interval", self.buffer_size))
        if self.update_interval > self.buffer_size:
            raise ValueError("PPO update_interval cannot exceed trainer buffer_size")
        self.replay_buffer = deque(maxlen=self.buffer_size)

        self.phase = bool(model.get("phase", False))
        self.one_hot = bool(model.get("one_hot", False))
        self.gamma = float(model.get("gamma", 0.95))
        self.gae_lambda = float(model.get("gae_lambda", 0.95))
        self.clip_eps = float(model.get("clip_eps", 0.1))
        self.value_coef = float(model.get("value_coef", 0.5))
        self.entropy_coef = float(model.get("entropy_coef", 0.001))
        self.ppo_epochs = int(model.get("ppo_epochs", 4))
        self.batch_size = int(model.get("batch_size", 64))
        self.grad_clip = float(model.get("grad_clip", 0.5))
        self.learning_rate = float(model.get("learning_rate", 2.5e-4))
        self.reward_scale = float(model.get("reward_scale", 0.01))
        self.activation = str(model.get("activation", "tanh")).lower()
        self.lane_max_reward = bool(model.get("lane_max_reward", False))
        self.normalize_lane_count = bool(model.get("normalize_lane_count", False))
        self.pilot_features = model.get("pilot_features")

        # Keep these defaults exactly aligned with dqn_lane_max_reward so the
        # cumulative PPO ablation changes the algorithm, not the reward formula.
        self.full_threshold = float(model.get("spillback_full_threshold", .85))
        self.release_threshold = float(model.get("spillback_release_threshold", .70))
        self.grace_seconds = float(model.get("spillback_grace_seconds", 30))
        self.duration_scale = float(model.get("spillback_duration_scale", 60))
        self.penalty_weight = float(model.get("spillback_penalty_weight", 12))
        self.penalty_cap = float(model.get("spillback_penalty_cap", 10))
        self.spacing = float(model.get("spillback_vehicle_spacing", 7.5))
        if not 0 < self.release_threshold < self.full_threshold <= 1:
            raise ValueError("Require 0 < release threshold < full threshold <= 1")
        if min(self.duration_scale, self.spacing) <= 0:
            raise ValueError("Spillback duration scale and vehicle spacing must be positive")

        self._bind_generators()
        if self.lane_max_reward or self.normalize_lane_count:
            self._init_lane_geometry()
        self.action_space = gym.spaces.Discrete(len(self.inter.phases))
        self.ob_length = self.ob_generator.ob_length
        if self.pilot_features is not None:
            self.ob_length += self.action_space.n * PHASE_CHANNELS
        if self.phase:
            self.ob_length += self.action_space.n if self.one_hot else 1

        self.model = DiscreteActorCritic(
            self.ob_length, self.action_space.n, activation=self.activation
        )
        # Compatibility copy for the trainer's generic resume path. PPO itself
        # has no target network.
        self.target_model = copy.deepcopy(self.model)
        self.optimizer = torch.optim.Adam(self.model.parameters(), lr=self.learning_rate, eps=1e-5)

    def __repr__(self):
        return self.model.__repr__()

    def _bind_generators(self):
        self.inter = self.world.id2intersection[self.world.intersection_ids[self.rank]]
        self.ob_generator = LaneVehicleGenerator(
            self.world, self.inter, ["lane_count"], in_only=True, average=None
        )
        self.phase_generator = IntersectionPhaseGenerator(
            self.world, self.inter, ["phase"], targets=["cur_phase"], negative=False
        )
        self.reward_generator = LaneVehicleGenerator(
            self.world, self.inter, ["lane_waiting_count"],
            in_only=True, average="all", negative=True,
        )

    def reset(self):
        self._bind_generators()
        if self.lane_max_reward or self.normalize_lane_count:
            self._clear_lane_state()

    def _init_lane_geometry(self):
        if not all(isinstance(road, dict) for road in self.inter.in_roads):
            raise ValueError("PPO lane capacity features currently support CityFlow only")
        nodes = {node["id"]: node for node in self.world.roadnet["intersections"]}

        def effective_length(road):
            points = road["points"]
            length = sum(
                math.hypot(b["x"] - a["x"], b["y"] - a["y"])
                for a, b in zip(points, points[1:])
            )
            for endpoint in ("startIntersection", "endIntersection"):
                node = nodes[road[endpoint]]
                if not node["virtual"]:
                    length -= node["width"]
            return max(0, length)

        self.local_lanes = []
        capacities = []
        for road in self.inter.in_roads:
            capacity = max(1, math.floor(effective_length(road) / self.spacing))
            for lane_index in range(len(road["lanes"])):
                self.local_lanes.append(f"{road['id']}_{lane_index}")
                capacities.append(capacity)
        self.lane_capacity = np.asarray(capacities, dtype=np.float32)
        # LaneVehicleGenerator pads two- and three-lane observations to four
        # values.  The padded entries are always zero; unit capacity preserves
        # those zeros while keeping the feature widths aligned.
        self.observation_capacity = self.lane_capacity.copy()
        if len(self.observation_capacity) in (2, 3):
            self.observation_capacity = np.pad(
                self.observation_capacity,
                (0, 4 - len(self.observation_capacity)),
                constant_values=1.0,
            )
        if len(self.observation_capacity) != self.ob_generator.ob_length:
            raise ValueError(
                f"PPO lane-capacity width mismatch at {self.id}: "
                f"capacity={len(self.observation_capacity)}, "
                f"observation={self.ob_generator.ob_length}"
            )
        self._clear_lane_state()

    def _clear_lane_state(self):
        size = len(self.local_lanes)
        self.full_seconds = np.zeros(size)
        self.saturated = np.zeros(size, dtype=bool)
        self.occupancy = np.zeros(size)
        self._last_time = float(self.world.eng.get_current_time())
        self.last_spillback_penalty = 0.0
        self.max_spillback_penalty = 0.0

    def _update_lane_penalty(self):
        now = float(self.world.eng.get_current_time())
        if now < self._last_time:
            self._clear_lane_state()
        elapsed = max(0.0, now - self._last_time)
        if elapsed == 0:
            return
        self._last_time = now
        lane_count = self.world.get_info("lane_count")
        self.occupancy = np.asarray(
            [lane_count.get(lane, 0) for lane in self.local_lanes], dtype=float
        ) / self.lane_capacity
        self.saturated = (
            (self.occupancy >= self.full_threshold)
            | (self.saturated & (self.occupancy >= self.release_threshold))
        )
        self.full_seconds = np.where(
            self.saturated, self.full_seconds + elapsed, 0
        )
        duration = np.maximum(
            self.full_seconds - self.grace_seconds, 0
        ) / self.duration_scale
        penalties = self.penalty_weight * duration * self.occupancy
        self.last_spillback_penalty = min(
            self.penalty_cap,
            float(np.max(penalties)) if penalties.size else 0.0,
        )
        self.max_spillback_penalty = max(
            self.max_spillback_penalty, self.last_spillback_penalty
        )

    def get_ob(self):
        values = self.ob_generator.generate()
        if self.pilot_features is not None:
            values = np.concatenate((values, phase_inputs(
                self.world, self.inter, self.pilot_features
            )))
        return np.asarray([values], dtype=np.float32)

    def get_reward(self):
        reward = np.squeeze(
            np.asarray([self.reward_generator.generate()], dtype=np.float32)
        ) * 12
        if self.lane_max_reward:
            self._update_lane_penalty()
            reward = reward - self.last_spillback_penalty
        return reward

    def get_phase(self):
        return np.concatenate([self.phase_generator.generate()]).astype(np.int8)

    def _feature(self, observation, phase):
        observation = np.asarray(observation, dtype=np.float32).reshape(1, -1)
        if self.normalize_lane_count:
            width = len(self.observation_capacity)
            observation = np.concatenate((
                observation[:, :width] / self.observation_capacity,
                observation[:, width:],
            ), axis=1)
        if not self.phase:
            return observation
        phase = np.asarray(phase).reshape(1, -1)
        encoded = (utils.idx2onehot(phase, self.action_space.n)
                   if self.one_hot else phase.astype(np.float32))
        return np.concatenate([observation, encoded], axis=1).astype(np.float32)

    def _distribution(self, observation, phase):
        state = torch.as_tensor(self._feature(observation, phase), dtype=torch.float32)
        logits, _ = self.model(state)
        return Categorical(logits=logits)

    def get_action(self, ob, phase, test=False):
        with torch.no_grad():
            distribution = self._distribution(ob, phase)
            action = distribution.probs.argmax(dim=-1) if test else distribution.sample()
        return action.cpu().numpy().astype(np.int64)

    def get_action_prob(self, ob, phase):
        with torch.no_grad():
            return self._distribution(ob, phase).probs.cpu().numpy()

    def sample(self):
        return np.asarray([self.action_space.sample()], dtype=np.int64)

    def remember(self, last_obs, last_phase, actions, actions_prob, rewards,
                 obs, cur_phase, done, key):
        state = self._feature(last_obs, last_phase).reshape(-1)
        next_state = self._feature(obs, cur_phase).reshape(-1)
        action = int(np.asarray(actions).reshape(-1)[0])
        probabilities = np.asarray(actions_prob, dtype=np.float32).reshape(-1)
        if probabilities.shape != (self.action_space.n,):
            raise ValueError("PPO action probability vector has the wrong size")
        old_log_prob = float(np.log(np.clip(probabilities[action], 1e-8, 1.0)))
        reward = float(np.asarray(rewards).reshape(-1)[0]) * self.reward_scale
        terminal = bool(np.asarray(done).reshape(-1)[0])
        self.replay_buffer.append((state, action, old_log_prob, reward, next_state, terminal))

    def train(self):
        if len(self.replay_buffer) < self.update_interval:
            return 0.0

        samples = list(self.replay_buffer)[-self.update_interval:]
        self.replay_buffer.clear()
        states = torch.as_tensor(np.stack([row[0] for row in samples]), dtype=torch.float32)
        actions = torch.as_tensor([row[1] for row in samples], dtype=torch.long)
        old_log_probs = torch.as_tensor([row[2] for row in samples], dtype=torch.float32)
        rewards = torch.as_tensor([row[3] for row in samples], dtype=torch.float32)
        next_states = torch.as_tensor(np.stack([row[4] for row in samples]), dtype=torch.float32)
        terminals = torch.as_tensor([row[5] for row in samples], dtype=torch.float32)

        with torch.no_grad():
            _, values = self.model(states)
            _, next_values = self.model(next_states)
            advantages = torch.zeros_like(rewards)
            gae = torch.tensor(0.0)
            for index in range(len(rewards) - 1, -1, -1):
                mask = 1.0 - terminals[index]
                delta = rewards[index] + self.gamma * next_values[index] * mask - values[index]
                gae = delta + self.gamma * self.gae_lambda * mask * gae
                advantages[index] = gae
            returns = advantages + values
            advantages = (advantages - advantages.mean()) / (advantages.std(unbiased=False) + 1e-8)

        losses = []
        for _ in range(self.ppo_epochs):
            permutation = torch.randperm(len(states))
            for start in range(0, len(states), self.batch_size):
                indices = permutation[start:start + self.batch_size]
                logits, predicted_values = self.model(states[indices])
                distribution = Categorical(logits=logits)
                new_log_probs = distribution.log_prob(actions[indices])
                ratio = (new_log_probs - old_log_probs[indices]).exp()
                unclipped = ratio * advantages[indices]
                clipped = ratio.clamp(1.0 - self.clip_eps, 1.0 + self.clip_eps) * advantages[indices]
                policy_loss = -torch.minimum(unclipped, clipped).mean()
                value_loss = nn.functional.mse_loss(predicted_values, returns[indices])
                entropy = distribution.entropy().mean()
                loss = policy_loss + self.value_coef * value_loss - self.entropy_coef * entropy

                self.optimizer.zero_grad(set_to_none=True)
                loss.backward()
                nn.utils.clip_grad_norm_(self.model.parameters(), self.grad_clip)
                self.optimizer.step()
                losses.append(float(loss.detach()))

        self.target_model.load_state_dict(self.model.state_dict())
        return float(np.mean(losses)) if losses else 0.0

    def update_target_network(self):
        self.target_model.load_state_dict(self.model.state_dict())

    def load_model(self, e):
        # Standalone evaluation supplies the checkpoint directory through
        # --eval_model_dir (model.load_dir).  The previous PPO implementation
        # looked up an unregistered logger_mapping/output_path entry, so a
        # completed PPO checkpoint could not be evaluated in a new run.
        load_dir = Registry.mapping["model_mapping"]["setting"].param.get("load_dir")
        if load_dir:
            model_name = os.path.join(load_dir, f"{e}_{self.rank}.pt")
        else:
            path = Registry.mapping["logger_mapping"]["path"].path
            model_name = os.path.join(path, "model", f"{e}_{self.rank}.pt")
        state = torch.load(model_name, map_location="cpu", weights_only=True)
        self.model.load_state_dict(state)
        self.target_model.load_state_dict(state)

    def save_model(self, e):
        path = os.path.join(Registry.mapping["logger_mapping"]["path"].path, "model")
        os.makedirs(path, exist_ok=True)
        torch.save(self.model.state_dict(), os.path.join(path, f"{e}_{self.rank}.pt"))

import gym
import numpy as np
from common.traffic_observation import TrafficObservation
from common.queue_head_observation import QUEUE_MODES


class TSCEnv(gym.Env):
    """
    Environment for Traffic Signal Control task.
    Parameters
    ----------
    world: World object
    agents: list of agents, corresponding to each intersection in world.intersections
    metric: Metric object, used to calculate evaluation metric
    """

    def __init__(self, world, agents, metric, traffic_modes=None,
                 traffic_diagnostics=False, action_interval=10, queue_head_diagnostics=False,
                 phase_diagnostics=False, event_tracking=False):
        """
        :param world: one world object to interact with agents. Support multi world
        objects in different TSCEnvs.
        :param agents: single agents, each control all intersections. Or multi agents,
        each control one intersection.
        actions is a list of actions, agents is a list of agents.
        :param metric: metrics to evaluate policy.
        """
        self.world = world
        self.eng = self.world.eng
        self.n_agents = len(agents) * agents[0].sub_agents
        # test agents number == intersection number
        assert len(world.intersection_ids) == self.n_agents
        self.agents = agents
        action_dims = [agent.action_space.n * agent.sub_agents for agent in agents]
        # total action space of all agents.
        self.action_space = gym.spaces.MultiDiscrete(action_dims)
        self.metric = metric
        self.traffic_observation = None
        modes = set(traffic_modes or ())
        queue_modes = QUEUE_MODES & modes
        if len(queue_modes) > 1 or (queue_modes and "recent" in modes):
            raise ValueError("Queue-waiting and recent-flow modes reuse the same input slot")
        if queue_modes & {"wait_plus_space", "wait_plus_tail"} and "space" in modes:
            raise ValueError("The additional queue-head feature and phase space reuse the same input slot")
        if traffic_modes is not None or traffic_diagnostics or event_tracking:
            if not hasattr(world, "roadnet") or world.interval != 1:
                raise ValueError("Pilot traffic observations require CityFlow with 1-second ticks")
            self.traffic_observation = TrafficObservation(
                world, action_interval, "recent" in modes, traffic_diagnostics,
                bool(queue_modes) or queue_head_diagnostics,
                phase_diagnostics,
                event_tracking=event_tracking,
                track_wait_tail="wait_plus_tail" in modes,
            )
            world.traffic_observation = self.traffic_observation

    def step(self, actions):
        """
        :param actions: keep action as N_agents * 1
        """
        if not actions.shape:
            assert(self.n_agents == 1)
            actions = actions[np.newaxis]
        else:
            assert len(actions) == self.n_agents
        self.world.step(actions)
        if self.traffic_observation is not None:
            self.traffic_observation.step()
            if self.traffic_observation.phase_diagnostics:
                self.traffic_observation.record_phases(actions)

        if not len(self.agents) == 1:
            obs = [agent.get_ob() for agent in self.agents]
            # obs = np.expand_dims(np.array(obs),axis=1)
            rewards = [agent.get_reward() for agent in self.agents]
            # rewards = np.expand_dims(np.array(rewards),axis=1)
        else:
            obs = [self.agents[0].get_ob()]
            rewards = [self.agents[0].get_reward()]
        dones = [False] * self.n_agents
        # infos = {"metric": self.metric.update()}
        infos = {}

        return obs, rewards, dones, infos

    def reset(self):
        self.world.reset()
        if self.traffic_observation is not None:
            self.traffic_observation.reset()
        if not len(self.agents) == 1:
            obs = [agent.get_ob() for agent in self.agents]  # [agent, sub_agent==1, feature]
            # obs = np.expand_dims(np.array(obs),axis=1)
        else:
            obs = [self.agents[0].get_ob()]  # [agent==1, sub_agent, feature]
        return obs

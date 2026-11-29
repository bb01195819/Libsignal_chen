from .base import BaseAgent
from .rl_agent import RLAgent
from .maxpressure import MaxPressureAgent
from .colight import CoLightAgent
from .dqn import DQNAgent
from .dqn_spillback import DQNSpillbackAgent
from .dqn_spillback_guard import DQNSpillbackGuardAgent
from .dqn_lane_max_reward import DQNLaneMaxRewardAgent
from .dqn_flat_lane_max_neighbor_comm import DQNFlatLaneMaxNeighborCommAgent
from .dqn_graph_lane_max_reward import DQNGraphLaneMaxRewardFullStateAgent
from .dqn_graph_lane_max_reward_matched import DQNGraphLaneMaxRewardAgent
from .dqn_graph_lane_max_reward_phase_equivariant import (
    DQNGraphLaneMaxRewardPhaseEquivariantAgent,
)
from .dqn_graph_lane_max_reward_equivariant_v2 import (
    DQNGraphLaneMaxRewardEquivariantV2Agent,
)
from .dqn_graph_lane_max_reward_equivariant_v3 import (
    DQNGraphLaneMaxRewardEquivariantV3Agent,
)
from .dqn_congestion_variants import (
    DQNLaneOccupancyRewardAgent,
    DQNLaneQueueRewardAgent,
    DQNUpstreamQueueRewardAgent,
    DQNCongestionObservationAgent,
    DQNMaxRedGuardAgent,
    DQNQueueClearGuardAgent,
    DQNDownstreamGuardAgent,
)
from .sotl import SOTLAgent
from .frap import FRAP_DQNAgent
from .ppo import PPOAgent
from .ppo_pfrl import IPPO_pfrl
# from .maddpg import MADDPGAgent
from .maddpg_v2 import MADDPGAgent
from .magd import MAGDAgent
from .presslight import PressLightAgent
from .fixedtime import FixedTimeAgent
from .mplight import MPLightAgent

# from .ppo_pfrl import IPPO_pfrl

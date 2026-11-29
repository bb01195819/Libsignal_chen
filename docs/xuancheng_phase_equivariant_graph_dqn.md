# Xuancheng phase-equivariant graph DQN

`dqn_graph_lane_max_reward_phase_equivariant` is the paper-aligned discrete-DQN
adapter. It is intentionally separate from the earlier full-state and global-
mean matched graph agents.

The paper-derived part keeps a persistent embedding for every lane node and
movement edge. Each layer updates the edge from its previous embedding and its
source/destination nodes, sums updated incoming edges at each node, and then
updates that node. There is no whole-intersection mean pooling.

The paper uses a continuous DDPG actor, while LibSignal uses discrete phases.
The adapter therefore scores every candidate phase by summing the final
embeddings of the forward lane links served by that phase. The same scorer is
shared by every phase and receives the served movements, all other movements,
and whether the candidate is current. Relabeling movements and phases therefore
relabels the Q-values instead of erasing the action/movement relationship.

For a controlled comparison with flat lane-max DQN, dynamic observations remain
incoming raw `lane_count` plus current phase. Reward, replay, whole-Q-vector MSE,
RMSprop, epsilon schedule, target network, action space and 200-episode h20
training configuration are inherited unchanged. Hidden width is selected per
intersection to minimize the total parameter-count difference from flat DQN.

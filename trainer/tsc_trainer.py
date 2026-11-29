import os
import json
import gc
import ctypes
import numpy as np
import torch
from common.metrics import Metrics
from environment import TSCEnv
from common.registry import Registry
from trainer.base_trainer import BaseTrainer


@Registry.register_trainer("tsc")
class TSCTrainer(BaseTrainer):
    '''
    Register TSCTrainer for traffic signal control tasks.
    '''
    def __init__(
        self,
        logger,
        gpu=0,
        cpu=False,
        name="tsc"
    ):
        super().__init__(
            logger=logger,
            gpu=gpu,
            cpu=cpu,
            name=name
        )
        self.episodes = Registry.mapping['trainer_mapping']['setting'].param['episodes']
        self.steps = Registry.mapping['trainer_mapping']['setting'].param['steps']
        self.test_steps = Registry.mapping['trainer_mapping']['setting'].param['test_steps']
        self.buffer_size = Registry.mapping['trainer_mapping']['setting'].param['buffer_size']
        self.action_interval = Registry.mapping['trainer_mapping']['setting'].param['action_interval']
        self.save_rate = Registry.mapping['logger_mapping']['setting'].param['save_rate']
        self.checkpoint_episodes = Registry.mapping['trainer_mapping']['setting'].param.get(
            'checkpoint_episodes'
        )
        self.learning_start = Registry.mapping['trainer_mapping']['setting'].param['learning_start']
        self.update_model_rate = Registry.mapping['trainer_mapping']['setting'].param['update_model_rate']
        self.update_target_rate = Registry.mapping['trainer_mapping']['setting'].param['update_target_rate']
        self.test_when_train = Registry.mapping['trainer_mapping']['setting'].param['test_when_train']
        self.resume_episode = Registry.mapping['trainer_mapping']['setting'].param.get(
            'resume_episode'
        )
        self.memory_guard = Registry.mapping['trainer_mapping']['setting'].param.get(
            'memory_guard', False
        )
        self.train_flow_files = Registry.mapping['world_mapping']['setting'].param.get('train_flow_files', [])
        self.test_flow_file = Registry.mapping['world_mapping']['setting'].param.get('test_flow_file')
        self.replay_episodes = set(
            Registry.mapping['world_mapping']['setting'].param.get('replay_episodes', [])
        )
        self.replay_final_only = Registry.mapping['world_mapping']['setting'].param.get(
            'replay_final_only', False
        )
        # replay file is only valid in cityflow now. 
        # TODO: support SUMO and Openengine later
        
        # TODO: support other dataset in the future
        self.dataset = Registry.mapping['dataset_mapping'][Registry.mapping['command_mapping']['setting'].param['dataset']](
            os.path.join(Registry.mapping['logger_mapping']['path'].path,
                         Registry.mapping['logger_mapping']['setting'].param['data_dir'])
        )
        self.dataset.initiate(ep=self.episodes, step=self.steps, interval=self.action_interval)
        self.yellow_time = Registry.mapping['trainer_mapping']['setting'].param['yellow_length']
        # consists of path of output dir + log_dir + file handlers name
        self.log_file = os.path.join(Registry.mapping['logger_mapping']['path'].path,
                                     Registry.mapping['logger_mapping']['setting'].param['log_dir'],
                                     os.path.basename(self.logger.handlers[-1].baseFilename).rstrip('_BRF.log') + '_DTL.log'
                                     )

    def create_world(self):
        '''
        create_world
        Create world, currently support CityFlow World, SUMO World and Citypb World.

        :param: None
        :return: None
        '''
        # traffic setting is in the world mapping
        self.world = Registry.mapping['world_mapping'][Registry.mapping['command_mapping']['setting'].param['world']](
            self.path, Registry.mapping['command_mapping']['setting'].param['thread_num'],interface=Registry.mapping['command_mapping']['setting'].param['interface'])

    def create_metrics(self):
        '''
        create_metrics
        Create metrics to evaluate model performance, currently support reward, queue length, delay(approximate or real) and throughput.

        :param: None
        :return: None
        '''
        if Registry.mapping['command_mapping']['setting'].param['delay_type'] == 'apx':
            lane_metrics = ['rewards', 'queue', 'delay']
            world_metrics = ['real avg travel time', 'throughput']
        else:
            lane_metrics = ['rewards', 'queue']
            world_metrics = ['delay', 'real avg travel time', 'throughput']
        self.metric = Metrics(lane_metrics, world_metrics, self.world, self.agents)

    def create_agents(self):
        '''
        create_agents
        Create agents for traffic signal control tasks.

        :param: None
        :return: None
        '''
        self.agents = []
        agent = Registry.mapping['model_mapping'][Registry.mapping['command_mapping']['setting'].param['agent']](self.world, 0)
        print(agent)
        num_agent = int(len(self.world.intersections) / agent.sub_agents)
        self.agents.append(agent)  # initialized N agents for traffic light control
        for i in range(1, num_agent):
            self.agents.append(Registry.mapping['model_mapping'][Registry.mapping['command_mapping']['setting'].param['agent']](self.world, i))

        # for magd agents should share information 
        if Registry.mapping['model_mapping']['setting'].param['name'] == 'magd':
            for ag in self.agents:
                ag.link_agents(self.agents)

    def create_env(self):
        '''
        create_env
        Create simulation environment for communication with agents.

        :param: None
        :return: None
        '''
        # TODO: finalized list or non list
        model = Registry.mapping['model_mapping']['setting'].param
        settings = Registry.mapping['trainer_mapping']['setting'].param
        self.env = TSCEnv(
            self.world, self.agents, self.metric,
            traffic_modes=model.get('pilot_features'),
            event_tracking=model.get('zero_discharge_replay', False),
            traffic_diagnostics=settings.get('pilot_diagnostics', False),
            action_interval=settings['action_interval'],
            queue_head_diagnostics=settings.get('pilot_queue_head_diagnostics', False),
            phase_diagnostics=settings.get('pilot_phase_diagnostics', False),
        )

    def train(self):
        '''
        train
        Train the agent(s).

        :param: None
        :return: None
        '''
        start_episode = 0
        if self.resume_episode is not None:
            load_dir = Registry.mapping['model_mapping']['setting'].param.get('load_dir')
            if not load_dir:
                raise ValueError('trainer.resume_episode requires model.load_dir')
            for agent in self.agents:
                model_name = os.path.join(
                    load_dir, f'{self.resume_episode}_{agent.rank}.pt'
                )
                state = torch.load(
                    model_name, map_location='cpu', weights_only=True
                )
                # Keep the freshly-created model objects so the optimizer still
                # references their parameters; only restore learned weights.
                agent.model.load_state_dict(state)
                agent.target_model.load_state_dict(state)
            start_episode = int(self.resume_episode) + 1
            self.logger.info(
                'Resuming training after episode %d from %s; replay and optimizer restart empty',
                self.resume_episode, load_dir,
            )

        total_decision_num = 0
        flush = 0
        for e in range(start_episode, self.episodes):
            if self.train_flow_files:
                if not hasattr(self.world, 'switch_flow'):
                    raise ValueError("This simulator does not support train_flow_files")
                flow_file = self.train_flow_files[e % len(self.train_flow_files)]
                self.world.switch_flow(flow_file)
                self.env.eng = self.world.eng
                self.logger.info("Training episode %d uses flow: %s", e, flow_file)
            # TODO: check this reset agent
            self.metric.clear()
            last_obs = self.env.reset()  # agent * [sub_agent, feature]

            for a in self.agents:
                a.reset()
                if hasattr(a, "begin_replay_flow"):
                    a.begin_replay_flow(flow_file if self.train_flow_files else None)
            # SUMO rebuilds Intersection objects on reset. Re-read the initial
            # observation after generators have been rebound to those objects.
            last_obs = [agent.get_ob() for agent in self.agents]
            if Registry.mapping['command_mapping']['setting'].param['world'] == 'cityflow':
                save_this_replay = self.save_replay and not self.replay_final_only and (
                    e in self.replay_episodes
                    if self.replay_episodes
                    else e % self.save_rate == 0
                )
                if save_this_replay:
                    self.env.eng.set_save_replay(True)
                    self.env.eng.set_replay_file(os.path.join(self.replay_file_dir, f"episode_{e}.txt"))
                else:
                    self.env.eng.set_save_replay(False)
            episode_loss = []
            i = 0
            while i < self.steps:
                if i % self.action_interval == 0:
                    last_phase = np.stack([ag.get_phase() for ag in self.agents])  # [agent, intersections]

                    if total_decision_num > self.learning_start:
                        actions = []
                        for idx, ag in enumerate(self.agents):
                            actions.append(ag.get_action(last_obs[idx], last_phase[idx], test=False))                            
                        actions = np.stack(actions)  # [agent, intersections]
                    else:
                        actions = np.stack([ag.sample() for ag in self.agents])

                    actions_prob = []
                    for idx, ag in enumerate(self.agents):
                        actions_prob.append(ag.get_action_prob(last_obs[idx], last_phase[idx]))

                    rewards_list = []
                    for _ in range(self.action_interval):
                        obs, rewards, dones, _ = self.env.step(actions.flatten())
                        i += 1
                        rewards_list.append(np.stack(rewards))
                    rewards = np.mean(rewards_list, axis=0)  # [agent, intersection]
                    self.metric.update(rewards)

                    cur_phase = np.stack([ag.get_phase() for ag in self.agents])
                    for idx, ag in enumerate(self.agents):
                        ag.remember(last_obs[idx], last_phase[idx], actions[idx], actions_prob[idx], rewards[idx],
                            obs[idx], cur_phase[idx], dones[idx], f'{e}_{i//self.action_interval}_{ag.id}')
                    flush += 1
                    if flush == self.buffer_size - 1:
                        flush = 0
                        # self.dataset.flush([ag.replay_buffer for ag in self.agents])
                    total_decision_num += 1
                    last_obs = obs
                if total_decision_num > self.learning_start and\
                        total_decision_num % self.update_model_rate == self.update_model_rate - 1:

                    cur_loss_q = np.stack([ag.train() for ag in self.agents])  # TODO: training

                    episode_loss.append(cur_loss_q)
                if total_decision_num > self.learning_start and \
                        total_decision_num % self.update_target_rate == self.update_target_rate - 1:
                    [ag.update_target_network() for ag in self.agents]

                if all(dones):
                    break
            if len(episode_loss) > 0:
                mean_loss = np.mean(np.array(episode_loss))
            else:
                mean_loss = 0
            
            completion = self.metric.completion()
            self.writeLog("TRAIN", e, self.metric.real_average_travel_time(),\
                mean_loss, self.metric.rewards(), self.metric.queue(), self.metric.delay(), self.metric.throughput(), *completion)
            self.logger.info("step:{}/{}, q_loss:{}, rewards:{}, queue:{}, delay:{}, throughput:{}, completion:{}/{} ({:.2%})".format(i, self.steps,\
                mean_loss, self.metric.rewards(), self.metric.queue(), self.metric.delay(), int(self.metric.throughput()),\
                completion[0], completion[1], completion[2]))
            if self.checkpoint_episodes is None:
                if e % self.save_rate == 0:
                    [ag.save_model(e=e) for ag in self.agents]
            elif e + 1 < self.episodes and e + 1 in self.checkpoint_episodes:
                [ag.save_model(e=e + 1) for ag in self.agents]
            self.logger.info("episode:{}/{}, real avg travel time:{}".format(e, self.episodes, self.metric.real_average_travel_time()))
            self._log_control_diagnostics('train', e)
            for j in range(len(self.world.intersections)):
                self.logger.debug("intersection:{}, mean_episode_reward:{}, mean_queue:{}".format(j, self.metric.lane_rewards()[j],\
                     self.metric.lane_queue()[j]))
            if self.test_when_train:
                self.train_test(e)
            if self.memory_guard:
                episode_loss.clear()
                gc.collect()
                try:
                    ctypes.CDLL('libc.so.6').malloc_trim(0)
                except (OSError, AttributeError):
                    pass
                rss_kib = 0
                with open('/proc/self/status') as status:
                    for line in status:
                        if line.startswith('VmRSS:'):
                            rss_kib = int(line.split()[1])
                            break
                self.logger.info(
                    'Memory guard episode=%d rss_mib=%.1f replay_min=%d replay_max=%d',
                    e, rss_kib / 1024.0,
                    min(len(agent.replay_buffer) for agent in self.agents),
                    max(len(agent.replay_buffer) for agent in self.agents),
                )
        # self.dataset.flush([ag.replay_buffer for ag in self.agents])
        [ag.save_model(e=self.episodes) for ag in self.agents]

    def train_test(self, e):
        '''
        train_test
        Evaluate model performance after each episode training process.

        :param e: number of episode
        :return self.metric.real_average_travel_time: travel time of vehicles
        '''
        if self.test_flow_file:
            if not hasattr(self.world, 'switch_flow'):
                raise ValueError("This simulator does not support test_flow_file")
            self.world.switch_flow(self.test_flow_file)
            self.env.eng = self.world.eng
            self.logger.info("Held-out test for episode %d uses flow: %s", e, self.test_flow_file)
        obs = self.env.reset()
        self.metric.clear()
        if self.replay_final_only and Registry.mapping['command_mapping']['setting'].param['world'] == 'cityflow':
            self.env.eng.set_save_replay(False)
        for a in self.agents:
            a.reset()
        obs = [agent.get_ob() for agent in self.agents]
        for i in range(self.test_steps):
            if i % self.action_interval == 0:
                phases = np.stack([ag.get_phase() for ag in self.agents])
                actions = []
                for idx, ag in enumerate(self.agents):
                    actions.append(ag.get_action(obs[idx], phases[idx], test=True))
                actions = np.stack(actions)
                rewards_list = []
                for _ in range(self.action_interval):
                    obs, rewards, dones, _ = self.env.step(actions.flatten())  # make sure action is [intersection]
                    i += 1
                    rewards_list.append(np.stack(rewards))
                rewards = np.mean(rewards_list, axis=0)  # [agent, intersection]
                self.metric.update(rewards)
            if all(dones):
                break
        completion = self.metric.completion()
        self.logger.info("Test step:{}/{}, travel time :{}, rewards:{}, queue:{}, delay:{}, throughput:{}, completion:{}/{} ({:.2%})".format(\
            e, self.episodes, self.metric.real_average_travel_time(), self.metric.rewards(),\
            self.metric.queue(), self.metric.delay(), int(self.metric.throughput()), completion[0], completion[1], completion[2]))
        self.writeLog("TEST", e, self.metric.real_average_travel_time(),\
            100, self.metric.rewards(),self.metric.queue(),self.metric.delay(), self.metric.throughput(), *completion)
        self._log_control_diagnostics('validation', e)
        return self.metric.real_average_travel_time()

    def test(self, drop_load=True):
        '''
        test
        Test process. Evaluate model performance.

        :param drop_load: decide whether to load pretrained model's parameters
        :return self.metric: including queue length, throughput, delay and travel time
        '''
        # A standalone evaluation starts from the simulator's default flow.
        # When an experiment defines a held-out demand file, select it here as
        # well (train_test already performs the same switch during training).
        if self.test_flow_file:
            if not hasattr(self.world, 'switch_flow'):
                raise ValueError("This simulator does not support test_flow_file")
            self.world.switch_flow(self.test_flow_file)
            self.env.eng = self.world.eng
            self.logger.info("Standalone test uses flow: %s", self.test_flow_file)
        if Registry.mapping['command_mapping']['setting'].param['world'] == 'cityflow':
            if self.save_replay:
                self.env.eng.set_save_replay(True)
                self.env.eng.set_replay_file(os.path.join(self.replay_file_dir, f"final.txt"))
            else:
                self.env.eng.set_save_replay(False)
        self.metric.clear()
        if not drop_load:
            [ag.load_model(self.episodes) for ag in self.agents]
        attention_mat_list = []
        obs = self.env.reset()
        for a in self.agents:
            a.reset()
        obs = [agent.get_ob() for agent in self.agents]
        for i in range(self.test_steps):
            if i % self.action_interval == 0:
                phases = np.stack([ag.get_phase() for ag in self.agents])
                actions = []
                for idx, ag in enumerate(self.agents):
                    actions.append(ag.get_action(obs[idx], phases[idx], test=True))
                actions = np.stack(actions)
                rewards_list = []
                for j in range(self.action_interval):
                    obs, rewards, dones, _ = self.env.step(actions.flatten())
                    i += 1
                    rewards_list.append(np.stack(rewards))
                rewards = np.mean(rewards_list, axis=0)  # [agent, intersection]
                self.metric.update(rewards)
            if all(dones):
                break
        completion = self.metric.completion()
        self.logger.info("Final Travel Time is %.4f, mean rewards: %.4f, queue: %.4f, delay: %.4f, throughput: %d, legacy_throughput: %d, completion: %d/%d (%.2f%%)" % (self.metric.real_average_travel_time(), \
            self.metric.rewards(), self.metric.queue(), self.metric.delay(), self.metric.throughput(),\
            self.metric.legacy_throughput(), completion[0], completion[1], completion[2] * 100))
        self._log_control_diagnostics('final')
        observation = self.env.traffic_observation
        if observation is not None and observation.diagnostics:
            output = Registry.mapping['logger_mapping']['path'].path
            with open(os.path.join(output, 'traffic_summary.json'), 'w') as handle:
                json.dump(observation.summary(), handle, indent=2)
            observation.save_trace(os.path.join(output, 'traffic_trace.npz'))
        return self.metric

    def _log_control_diagnostics(self, stage, episode=None):
        details = [ag.get_control_diagnostics() for ag in self.agents
                   if hasattr(ag, 'get_control_diagnostics')]
        if not details:
            return
        label = stage if episode is None else f'{stage}_{episode:03d}'
        directory = os.path.join(Registry.mapping['logger_mapping']['path'].path, 'control_diagnostics')
        os.makedirs(directory, exist_ok=True)
        with open(os.path.join(directory, label + '.json'), 'w') as handle:
            json.dump(details, handle, indent=2)
        self.logger.info(
            'Control guard %s: overrides=%d, max queued-movement red=%.1fs, max lane spillback penalty=%.3f',
            label, sum(x['guard_overrides'] for x in details),
            max(x['max_queued_red_seconds'] for x in details),
            max(x['max_spillback_penalty'] for x in details),
        )

    def writeLog(self, mode, step, travel_time, loss, cur_rwd, cur_queue, cur_delay, cur_throughput,
                 completed, eligible, completion_rate):
        '''
        writeLog
        Write log for record and debug.

        :param mode: "TRAIN" or "TEST"
        :param step: current step in simulation
        :param travel_time: current travel time
        :param loss: current loss
        :param cur_rwd: current reward
        :param cur_queue: current queue length
        :param cur_delay: current delay
        :param cur_throughput: current throughput
        :param completed: number of vehicles that finished their trips
        :param eligible: number of vehicles scheduled to depart so far
        :param completion_rate: completed / eligible
        :return: None
        '''
        res = Registry.mapping['model_mapping']['setting'].param['name'] + '\t' + mode + '\t' + str(
            step) + '\t' + "%.1f" % travel_time + '\t' + "%.1f" % loss + "\t" +\
            "%.2f" % cur_rwd + "\t" + "%.2f" % cur_queue + "\t" + "%.2f" % cur_delay + "\t" + "%d" % cur_throughput + \
            "\t" + "%d" % completed + "\t" + "%d" % eligible + "\t" + "%.6f" % completion_rate
        log_handle = open(self.log_file, "a")
        log_handle.write(res + "\n")
        log_handle.close()

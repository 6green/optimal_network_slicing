import numpy as np
import gymnasium as gym
from arrival import SliceGenerator
import logging
import pickle
import copy



class NetworkEnvNoSplit(gym.Env):

    def __init__(self, num_dus=3, u_max=8, rc_capacity=256, ec_capacity=64, fh_bw=2000,
                 mh_bw=4000, fh_latency=4, mh_latency=8, Pmax=1, gamma=0.8,
                 Pmax_links=1, Pfixed_links=0.8, H=12, Dt=1, dr=1, request_rate=1, training_mode = True, dataset=2):
        self.horizon_length = H # Total number of time slots
        self.Pmax = Pmax                   # Maximum power consumption
        self.gamma = gamma     # Proportion of the idle power consumption
        self.Pmax_net = Pmax_links
        self.Pfix_net = Pfixed_links

        self.accepted = 0
        self.rc_capacity = rc_capacity
        self.ec_capacity = ec_capacity
        self.fh_bw = fh_bw
        self.mh_bw = mh_bw
        self.fh_latency = fh_latency
        self.mh_latency = mh_latency
        self.nodes = num_dus
        self.vnfs = u_max

        if training_mode:
            self.dataset_file = f"dataset_exp2/historic_data{dataset}.pkl"
            self.total_episodes = 1000
        else:
            self.dataset_file = f"dataset_exp2/test_data{dataset}.pkl"
            self.total_episodes = 10

        with open(self.dataset_file, "rb") as f:
            scenarios = pickle.load(f)

        self.scenarios = scenarios
        self.scenarios_idx = 0

        self.current_scenario = [None] * self.horizon_length

        for sl in self.scenarios[self.scenarios_idx].arriving_slices:
            if self.current_scenario[sl[1]] == None:
                self.current_scenario[sl[1]] = [sl.copy()]
            else:
                self.current_scenario[sl[1]].append(sl.copy())

        self.current_scenario_active_slices = self.scenarios[self.scenarios_idx].total_active
        self.scenario_reward = 0
        self.score_history = []

        self.computing_capacity = np.ones(self.nodes, dtype=np.float64) * self.ec_capacity

        # Define the maximum bandwidth capacity of each link
        self.fh_bw_capacity = np.ones(self.nodes, dtype=np.float64) * self.fh_bw

        self.mh_bw_capacity = np.ones(self.nodes, dtype=np.float64) * self.mh_bw


        self._ec_capacity = np.full(shape=(self.horizon_length, self.nodes, 1), fill_value=self.ec_capacity, dtype=np.float64) # Available computing resources as function of time
        self._rc_capacity = np.full(shape=(self.horizon_length, 1), fill_value=self.rc_capacity, dtype=np.float64)
        self._fh_link_capacity = np.full(shape=(self.horizon_length, self.nodes, 1), fill_value=self.fh_bw, dtype=np.float64) # Available bandwidth as function of time
        self._mh_link_capacity = np.full(shape=(self.horizon_length, self.nodes, 1), fill_value=self.mh_bw, dtype=np.float64) # Available bandwidth as function of time


        self._time_to_sleep = np.zeros(shape=(self.nodes, 1), dtype=np.float64)                        # Remaining number of time slots for each node to sleep
        self._link_time_to_sleep = np.zeros(shape=(self.nodes, 1), dtype=np.float64)                        # Remaining number of time slots for each node to sleep



        self.timestep = 0
        while self.current_scenario[self.timestep] == None:
            self.timestep += 1

        self.current_slice = self.current_scenario[self.timestep].pop()
        #if self.current_slice[0] == 0:
        #    self._cpu_dem = [sum(self.current_slice[5]), 0]
        #    self._bw_dem = [self.current_slice[6][0], 0]
        #else:
        #    self._cpu_dem = [self.current_slice[5][0], sum(self.current_slice[5][1:])]
        #    self._bw_dem = [self.current_slice[6][0], self.current_slice[6][1]]

        if self.current_slice[0] == 0:
            #self._cpu_dem = [sum(self.current_slice[5]), 0]
            #self._bw_dem = [self.current_slice[6][0], 0]
            self._cpu_dem = [sum(self.current_slice[5][:1]), sum(self.current_slice[5][1:])]
            self._bw_dem = [self.current_slice[6][0], self.current_slice[6][1]]
        else:
            #self._cpu_dem = [self.current_slice[5][0], sum(self.current_slice[5][1:])]
            #self._bw_dem = [self.current_slice[6][0], self.current_slice[6][1]]
            self._cpu_dem = [sum(self.current_slice[5][:3]), sum(self.current_slice[5][3:])]
            self._bw_dem = [self.current_slice[6][0], self.current_slice[6][3]]

        lower_bds = [0] * (self.nodes * 5 + 1) + [2.4, 25, 0] + [2, 2]  + [100, 100]  + [0]
        upper_bds = [self.ec_capacity] * (self.nodes * 5 + 1) + [3, 50, self.horizon_length - 1] + [56, 56] + [200, 200] + [self.horizon_length-1]

        lower_bds = np.array(lower_bds)
        upper_bds = np.array(upper_bds)

        self.observation_space = gym.spaces.Box(
            low=lower_bds, high=upper_bds, shape=(5 * self.nodes +  9,), dtype=np.float64
        )

        self.action_space = gym.spaces.Discrete(self.nodes + 1)

    def reset(self, seed=None, options=None):
        self.scenarios_idx  += 1
        if self.scenarios_idx == len(self.scenarios):
            with open(self.dataset_file, "rb") as f:
                scenarios = pickle.load(f)

            self.scenarios = scenarios
            self.scenarios_idx = 0

        self.current_scenario = [None] * self.horizon_length
        self.scenario_reward = 0

        for sl in self.scenarios[self.scenarios_idx].arriving_slices:
            if self.current_scenario[sl[1]] == None:
                self.current_scenario[sl[1]] = [sl.copy()]
            else:
                self.current_scenario[sl[1]].append(sl.copy())

        self.current_scenario_active_slices = self.scenarios[self.scenarios_idx].total_active

        self.computing_capacity = np.ones(self.nodes, dtype=np.float64) * self.ec_capacity

        # Define the maximum bandwidth capacity of each link
        self.fh_bw_capacity = np.ones(self.nodes, dtype=np.float64) * self.fh_bw

        self.mh_bw_capacity = np.ones(self.nodes, dtype=np.float64) * self.mh_bw


        self._ec_capacity = np.full(shape=(self.horizon_length, self.nodes, 1), fill_value=self.ec_capacity, dtype=np.float64) # Available computing resources as function of time
        self._rc_capacity = np.full(shape=(self.horizon_length, 1), fill_value=self.rc_capacity, dtype=np.float64)
        self._fh_link_capacity = np.full(shape=(self.horizon_length, self.nodes, 1), fill_value=self.fh_bw, dtype=np.float64) # Available bandwidth as function of time
        self._mh_link_capacity = np.full(shape=(self.horizon_length, self.nodes, 1), fill_value=self.mh_bw, dtype=np.float64) # Available bandwidth as function of time


        self._time_to_sleep = np.zeros(shape=(self.nodes, 1), dtype=np.float64)                        # Remaining number of time slots for each node to sleep
        self._link_time_to_sleep = np.zeros(shape=(self.nodes, 1), dtype=np.float64)                        # Remaining number of time slots for each node to sleep



        self.timestep = 0
        while self.current_scenario[self.timestep] == None:
            self.timestep += 1

        self.current_slice = self.current_scenario[self.timestep].pop()
        if self.current_slice[0] == 0:
            #self._cpu_dem = [sum(self.current_slice[5]), 0]
            #self._bw_dem = [self.current_slice[6][0], 0]
            self._cpu_dem = [sum(self.current_slice[5][:1]), sum(self.current_slice[5][1:])]
            self._bw_dem = [self.current_slice[6][0], self.current_slice[6][1]]
        else:
            #self._cpu_dem = [self.current_slice[5][0], sum(self.current_slice[5][1:])]
            #self._bw_dem = [self.current_slice[6][0], self.current_slice[6][1]]
            self._cpu_dem = [sum(self.current_slice[5][:3]), sum(self.current_slice[5][3:])]
            self._bw_dem = [self.current_slice[6][0], self.current_slice[6][3]]

        return self._get_obs(), {}


    def _get_obs(self):
            return np.concatenate((self._rc_capacity[self.timestep], self._ec_capacity[self.timestep].flatten(), self._fh_link_capacity[self.timestep].flatten(), self._mh_link_capacity[self.timestep].flatten(), self._time_to_sleep.flatten(), self._link_time_to_sleep.flatten(), self.current_slice[2:5], self._cpu_dem, self._bw_dem, [self.timestep]))

    def _get_info(self):
        info = {
            'time': self.timestep,
            'active': self.current_scenario_active_slices
        }
        return info

    def step(self, action):
        current_state = self._get_obs()
        reward = 0

        if action == 0:
            if self.timestep < self.horizon_length - 1 and self.current_slice[4] > 0:
                self.current_slice[4] = self.current_slice[4] - 1
                if self.current_scenario[self.timestep+1] == None:
                    self.current_scenario[self.timestep + 1] = [self.current_slice.copy()]
                else:
                    self.current_scenario[self.timestep + 1].append(self.current_slice.copy())

        else:
            ec = (action - 1)#[0]


            for t in range(self.current_slice[4]):
                self._ec_capacity[self.timestep + t][ec][0] = self._ec_capacity[self.timestep + t][ec][0] - self._cpu_dem[0]
                self._rc_capacity[self.timestep + t][0] = self._rc_capacity[self.timestep + t][0] - self._cpu_dem[1]
                self._fh_link_capacity[self.timestep + t][ec][0] = self._fh_link_capacity[self.timestep + t][ec][0] - self._bw_dem[0]
                self._mh_link_capacity[self.timestep + t][ec][0] = self._mh_link_capacity[self.timestep + t][ec][0] - self._bw_dem[1]

            reward += self.current_slice[2] * self.current_slice[4] - (1 - self.gamma) * self._cpu_dem[0] * self.Pmax / self.ec_capacity * self.current_slice[4] - self.Pmax_net * self._bw_dem[0] / self.fh_bw * self.current_slice[4]

            if self.current_slice[4] > self._time_to_sleep[ec][0]:

                reward -= (self.gamma * self.Pmax + self.Pfix_net ) * (self.current_slice[4] - self._time_to_sleep[ec][0])
                self._time_to_sleep[ec][0] = self.current_slice[4]

            if self._cpu_dem[1] > 0.1:
                reward -= self.Pmax_net * self._bw_dem[1] / self.mh_bw * self.current_slice[4]

                if self.current_slice[4] > self._link_time_to_sleep[ec][0]:
                    reward -= self.Pfix_net * (self.current_slice[4] - self._link_time_to_sleep[ec][0])
                    self._link_time_to_sleep[ec][0] = self.current_slice[4]


        self.scenario_reward += reward

        terminated = False

        dt = 0
        while self.current_scenario[self.timestep] == None or self.current_scenario[self.timestep] == []:
            self.timestep += 1
            dt += 1
            if self.timestep == self.horizon_length:
                terminated = True
                self.score_history.append(self.scenario_reward)
                self.timestep = 0
                break

        if not terminated:

            self.current_slice = self.current_scenario[self.timestep].pop()
            #if self.current_slice[0] == 0:
            #    self._cpu_dem = [sum(self.current_slice[5]), 0]
            #    self._bw_dem = [self.current_slice[6][0], 0]
            #else:
            #    self._cpu_dem = [self.current_slice[5][0], sum(self.current_slice[5][1:])]
            #    self._bw_dem = [self.current_slice[6][0], self.current_slice[6][1]]

            if self.current_slice[0] == 0:
                #self._cpu_dem = [sum(self.current_slice[5]), 0]
                #self._bw_dem = [self.current_slice[6][0], 0]
                self._cpu_dem = [sum(self.current_slice[5][:1]), sum(self.current_slice[5][1:])]
                self._bw_dem = [self.current_slice[6][0], self.current_slice[6][1]]
            else:
                #self._cpu_dem = [self.current_slice[5][0], sum(self.current_slice[5][1:])]
                #self._bw_dem = [self.current_slice[6][0], self.current_slice[6][1]]
                self._cpu_dem = [sum(self.current_slice[5][:3]), sum(self.current_slice[5][3:])]
                self._bw_dem = [self.current_slice[6][0], self.current_slice[6][3]]

            self._time_to_sleep = np.maximum(self._time_to_sleep - dt, 0)
            self._link_time_to_sleep = np.maximum(self._link_time_to_sleep - dt, 0)

        observation = self._get_obs()

        return observation, reward, terminated, False, self._get_info()



    def action_masks(self):

        state = self._get_obs()

        mask = np.array([True] * (self.nodes+1))

        if self._cpu_dem[1] > self._rc_capacity[self.timestep]:
            for ec in range(self.nodes):
                mask[ec+1] = False

        for ec in range(self.nodes):
            if self._bw_dem[0] > self._fh_link_capacity[self.timestep][ec] or self._bw_dem[1] > self._mh_link_capacity[self.timestep][ec] or self._cpu_dem[0] > self._ec_capacity[self.timestep][ec]:
                mask[ec + 1] = False

        return mask

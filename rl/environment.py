import numpy as np
import gymnasium as gym
from arrival import SliceGenerator
import logging
import pickle
import copy



class NetworkEnv(gym.Env):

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

        lower_bds = [0] * (self.nodes * 5 + 1) + [2.4, 25, 0] + [2] * (self.vnfs - 1) + [100] * (self.vnfs - 1) + [0]
        upper_bds = [self.ec_capacity] * (self.nodes * 5 + 1) + [3, 50, self.horizon_length - 1] + [8] * (self.vnfs - 1) + [200] * (self.vnfs - 1) + [self.horizon_length-1]

        lower_bds = np.array(lower_bds)
        upper_bds = np.array(upper_bds)

        self.observation_space = gym.spaces.Box(
            low=lower_bds, high=upper_bds, shape=(5 * self.nodes + self.vnfs * 2 + 3,), dtype=np.float64
        )
        self.action_space = gym.spaces.Discrete(self.nodes * (self.vnfs - 1)+ 1)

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


        return self._get_obs(), {}


    def _get_obs(self):
            return np.concatenate((self._rc_capacity[self.timestep], self._ec_capacity[self.timestep].flatten(), self._fh_link_capacity[self.timestep].flatten(), self._mh_link_capacity[self.timestep].flatten(), self._time_to_sleep.flatten(), self._link_time_to_sleep.flatten(), self.current_slice[2:5], self.current_slice[5], self.current_slice[6], [self.timestep]))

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
            ec = ((action - 1) // (self.vnfs - 1))#[0]
            vnf = ((action - 1) % (self.vnfs - 1))#[0]

            comp_cap_dem = sum(self.current_slice[5][0:vnf+1])
            rcomp_cap_dem = sum(self.current_slice[5][vnf+1:])

            fh_bw_dem = self.current_slice[6][0]
            if vnf < self.vnfs - 2:
                mh_bw_dem = self.current_slice[6][vnf+1]

            for t in range(self.current_slice[4]):
                self._ec_capacity[self.timestep + t][ec][0] = self._ec_capacity[self.timestep + t][ec][0] - comp_cap_dem
                self._rc_capacity[self.timestep + t][0] = self._rc_capacity[self.timestep + t][0] - rcomp_cap_dem
                self._fh_link_capacity[self.timestep + t][ec][0] = self._fh_link_capacity[self.timestep + t][ec][0] - fh_bw_dem
                if vnf < self.vnfs - 2:
                    self._mh_link_capacity[self.timestep + t][ec][0] = self._mh_link_capacity[self.timestep + t][ec][0] - mh_bw_dem

            reward += self.current_slice[2] * self.current_slice[4] - (1 - self.gamma) * comp_cap_dem * self.Pmax / self.ec_capacity * self.current_slice[4] - self.Pmax_net * fh_bw_dem / self.fh_bw * self.current_slice[4]

            if self.current_slice[4] > self._time_to_sleep[ec][0]:

                reward -= (self.gamma * self.Pmax + self.Pfix_net ) * (self.current_slice[4] - self._time_to_sleep[ec][0])
                self._time_to_sleep[ec][0] = self.current_slice[4]

            if vnf < self.vnfs - 2:
                reward -= self.Pmax_net * mh_bw_dem / self.mh_bw * self.current_slice[4]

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

            self._time_to_sleep = np.maximum(self._time_to_sleep - dt, 0)
            self._link_time_to_sleep = np.maximum(self._link_time_to_sleep - dt, 0)

        observation = self._get_obs()

        return observation, reward, terminated, False, self._get_info()



    def action_masks(self):

        state = self._get_obs()

        mask = np.array([True] * (self.nodes * (self.vnfs - 1)+1))

        comp_cap_dem = self.current_slice[5]

        bw_dem = self.current_slice[6]

        for ec in range(self.nodes):
            if bw_dem[0] > self._fh_link_capacity[self.timestep][ec]:
                for i in range(self.vnfs - 1):
                    mask[ec * (self.vnfs-1) + 1 + i] = False
            for n in range(self.vnfs-1):

                comp_cap_dem = sum(self.current_slice[5][0:n+1])
                rcomp_cap_dem = sum(self.current_slice[5][n+1:])
                fh_bw_dem = self.current_slice[6][0]
                if n < self.vnfs - 2:
                    mh_bw_dem = self.current_slice[6][n+1]
                    if self._mh_link_capacity[self.timestep][ec][0] < mh_bw_dem:
                        mask[ec * (self.vnfs - 1) + n + 1] = False

                if self._ec_capacity[self.timestep][ec][0] < comp_cap_dem or self._rc_capacity[self.timestep][0] < rcomp_cap_dem or self._fh_link_capacity[self.timestep][ec][0] < fh_bw_dem:
                    mask[ec * (self.vnfs - 1) + n + 1] = False

        return mask

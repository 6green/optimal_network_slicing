import numpy as np
import pickle

class SliceGenerator:
    def __init__(self, u_max):
        """
        Slice arrival generator for simulating slice requests.
        :param env: SimPy environment.
        :param u_max: Maximum number of VNFs in a slice.
        :param dr: Data rate for slice requests.
        :param request_rate: Rate of slice arrivals.
        """
        self.u_max = u_max-1
        self.arriving_slices = []
        self.total_active = np.zeros(12)
        total = np.random.randint(20, 30)
        self.generate_requests(S = total, H = 12, t_0 = 0)


    def generate_requests(self, S, H, t_0):
        #np.random.seed(seed)
        urlcc_prob = 0.55
        for s in range(S):
            flag = np.random.choice([True, False], p=[urlcc_prob, 1-urlcc_prob])
            dr_s = np.zeros(self.u_max, dtype=int)
            #r_s = np.random.choice([2, 4, 6])  # Random reward for the slice
            #C_s.append([np.random.choice([1, 2, 4]) for _ in range(F)]) # Each slice vnf chooses a flavor between 1, 2, 4 cpu cores
            c_s = [np.random.choice([2, 4, 8]) for _ in range(self.u_max)]
            if flag: #URLLC
                type_s = 0
                #r_s = np.random.choice([4, 6])
                r_s = 3
                #dreq_s = np.random.choice([5, 10, 15])
                dreq_s=25
                # dr_s[0] = np.random.choice([100, 200])
                # dr_s[1:self.u_max] = np.random.choice([300, 500], size=self.u_max-1)
                #dr_s = np.random.choice([50, 100, 150], size=self.u_max)
                dr_s = np.full(self.u_max, 100)
            else: #embb
                type_s = 1
                #r_s = np.random.choice([2, 4])
                r_s = 2.4
                #dreq_s = np.random.choice([15, 20])
                dreq_s=50
                #B_s.append([data_rate * 2] * (F - 1))
                # dr_s[0] = np.random.choice([100, 200])
                # dr_s[1:self.u_max] = np.random.choice([400, 1000, 1500], size=self.u_max-1)
                #dr_s = np.random.choice([200, 300, 400], size=self.u_max)
                dr_s = np.full(self.u_max, 200)


            dr_s = dr_s.tolist()

            # Normal Distribution
            #mu = (H+t_0)/2-1
            #sigma = 0.9
            #t_s = int(np.clip(np.random.normal(loc=mu, scale=sigma), t_0, H + t_0-1))

            # Poisson distribution
            # t_s = np.clip(np.random.poisson(lam=mu/2), t_0, H + t_0)

            # # Exponential distribution
            t_s = int(np.clip(np.random.exponential(scale=(H+t_0)/4), t_0, H + t_0-1))

            # # Beta Distribution
            #a, b = 10, 2
            #t_s = int(np.clip(np.random.beta(a, b) * (H + t_0 - 1), t_0, H + t_0 - 1))

            # Uniform Distribution
            #t_s = np.random.randint(t_0, H + t_0)

            #Ht_s.append(max(min(np.random.randint(H / 4, H / 2 + 1), t_0 + H - T_s[s]), 0)) #the duration a slice remains active, dont exceed the horizon
            ht_s = min(np.random.randint(H / 4, H / 2), t_0 + H - t_s)
            for tau in range(t_s, t_s + ht_s):
                self.total_active[tau] = self.total_active[tau] + 1
            #flag = not flag # This works for equally distributed slices
            self.arriving_slices.append([type_s, t_s, r_s, dreq_s, ht_s, c_s, dr_s])


def load():
    with open('dataset_exp2/historic_data2.pkl', 'rb') as f:
        loaded_episodes = pickle.load(f)
        print(f"Loaded {len(loaded_episodes)} episodes.")
        print(loaded_episodes[0])  # Print the first episode for verification


if __name__ == '__main__':
    all_episodes, test_episodes = [], []
    num_episodes = 1000
    tests = 10
    u_max = 8
    np.random.seed(443)

    # Generate 500 episodes
    for _ in range(num_episodes):
        episode = SliceGenerator(u_max)
        all_episodes.append(episode)

    # Save episodes to pickle file
    with open('dataset_exp2/historic_data2.pkl', 'wb') as f:
        pickle.dump(all_episodes, f)

    for _ in range(tests):
        episode = SliceGenerator(u_max)
        test_episodes.append(episode)

    with open('dataset_exp2/test_data2.pkl', 'wb') as f:
       pickle.dump(test_episodes, f)

    load()

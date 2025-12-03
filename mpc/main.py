import os
import numpy as np
from oran import Oran
from generate_dataset import generate_testing_dataset
from mpc import MPC

def main():
    # Define O-RAN architecture configuration
    # I set some default parametrs but you should try various parameters in order to properly 
    # configure the experimental set
    nECs = 3
    ECs = [16 for _ in range(nECs)]
    RC = 64
    FHs = [{"bw": 20, "del": 4} for _ in range(nECs)]
    MHs = [{"bw": 40, "del": 8} for _ in range(nECs)]
    oran_arch = Oran(ECs, RC, FHs, MHs)
    # Create the realized slice dataset, i.e. the one that should we expect in case of perfect forecasting
    H = 5 # Control horizon parameter
    seed = 4
    rng = np.random.default_rng(np.random.MT19937(seed=seed))
    test_path = os.path.join(os.getcwd(),f"datasets/test_{seed}.pkl")
    if not os.path.isfile(test_path):
        slices = generate_testing_dataset(H, seed, rng)
    # Set configuration for mpc
    config = {
         'P_max': 1,
         'gamma': 0.8,
         'P_fix_net': 0.8,
         'ksi_erc': 0.3,
         'ksi_ee': 0.1,
    }  
    t0 = 0
    # in case of no reallocation set reall = 0
    mpc = MPC(seed + 1, t0, H, oran_arch, seed, config, reall=0)
    mpc.mpc()
if __name__ == "__main__":
    main()
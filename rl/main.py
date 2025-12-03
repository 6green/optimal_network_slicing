import argparse
from sb3_contrib import MaskablePPO
from environment import NetworkEnv
from stable_baselines3.common.vec_env import DummyVecEnv, VecNormalize
from sb3_contrib import MaskablePPO
from sb3_contrib.common.wrappers import ActionMasker
import numpy as np
import matplotlib.pyplot as plt
import networkx as nx
import pickle
from arrival import SliceGenerator
import pandas as pd

parser = argparse.ArgumentParser(description="CLI")

parser.add_argument("--training", action="store_true", help="Enable training mode")
parser.add_argument("--dataset",  type=int, choices=range(1,4), default=1)
parser.add_argument("--agent",  type=int, choices=range(1,6), default=1)
parser.add_argument("--test",  type=int, choices=range(1,4), default=1)

args = parser.parse_args()

training = args.training
dataset = args.dataset
agent = args.agent

if training:
    test = dataset
else:
    test = args.test

def mask_fn(env):
    return env.action_masks()

env = NetworkEnv(training_mode=training, dataset=test)

env = ActionMasker(env, mask_fn)
env = DummyVecEnv([lambda: env])


if training:
    env = VecNormalize(env, norm_obs=True, norm_reward=True, clip_obs=10.0)
    model = MaskablePPO("MlpPolicy", env, gamma=0.99,  verbose=2, tensorboard_log="./ppo_tensorboard/", seed = 12)
    #model.learn(total_timesteps=1000000,
    #            log_interval=10,
    #            tb_log_name="maskable_ppo")

    #model = MaskablePPO("MlpPolicy", env, learning_rate=0.0002, n_steps=1200, batch_size=60,
    #            n_epochs=10, ent_coef=0.01, gamma=0.999, clip_range=0.2, verbose=1, tensorboard_log="./ppo_tensorboard/",
    #            policy_kwargs=dict(net_arch=dict(pi=[128, 64, 32], vf=[128, 64, 16])), seed=10) #ent_coef for more exploration

    model.learn(total_timesteps=1_000_000, progress_bar=True) #number of interactions, not episodes

    model.save(f"res_exp2/train{dataset}/agent{agent}/agent.zip")
    env.save(f"res_exp2/train{dataset}/agent{agent}/vec_normalize.pkl")

    wrapped_env = env.envs[0]
    while hasattr(wrapped_env, 'env'):
        wrapped_env = wrapped_env.env

    with open(f"res_exp2/train{dataset}/agent{agent}/score_history.pkl", "wb") as f:
        pickle.dump(wrapped_env.score_history, f)

else:
    env = VecNormalize.load(f"res_exp2/train{dataset}/agent{agent}/vec_normalize.pkl", env)
    #env = ActionMasker(env, mask_fn)
    #env = DummyVecEnv([lambda: env])
    #env = VecNormalize.load("code/no-split/experiments/experiment1/maskable_vec_normalize.pkl", env)
    #env = VecNormalize.load("maskable_vec_normalize_test_1_1.pkl", env)

    #env.training = False
    env.norm_reward = False #why want this??

    #model = MaskablePPO.load("code/no-split/experiments/experiment1/maskable_ppo.zip")
    model = MaskablePPO.load(f"res_exp2/train{dataset}/agent{agent}/agent.zip")
    test_games = 10 # number of episodes
    #info_callback = InfoLoggerCallback()
    split = np.zeros(7)

    test_score_history = []
    observation = env.reset()
    for i in range(test_games):

        done = False
        score = 0
        #print('start of episode')
        revenue = np.zeros(12, dtype=np.float32)
        power_cons = np.zeros(12, dtype=np.float32)
        cpu = np.zeros(shape=(3, 12), dtype=np.float32)
        cr_cpu = np.zeros(12, dtype=np.float32)
        fh_bw = np.zeros(shape=(3, 12), dtype=np.float32)
        mh_bw = np.zeros(shape=(3, 12), dtype=np.float32)
        ut_ec = np.zeros(shape=(3, 12))
        ut_bw = np.zeros(shape=(3, 12))
        accepted = np.zeros(12)
        active = np.zeros(12)
        acc_ratio = np.zeros(12, dtype=np.float32)
        power_eff = np.zeros(12, dtype=np.float32)

        while not done:
            action_masks = env.get_attr("action_masks")[0]()   # Fetch mask from Dummy wrapped env, it doesnt directly expose valid_action_mask()

            flattened_action, _= model.predict(observation, action_masks=action_masks, deterministic=True) #evaluation mode
            #print('action decided, going to step')

            #unnormalized_obs = observation
            unnormalized_obs = env.unnormalize_obs(observation).flatten()

            if flattened_action == 0:  # Rejected slice
                ec, vnf = -1, -1

            else:
                ec = ((flattened_action - 1) // 7)[0]
                # Action1 ranges from 0 to u_max - 2 (since vnf0 is excluded)
                vnf = ((flattened_action - 1) % 7)[0]

                split[vnf] += 1
                for t in range(round(unnormalized_obs[-1]), round(unnormalized_obs[-1]) + round(unnormalized_obs[18])):

                    revenue[t] = revenue[t] + (round(unnormalized_obs[16]) - 2) * 0.6 + 2.4


                    accepted[t] = accepted[t] + 1
                    active[t] = active[t] + 1

                    ut_ec[ec][t] = 1
                    if vnf < 6:
                        mh_bw[ec][t] = mh_bw[ec][t] + unnormalized_obs[-2]
                        ut_bw[ec][t] = 1
                        cr_cpu[t] = cr_cpu[t] + sum(unnormalized_obs[18+vnf+2: 26])

                    cpu[ec][t] = cpu[ec][t] + sum(unnormalized_obs[18+1: 18 + vnf+2])
                    fh_bw[ec][t] = fh_bw[ec][t] + unnormalized_obs[-2]


            vnf += 1

            observation_, reward, done, info = env.step((flattened_action)) #modify step to return violations?
            if ec == -1:
                active[round(unnormalized_obs[-1])] = active[round(unnormalized_obs[-1])] + 1
            #print('action is imposed')

            if isinstance(reward, list):
                reward = reward

            score += reward #score marks the total reward of episode

            observation = observation_

        #print('end of episode')
        for t in range(12):
            if info[0]["active"][t] != 0:
                acc_ratio[t] = accepted[t] / info[0]["active"][t]


            for ec in range(3):
                power_cons[t] = power_cons[t] + 0.8 * 1* ut_ec[ec][t] + 0.2 * 1 * cpu[ec][t] / 64
                power_cons[t] = power_cons[t] + 0.8 * 1 * ut_ec[ec][t] + 1 * fh_bw[ec][t] / 2000
                power_cons[t] = power_cons[t] + 0.8 * 1 * ut_bw[ec][t] + 1 * mh_bw[ec][t] / 4000

            if revenue[t] != 0 :
                power_eff[t] = power_cons[t] / revenue[t]

        data = {
                "Time": np.arange(12),
                "Accepted Slices": accepted,
                "Revenue": revenue,
                "Power Consumption": power_cons,
                "Objective":  revenue - power_cons,
                "Active": info[0]['active'],
                "Acceptance Ratio": acc_ratio,
                "Power Consumption Efficiency": power_eff
        }

        df = pd.DataFrame(data)
        df.to_csv(f"res_exp2/train{dataset}/agent{agent}/test{test}/case_{i}.csv")
        score = score.item()
        test_score_history.append(score)

        print(f'Test episode {i}, score {score:.1f}')

    avg_test_score = np.mean(test_score_history)
    print(f'Average test score over {test_games} episodes: {avg_test_score:.1f}')
    np.save(f"vnf{(agent-1)*2 + test}", split)

    plt.figure()
    plt.bar(np.arange(1, 8), split)
    plt.xlabel('VNFs on DU')
    plt.ylabel('Count')
    plt.show()

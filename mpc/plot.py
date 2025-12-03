import matplotlib.pyplot as plt
import os
import pickle
import numpy as np
import pandas as pd

def plot(metric):
    results_folder = os.path.join(os.getcwd(), "results")

    mpc_results = []
    mpc_nr_results = []
    one_shot_results = []
    for test in os.listdir(results_folder):
        if not os.path.isdir(os.path.join(results_folder, test)):
            continue 
        if test=="acceptance_example" or test=="power-delay_example":
            continue
        with open(os.path.join(results_folder, f"{test}/mpc.pkl"), "rb") as f:
            mpc_result = pd.DataFrame(pickle.load(f))
            mpc_result.drop(columns='acc-slices', errors='ignore', inplace=True)
        mpc_results.append(mpc_result)
        with open(os.path.join(results_folder, f"{test}/mpc_nr.pkl"), "rb") as f:
            mpc_nr_result = pd.DataFrame(pickle.load(f))
            mpc_nr_result.drop(columns=['acc-slices'], errors='ignore', inplace=True)
        mpc_nr_results.append(mpc_nr_result)
        with open(os.path.join(results_folder, f"{test}/one_shot.pkl"), "rb") as f:
            one_shot_result = pd.DataFrame(pickle.load(f))
            one_shot_result.drop(columns='acc-slices', errors='ignore', inplace=True)
        one_shot_results.append(one_shot_result)
    df_mpc = pd.concat(mpc_results, ignore_index=True)
    mean_df_mpc = df_mpc.groupby('time').mean().reset_index()
    mpc_objective = mean_df_mpc["objective"].cumsum()
    df_mpc_nr = pd.concat(mpc_nr_results, ignore_index=True)
    mean_df_mpc_nr = df_mpc_nr.groupby('time').mean().reset_index()
    mpc_nr_objective = mean_df_mpc_nr["objective"].cumsum()
    df_one_shot = pd.concat(one_shot_results, ignore_index=True)
    mean_df_one_shot = df_one_shot.groupby('time').mean().reset_index()
    one_shot_objective = mean_df_one_shot["objective"].cumsum()
    
    plt.figure(figsize=(6.4, 4), dpi=400)
    plt.plot(mpc_objective, marker='s', linestyle='--', color='grey', label="MPC", linewidth=2, markersize=9)
    plt.plot(mpc_nr_objective, marker='^', linestyle='-.', color='orange', label="MPC-NR", linewidth=2, markersize=9)
    # plt.plot(one_shot_objective, marker='o', linestyle='-', color='steelblue', label="One-shot", linewidth=2, markersize=9)
    plt.xlabel('Time Steps', fontweight='bold', fontsize=14)
    plt.ylabel("Cumulative Objective Function", fontweight='bold', fontsize=14)
    # plt.title('Cumulative Distribution of Values')
    plt.legend(loc='upper left', bbox_to_anchor=(-0.02, 1.13), fancybox=True, shadow=True, ncol=3, fontsize=11)
    # plt.legend(loc='best')
    plt.grid(color='silver', linestyle='--', linewidth=0.5)
    # plt.patch.set_facecolor('silver')
    plt.savefig(os.path.join(results_folder, "objective"))
    plt.close()
    
    
    mean_df_mpc["cumulative-accepted-slices"] = mean_df_mpc["accepted-slices"].cumsum()
    mean_df_mpc["cumulative-active-slices"] = mean_df_mpc["active-slices"].cumsum()
    mpc_acceptance_ratio = mean_df_mpc.apply(lambda row: row[f"cumulative-accepted-slices"] / row["cumulative-active-slices"] 
                                          if row["cumulative-active-slices"] != 0 else 0, axis=1)
    mean_df_mpc_nr["cumulative-accepted-slices"] = mean_df_mpc_nr["accepted-slices"].cumsum()
    mean_df_mpc_nr["cumulative-active-slices"] = mean_df_mpc_nr["active-slices"].cumsum()
    mpc_nr_acceptance_ratio = mean_df_mpc_nr.apply(lambda row: row[f"cumulative-accepted-slices"] / row["cumulative-active-slices"] 
                                          if row["cumulative-active-slices"] != 0 else 0, axis=1)
    mean_df_one_shot["cumulative-accepted-slices"] = mean_df_one_shot["accepted-slices"].cumsum()
    mean_df_one_shot["cumulative-active-slices"] = mean_df_one_shot["active-slices"].cumsum()
    one_shot_acceptance_ratio = mean_df_one_shot.apply(lambda row: row[f"cumulative-accepted-slices"] / row["cumulative-active-slices"] 
                                          if row["cumulative-active-slices"] != 0 else 0, axis=1)
    
    plt.figure(figsize=(6.4, 4), dpi=400)
    plt.plot(mpc_acceptance_ratio, marker='s', linestyle='--', color='grey', label="MPC", linewidth=2, markersize=9)
    plt.plot(mpc_nr_acceptance_ratio, marker='^', linestyle='-.', color='orange', label="MPC-NR", linewidth=2, markersize=9)
    # plt.plot(one_shot_acceptance_ratio, marker='o', linestyle='-', color='steelblue', label="One-shot", linewidth=2, markersize=9)
    plt.xlabel('Time Steps', fontweight='bold', fontsize=14)
    plt.ylabel("Cumulative Acceptance Ratio", fontweight='bold', fontsize=14)
    # plt.title('Cumulative Distribution of Values')
    plt.legend(loc='upper left', bbox_to_anchor=(-0.02, 1.13), fancybox=True, shadow=True, ncol=3, fontsize=11)
    # plt.legend(loc='best')
    plt.grid(color='silver', linestyle='--', linewidth=0.5)
    # plt.patch.set_facecolor('silver')
    plt.savefig(os.path.join(results_folder, "acceptance-ratio"))
    plt.close()
    
    
    mean_df_mpc["cumulative-power-consumption"] = mean_df_mpc["power-consumption"].cumsum()
    mpc_power_efficiency = mean_df_mpc.apply(lambda row: row[f"cumulative-power-consumption"] / row["cumulative-accepted-slices"] 
                                          if row["cumulative-accepted-slices"] != 0 else 0, axis=1)
    mean_df_mpc_nr["cumulative-power-consumption"] = mean_df_mpc_nr["power-consumption"].cumsum()
    mpc_nr_power_efficiency = mean_df_mpc_nr.apply(lambda row: row[f"cumulative-power-consumption"] / row["cumulative-accepted-slices"] 
                                          if row["cumulative-accepted-slices"] != 0 else 0, axis=1)
    mean_df_one_shot["cumulative-power-consumption"] = mean_df_one_shot["power-consumption"].cumsum()
    one_shot_power_efficiency = mean_df_one_shot.apply(lambda row: row[f"cumulative-power-consumption"] / row["cumulative-accepted-slices"] 
                                          if row["cumulative-accepted-slices"] != 0 else 0, axis=1)
    
    plt.figure(figsize=(6.4, 4), dpi=400)
    plt.plot(mpc_power_efficiency, marker='s', linestyle='--', color='grey', label="MPC", linewidth=2, markersize=9)
    plt.plot(mpc_nr_power_efficiency, marker='^', linestyle='-.', color='orange', label="MPC-NR", linewidth=2, markersize=9)
    # plt.plot(one_shot_power_efficiency, marker='o', linestyle='-', color='steelblue', label="One-shot", linewidth=2, markersize=9)
    plt.xlabel('Time Steps', fontweight='bold', fontsize=14)
    plt.ylabel("Cumulative Power Efficiency", fontweight='bold', fontsize=14)
    # plt.title('Cumulative Distribution of Values')
    plt.legend(loc='upper left', bbox_to_anchor=(-0.02, 1.13), fancybox=True, shadow=True, ncol=3, fontsize=11)
    # plt.legend(loc='best')
    plt.grid(color='silver', linestyle='--', linewidth=0.5)
    # plt.patch.set_facecolor('silver')
    plt.savefig(os.path.join(results_folder, "power-efficiency"))
    plt.close()

    mean_df_mpc["cumulative-reall-cost"] = mean_df_mpc["reall-cost"].cumsum()
    mpc_reall = mean_df_mpc["cumulative-reall-cost"]
    # mpc_delay = mean_df_mpc.apply(lambda row: row[f"cumulative-power-consumption"] / row["cumulative-accepted-slices"] 
    #                                       if row["cumulative-accepted-slices"] != 0 else 0, axis=1)
    mean_df_mpc_nr["cumulative-reall-cost"] = mean_df_mpc_nr["reall-cost"].cumsum()
    mpc_nr_reall = mean_df_mpc_nr["cumulative-reall-cost"]
    # mpc_nr_delay = mean_df_mpc_nr.apply(lambda row: row[f"cumulative-power-consumption"] / row["cumulative-accepted-slices"] 
    #                                       if row["cumulative-accepted-slices"] != 0 else 0, axis=1)
    mean_df_one_shot["cumulative-reall-cost"] = mean_df_one_shot["reall-cost"].cumsum()
    one_shot_reall = mean_df_one_shot["cumulative-reall-cost"]
    # one_shot_delay = mean_df_one_shot.apply(lambda row: row[f"cumulative-power-consumption"] / row["cumulative-accepted-slices"] 
    #                                       if row["cumulative-accepted-slices"] != 0 else 0, axis=1)
    
    plt.figure(figsize=(6.4, 4), dpi=400)
    plt.plot(mpc_reall, marker='s', linestyle='--', color='grey', label="MPC", linewidth=2, markersize=9)
    plt.plot(mpc_nr_reall, marker='^', linestyle='-.', color='orange', label="MPC-NR", linewidth=2, markersize=9)
    # plt.plot(one_shot_reall, marker='o', linestyle='-', color='steelblue', label="One-shot", linewidth=2, markersize=9)
    plt.xlabel('Time Steps', fontweight='bold', fontsize=14)
    plt.ylabel("Cumulative Reallocation Cost", fontweight='bold', fontsize=14)
    # plt.title('Cumulative Distribution of Values')
    plt.legend(loc='upper left', bbox_to_anchor=(-0.02, 1.13), fancybox=True, shadow=True, ncol=3, fontsize=11)
    # plt.legend(loc='best')
    plt.grid(color='silver', linestyle='--', linewidth=0.5)
    # plt.patch.set_facecolor('silver')
    plt.savefig(os.path.join(results_folder, "reallocation"))
    plt.close()

    

if __name__ == "__main__":
    plot("metric")
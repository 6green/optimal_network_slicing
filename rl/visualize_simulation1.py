import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

oracle_cumul_obj = np.zeros((3, 12), dtype=np.float32)
oracle_cumul_rev = np.zeros((3, 12), dtype=np.float32)
oracle_cumul_cost = np.zeros((3, 12), dtype=np.float32)
oracle_cumul_acc = np.zeros((3, 12), dtype=np.float32)
oracle_cumul_pf = np.zeros((3, 12, 10), dtype=np.float32)
oracle_cumul_eff = np.zeros((3, 12), dtype=np.float32)

train_cumul_obj = np.zeros((3, 3, 12), dtype=np.float32)
train_cumul_rev = np.zeros((3, 3, 12), dtype=np.float32)
train_cumul_cost = np.zeros((3, 3, 12), dtype=np.float32)
train_cumul_acc = np.zeros((3, 3, 12), dtype=np.float32)
train_cumul_pf = np.zeros((3, 3, 12, 30), dtype=np.float32)
train_cumul_eff = np.zeros((3, 3, 12), dtype=np.float32)

for case in range(1, 4):
    for i in range(10):
        csv_path = f'oracle_test{case}/oracle{i}.csv'
        df = pd.read_csv(csv_path)

        objective_sum = df['Objective'].cumsum()
        oracle_cumul_obj[case-1] += objective_sum

        power_cost = df['Power Consumption'].cumsum()
        oracle_cumul_cost[case-1] += power_cost

        revenue = df['Revenue'].cumsum()
        oracle_cumul_rev[case-1] += revenue

        for t in range(12):
            oracle_cumul_pf[case-1][t][i] = power_cost[t] / revenue[t] if revenue[t] > 1e-6 else 0

for case in range(1, 4):
    for train in range(1, 4):
        for ag in range(1, 4):
            for i in range(10):
                csv_path = f'res/train{train}/agent{ag}/test{case}/case_{i}.csv'
                df = pd.read_csv(csv_path)

                objective_sum = df['Objective'].cumsum()
                train_cumul_obj[case-1][train-1] += objective_sum

                power_cost = df['Power Consumption'].cumsum()
                train_cumul_cost[case-1][train-1] += power_cost

                revenue = df['Revenue'].cumsum()
                train_cumul_rev[case-1][train-1] += revenue

                for t in range(12):
                    train_cumul_pf[case-1][train-1][t][(ag-1)*10 + i] = power_cost[t] / revenue[t] if revenue[t] > 1e-6 else 0


for case in range(1, 4):
    for t in range(12):
            oracle_cumul_eff[case-1][t] = np.mean(oracle_cumul_pf[case-1][t])
            for train in range(1, 4):
                train_cumul_eff[case-1][train-1][t] = np.mean(train_cumul_pf[case-1][train-1][t])


for case in range(1, 4):
    plt.figure()
    plt.plot(np.arange(12), oracle_cumul_obj[case-1]/10/np.arange(1, 13), color='b', label="Oracle", linewidth=2, marker='o')
    plt.plot(np.arange(12), train_cumul_obj[case-1][0]/30/np.arange(1, 13), color='r', label="Agent 1", linewidth=2, marker='s')
    plt.plot(np.arange(12), train_cumul_obj[case-1][1]/30/np.arange(1,13), color='m', label="Agent 2", linewidth=2, marker='^')
    plt.plot(np.arange(12), train_cumul_obj[case-1][2]/30/np.arange(1,13), color='g', label="Agent 3", linewidth=2, marker='D')
    #plt.plot(np.arange(12), oracle_cumul_obj[case-1]/10, color='b')
    #plt.plot(np.arange(12), train_cumul_obj[case-1][0]/30, color='r')
    #plt.plot(np.arange(12), train_cumul_obj[case-1][1]/30, color='m')
    #plt.plot(np.arange(12), train_cumul_obj[case-1][2]/30, color='g')

    plt.xlabel('Time Slot', fontweight='bold')
    plt.ylabel('Cumulative Average Objective Value', fontweight='bold')
    plt.xticks(np.arange(0, 12, 1), fontweight='bold')
    plt.yticks(fontweight='bold')
    #plt.title('Cumulative Sum of Objective Over Time')
    plt.grid(True)
    plt.legend(fontsize='medium', frameon=True).set_title(None)  # Remove legend title
    for text in plt.gca().get_legend().get_texts():
        text.set_fontweight('bold')
    plt.tight_layout()
    plt.show()

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

oracle_cumul_obj = np.zeros((2, 12), dtype=np.float32)
oracle_cumul_rev = np.zeros((2, 12), dtype=np.float32)
oracle_cumul_cost = np.zeros((2, 12), dtype=np.float32)
oracle_cumul_acc = np.zeros((2 ,12), dtype=np.float32)
oracle_cumul_pf = np.zeros((2, 12, 10), dtype=np.float32)
oracle_cumul_eff = np.zeros((2, 12), dtype=np.float32)

train_cumul_obj = np.zeros((2, 2, 12), dtype=np.float32)
train_cumul_rev = np.zeros((2, 2, 12), dtype=np.float32)
train_cumul_cost = np.zeros((2, 2, 12), dtype=np.float32)
train_cumul_acc = np.zeros((2, 2, 12), dtype=np.float32)
train_cumul_pf = np.zeros((2, 2, 12, 30), dtype=np.float32)
train_cumul_eff = np.zeros((2, 2, 12), dtype=np.float32)


for case in range(2):
    for i in range(10):
        csv_path = f'res_exp2/oracle{case+1}/oracle{i}.csv'
        df = pd.read_csv(csv_path)

        objective_sum = df['Objective'].cumsum()
        oracle_cumul_obj[case] += objective_sum

        power_cost = df['Power Consumption'].cumsum()
        oracle_cumul_cost[case] += power_cost

        revenue = df['Revenue'].cumsum()
        oracle_cumul_rev[case] += revenue


for idx, case in enumerate(["", "ns_"]):
    for train in range(1, 2):
        for ag in range(1, 4):
            for test in range(1, 3):
                for i in range(10):
                    csv_path = f'res_exp2/train1/{case}agent{ag}/test{test}/case_{i}.csv'
                    df = pd.read_csv(csv_path)

                    objective_sum = df['Objective'].cumsum()
                    train_cumul_obj[idx][test-1] += objective_sum

                    power_cost = df['Power Consumption'].cumsum()
                    train_cumul_cost[idx][test-1] += power_cost

                    revenue = df['Revenue'].cumsum()
                    train_cumul_rev[idx][test-1] += revenue



plt.figure()

plt.plot(np.arange(12), oracle_cumul_obj[0]/10/np.arange(1, 13), color='r', label="Oracle, LI", linewidth=2, marker='o')
plt.plot(np.arange(12), oracle_cumul_obj[1]/10/np.arange(1, 13), color='r', label="Oracle, HI", linewidth=2, marker='o', linestyle='dashed')
plt.plot(np.arange(12), train_cumul_obj[1][0]/30/np.arange(1, 13), color='b', label="RL-NS, LI", linewidth=2, marker='o')
plt.plot(np.arange(12), train_cumul_obj[0][0]/30/np.arange(1, 13), color='g', label="RL, LI", linewidth=2, marker='D')
plt.plot(np.arange(12), train_cumul_obj[1][1]/30/np.arange(1,13), color='b', label="RL-NS, HI", linewidth=2, marker='s', linestyle="dashed")
plt.plot(np.arange(12), train_cumul_obj[0][1]/30/np.arange(1,13), color='g', label="RL, HI", linewidth=2, marker='^', linestyle="dashed")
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

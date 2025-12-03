import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np
import pickle
from arrival import SliceGenerator

with open("dataset/historic_data1.pkl", "rb") as f:
    dataset1 = pickle.load(f)

with open("dataset/historic_data2.pkl", "rb") as f:
    dataset2 = pickle.load(f)

with open("dataset/historic_data3.pkl", "rb") as f:
    dataset3 = pickle.load(f)

arrivals1 = np.zeros(12)
arr_time1 = []
act_time1 = []
active1 = np.zeros(12)

for inst in dataset1:
    for sl in inst.arriving_slices:
        arrivals1[sl[1]] += 1
        arr_time1.append(sl[1]+1)
        for t in range(sl[1], sl[1] + sl[4]):
            act_time1.append(t+1)
    active1 += inst.total_active

arrivals2 = np.zeros(12)
active2 = np.zeros(12)
arr_time2 = []
act_time2 = []

for inst in dataset2:
    for sl in inst.arriving_slices:
        arrivals2[sl[1]] += 1
        arr_time2.append(sl[1]+1)
        for t in range(sl[1], sl[1] + sl[4]):
            act_time2.append(t+1)
    active2 += inst.total_active

arrivals3 = np.zeros(12)
active3 = np.zeros(12)
arr_time3 = []
act_time3 = []

for inst in dataset3:
    for sl in inst.arriving_slices:
        arrivals3[sl[1]] += 1
        arr_time3.append(sl[1]+1)
        for t in range(sl[1], sl[1] + sl[4]):
            act_time3.append(t+1)
    active3 += inst.total_active


plt.figure(figsize=(6, 4))
sns.histplot(x=arr_time1, label='Dataset 1', kde=False, stat='count', bins=30, weights=np.ones_like(arr_time1) / 1000, color='blue')
sns.histplot(x=arr_time2, label='Dataset 2', kde=False, stat='count', bins=30, weights=np.ones_like(arr_time2) / 1000, color='green')
sns.histplot(x=arr_time3, label='Dataset 3', kde=False, stat='count', bins=30, weights=np.ones_like(arr_time3) / 1000, color='red')

#plt.title('Empirical Distributions')
plt.xlabel('Time Slot', fontweight='bold')
plt.xticks(np.arange(1, 13, 1), fontweight='bold')
plt.ylabel('Average Number of Arrivals', fontweight='bold')
plt.yticks(fontweight='bold')
plt.legend(fontsize='medium', frameon=True).set_title(None)  # Remove legend title
for text in plt.gca().get_legend().get_texts():
    text.set_fontweight('bold')
plt.grid(True)
plt.tight_layout()
plt.show()

plt.figure(figsize=(6, 4))
sns.histplot(x=act_time1, label='Dataset 1', kde=False, stat='count', bins=30, weights=np.ones_like(act_time1) / 1000, color='blue')
sns.histplot(x=act_time2, label='Dataset 2', kde=False, stat='count', bins=30, weights=np.ones_like(act_time2) / 1000, color='green')
sns.histplot(x=act_time3, label='Dataset 3', kde=False, stat='count', bins=30, weights=np.ones_like(act_time3) / 1000, color='red')

#plt.title('Empirical Distributions')
plt.xlabel('Time Slot', fontweight='bold')
plt.xticks(np.arange(1, 13, 1), fontweight='bold')
plt.ylabel('Average Number of Active Slices', fontweight='bold')
plt.yticks(fontweight='bold')
plt.legend(fontsize='medium', frameon=True).set_title(None)  # Remove legend title
for text in plt.gca().get_legend().get_texts():
    text.set_fontweight('bold')
plt.grid(True)
plt.tight_layout()
plt.show()

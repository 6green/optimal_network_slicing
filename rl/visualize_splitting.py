import os
import matplotlib.pyplot as plt
import pandas as pd
from matplotlib import font_manager
import numpy as np

font_path = "/var/home/ggotz/ECEProjects/network_slicing/core/Times New Roman.ttf"
font_prop = font_manager.FontProperties(fname=font_path)
plt.rcParams["font.family"] = font_prop.get_name()

split = np.zeros(7)
for i in range(1, 7):
    tmp = np.load(f"vnf{i}.npy")
    split += tmp

split = split/sum(split)

plt.figure(figsize=(6, 4), dpi=400)

plt.bar(np.arange(1, 8), split)
plt.xlabel('Number of Slice\'s VNFs on DU', fontweight='bold', fontsize=14)
plt.ylabel('Frequency', fontweight='bold', fontsize=14)
plt.xticks(fontweight='bold')
plt.yticks(fontweight='bold')
#plt.title('Cumulative Distribution of Values')
# if metric == "Objective":
#plt.legend(loc='upper left', bbox_to_anchor=(-0.02, 1.13), fancybox=True, shadow=True, ncol=4, fontsize=10.9)
# plt.legend(loc='best')
#plt.grid(color='silver', linestyle='--', linewidth=0.5)
# plt.patch.set_facecolor('silver')
plt.savefig(os.path.join(os.getcwd(),f"VNFsplit"))
plt.close()

import seaborn as sns
import matplotlib.pyplot as plt
import numpy as np

import pickle

with open('svhn.pkl', 'rb') as file:
    data = pickle.load(file)

data = np.array(data).transpose()

FRONTSIZE = 15

# 设置Times New Roman字体
plt.rcParams["font.family"] = "Times New Roman"

# plt.rcParams["font.size"] = 12  # 设置字体大小为12

# 在y轴左边添加文本
plt.text(-0.7, 5.0, 'Label', rotation=90, va='center', ha='right', fontsize=FRONTSIZE)

# 在x轴下边添加文本
plt.text(5, 11.00, 'Clients ID', va='center', ha='center', fontsize=FRONTSIZE)

# 绘制热力图
ax = sns.heatmap(data, cmap='Blues')

# 设置y轴的刻度标签竖直显示
ax.set_yticklabels(ax.get_yticklabels(), rotation=0)

# 显示图形
plt.show()

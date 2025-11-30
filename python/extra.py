import matplotlib.pyplot as plt
import numpy as np

FRONTSIZE = 16

# 设置Times New Roman字体
plt.rcParams["font.family"] = "Times New Roman"

plt.rcParams["font.size"] = 12  # 设置字体大小为12

size = 3

a = [55.31, 58.1, 64.26]
b = [54.29, 61.96, 66.28]
c = [51.1, 58.95, 66.32]
d = [47.52, 59.7, 68.48]
e = [54.82, 58.18, 64.7]
f = [66.45, 74.82, 77.84]



# x轴坐标, size=3, 返回[0, 1, 2]
x = np.arange(size)

# 有a/b/c/d/f六种类型的数据，n设置为6
total_width, n = 0.65, 6
# 每种类型的柱状图宽度
width = total_width / 6

# 重新设置x轴的坐标
x = x - (total_width - width) / 2
print(x)

width_ = width - 0.02

# 设置自定义的x轴刻度标签
custom_labels = ['α=0.1', 'α=0.5', 'α=5.0']
plt.xticks(x + 2.5*width, custom_labels, fontsize=FRONTSIZE)

# # 设置自定义的图标题
# plt.title("CIFAR10-LT", fontsize=FRONTSIZE)

# 设置y轴标签
plt.ylabel("Test Accuracy (%)", fontsize=FRONTSIZE)

# 调整x轴和y轴刻度的大小
plt.tick_params(axis="x", labelsize=FRONTSIZE)  
plt.tick_params(axis="y", labelsize=FRONTSIZE)  

# 画柱状图
plt.bar(x, a, width=width_, label="FedAvg")
plt.bar(x + width, b, width=width_, label="FedProx")
plt.bar(x + 2*width, c, width=width_, label="MOON")
plt.bar(x + 3*width, b, width=width_, label="FedNTD")
plt.bar(x + 4*width, e, width=width_, label="FedDecorr")
plt.bar(x + 5*width, f, color='hotpink', width=width_, label="FedDBK")


# 显示图例
plt.legend()

# 设置y轴范围为[50, 100]
plt.ylim(50, 80)

# 显示柱状图
plt.show()

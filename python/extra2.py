import matplotlib.pyplot as plt

FRONTSIZE = 16

# 设置Times New Roman字体
plt.rcParams["font.family"] = "Times New Roman"

plt.rcParams["font.size"] = 12  # 设置字体大小为12



# 数据
x = [1, 2, 3, 4, 5]
y1 = [41.04, 43.23, 55.10, 57.44, 58.10]
y2 = [40.58, 42.27, 53.13, 55.71, 58.84]
y3 = [44.31, 47.09, 58.81, 62.58, 64.61]
y4 = [47.62, 58.64, 64.36, 67.49, 72.60]
y5 = [44.87, 56.99, 61.16, 66.59, 68.83]
y6 = [50.61, 60.53, 67.09, 69.84, 74.82]

# 画图
plt.plot(x, y1, label = 'FedAvg', marker='o')
plt.plot(x, y2, label = 'Focal Loss', marker='^')
plt.plot(x, y3, label = 'Ratio Loss', marker='*')
plt.plot(x, y4, label = 'FedRS', marker='x')
plt.plot(x, y5, label = 'FedLC', marker='d')
plt.plot(x, y6, color='hotpink', label = 'FedDBK', marker='s')

# 图例，设置位置为右下角
plt.legend(loc='lower right')

# 标题和坐标轴标签
# plt.title("CIFAR10-LT", fontsize=FRONTSIZE)
plt.ylabel("Test Accuracy (%)", fontsize=FRONTSIZE)

# import matplotlib
# matplotlib.rcParams['font.family']='SimHei'

# plt.xlabel('全局数据规模', fontsize=FRONTSIZE)

plt.ylim(35, 80)

# 设置自定义的x轴刻度标签
custom_labels = ['0.2', '0.4', '0.6', '0.8', '1.0']
plt.xticks(x, custom_labels)

# 调整x轴和y轴刻度的大小
plt.tick_params(axis="x", labelsize=FRONTSIZE)  
plt.tick_params(axis="y", labelsize=FRONTSIZE)  

# 添加虚线网格
plt.grid(True, linestyle='--', alpha=0.5)

# 显示图像
plt.show()
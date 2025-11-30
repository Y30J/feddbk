import seaborn as sns
import matplotlib.pyplot as plt

# distribution = [8, 398, 242, 51, 0, 0, 0, 0, 0, 0]

# total_sum = sum(distribution)

# normalized_distribution = [round(x / total_sum, 2) for x in distribution]
# print(normalized_distribution)
# print(sum(normalized_distribution))

# 示例数据
# data = [
#     [0.357, 0.231, 0.15, 0.097, 0.063, 0.041, 0.026, 0.017, 0.011, 0.007]
#     ]

# data = [
#     [0.978, 0.923, 0.833, 0.511, 0.497, 0.467, 0.619, 0.5, 0.341, 0.141]
#     ]

# data = [
#     [0.01, 0.57, 0.35, 0.07, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]
#     ]

# data = [
#     [0.422, 0.987, 0.952, 0.69, 0.157, 0.098, 0.153, 0.348, 0.360, 0.051]
#     ]

data = [
    [0.68, 0.975, 0.963, 0.539, 0.073, 0.143, 0.326, 0.187, 0.245, 0.003]
    ]



# 设置热力图的大小
plt.figure(figsize=(10, 1))

# 绘制绿色的热力图
heatmap = sns.heatmap(data, cmap='Blues', annot=True, fmt=".2f", cbar=False)

# # 设置x轴刻度标签在上方
heatmap.xaxis.tick_top()

# 隐藏y轴刻度标签
heatmap.set_xticks([])
heatmap.set_yticks([])

# 显示图形
plt.savefig('test5.svg', format='svg')

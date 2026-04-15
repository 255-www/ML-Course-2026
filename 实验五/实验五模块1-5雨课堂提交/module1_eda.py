# 导入用来处理表格数据的pandas库
import pandas as pd
# 导入用来做数值计算的numpy库
import numpy as np
# 导入画图用的matplotlib库
import matplotlib.pyplot as plt
# 导入更美观的统计画图库seaborn
import seaborn as sns

# -------------------------- 解决画图中文乱码的问题 --------------------------
plt.rcParams['font.sans-serif'] = ['SimHei']  # 设置中文显示的字体
plt.rcParams['axes.unicode_minus'] = False    # 解决负号显示不正常的问题

# -------------------------- 1. 读取并合并4个数据文件 --------------------------
# 定义4个数据文件的名字，它们都和这个代码放在同一个文件夹里
data_files = [
    'opel_corsa_01.csv',
    'opel_corsa_02.csv',
    'peugeot_207_01.csv',
    'peugeot_207_02.csv'
]

# 用来存每个文件读出来的数据
all_data = []

# 循环读取每个文件
for file in data_files:
    # 注意！这个数据集的分隔符是分号;不是逗号，所以要专门指定sep=';'
    df = pd.read_csv(file, sep=';')
    all_data.append(df)

# 把4个文件的数据合并成一个大的表格
df = pd.concat(all_data, ignore_index=True)

# -------------------------- 2. 基础数据统计 --------------------------
print("===== 模块一：数据初步统计结果 =====")
print(f"1. 数据文件总数：{len(data_files)} 个")
print(f"2. 合并后的总样本数：{len(df)} 条")
print(f"3. 总列数（特征+标签）：{len(df.columns)} 列")

# -------------------------- 3. 查看标签的分布（看类别平不均衡） --------------------------
print("\n===== 标签分布统计 =====")
# 路面情况的标签分布
road_dist = df['roadSurface'].value_counts()
print("\n--- 路面情况 ---")
print("各类别的样本数量：")
print(road_dist)
print("各类别的占比：")
print((road_dist / len(df)).round(3) * 100, "%")

# 驾驶风格的标签分布
style_dist = df['drivingStyle'].value_counts()
print("\n--- 驾驶风格 ---")
print("各类别的样本数量：")
print(style_dist)
print("各类别的占比：")
print((style_dist / len(df)).round(3) * 100, "%")

# 把标签分布画成柱状图，更直观
plt.figure(figsize=(12, 5))
# 左边子图：路面情况分布
plt.subplot(1, 2, 1)
sns.barplot(x=road_dist.index, y=road_dist.values)
plt.title('路面情况类别分布')
plt.xlabel('路面类型')
plt.ylabel('样本数量')
# 右边子图：驾驶风格分布
plt.subplot(1, 2, 2)
sns.barplot(x=style_dist.index, y=style_dist.values)
plt.title('驾驶风格类别分布')
plt.xlabel('驾驶风格类型')
plt.ylabel('样本数量')

plt.tight_layout() # 调整布局，避免文字重叠
plt.savefig('label_distribution.png', dpi=100, bbox_inches='tight') # 保存图片
print("\n标签分布的图片已保存为：label_distribution.png")
plt.close()

# -------------------------- 4. 查看缺失值 --------------------------
print("\n===== 缺失值统计 =====")
# 统计每一列的缺失值数量
missing = df.isnull().sum()
# 只显示有缺失值的列
missing = missing[missing > 0]
if len(missing) > 0:
    print("存在缺失值的特征及缺失的数量：")
    print(missing)
else:
    print("所有特征都没有缺失值！")

# -------------------------- 5. 查看特征的量纲差异 --------------------------
print("\n===== 数值特征统计描述（看量纲差异） =====")
# 只取数值类型的特征，排除标签列
numeric_cols = df.select_dtypes(include=['number']).columns
feature_stats = df[numeric_cols].describe()
print(feature_stats.round(2))

# 把统计结果画成热力图，更直观
plt.figure(figsize=(14, 8))
sns.heatmap(feature_stats.T, annot=True, fmt='.2f', cmap='YlGnBu')
plt.title('数值特征统计信息（均值、标准差、最值等）')
plt.tight_layout()
plt.savefig('feature_stats.png', dpi=100, bbox_inches='tight')
print("特征统计的图片已保存为：feature_stats.png")
plt.close()

print("\n✅ 模块一的代码运行完成！")
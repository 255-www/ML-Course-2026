# 导入需要的工具库
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
# 导入预处理需要的工具
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.impute import SimpleImputer

# 解决画图中文乱码
plt.rcParams['font.sans-serif'] = ['SimHei']
plt.rcParams['axes.unicode_minus'] = False

# -------------------------- 1. 读取并合并数据 --------------------------
data_files = [
    'opel_corsa_01.csv',
    'opel_corsa_02.csv',
    'peugeot_207_01.csv',
    'peugeot_207_02.csv'
]
all_data = []
for file in data_files:
    df = pd.read_csv(file, sep=';')
    all_data.append(df)
df = pd.concat(all_data, ignore_index=True)

# 分离特征和标签
numeric_cols = df.select_dtypes(include=['number']).columns
X = df[numeric_cols].values  # 所有的数值特征
y_road = df['roadSurface'].values  # 路面情况的标签

# -------------------------- 2. 划分训练集和测试集 --------------------------
# 70%的数据用来训练模型，30%用来测试模型效果
# stratify=y_road 是分层划分，保证训练集和测试集的标签分布和原数据一样，不会出现训练集全是平整路面的情况
X_train, X_test, y_train, y_test = train_test_split(
    X, y_road, 
    test_size=0.3,  # 测试集占30%
    random_state=42,  # 固定随机种子，保证每次划分结果一样
    stratify=y_road  # 分层划分，解决类别不均衡的划分问题
)

# -------------------------- 3. 缺失值填补 --------------------------
# 初始化缺失值填补工具，用均值来填补缺失的数值
imputer = SimpleImputer(strategy='mean')
# 重点！只使用训练集的数据来学习填补规则！不能用测试集的，不然会泄露测试集的信息
X_train_imputed = imputer.fit_transform(X_train)
# 用训练集学到的规则，来填补测试集的缺失值
X_test_imputed = imputer.transform(X_test)

# -------------------------- 4. 特征标准化 --------------------------
# 初始化标准化工具，把特征缩放到均值0、标准差1的范围，消除量纲差异
scaler = StandardScaler()
# 同样！只使用训练集的数据来学习标准化的均值和标准差！
X_train_scaled = scaler.fit_transform(X_train_imputed)
# 用训练集学到的规则，来标准化测试集
X_test_scaled = scaler.transform(X_test_imputed)

# -------------------------- 输出结果 --------------------------
print("===== 模块二：预处理结果 =====")
print(f"原始总样本数：{len(X)}")
print(f"训练集样本数：{len(X_train)}，占比：{len(X_train)/len(X):.1%}")
print(f"测试集样本数：{len(X_test)}，占比：{len(X_test)/len(X):.1%}")

print("\n标准化前，训练集特征的均值范围：", X_train_imputed.mean(axis=0).round(2).min(), "~", X_train_imputed.mean(axis=0).round(2).max())
print("标准化后，训练集特征的均值：", X_train_scaled.mean(axis=0).round(2))  # 标准化后所有特征的均值都接近0
print("标准化后，训练集特征的标准差：", X_train_scaled.std(axis=0).round(2))  # 标准化后所有特征的标准差都接近1

print("\n✅ 模块二的代码运行完成！")
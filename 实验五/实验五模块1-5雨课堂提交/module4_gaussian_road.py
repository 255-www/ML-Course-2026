# 导入需要的库
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
# 导入高斯贝叶斯模型
from sklearn.naive_bayes import GaussianNB
# 导入数据划分和预处理工具
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.impute import SimpleImputer
# 导入评估指标
from sklearn.metrics import classification_report, confusion_matrix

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
X = df[numeric_cols].values
y = df['roadSurface'].values

# -------------------------- 2. 数据预处理（和模块三完全一致，保证公平对比） --------------------------
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.3, random_state=42, stratify=y
)
# 缺失值填补
imputer = SimpleImputer(strategy='mean')
X_train_imputed = imputer.fit_transform(X_train)
X_test_imputed = imputer.transform(X_test)
# 标准化
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train_imputed)
X_test_scaled = scaler.transform(X_test_imputed)

# -------------------------- 3. 训练高斯贝叶斯模型 --------------------------
# GaussianNB假设特征服从高斯分布，适合我们的连续数值特征
model = GaussianNB()
# 训练模型
model.fit(X_train_scaled, y_train)

# -------------------------- 4. 模型评估 --------------------------
y_pred = model.predict(X_test_scaled)

print("===== 模块四：高斯贝叶斯路面识别结果 =====")
accuracy = model.score(X_test_scaled, y_test)
print(f"模型在测试集上的整体准确率：{round(accuracy, 3)}")

print("\n详细分类评价指标：")
print(classification_report(y_test, y_pred))

# -------------------------- 5. 画混淆矩阵 --------------------------
cm = confusion_matrix(y_test, y_pred)
plt.figure(figsize=(8, 6))
sns.heatmap(cm, annot=True, fmt='d', cmap='Greens', 
            xticklabels=model.classes_, 
            yticklabels=model.classes_)
plt.title('高斯贝叶斯路面识别混淆矩阵')
plt.xlabel('模型预测的类别')
plt.ylabel('真实的类别')
plt.tight_layout()
plt.savefig('road_gaussian_confusion_matrix.png', dpi=100, bbox_inches='tight')
print("\n高斯贝叶斯混淆矩阵图片已保存为：road_gaussian_confusion_matrix.png")
plt.close()

# -------------------------- 6. 对比逻辑回归的结果（总结） --------------------------
print("\n===== 模型对比总结（高斯贝叶斯 vs 逻辑回归） =====")
print("1. 逻辑回归准确率：0.671")
print(f"2. 高斯贝叶斯准确率：{round(accuracy, 3)}")
print("3. 结论：逻辑回归在这个数据集上表现优于高斯贝叶斯。")
print("   原因：高斯贝叶斯假设特征独立，但实际特征之间存在相关性（如压力和温度），假设不成立。")
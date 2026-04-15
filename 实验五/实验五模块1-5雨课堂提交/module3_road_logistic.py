# 导入需要的工具库
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
# 导入模型和评估工具
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.impute import SimpleImputer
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

# 分离特征和路面情况的标签
numeric_cols = df.select_dtypes(include=['number']).columns
X = df[numeric_cols].values
y = df['roadSurface'].values

# -------------------------- 2. 划分数据集+预处理（和模块二一样的步骤） --------------------------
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

# -------------------------- 3. 训练多分类逻辑回归模型 --------------------------
# 适配老版本sklearn，去掉了不支持的multi_class参数
model = LogisticRegression(max_iter=1000, random_state=42)
# 用训练集训练模型
model.fit(X_train_scaled, y_train)

# -------------------------- 4. 模型评估 --------------------------
# 预测测试集
y_pred = model.predict(X_test_scaled)

print("===== 模块三：逻辑回归路面识别结果 =====")
# 改这里！用round()函数处理浮点数，而不是.float.round()方法
accuracy = model.score(X_test_scaled, y_test)
print(f"模型在测试集上的整体准确率：{round(accuracy, 3)}")

print("\n详细分类评价指标：")
print(classification_report(y_test, y_pred))

# -------------------------- 5. 画混淆矩阵，看哪两类容易混淆 --------------------------
cm = confusion_matrix(y_test, y_pred)
plt.figure(figsize=(8, 6))
sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', 
            xticklabels=model.classes_, 
            yticklabels=model.classes_)
plt.title('路面情况识别混淆矩阵')
plt.xlabel('模型预测的类别')
plt.ylabel('真实的类别')
plt.tight_layout()
plt.savefig('road_confusion_matrix.png', dpi=100, bbox_inches='tight')
print("\n混淆矩阵图片已保存为：road_confusion_matrix.png")
plt.close()

# -------------------------- 6. 看特征重要性，哪些特征对识别路面更重要 --------------------------
# 逻辑回归的系数绝对值越大，说明这个特征对预测的影响越大
feature_names = numeric_cols
coefficients = model.coef_
# 取所有类别系数的绝对值平均，衡量特征的整体重要性
feature_importance = np.mean(np.abs(coefficients), axis=0)
# 排序，从大到小
feature_importance = sorted(zip(feature_names, feature_importance), key=lambda x: x[1], reverse=True)

print("\n特征重要性排序（值越大，对路面识别的影响越大）：")
for name, imp in feature_importance:
    print(f"{name}: {round(imp, 3)}")  # 这里也改成round函数，避免同样的问题

# 画特征重要性的图
plt.figure(figsize=(10, 6))
names = [x[0] for x in feature_importance]
imps = [x[1] for x in feature_importance]
sns.barplot(x=imps, y=names)
plt.title('路面识别的特征重要性')
plt.xlabel('重要性得分')
plt.ylabel('特征名称')
plt.tight_layout()
plt.savefig('road_feature_importance.png', dpi=100, bbox_inches='tight')
print("特征重要性图片已保存为：road_feature_importance.png")
plt.close()

print("\n✅ 模块三的代码运行完成！")
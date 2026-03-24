# ============================================================
# 实验三：基于智慧农业温室时序数据的番茄产量预测
# ============================================================

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error, r2_score

# 设置中文显示（如果需要）
plt.rcParams['font.sans-serif'] = ['SimHei']
plt.rcParams['axes.unicode_minus'] = False

# ============================================================
# 模块一：数据读取与基础检查
# ============================================================
print("=" * 60)
print("模块一：数据读取与基础检查")
print("=" * 60)

# 读取Excel数据文件（注意：你的文件是.xlsx格式）
df = pd.read_excel(r"D:\王添添\smart_agri_tomato_timeseries_raw.xlsx")

# 查看数据集的行数和列数
print(f"\n数据集形状：{df.shape[0]} 行，{df.shape[1]} 列")

# 查看前5行数据
print("\n前5行数据：")
print(df.head())

# 查看数据类型
print("\n数据类型：")
print(df.dtypes)

# 查看缺失值情况
print("\n缺失值统计：")
print(df.isnull().sum())

# 查看基本统计信息
print("\n基本统计信息：")
print(df.describe())

# ============================================================
# 模块二：EDA（缺失/分布/相关性/可视化）
# ============================================================
print("\n" + "=" * 60)
print("模块二：EDA 探索性数据分析")
print("=" * 60)

# --- 2.1 缺失值可视化 ---
missing_counts = df.isnull().sum()  # 计算每列的缺失值数量

plt.figure(figsize=(10, 5))  # 创建图形，设置大小
missing_counts.plot(kind="bar")  # 绘制柱状图
plt.title("Missing Values Count")  # 设置标题
plt.ylabel("Count")  # 设置Y轴标签
plt.xlabel("Features")  # 设置X轴标签
plt.grid(axis="y")  # 添加Y轴网格线
plt.tight_layout()  # 自动调整布局
plt.savefig("exp3_missing_values.png", dpi=200)  # 保存图片
plt.show()

# --- 2.2 数值特征分布图 ---
numeric_cols = [
    "temp", "humidity", "light", "co2", "irrigation", "fertilizer_ec",
    "ph", "canopy_temp", "temp_24h_mean", "light_24h_sum",
    "co2_24h_mean", "irrigation_24h_sum", "growth_index",
    "yield_now", "yield_next_24h"
]

# 只选择数据中存在的列
numeric_cols_exist = [col for col in numeric_cols if col in df.columns]

df[numeric_cols_exist].hist(figsize=(14, 10), bins=20)  # 绘制直方图
plt.suptitle("Numerical Feature Distributions")  # 总标题
plt.tight_layout()  # 自动调整布局
plt.savefig("exp3_distributions.png", dpi=200)  # 保存图片
plt.show()

# --- 2.3 相关性矩阵 ---
corr = df[numeric_cols_exist].corr()  # 计算相关系数矩阵

plt.figure(figsize=(12, 10))  # 创建图形
plt.imshow(corr, cmap="coolwarm", interpolation="nearest")  # 绘制热力图
plt.colorbar()  # 添加颜色条
plt.xticks(range(len(corr.columns)), corr.columns, rotation=45, ha='right')  # X轴标签
plt.yticks(range(len(corr.columns)), corr.columns)  # Y轴标签
plt.title("Correlation Matrix")  # 标题
plt.tight_layout()  # 自动调整
plt.savefig("exp3_correlation.png", dpi=200)  # 保存
plt.show()

# 打印与目标变量的相关性
if "yield_next_24h" in df.columns:
    print("\n与 yield_next_24h 的相关性（从高到低）：")
    target_corr = corr["yield_next_24h"].drop("yield_next_24h").sort_values(ascending=False)
    print(target_corr)

# --- 2.4 关键变量与产量的关系散点图 ---
fig, axes = plt.subplots(2, 2, figsize=(10, 8))  # 创建2x2子图

# 温度 vs 产量
axes[0, 0].scatter(df["temp"], df["yield_next_24h"], alpha=0.5)
axes[0, 0].set_title("Temp vs Yield_next_24h")
axes[0, 0].set_xlabel("temp")
axes[0, 0].set_ylabel("yield_next_24h")

# 光照 vs 产量
axes[0, 1].scatter(df["light"], df["yield_next_24h"], alpha=0.5)
axes[0, 1].set_title("Light vs Yield_next_24h")
axes[0, 1].set_xlabel("light")
axes[0, 1].set_ylabel("yield_next_24h")

# CO2 vs 产量
axes[1, 0].scatter(df["co2"], df["yield_next_24h"], alpha=0.5)
axes[1, 0].set_title("CO2 vs Yield_next_24h")
axes[1, 0].set_xlabel("co2")
axes[1, 0].set_ylabel("yield_next_24h")

# 生长指数 vs 产量
axes[1, 1].scatter(df["growth_index"], df["yield_next_24h"], alpha=0.5)
axes[1, 1].set_title("Growth Index vs Yield_next_24h")
axes[1, 1].set_xlabel("growth_index")
axes[1, 1].set_ylabel("yield_next_24h")

plt.tight_layout()
plt.savefig("exp3_scatter_plots.png", dpi=200)
plt.show()

# --- 2.5 时间序列示例图 ---
if "greenhouse_id" in df.columns and "timestamp" in df.columns:
    gh1 = df[df["greenhouse_id"] == 1].sort_values("timestamp")  # 筛选温室1的数据
    
    plt.figure(figsize=(12, 4))
    plt.plot(gh1["timestamp"][:200], gh1["temp"][:200], label="temp")  # 绘制温度
    plt.plot(gh1["timestamp"][:200], gh1["humidity"][:200], label="humidity")  # 绘制湿度
    plt.legend()  # 添加图例
    plt.title("Greenhouse 1 Time Series Example")
    plt.xticks(rotation=45)
    plt.tight_layout()
    plt.savefig("exp3_timeseries.png", dpi=200)
    plt.show()

# ============================================================
# 模块三：预处理与Pipeline
# ============================================================
print("\n" + "=" * 60)
print("模块三：预处理与Pipeline")
print("=" * 60)

# 定义特征和目标变量
X = df.drop(columns=["yield_next_24h", "timestamp"])  # 删除目标变量和时间戳
y = df["yield_next_24h"]  # 目标变量

# 定义数值特征列表
numeric_features = [
    "temp", "humidity", "light", "co2", "irrigation", "fertilizer_ec",
    "ph", "canopy_temp", "temp_24h_mean", "light_24h_sum",
    "co2_24h_mean", "irrigation_24h_sum", "growth_index", "yield_now"
]
# 只保留数据中存在的列
numeric_features = [col for col in numeric_features if col in X.columns]

# 定义类别特征
categorical_features = ["greenhouse_id"] if "greenhouse_id" in X.columns else []

# 数值特征处理Pipeline：缺失值填充 + 标准化
numeric_transformer = Pipeline([
    ("imputer", SimpleImputer(strategy="mean")),  # 用均值填充缺失值
    ("scaler", StandardScaler())  # 标准化处理
])

# 类别特征处理Pipeline：缺失值填充 + 独热编码
categorical_transformer = Pipeline([
    ("imputer", SimpleImputer(strategy="most_frequent")),  # 用众数填充
    ("onehot", OneHotEncoder(handle_unknown="ignore"))  # 独热编码
])

# 组合预处理器
preprocessor = ColumnTransformer([
    ("num", numeric_transformer, numeric_features),  # 数值特征处理
    ("cat", categorical_transformer, categorical_features)  # 类别特征处理
])

print("预处理Pipeline构建完成")
print(f"数值特征：{numeric_features}")
print(f"类别特征：{categorical_features}")

# ============================================================
# 模块四：防数据泄漏（按时间顺序划分）
# ============================================================
print("\n" + "=" * 60)
print("模块四：防数据泄漏")
print("=" * 60)

# 按时间排序（非常重要！）
df = df.sort_values("timestamp").reset_index(drop=True)

# 重新定义X和y（排序后）
X = df.drop(columns=["yield_next_24h", "timestamp"])
y = df["yield_next_24h"]

# 按时间顺序划分：前80%训练，后20%测试
split_idx = int(len(df) * 0.8)

X_train = X.iloc[:split_idx].copy()  # 训练集特征
X_test = X.iloc[split_idx:].copy()   # 测试集特征
y_train = y.iloc[:split_idx].copy()  # 训练集标签
y_test = y.iloc[split_idx:].copy()   # 测试集标签

# 在训练集上fit预处理器，然后transform训练集和测试集
X_train_processed = preprocessor.fit_transform(X_train)  # fit + transform
X_test_processed = preprocessor.transform(X_test)        # 只transform

print(f"训练集形状：{X_train_processed.shape}")
print(f"测试集形状：{X_test_processed.shape}")

# ============================================================
# 模块五：线性回归（手写梯度下降）
# ============================================================
print("\n" + "=" * 60)
print("模块五：手写梯度下降线性回归")
print("=" * 60)

# 将稀疏矩阵转换为密集数组（如果需要）
X_train_gd = X_train_processed.toarray() if hasattr(X_train_processed, "toarray") else X_train_processed
X_test_gd = X_test_processed.toarray() if hasattr(X_test_processed, "toarray") else X_test_processed

# 添加偏置项（截距项），在第一列添加全1
X_train_b = np.c_[np.ones((X_train_gd.shape[0], 1)), X_train_gd]
X_test_b = np.c_[np.ones((X_test_gd.shape[0], 1)), X_test_gd]

# 将y转换为numpy数组并reshape
y_train_np = y_train.values.reshape(-1, 1)
y_test_np = y_test.values.reshape(-1, 1)

# 初始化参数theta为全0
theta = np.zeros((X_train_b.shape[1], 1))

# 设置超参数
lr = 0.01      # 学习率
epochs = 500   # 迭代次数

# 记录损失历史
loss_history = []

# 梯度下降迭代
for epoch in range(epochs):
    # 1. 计算预测值
    y_pred = X_train_b @ theta
    
    # 2. 计算误差
    error = y_pred - y_train_np
    
    # 3. 计算损失（MSE）
    loss = np.mean(error ** 2)
    loss_history.append(loss)
    
    # 4. 计算梯度
    grad = (2 / X_train_b.shape[0]) * X_train_b.T @ error
    
    # 5. 更新参数
    theta = theta - lr * grad
    
    # 每100次打印一次
    if epoch % 100 == 0:
        print(f"Epoch {epoch}: Loss = {loss:.4f}")

# 绘制损失曲线
plt.figure(figsize=(8, 4))
plt.plot(loss_history)
plt.title("Handwritten GD Loss Curve")
plt.xlabel("Epoch")
plt.ylabel("MSE Loss")
plt.grid()
plt.savefig("exp3_gd_loss.png", dpi=200)
plt.show()

# 在测试集上预测
y_test_pred_gd = X_test_b @ theta

# 计算评估指标
mse_gd = mean_squared_error(y_test_np, y_test_pred_gd)
r2_gd = r2_score(y_test_np, y_test_pred_gd)

print(f"\n手写GD线性回归结果：")
print(f"MSE = {mse_gd:.4f}")
print(f"R2 = {r2_gd:.4f}")

# ============================================================
# 模块六：sklearn线性回归对照
# ============================================================
print("\n" + "=" * 60)
print("模块六：sklearn线性回归对照")
print("=" * 60)

# 重新构建Pipeline（包含预处理和回归器）
model = Pipeline([
    ("preprocessor", preprocessor),  # 预处理
    ("regressor", LinearRegression())  # 线性回归
])

# 训练模型（在原始X_train上，Pipeline会自动处理）
# 需要重新获取X_train和X_test（因为preprocessor已经fit过了）
df = df.sort_values("timestamp").reset_index(drop=True)
X = df.drop(columns=["yield_next_24h", "timestamp"])
y = df["yield_next_24h"]

X_train = X.iloc[:split_idx].copy()
X_test = X.iloc[split_idx:].copy()
y_train = y.iloc[:split_idx].copy()
y_test = y.iloc[split_idx:].copy()

model.fit(X_train, y_train)  # 训练
y_test_pred_sklearn = model.predict(X_test)  # 预测

# 计算评估指标
mse_sklearn = mean_squared_error(y_test, y_test_pred_sklearn)
r2_sklearn = r2_score(y_test, y_test_pred_sklearn)

print(f"sklearn线性回归结果：")
print(f"MSE = {mse_sklearn:.4f}")
print(f"R2 = {r2_sklearn:.4f}")

# 对比两种方法
print(f"\n===== 结果对比 =====")
print(f"手写GD:  MSE={mse_gd:.4f}, R2={r2_gd:.4f}")
print(f"sklearn: MSE={mse_sklearn:.4f}, R2={r2_sklearn:.4f}")

# ============================================================
# 模块七：残差分析
# ============================================================
print("\n" + "=" * 60)
print("模块七：残差分析")
print("=" * 60)

# 计算残差
residuals = y_test - y_test_pred_sklearn

# --- 7.1 残差散点图 ---
plt.figure(figsize=(8, 4))
plt.scatter(y_test_pred_sklearn, residuals, alpha=0.7)  # X轴预测值，Y轴残差
plt.axhline(0, color="red", linestyle="--")  # 添加y=0的参考线
plt.title("Residual Plot")
plt.xlabel("Predicted Yield")
plt.ylabel("Residual")
plt.grid()
plt.savefig("exp3_residual_plot.png", dpi=200)
plt.show()

# --- 7.2 残差分布直方图 ---
plt.figure(figsize=(8, 4))
plt.hist(residuals, bins=20, edgecolor="black")  # 绘制直方图
plt.title("Residual Distribution")
plt.xlabel("Residual")
plt.ylabel("Frequency")
plt.grid()
plt.savefig("exp3_residual_hist.png", dpi=200)
plt.show()

# --- 7.3 真实值 vs 预测值 ---
plt.figure(figsize=(8, 4))
plt.scatter(y_test, y_test_pred_sklearn, alpha=0.7)  # 散点图
plt.plot([y_test.min(), y_test.max()], [y_test.min(), y_test.max()], "r--")  # 对角线
plt.title("True vs Predicted")
plt.xlabel("True Yield")
plt.ylabel("Predicted Yield")
plt.grid()
plt.savefig("exp3_true_vs_pred.png", dpi=200)
plt.show()

# 残差统计
print(f"残差统计：")
print(f"残差均值：{residuals.mean():.4f}")
print(f"残差标准差：{residuals.std():.4f}")
print(f"残差最小值：{residuals.min():.4f}")
print(f"残差最大值：{residuals.max():.4f}")

# ============================================================
# 实验完成
# ============================================================
print("\n" + "=" * 60)
print("实验三完成！")
print("=" * 60)
print("\n生成的图片文件：")
print("- exp3_missing_values.png")
print("- exp3_distributions.png")
print("- exp3_correlation.png")
print("- exp3_scatter_plots.png")
print("- exp3_timeseries.png")
print("- exp3_gd_loss.png")
print("- exp3_residual_plot.png")
print("- exp3_residual_hist.png")
print("- exp3_true_vs_pred.png")
import torch
import numpy as np
import matplotlib.pyplot as plt
from scipy.stats import beta

# =========================
# 1. 使用 PyTorch 计算 MLE 和 MAP
# =========================
data = torch.tensor([1., 1., 0., 1., 0.])

p_mle = torch.mean(data)

alpha = 2
beta_param = 2

p_map = (torch.sum(data) + alpha - 1) / (len(data) + alpha + beta_param - 2)

print("===== MLE 与 MAP 数值结果 =====")
print("样本数据:", data.tolist())
print("MLE =", p_mle.item())
print("MAP =", p_map.item())

# =========================
# 2. 可视化 Likelihood / Prior / Posterior
# =========================
data_np = np.array([1, 1, 0, 1, 0])
N = len(data_np)
sum_x = np.sum(data_np)

p = np.linspace(0.001, 0.999, 200)

likelihood = p**sum_x * (1 - p)**(N - sum_x)
prior = beta.pdf(p, 2, 2)
posterior = p**(sum_x + 1) * (1 - p)**(N - sum_x + 1)

p_mle_np = sum_x / N
p_map_np = (sum_x + 1) / (N + 2)

plt.figure(figsize=(8, 5))
plt.plot(p, likelihood, label="Likelihood")
plt.plot(p, prior, label="Prior")
plt.plot(p, posterior, label="Posterior")
plt.axvline(p_mle_np, color='r', linestyle='--', label="MLE")
plt.axvline(p_map_np, color='g', linestyle='--', label="MAP")
plt.legend()
plt.title("MLE vs MAP")
plt.xlabel("p")
plt.ylabel("Density / Relative Value")
plt.grid(True)
plt.savefig("exp2_mle_map.png", dpi=200)
plt.show()
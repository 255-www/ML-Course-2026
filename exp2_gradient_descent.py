import torch
import matplotlib.pyplot as plt
import numpy as np

# =========================
# 1. 基本梯度下降
# 目标函数: y = x^2 + 2x + 1 = (x + 1)^2
# 最优解应该在 x = -1
# =========================
x = torch.tensor([5.0], requires_grad=True)
lr = 0.1

print("===== 梯度下降迭代过程 =====")
for i in range(20):
    y = x**2 + 2*x + 1
    y.backward()

    with torch.no_grad():
        x -= lr * x.grad

    print(f"第{i+1:02d}次迭代: x = {x.item():.6f}, y = {y.item():.6f}")

    x.grad.zero_()

print("\n最终结果:")
print("x =", x.item())
print("y =", (x**2 + 2*x + 1).item())

# =========================
# 2. 观察损失曲线
# =========================
loss = []
x2 = torch.tensor([5.0], requires_grad=True)

for i in range(20):
    y2 = x2**2 + 2*x2 + 1
    loss.append(y2.item())

    y2.backward()
    with torch.no_grad():
        x2 -= 0.1 * x2.grad
    x2.grad.zero_()

plt.figure(figsize=(7, 5))
plt.plot(loss, marker='o')
plt.title("Loss Curve")
plt.xlabel("Iteration")
plt.ylabel("Loss")
plt.grid(True)
plt.savefig("exp2_loss_curve.png", dpi=200)
plt.show()

# =========================
# 3. 观察优化路径
# =========================
x_vals = np.linspace(-5, 5, 200)
y_vals = x_vals**2 + 2*x_vals + 1

x_path = []
x3 = torch.tensor([5.0], requires_grad=True)

for i in range(10):
    y3 = x3**2 + 2*x3 + 1
    x_path.append(x3.item())

    y3.backward()
    with torch.no_grad():
        x3 -= 0.3 * x3.grad
    x3.grad.zero_()

plt.figure(figsize=(7, 5))
plt.plot(x_vals, y_vals)
plt.scatter(x_path, [xx**2 + 2*xx + 1 for xx in x_path], color='r')
plt.title("Gradient Descent Path")
plt.xlabel("x")
plt.ylabel("y")
plt.grid(True)
plt.savefig("exp2_gradient_path.png", dpi=200)
plt.show()
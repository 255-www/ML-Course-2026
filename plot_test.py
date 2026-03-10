import numpy as np
import matplotlib.pyplot as plt

x = np.linspace(0, 2 * np.pi, 200)
y = np.sin(x)

plt.figure(figsize=(8, 5))
plt.plot(x, y, label='y = sin(x)', linewidth=2)

plt.title('Visualization Test: Sine Wave')
plt.xlabel('x')
plt.ylabel('sin(x)')
plt.text(1.0, 0.5, r'$y=\sin(x)$', fontsize=14)
plt.grid(True)
plt.legend()

plt.savefig("sin_wave.png", dpi=200)
print("图像已保存为 sin_wave.png")
plt.show()
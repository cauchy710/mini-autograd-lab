"""在仓库根目录运行 python -m examples.demo，用手算梯度观察偏置的六次更新。"""

import numpy as np

x = np.array([1.0, 3.0])
y = np.array([2.0, 6.0])
b = 0.0
lr = 0.25
print(
    f"x = {x}, y = {y}, dtype = {x.dtype}, shape = {x.shape}, ndim = {x.ndim}, size = {x.size}"
)
for step in range(7):
    prediction = x + b
    residual = prediction - y
    squared_error = residual * residual
    loss = squared_error.mean()
    grad = 2 * residual.mean()
    if step == 0:
        print(
            f"预测 = {prediction}, 残差 = {residual}, 平方误差 = {squared_error}, 损失形状 = {loss.shape}"
        )
    print(f"更新 {step} 次 | b = {b:g} | MSE = {loss:.12g} | 梯度 = {grad:g}")
    if step < 6:
        b -= lr * grad
assert b == 1.96875 and loss == 1.0009765625

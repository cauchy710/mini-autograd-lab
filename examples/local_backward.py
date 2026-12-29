"""在仓库根目录运行 python -m examples.local_backward，按逆序手动调用每个算子的局部反传。"""

from engine import Tensor

a, b = Tensor(2), Tensor(3)
u = b * a
loss = u + a
loss.grad[...] = 1
# 先让加法把梯度传给 u，再由乘法传给 a 和 b。
loss._backward()
u._backward()
print(f"b * a + a | L = {loss.data}, du = {u.grad}, da = {a.grad}, db = {b.grad}")
assert u.grad == 1 and a.grad == 4 and b.grad == 2

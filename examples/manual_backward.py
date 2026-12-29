"""在仓库根目录运行 python -m examples.manual_backward，手动累加重复边和不同路径的梯度。"""

from engine import Tensor

a = Tensor(2)
u = a * a
loss = u + u
loss.grad[...] = 1
# 两个操作数指向同一节点，仍要分别累加。
u.grad += loss.grad
u.grad += loss.grad
a.grad += u.grad * a.data
a.grad += u.grad * a.data
print(f"u + u | L = {loss.data}, du = {u.grad}, da = {a.grad}")
assert u.grad == 2 and a.grad == 8

a, b = Tensor(2), Tensor(3)
u = a * b
loss = u + a
loss.grad[...] = 1
u.grad += loss.grad
a.grad += loss.grad
b.grad += u.grad * a.data
a.grad += u.grad * b.data
print(f"a * b + a | L = {loss.data}, du = {u.grad}, da = {a.grad}, db = {b.grad}")
assert a.grad == 4 and b.grad == 2

# 完成一次手动的反向传播
from engine import Tensor

# 1. 前向传播
a = Tensor(2.0)
u = a * a
L = u + u

# 2. 初始化最终节点的梯度
L.grad = 1.0

# 3. 加法的反向传播
u.grad += L.grad #u的第一条线
u.grad += L.grad #第二条线

# 4. 乘法的反向传播
a.grad += u.grad * a.data
a.grad += u.grad * a.data

# 5. 检查结果
print("L.grad =", L.grad)
print("u.grad =", u.grad)
print("a.grad =", a.grad)
# 完成一次手动的反向传播,更偏向后向传播的版本

from engine import Tensor

# 1. 前向传播
a = Tensor(2.0)
b = Tensor(3.0)

u = a * b
L = u + a

# 反向传播
L.grad = 1.0# 这永远是默认值，因为Loss就是L
u.grad+=L.grad
a.grad+=L.grad #注意这里就要先算一次，每一层运算都要进行一层传播，这里的梯度来源于L

b.grad+=u.grad *a.data
a.grad+=u.grad*b.data
print(L.grad)
print(u.grad)
print(a.grad)
print(b.grad)


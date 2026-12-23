# 验证是否可以处理数组情况了

import numpy as np
from engine import Tensor

a = Tensor(2.0)
b = Tensor([2.0])
c = Tensor([[2.0]])
d = Tensor([[1, 2],
            [3, 4]])

for t in (a, b, c, d):
    print("data:")
    print(t.data)

    print("grad:")
    print(t.grad)

    print("shape:", t.data.shape)
    print("dtype:", t.data.dtype)

    assert isinstance(t.data, np.ndarray)
    assert isinstance(t.grad, np.ndarray)

    assert t.data.shape == t.grad.shape
    assert t.data.dtype == np.float64
    assert np.all(t.grad == 0)

    print("----------------")

# Test1: 验证之前标量的功能还在
a = Tensor(2.0)

u = a * a
L = u * u + u

L.backward()

print("L =", L.data)
print("a.grad =", a.grad)

assert L.data == 20.0
assert a.grad == 36.0
assert a.grad.shape == ()

L.backward()

assert a.grad == 36.0

print("Scalar backward Test passed!\n")

# 测试数组的前向传播

a = Tensor([[1., 2.],
            [3., 4.]])

b = Tensor([[2., 3.],
            [4., 5.]])

c = a * b + a

print(c.data)
print(c.grad)

assert c.data.shape == (2, 2)

np.testing.assert_allclose(
    c.data,
    [[3., 8.],
     [15., 24.]]
)
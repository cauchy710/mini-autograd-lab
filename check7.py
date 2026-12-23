import numpy as np
from engine import Tensor

x = Tensor([[1., 2.],
            [3., 4.]])

L = x.sum()

L.backward()

print("L =", L.data)
print("x.grad =")
print(x.grad)


x = Tensor([[1., 2.],
            [3., 4.]])

L = (x * x).mean()

L.backward()

print("L =", L.data)
print("x.grad =")
print(x.grad)

np.testing.assert_allclose(L.data, 7.5)

np.testing.assert_allclose(
    x.grad,
    [[0.5, 1.0],
     [1.5, 2.0]]
)
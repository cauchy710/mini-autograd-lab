# 验证tanh 函数的传播

import numpy as np
from engine import Tensor

x = Tensor([[-1., 0.],
            [1., 2.]])

L = x.tanh().mean()
L.backward()

expected = (1 - np.tanh(x.data) ** 2) / x.data.size

print(x.grad)
np.testing.assert_allclose(x.grad, expected)

print("Tanh test passed!")

b=np.array([[1]])
print(b.shape)
print(len(b.shape))
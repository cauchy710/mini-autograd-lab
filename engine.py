# 自动微分的核心代码
import numpy as np


class Tensor:
    """保存数值、梯度和生成当前节点的运算。"""

    def __init__(self, data, op="", parents=()):
        self.data = np.asarray(data, dtype=np.float64)

        self.op = op
        self.parents = parents
        self.grad = np.zeros_like(self.data)

        self._backward = lambda: None

    def __add__(self, other):
        return add(self, other)

    def __mul__(self, other):
        return mul(self, other)

    def __matmul__(self, other):
        return matmul(self, other)

    def sum(self):
        return tensor_sum(self)

    def mean(self):
        return tensor_mean(self)

    def tanh(self):
        return tensor_tanh(self)

    def backward(self):
        """从标量损失出发，清零后按逆拓扑序累加每条边的梯度。"""

        if self.data.shape != ():
            raise ValueError("backward requires a scalar output")
        # 第一部分：构造拓扑排序
        seen = set()
        order = []

        def visit(t):
            if id(t) in seen:
                return

            seen.add(id(t))
            for parent in t.parents:
                visit(parent)

            order.append(t)

        visit(self)

        # 第二部分：清空已有梯度
        for t in order:
            t.grad = np.zeros_like(t.data)

        # 第三部分：初始化最终节点梯度
        self.grad = np.ones_like(self.data)

        # 第四部分：按照逆拓扑序反向传播
        for t in reversed(order):
            t._backward()


def add(a, b):
    """逐元素相加，支持广播。"""
    data = a.data + b.data
    result = Tensor(data, op="+", parents=(a, b))

    def _backward():
        a.grad += sum_to(result.grad, a.data.shape)
        b.grad += sum_to(result.grad, b.data.shape)

    result._backward = _backward
    return result


def mul(a, b):
    """逐元素相乘，支持广播。"""
    data = a.data * b.data
    result = Tensor(data, op="*", parents=(a, b))

    def _backward():
        a.grad += sum_to(result.grad * b.data, a.data.shape)

        b.grad += sum_to(result.grad * a.data, b.data.shape)

    result._backward = _backward
    return result


def matmul(a, b):
    """对最后两轴做矩阵乘法，批次轴按广播规则对齐。"""
    if a.data.ndim < 2 or b.data.ndim < 2:
        raise ValueError("matmul requires at least two dimensions per input")
    result = Tensor(a.data @ b.data, op="@", parents=(a, b))

    def _backward():
        # 只转置矩阵轴，再把广播批次的贡献加回原形状。
        a.grad += sum_to(result.grad @ b.data.swapaxes(-1, -2), a.data.shape)
        b.grad += sum_to(a.data.swapaxes(-1, -2) @ result.grad, b.data.shape)

    result._backward = _backward
    return result


def tensor_sum(x):
    data = x.data.sum()

    result = Tensor(data, op="sum", parents=(x,))

    def _backward():
        x.grad += result.grad * np.ones_like(x.data)

    result._backward = _backward

    return result


def tensor_mean(x):
    data = x.data.mean()
    result = Tensor(data, op="mean", parents=(x,))
    N = x.data.size

    def _backward():
        x.grad += result.grad * np.ones_like(x.data) / N

    result._backward = _backward
    return result


def tensor_tanh(x):
    data = np.tanh(x.data)
    result = Tensor(data, op="tanh", parents=(x,))

    def _backward():
        x.grad += result.grad * (1 - result.data**2)

    result._backward = _backward
    return result


def sum_to(g, shape):
    """先消去多出的前缀轴，再沿原长为 1 的广播轴求和。"""
    while g.ndim > len(shape):
        g = g.sum(axis=0)

    for axis, size in enumerate(shape):
        if size == 1 and g.shape[axis] != 1:
            g = g.sum(axis=axis, keepdims=True)
    return g

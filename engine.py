# 自动微分的核心代码
import numpy as np


class Tensor:
    def __init__(self, data, op='', parents=()):
        # 统一数据类型
        self.data = np.asarray(data, dtype=np.float64)
        # 记录计算图信息
        self.op = op
        self.parents = parents
        self.grad = np.zeros_like(self.data)

        self._backward = lambda: None  # 后向传播函数

        # 最终损失对于当前节点的导数

    # 我们给Tensor 类中规定加法的含义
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
        # 目前反向传播还无法处理多元函数，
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


# 为什么要在类的外部定义：因为要引用类
def add(a, b):
    data = a.data + b.data
    result = Tensor(
        data,
        op='+',
        parents=(a, b)
    )

    def _backward():
        a.grad += sum_to(result.grad, a.data.shape)
        b.grad += sum_to(result.grad, b.data.shape)
        pass

    result._backward = _backward
    return result


def mul(a, b):
    data = a.data * b.data
    result = Tensor(
        data,
        op='*',
        parents=(a, b)
    )

    # 12.21新增
    def _backward():
        a.grad += sum_to(
            result.grad * b.data, a.data.shape
        )

        b.grad += sum_to(
            result.grad * a.data, b.data.shape
        )

    # 保存规则
    result._backward = _backward
    return result


def matmul(a, b):
    if a.data.ndim < 2 or b.data.ndim < 2:
        raise ValueError("matmul requires at least two dimensions per input")
    result = Tensor(a.data @ b.data, op='@', parents=(a, b))

    def _backward():
        # 只转置矩阵轴，再把广播批次的贡献加回原形状。
        a.grad += sum_to(result.grad @ b.data.swapaxes(-1, -2), a.data.shape)
        b.grad += sum_to(a.data.swapaxes(-1, -2) @ result.grad, b.data.shape)

    result._backward = _backward
    return result


def tensor_sum(x):
    # 前向传播
    data = x.data.sum()
    # 建立计算图节点
    result = Tensor(
        data,
        op='sum',
        parents=(x,)
        # 单元组需要加','
    )

    # 局部反向传播
    def _backward():
        x.grad += result.grad * np.ones_like(x.data)
        # 这里注意 x是前向传播的顺序， result 是反向传播的顺序

    result._backward = _backward
    # 将局部反向求导节点绑定到求导节点
    return result  # 漏写


def tensor_mean(x):
    data = x.data.mean()
    result = Tensor(
        data,
        op='mean',
        parents=(x,)
    )
    N = x.data.size  # x本身是Tensor 对象，没有size,但是np有

    def _backward():
        x.grad += result.grad * np.ones_like(x.data) / N

    result._backward = _backward
    return result


def tensor_tanh(x):
    data = np.tanh(x.data)
    result = Tensor(
        data,
        op='tanh',
        parents=(x,)
    )

    def _backward():
        x.grad += result.grad * (1 - result.data ** 2)

    result._backward = _backward
    return result


# 广播机制

def sum_to(g, shape):
    # 消除多出来的左侧维度,删除轴
    while g.ndim > len(shape):
        # g,ndim 表示当前梯度的维数
        # len(shape) 表示目标梯度的维数
        g = g.sum(axis=0)

    for axis, size in enumerate(shape):
        if size == 1 and g.shape[axis] != 1:
            g = g.sum(axis=axis, keepdims=True)
    return g

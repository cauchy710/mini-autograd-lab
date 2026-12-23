# 自动微分的核心代码

class Tensor:
    def __init__(self, data,op='',parents=()):
        self.data = data
        self.op = op
        self.parents = parents
        self.grad=0.0

        self._backward=lambda:None #后向传播函数

        # 最终损失对于当前节点的导数

    # 我们给Tensor 类中规定加法的含义
    def __add__(self, other):
        return add(self,other)
    def __mul__(self, other):
        return mul(self,other)

    def backward(self):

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
            t.grad = 0.0

        # 第三部分：初始化最终节点梯度
        self.grad = 1.0

        # 第四部分：按照逆拓扑序反向传播
        for t in reversed(order):
            t._backward()

#为什么要在类的外部定义：因为要引用类
def add(a,b):
    data=a.data+b.data
    result=Tensor(
        data,
        op='+',
        parents=(a,b)
    )

    def _backward():
        a.grad+=result.grad
        b.grad+=result.grad
        pass
    result._backward= _backward
    return result

def mul(a,b):
    data=a.data*b.data
    result=Tensor(
        data,
        op='*',
        parents=(a,b)
    )
    #12.21新增
    def _backward():
        a.grad+=result.grad*b.data
        b.grad+=result.grad*a.data  #这里和公式是一样的

    # 保存规则
    result._backward= _backward
    return result


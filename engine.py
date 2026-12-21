# 自动微分的核心代码

class Tensor:
    def __init__(self, data,op='',parents=()):
        self.data = data
        self.op = op
        self.parents = parents
        self.grad=0.0
        # 最终损失对于当前节点的导数

    # 我们给Tensor 类中规定加法的含义
    def __add__(self, other):
        return add(self,other)
    def __mul__(self, other):
        return mul(self,other)


#为什么要在类的外部定义：因为要引用类
def add(a,b):
    data=a.data+b.data
    result=Tensor(
        data,
        op='+',
        parents=(a,b)
    )
    return result
def mul(a,b):
    data=a.data*b.data
    result=Tensor(
        data,
        op='*',
        parents=(a,b)
    )
    return result


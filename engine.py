# 自动微分的核心代码

class Tensor:
    def __init__(self, data,op='',parents=()):
        self.data = data
        self.op = op
        self.parents = parents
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



print('==类的实例==')

a=Tensor(2.0)
u= Tensor(4.0,op='*',parents=(a,a))
L=Tensor(8.0,op='+',parents=(u,u))

print(L.data)
print(L.op)
print(L.parents)

print(L.parents[0].data)
print(L.parents[0].op)

print(L.parents[0].parents[0].data)



print('\n == 加法示例==')
a = Tensor(2.0)
b = Tensor(3.0)
c = add(a, b)
print(c.data)
print(c.op)
print(c.parents[0].data)
print(c.parents[1].data)


print('\n == 乘法示例==')
a = Tensor(2.0)

u = mul(a, a)
L = add(u, u)

print(u.data)
print(L.data)
print(L.op)
print(L.parents[0] is L.parents[1])

print('\n == 加法方法实例==')
a = Tensor(2.0)
b = Tensor(3.0)

c=a.__add__(b)
print(c.data)
print(c.op)
print(c.parents[0].data)
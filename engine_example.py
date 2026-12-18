# 对于engine 的实例解答
from engine import Tensor, add, mul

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

#这里先用比较复杂的表示方法
c=a.__add__(b)
print(c.data)
print(c.op)
print(c.parents[0].data)


print('\n ==运算符重载的威力== ')
a = Tensor(2.0)
b=Tensor(3.0)

c=a+b
print(c.data)
print(c.op)
print(c.parents[0].data)

d=a*b+b
print(d.data)
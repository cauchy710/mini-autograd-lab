# 集中验证自动微分引擎正确性的入口

from engine import  Tensor

a=Tensor(2.0)

u=a*a
L=u+u
L.backward()

assert L.data==8.0
assert u.grad==2.0
assert a.grad==8.0

print('Test 1 通过\n')

# Test2
# 共享中间节点

u=a*a
v=u*u
L=v+u
L.backward()
assert L.data ==20.0
assert v.grad==1.0
assert u.grad==9.0
assert a.grad==36.0

#其实最好自己也手算一遍
# 重复计算一遍，看看清楚工作做的怎么样
L.backward()
assert u.grad==9.0
assert a.grad==36.0
print('Test 2 passed')

# 测试3
# a=2,b=3
# u=ab=6
# v=u+a=8
# L=uv=48

a=Tensor(2.0)
b=Tensor(3.0)
u=a*b
v=u+a
L=u*v
L.backward()
assert L.data==48
assert v.grad==6
assert u.grad==14
print(a.grad) #42+6=48
print('Test 3 passed')
from engine import Tensor
#12.22 用创建的反向传播去验证之前的check2例子
a=Tensor(2)
b=Tensor(3)
u=b*a
L=u+a
L.grad=1.0# 必须初始化

# u._backward() 这样对于u的梯度默认值是0
# L._backward() 这个顺序是有问题的
L._backward()
u._backward()
print(a.grad)
print(b.grad)
print(u.grad)
print(L.grad)


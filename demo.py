import numpy as np
x=np.array([1.,3.])
y=np.array([2.,6.])

b=0.0
print(x,y,b)
print(type(x),x.dtype,x.shape,x.ndim,x.size)
# 分别表示python 对象类型， numpy数组元素的数据类型, 数组的形状(各个轴的大小)
# x.ndim 轴的数量，x,size 元素总数

# 实现前向传播
p=x+b
r=p-y
# 计算损失函数
squared_error=r*r # 数组的逐元素乘积
loss=squared_error.mean() #规约运算

# 打印结果
print("\n x:", x, x.shape)
print("p:", p, p.shape)
print("r:", r, r.shape)
print("squared_error:", squared_error, squared_error.shape)
print("loss:", loss, loss.shape) #零维数组

# 4. 手动计算梯度
grad = 2 * r.mean()
b = 0.0   # 初始点
lr = 0.25


print("Before update:")
print("b =", b)
print("loss =", loss)
print("grad =", grad)

# 5. 参数更新
b = b - lr * grad

# 6. 重新计算损失
new_r = x + b - y
new_loss = (new_r * new_r).mean()
print("After update:")
print("b =", b)
print("loss =", new_loss)


# 实行五次下降循环，用for循环
for n in range(5): #0-4
    grad = 2 * new_r.mean()
    b=b - lr * grad
    # 梯度更新
    new_r = x + b - y
    new_loss=(new_r * new_r).mean()
    print(f'第{n+1}次更新，最新参数是{b}')
    print(f'第{n + 1}次更新，损失函数为：{new_loss}')

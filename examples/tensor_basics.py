"""在仓库根目录运行 python -m examples.tensor_basics，查看父节点、共享关系与运算符重载。"""

from engine import Tensor, add, mul

a = Tensor(2)
b = Tensor(3)
u = Tensor(4, op="*", parents=(a, a))
loss = Tensor(8, op="+", parents=(u, u))
print("手动建图", loss.data, loss.op, u.data, u.op, u.parents[0].data)
c = add(a, b)
print("加法的两个输入", c.parents[0].data, c.parents[1].data)
u = mul(a, a)
loss = add(u, u)
print("u + u =", loss.data, "共享同一节点", loss.parents[0] is loss.parents[1])
print("显式调用与运算符", a.__add__(b).data, (a + b).data)
print("a * b + b =", (a * b + b).data)
assert loss.parents[0] is loss.parents[1] and loss.data == 8
assert c.data == (a + b).data == 5

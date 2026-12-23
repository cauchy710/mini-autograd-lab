# 单独验证遍历算法

from engine import Tensor

a=Tensor(3.0)

u=a*a
v=u*u
L=v+u

order=[]
# 拓扑排序 的集合

seen=set()

def visit(t):
    #如果已经访问过，直接返回
    #这里思考为什么用id来做
    if id(t) in seen:
        return
    seen.add(id(t))

    #递归访问所有输入节点
    for parent in t.parents:
        visit(parent)
    order.append(t)
    # 这段代码就是数学上的拓扑排序，只要有运算，一定是父节点先加入
visit(L)
# 逻辑就是不断地递归，最终从最初的输入开始叠加。
#如果不是最初的输入，也就是还有父节点，那就还要进行递归


for t in order:
    print(t.data)
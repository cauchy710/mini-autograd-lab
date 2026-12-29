"""在仓库根目录运行 python -m examples.topological_sort，用深度优先遍历确定反向传播顺序。"""

from engine import Tensor

a = Tensor(3)
u = a * a
v = u * u
loss = v + u
order = []
seen = set()


def visit(node):
    if id(node) in seen:
        return
    seen.add(id(node))
    for parent in node.parents:
        visit(parent)
    order.append(node)


visit(loss)
assert order == [a, u, v, loss]
print("拓扑顺序", [node.data.item() for node in order])
print("反传顺序", [node.data.item() for node in reversed(order)])

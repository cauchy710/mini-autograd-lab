# 集中验证自动微分引擎正确性的入口

import numpy as np

from engine import Tensor
from train import DATA, RESULTS, init_params, load_split, loss_fn, mse

a=Tensor(2.0)

u=a*a
L=u+u
L.backward()

assert L.data==8.0
assert u.grad==2.0
assert a.grad==8.0

print('Test 1 passed')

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
assert a.grad == 48
assert b.grad == 28
print('Test 3 passed')

# 二维手算和缺少前缀批次轴的情形
A, B = Tensor([[1, 2]]), Tensor([[3], [4]])
loss = ((A @ B) * Tensor([[2]])).sum()
loss.backward()
assert loss.data == 22
np.testing.assert_array_equal(A.grad, [[6, 8]])
np.testing.assert_array_equal(B.grad, [[2], [4]])
(A @ Tensor([[[1], [2]], [[3], [4]]])).sum().backward()
np.testing.assert_array_equal(A.grad, [[4, 6]])


def check_diff(name, fn, x, grad):
    assert grad.shape == x.shape and np.isfinite(grad).all()
    rng = np.random.default_rng(42)
    directions = rng.normal(size=(3, *x.shape))
    for v in directions:
        v /= np.linalg.norm(v)
    for h in (1e-2, 1e-4, 1e-6, 1e-8):
        numeric = np.empty_like(x)
        for index in np.ndindex(x.shape):
            delta = np.zeros_like(x)
            delta[index] = h
            numeric[index] = (fn(x + delta) - fn(x - delta)) / (2 * h)
        coord = np.max(np.abs(numeric - grad))
        directional = max(abs((fn(x + h*v) - fn(x - h*v)) / (2*h)
                              - np.sum(grad * v)) for v in directions)
        print(f"{name} h={h:.0e} coord={coord:.3e} direction={directional:.3e}")
        rows.append(f"{name},{h},{coord:.12e},{directional:.12e}")
        if h == 1e-6:
            assert max(coord, directional) < 1e-7


rows = ["input,h,max_abs_coordinate,max_abs_direction"]
shared = Tensor([1., -2.])
(shared + shared).sum().backward()
np.testing.assert_array_equal(shared.grad, [2., 2.])
check_diff("shared", lambda x: (x + x).sum(), shared.data, shared.grad)

with np.load(DATA / "operator_case.npz") as case:
    a, b, g = case["A"], case["B"], case["G"]
A, B = Tensor(a), Tensor(b)
Y = A @ B
assert Y.data.shape == g.shape == (2, 5, 3, 2)
np.testing.assert_allclose(Y.data, a @ b)
((Y * Tensor(g)).sum()).backward()
# 直接按下标求和，独立核对两个广播轴。
da = np.einsum("ijmn,jkn->imk", g, b[0])[:, None]
db = np.einsum("imk,ijmn->jkn", a[:, 0], g)[None]
for t, expected in ((A, da), (B, db)):
    np.testing.assert_allclose(t.grad, expected, atol=1e-12, rtol=0)
    print("gradient", t.grad.shape, "max error", np.max(np.abs(t.grad - expected)))
check_diff("A", lambda x: np.sum((x @ b) * g), a, A.grad)
check_diff("B", lambda x: np.sum((a @ x) * g), b, B.grad)

X, y = load_split("train")
X, y = X[:4], y[:4]
params = init_params()
loss = loss_fn(X, y, *params)
loss.backward()
values = [p.data for p in params]
for i, (name, p) in enumerate(zip(("W", "b", "V", "c"), params)):
    def forward(x, index=i):
        return mse(X, y, *values[:index], x, *values[index + 1:])

    check_diff(name, forward, p.data, p.grad)
for p in params:
    p.data -= 0.1 * p.grad
after = mse(X, y, *values)
assert after < loss.data
print("Four-sample MSE:", loss.data, "->", after)
RESULTS.mkdir(exist_ok=True)
(RESULTS / "gradients.csv").write_text("\n".join(rows) + "\n", encoding="utf-8")

# MiniAutograd · 从一个偏置到张量自动微分

**cauchy710 · Python 科学计算课程项目 08 · 开发笔记 00–05 · 截至 5.4 节**

> 我想知道为什么一个偏置会收到两个样本的梯度。
>
> —— [仓库第一次提交的 README](https://github.com/cauchy710/mini-autograd-lab/blob/9b682b5dda11c93ab64a9dc5ebd326f5b53aefcf/README.md)

两个样本共用一个偏置 $b$。在 $b=0$ 处，一个样本给它的梯度贡献是 $-1$，另一个给的是 $-3$。最开始，我在 NumPy 里写了一行 `grad = 2 * r.mean()`，直接告诉计算机答案该怎么算。到第 5.4 节，程序能从损失出发，沿着运算关系自己算出 $-4$，并且知道应当把这个数装进一个形状为 `(1, 1)` 的数组。

这份记录追踪的就是那一行手写公式怎样逐步交给程序。

<a id="contents"></a>

| 章节 | 当时的问题 | 可以对照的代码 |
|---|---|---|
| [00　从问题出发](#ch00) | 求导时，程序缺了什么信息？ | [最初的说明](https://github.com/cauchy710/mini-autograd-lab/blob/9b682b5dda11c93ab64a9dc5ebd326f5b53aefcf/README.md) |
| [01　留下第一个版本](#ch01) | 怎么让每一步都能单独运行？ | [第一次提交](https://github.com/cauchy710/mini-autograd-lab/commit/9b682b5dda11c93ab64a9dc5ebd326f5b53aefcf) |
| [02　手动训练一个偏置](#ch02) | 为什么做了六次更新，损失仍接近 1？ | [demo.py](https://github.com/cauchy710/mini-autograd-lab/blob/f56a133397621094e5afcb19aeae123738fc09d1/demo.py) |
| [03　让结果记住输入](#ch03) | 怎样让 `a * a` 记住两次使用了同一个对象？ | [engine_example.py](https://github.com/cauchy710/mini-autograd-lab/blob/87f35db044fce8a7c5218cb6df00ee3db178c9ee/engine_example.py) |
| [04　从手算到 backward](#ch04) | 每个节点什么时候可以向前一层传梯度？ | [标量引擎](https://github.com/cauchy710/mini-autograd-lab/blob/4d8bbc3618031afe8343c5170772eb80ec1ba554/engine.py) |
| [05　从标量到数组](#ch05) | 广播之后，该沿哪些轴把梯度加回来？ | [张量引擎](https://github.com/cauchy710/mini-autograd-lab/blob/adbb33725e0786d2e52b242bdac547ed9efee663/engine.py) |
| [复现索引](#replay) | 哪段实验应该搭配哪个版本？ | [截至 5.4 的仓库](https://github.com/cauchy710/mini-autograd-lab/tree/adbb33725e0786d2e52b242bdac547ed9efee663) |

**阅读约定**　我在 GPT 辅助教学下逐步编写、运行和调试项目。本文由 GPT 协助整理，依据是 Git 提交、四份个人笔记和当时的问答。正文代码为便于阅读做了排版和节选，原始写法可从各节固定版本链接核对。标为“复盘补测”的例子是整理时补做的实验。原仓库为私有仓库，源码链接需要相应访问权限。

<a id="ch00"></a>

## 00　从问题出发

最早的笔记里，我把在深度学习代码中经常放在一起的两行抄了下来。

```python
loss.backward()
optimizer.step()
```

这两行之间隔着一个重要的数学问题。给定参数的当前取值，第一行求出损失对参数的导数。拿到导数以后，第二行才决定怎么改变参数。如果把参数更新暂时拿掉，光看第一行，问题就变得很具体了。

假设程序只留下了一个数 $L=8$。它可能来自 $L=2a^2$，也可能来自 $L=4a$。当 $a=2$ 时，两者的值相等，导数却分别为 $8$ 和 $4$。即使把输入和输出都保存下来，仍然没有足够的信息确定导数。

于是我把目标缩小到一个小型反向模式自动微分引擎。它接收我定义过的运算，在算出结果的同时记录依赖，最后从一个标量损失反向求导。这个设计在开发中分三次成形。

| 第一次遇到的困难 | 增加的机制 | 由谁负责 |
|---|---|---|
| 只知道结果，无法追溯来源 | 保存数值、运算和输入对象 | `Tensor.data`、`op`、`parents` |
| 知道来源，仍要人手写链式法则 | 在每次前向运算时保存局部反向函数 | `result._backward` |
| 局部公式都有了，调用顺序还要人判断 | 从损失出发排出依赖顺序，逆序执行 | `loss.backward()` |

到了数组阶段，又多了一条约束。每个节点的梯度必须和它自己的数值同形。第 05 章会看到，正是这条约束让最初的偏置问题重新出现。

<a id="ch01"></a>

## 01　留下第一个版本

**2026-12-17 · [9b682b5](https://github.com/cauchy710/mini-autograd-lab/commit/9b682b5dda11c93ab64a9dc5ebd326f5b53aefcf) → [de7561d](https://github.com/cauchy710/mini-autograd-lab/commit/de7561d408c42c4d1cc7b1b0a43280973e02db73)**

我重新建了一个空项目 `mini-autograd-lab`，在 PyCharm 中使用独立的 Python 环境，从最小例子往上写。第一次运行 `git status` 时，分支是 `main`，还没有任何提交，只有两个未跟踪的文件。

- `README.md` 写下目标和第一个问题。
- [`.gitignore`](https://github.com/cauchy710/mini-autograd-lab/blob/9b682b5dda11c93ab64a9dc5ebd326f5b53aefcf/.gitignore) 排除虚拟环境、IDE 设置、缓存、数据和运行输出。

第一条提交的说明是 `docs: define the first gradient question`。之后才有 `demo.py`，再之后才有 `engine.py`。这个顺序使我可以在还没有引擎时，先写一份不依赖它的计算，作为后来检查答案的依据。

### 怎样重放一个历史阶段

例如，想看第 04 章末尾的标量版本，可以在已有仓库根目录执行下面的命令。`git worktree` 会把该提交放到相邻目录，当前工作目录里的代码保持原样。这里沿用已经能导入 NumPy 的 Python 环境。

```powershell
git worktree add --detach ../mini-autograd-scalar 4d8bbc3
python ../mini-autograd-scalar/checks.py
```

单独看文件也可以运行 `git show 4d8bbc3:engine.py`。这一点后来很有用，同名的 `engine.py` 在不同阶段对梯度类型有不同约定。把最早的实验直接搬到最新版本，有可能得到当初没有出现过的错误。

<a id="ch02"></a>

## 02　手动训练一个偏置

**2026-12-17 · [第一版 demo.py](https://github.com/cauchy710/mini-autograd-lab/blob/f56a133397621094e5afcb19aeae123738fc09d1/demo.py) · [后来修改的输出说明](https://github.com/cauchy710/mini-autograd-lab/commit/87f35db044fce8a7c5218cb6df00ee3db178c9ee)**

### 2.1　两个样本为什么会竞争

给定两个观测点 $(1,2)$ 和 $(3,6)$，拟合模型 $\hat y=x+b$。斜率固定为 1，只有截距可以改变。

| 样本 | 预测值 | 残差 $r_i=\hat y_i-y_i$ | 单独拟合时希望得到的 $b$ |
|---|---|---|---|
| $(1,2)$ | $1+b$ | $b-1$ | $1$ |
| $(3,6)$ | $3+b$ | $b-3$ | $3$ |

最初我在笔记里把这种情况称为“竞争”。两个样本都想让自己的残差变成零，但同一个 $b$ 无法同时取 1 和 3。把平方损失展开就看得更清楚了。

$$
L(b)=\frac{(b-1)^2+(b-3)^2}{2}
=b^2-4b+5=(b-2)^2+1.
$$

最优点是 $b^*=2$。此时残差分别为 $1$ 和 $-1$，损失为 $1$。这个下界来自固定斜率的模型限制，无论多做多少次迭代都无法消掉。

### 2.2　把数学式逐行翻译成 NumPy

下段保留了初版脚本的顺序，省去了形状和类型的打印。`r` 存两个残差，`loss` 把它们归约成一个数。

```python
import numpy as np

x = np.array([1., 3.])
y = np.array([2., 6.])
b = 0.0
lr = 0.25

p = x + b
r = p - y
squared_error = r * r
loss = squared_error.mean()
grad = 2 * r.mean()

b = b - lr * grad
new_r = x + b - y
new_loss = (new_r * new_r).mean()

for n in range(5):
    grad = 2 * new_r.mean()
    b = b - lr * grad
    new_r = x + b - y
    new_loss = (new_r * new_r).mean()
```

为什么是 `2 * r.mean()`？先保留样本下标，对任意 $n$ 个样本求导。

$$
\frac{dL}{db}
=\frac{1}{n}\sum_{i=1}^{n}2r_i\frac{dr_i}{db}
=\frac{2}{n}\sum_{i=1}^{n}r_i,
\qquad \frac{dr_i}{db}=1.
$$

这里 $n=2$，所以在 $b=0$ 处，梯度恰好是 $(-1)+(-3)=-4$。按学习率 $1/4$ 更新一次，$b$ 变成 $1$，损失从 $5$ 降到 $2$。

当时需要解释的一个细节是，既然已经有了 `r`，为什么还要另外计算 `new_r`？第一次的 `r` 存着 $b=0$ 时的结果。给 `b` 重新赋值以后，已有数组不会跟着变化。若一直用旧残差，每一步都会加 1，第三次更新就会越过最优点。

### 2.3　循环写了五次，实际更新了六次

第一步在循环外单独演示，随后又执行了五次。用迭代公式可以直接核对每一行输出。

$$
b_{k+1}=b_k-\frac14(2b_k-4)=1+\frac12b_k,
\qquad b_k=2-2^{1-k},\qquad L(b_k)=1+4^{-k}.
$$

| 累计更新次数 $k$ | 当前参数 $b_k$ | 当前损失 $L(b_k)$ |
|---:|---:|---:|
| 0 | 0 | 5 |
| 1 | 1 | 2 |
| 2 | 1.5 | 1.25 |
| 3 | 1.75 | 1.0625 |
| 4 | 1.875 | 1.015625 |
| 5 | 1.9375 | 1.00390625 |
| 6 | 1.96875 | 1.0009765625 |

历史里有一个容易忽略的细节。第一版循环打印的是变量 `b`，旁边的文字却写成了“梯度”。到第三讲提交时，说明改成了“最新参数”。在第一步就能看出两者的区别，求出的梯度是 $-4$，更新后的参数是 $1$。

此时还有一行代码非常依赖具体题目。只要把模型或者损失函数换掉，`grad = 2 * r.mean()` 就可能失效。**能否让我只写前向表达式，由程序根据实际执行的运算求导？**

<a id="ch03"></a>

## 03　让结果记住输入

**2026-12-18 · [87f35db](https://github.com/cauchy710/mini-autograd-lab/commit/87f35db044fce8a7c5218cb6df00ee3db178c9ee) · [engine.py](https://github.com/cauchy710/mini-autograd-lab/blob/87f35db044fce8a7c5218cb6df00ee3db178c9ee/engine.py) · [engine_example.py](https://github.com/cauchy710/mini-autograd-lab/blob/87f35db044fce8a7c5218cb6df00ee3db178c9ee/engine_example.py)**

### 3.1　先手工构造三个对象

为了单独研究计算历史，我暂时放下数组，取 $a=2$，计算 $u=a\cdot a$ 和 $L=u+u$。这是笔记里第一张 Tensor 表。

| 对象 | `data` | `op` | `parents` |
|---|---:|---|---|
| `a` | 2 | 空字符串 | `()` |
| `u` | 4 | `"*"` | `(a, a)` |
| `L` | 8 | `"+"` | `(u, u)` |

```mermaid
flowchart LR
    A["a = 2"] -->|"左输入"| U["u = a × a = 4"]
    A -->|"右输入"| U
    U -->|"左输入"| L["L = u + u = 8"]
    U -->|"右输入"| L
```

图中只有三个对象，却有四个输入位置。箭头按前向计算方向画，`parents` 则允许从结果反查输入。我先用构造函数把整张表手工填出来。

```python
from engine import Tensor

a = Tensor(2.0)
u = Tensor(4.0, op="*", parents=(a, a))
L = Tensor(8.0, op="+", parents=(u, u))

assert L.parents[0] is L.parents[1]
assert L.parents[0].parents[0] is a
```

这里特别要看 `is`。两个独立的 `Tensor(2.0)` 可以数值相同，但如果分别出现在表达式里，就应该各自保留梯度。在这个例子里，两个输入位置确实都指向同一对象。

### 3.2　创建结果的同时记录来源

手填 `Tensor(4.0, ...)` 有一个缺陷。即使把 4 写成 5，构造函数也照样接受。既然知道结果来自乘法，最合适的记录位置就是执行乘法的那一刻。

下面是这一阶段的核心定义，去掉了当时放在文件末尾的演示语句。

```python
class Tensor:
    def __init__(self, data, op="", parents=()):
        self.data = data
        self.op = op
        self.parents = parents

    def __add__(self, other):
        return add(self, other)

    def __mul__(self, other):
        return mul(self, other)


def add(a, b):
    return Tensor(a.data + b.data, op="+", parents=(a, b))


def mul(a, b):
    return Tensor(a.data * b.data, op="*", parents=(a, b))
```

把 `u = mul(a, a)` 和 `L = add(u, u)` 连起来，程序便会自己生成刚才的表。这里 `parents` 存的是对象引用。如果把它改成 `(a.data, b.data)`，下一步就没有办法沿引用找到更早的节点。

### 3.3　既然有 add，为什么还写 `__add__`？

这是我当时反复问的问题。把下面三种写法放在一起，区别就比较容易看出来。

```python
from engine import Tensor, add, mul

a, b = Tensor(2.0), Tensor(3.0)
p = add(mul(a, b), b)
q = a.__mul__(b).__add__(b)
s = a * b + b

assert p.data == q.data == s.data == 9.0
assert s.parents[0].op == "*"
assert s.parents[1] is b
```

在这里，两个操作数都是本项目的 `Tensor`。执行 `a * b` 时，Python 通过 `__mul__` 找到乘法实现，后者把工作交给 `mul`。相加同理。三段表达式各自创建新节点，结构相同，结果对象彼此独立。

把 `mul` 放在类外是一种组织选择。将其逻辑全部写进 `__mul__` 同样可行。这里保留两个入口，是为了让数学运算的实现集中在普通函数里，同时允许用熟悉的中缀表达式组合它们。

当时为了解决跨文件引用，我把实例放到同一目录下的 `engine_example.py`，用 `from engine import Tensor, add, mul` 导入。这个快照里的 `engine.py` 自己也有顶层演示，所以导入时会先看到几组额外输出。后来的版本把这些演示移出了核心文件。

到这里，程序已经能回答“这个数从哪里来”。下一步才轮到“这个数改变一点，会使最终损失改变多少”。


<a id="ch04"></a>

## 04　从手算到 backward

**2026-12-21 至 12-23 · [手动累加](https://github.com/cauchy710/mini-autograd-lab/commit/42d11e38fca7bba62187878fe13812f971a807a0) → [局部规则](https://github.com/cauchy710/mini-autograd-lab/commit/4bcef4ea7e882a51d2b0d86086347f9241a4724b) → [自动调度](https://github.com/cauchy710/mini-autograd-lab/commit/4d8bbc3618031afe8343c5170772eb80ec1ba554)**

这一章里，我把同一件事写了三遍。第一次，公式和顺序都由我写。第二次，运算自己知道怎么求导，我仍要告诉它先算哪一步。第三次，只留下 `L.backward()`。

### 4.1　先把手算过程写成程序

[第一版带 grad 的 Tensor](https://github.com/cauchy710/mini-autograd-lab/blob/42d11e38fca7bba62187878fe13812f971a807a0/engine.py) 只多了一个成员 `self.grad = 0.0`。对于图中的标量节点 $v$，我希望反向传播结束后有

$$
\bar v := \frac{\partial L}{\partial v}=\texttt{v.grad}.
$$

上横线表示最终损失对该节点的导数。在传播过程中，`grad` 里的值可能只收到了一部分贡献。这个时间差会决定后面的程序结构。

#### 同一个对象占据两个输入位置

回到 $u=a\cdot a$，$L=u+u$。先把左右两个输入位置临时写成不同的符号。对 $f(s,t)=st$，有

$$
df=t\,ds+s\,dt.
$$

令 $s=t=a$，则 $ds=dt=da$，得到 $du=a\,da+a\,da$。同样，$dL=du+du$。两个位置虽然引用同一个对象，两个偏导项仍然都要保留。

在 [check.py](https://github.com/cauchy710/mini-autograd-lab/blob/42d11e38fca7bba62187878fe13812f971a807a0/check.py) 里，这个计算几乎就是逐行翻译。

```python
from engine import Tensor

a = Tensor(2.0)
u = a * a
L = u + u

L.grad = 1.0
u.grad += L.grad
u.grad += L.grad
a.grad += u.grad * a.data
a.grad += u.grad * a.data
```

| 执行完哪一步 | `L.grad` | `u.grad` | `a.grad` |
|---|---:|---:|---:|
| 令 $\partial L/\partial L=1$ | 1 | 0 | 0 |
| 加法的左输入 | 1 | 1 | 0 |
| 加法的右输入 | 1 | 2 | 0 |
| 乘法的左输入 | 1 | 2 | 4 |
| 乘法的右输入 | 1 | 2 | 8 |

独立地化简 $L=2a^2$，便有 $L'(2)=8$。这一步同时检查了加法与乘法中重复出现的输入。

#### 同一个对象出现在不同深度

[check2.py](https://github.com/cauchy710/mini-autograd-lab/blob/42d11e38fca7bba62187878fe13812f971a807a0/check2.py) 换了一种共享方式。取 $a=2,b=3$，令 $u=ab$，$L=u+a$。

```mermaid
flowchart LR
    A["a = 2"] --> U["u = ab = 6"]
    B["b = 3"] --> U
    U --> L["L = u + a = 8"]
    A --> L
```

先从 $L$ 回传，$a$ 直接得到 1，$u$ 也得到 1。再从 $u$ 回传，$a$ 还要得到 $1\cdot b=3$，$b$ 得到 $1\cdot a=2$。所以

$$
\bar a=\underbrace{1}_{\text{直接贡献}}+
\underbrace{\bar u\,b}_{\text{经由 }u}=4,
\qquad
\bar b=\bar u\,a=2.
$$

如果最后写成 `a.grad = u.grad * b.data`，先前那一份 1 就消失了。这解释了另一个容易忽略的情况，哪怕每个运算的左右输入都不同，仍然需要 `+=`。

### 4.2　每个运算只交出自己负责的那一份

我在笔记里给自己留了一条提醒。每一层只计算它对输入梯度的贡献，最终梯度要等各处的贡献到齐才能确定。

设 $z=f(x_1,\ldots,x_m)$，已知上游传回了 $\bar z$。微分公式给出

$$
\bar z\,dz=\sum_{j=1}^{m}
\bar z\,\frac{\partial f}{\partial x_j}\,dx_j.
$$

局部函数只需把第 $j$ 项的系数加给对应输入。若多个 $x_j$ 是同一个变量，它们的 $dx_j$ 相同，系数自然要合并。

| 前向运算 | 向第一个输入累加 | 向第二个输入累加 |
|---|---:|---:|
| $z=a+b$ | $\bar z$ | $\bar z$ |
| $z=ab$ | $\bar z\,b$ | $\bar z\,a$ |

这里遇到了一个编程问题。创建 `u = a * b` 的时候，最终的损失甚至可能还没有定义，当然也不知道 `u.grad`。但乘法规则已经确定，可以先把规则存起来。

#### 为什么在 mul 里面再定义一个函数

下面是 [4bcef4e 的乘法](https://github.com/cauchy710/mini-autograd-lab/blob/4bcef4ea7e882a51d2b0d86086347f9241a4724b/engine.py#L37) 的整理写法。

```python
def mul(a, b):
    result = Tensor(a.data * b.data, op="*", parents=(a, b))

    def _backward():
        a.grad += result.grad * b.data
        b.grad += result.grad * a.data

    result._backward = _backward
    return result
```

理解这里的闭包，只需追踪一次具体调用。

1. 求 `u = a * b` 时，本次调用创建了一个结果对象 `result`，变量 `u` 随后指向它。
2. 内层函数引用这次调用里的 `a`、`b` 和 `result`。即使外层函数已经返回，这些引用仍可通过内层函数访问。
3. `result._backward = _backward` 把函数本身保存在结果上。若右边加了括号，就会立即执行函数，再把返回值 `None` 存进去。
4. 等到 `u._backward()` 真正执行时，它读取此刻的 `result.grad`，把两份贡献交给输入。

先保存规则、后读取梯度，解决了时间上的矛盾。这里还有一个实现限制，闭包读取的是对象在反传时的 `data`。如果在前向和反向之间改了其中一个输入，乘法反传用到的数值也会改变。因此这两个阶段之间要保持输入不变。

对于直接构造的叶节点，没有更早的输入需要接收梯度。构造函数先给所有节点设置 `self._backward = lambda: None`，运算创建的结果再覆盖它。这样遍历时可以统一调用。

#### 测试通过了，为什么仍可能漏掉贡献

[check3.py](https://github.com/cauchy710/mini-autograd-lab/blob/4bcef4ea7e882a51d2b0d86086347f9241a4724b/check3.py) 把上一个例子改写成如下调用，依然由人指定顺序。

```python
from engine import Tensor

a, b = Tensor(2), Tensor(3)
u = b * a
L = u + a
L.grad = 1.0
L._backward()
u._backward()
print(a.grad, b.grad)  # 4.0 2.0
```

如果把最后两次函数调用颠倒，乘法执行时 `u.grad` 仍是 0。等加法把 1 送到 `u`，乘法已经执行完了。一次正确的局部运算，也可能因为调用太早而传出错误的值。

**复盘补测 · 两个字符的顺序**　对照快照还发现，这一版加法右输入的代码有一个很小的笔误。

```diff
-        b.grad =+ result.grad
+        b.grad += result.grad
```

[旧版第 32 行](https://github.com/cauchy710/mini-autograd-lab/blob/4bcef4ea7e882a51d2b0d86086347f9241a4724b/engine.py#L32) 中的 `=+` 被 Python 解释成 `b.grad = (+result.grad)`，它会直接覆盖。到[下一版第 62 行](https://github.com/cauchy710/mini-autograd-lab/blob/4d8bbc3618031afe8343c5170772eb80ec1ba554/engine.py#L62) 已改成了累加。

为什么 `check3.py` 没能暴露它？在 `L = u + a` 里，右输入 `a` 当时的梯度恰好是 0。把 1 赋给 0 和在 0 上加 1，结果相同。只要把加法改成 `L = u + u`，左输入已经给同一对象加过一次，右输入的覆盖就显现出来。

| 相同的手动调用顺序，取 $a=2,\ u=a^2,\ L=u+u$ | `u.grad` | `a.grad` |
|---|---:|---:|
| 复跑 `4bcef4e` | 1 | 4 |
| 复跑 `4d8bbc3` | 2 | 8 |

这两个很短的例子检测的是两件不同的事。`u+a` 检查跨层累加，`u+u` 检查同一次运算内部的重复输入。

### 4.3　一个节点什么时候才能执行反向传播

我在笔记里给出了判断反传顺序的条件。

> 每个节点在执行局部反向传播之前，必须已经收齐所有直接使用它的后续运算传回的梯度贡献。

用 [check5.py](https://github.com/cauchy710/mini-autograd-lab/blob/4d8bbc3618031afe8343c5170772eb80ec1ba554/check5.py) 里的图来检验这句话。设

$$
u=a^2,\qquad v=u^2,\qquad L=v+u.
$$

```mermaid
flowchart LR
    A["a"] -->|"平方"| U["u"]
    U -->|"平方"| V["v"]
    V --> L["L = v + u"]
    U -->|"直接相加"| L
```

图中把平方的两个输入位置合并成一个标注，实际乘法依然接收两个输入。$u$ 要等 $L$ 和 $v$ 两处都传完，才可以把自己的梯度交给 $a$。

规定前向依赖边从输入指向输出。若 $x\to y$，拓扑序中的位置必须满足 $\operatorname{pos}(x)<\operatorname{pos}(y)$。每次运算都创建新结果，依赖只连向已存在的对象，因此正常构造出的图是有向无环图。

实现时，代码恰好沿父引用从 $L$ 向输入递归。**递归进入节点的顺序、把节点加入列表的顺序、真正执行局部反传的顺序**，三者容易混淆。

| 动作 | 在这张图上的顺序 |
|---|---|
| 首次进入 `visit` | $L,v,u,a$ |
| 访问完输入才 `append` | $a,u,v,L$ |
| 倒过来执行 `_backward` | $L,v,u,a$ |

这张图上第一行和第三行恰好相同。若把最后一步换成 `L = u + v`，先递归进入的就会是 $u$，而反传仍然必须先处理 $v$。因此不能直接拿“第一次遇到节点的顺序”做反向传播。

[check5.py](https://github.com/cauchy710/mini-autograd-lab/blob/4d8bbc3618031afe8343c5170772eb80ec1ba554/check5.py) 当时专门取了 $a=3$，只打印列表中各节点的数值，输出依次为 $3,9,81,90$。这一小步先独立核对排序，再接入求导代码。

### 4.4　把顺序和局部规则放进同一个入口

下段是 [4d8bbc3 的标量版 backward](https://github.com/cauchy710/mini-autograd-lab/blob/4d8bbc3618031afe8343c5170772eb80ec1ba554/engine.py#L22-L49)，写在 `Tensor` 类内。

```python
def backward(self):
    seen = set()
    order = []

    def visit(t):
        if id(t) in seen:
            return
        seen.add(id(t))
        for parent in t.parents:
            visit(parent)
        order.append(t)

    visit(self)

    for t in order:
        t.grad = 0.0
    self.grad = 1.0

    for t in reversed(order):
        t._backward()
```

**为什么用 `id(t)`？** 程序要识别的是同一个对象。两个不同的参数即使数值相等，也各自占一个节点。共享对象只放入 `order` 一次，否则已经汇总好的梯度会被重复发出去。

**去重会丢掉 `u+u` 的一条边吗？** `seen` 只影响节点是否再次进入排序列表。`add(u, u)` 创建的局部函数仍然执行两次累加。这里要分清遍历中处理了几个对象，以及公式中用了几个输入位置。

**为什么逆拓扑序足够？** 对任意节点 $x$，所有直接使用它的运算结果 $y$ 都满足 $x\to y$，所以 $y$ 在逆序中先于 $x$。从末端损失开始归纳，每个 $y$ 执行时已经拿到完整的 $\bar y$，并将对应贡献加给 $x$。等执行到 $x$，所有直接来源都已处理。只需执行一次它的局部函数，就可以把完整的 $\bar x$ 继续向前传递。

### 4.5　用三个算例检查整张图

[checks.py](https://github.com/cauchy710/mini-autograd-lab/blob/4d8bbc3618031afe8343c5170772eb80ec1ba554/checks.py) 中第二个算例把 $a$ 改为 2，此时 $u=4,v=16,L=20$。用一张表追踪同一个 `u.grad` 怎样从 0 变成 9。

| 执行动作 | $\bar L$ | $\bar v$ | $\bar u$ | $\bar a$ |
|---|---:|---:|---:|---:|
| 清零后给损失设置初值 | 1 | 0 | 0 | 0 |
| $L=v+u$ 回传 | 1 | 1 | 1 | 0 |
| $v=u\cdot u$ 回传 | 1 | 1 | $1+4+4=9$ | 0 |
| $u=a\cdot a$ 回传 | 1 | 1 | 9 | $9\cdot2+9\cdot2=36$ |

从解析式 $L=a^4+a^2$ 求导也得到 $4a^3+2a=36$。如果只收到第一份贡献就让 $u$ 回传，得到的将是 $4$。

```python
from engine import Tensor

a = Tensor(2.0)
u = a * a
v = u * u
L = v + u

L.backward()
assert (L.data, v.grad, u.grad, a.grad) == (20.0, 1.0, 9.0, 36.0)

L.backward()
assert (u.grad, a.grad) == (9.0, 36.0)
```

第二次调用的结果仍然是 36。本项目明确约定，每次进入 `backward()` 都先把当前损失可达的节点清零。同一遍反传中要累加不同路径的贡献，两遍独立反传之间则重新开始。

最后一个例子还同时复用了两个变量。取 $a=2,b=3,u=ab,v=u+a,L=uv$，则

$$
\bar v=u=6,\qquad
\bar u=v+\bar v=8+6=14,
$$

$$
\bar a=\bar v+b\bar u=6+42=48,\qquad
\bar b=a\bar u=28.
$$

原脚本断言了损失、$\bar v$ 和 $\bar u$，并打印了 $\bar a$。整理时补测了两个叶节点的梯度，结果分别为 48 和 28。至此，程序第一次可以仅凭前向表达式和一次 `L.backward()` 完成整张标量图的求导。


<a id="ch05"></a>

## 05　从标量到数组

**2026-12-23 至 12-28 · [第一次张量化](https://github.com/cauchy710/mini-autograd-lab/commit/26da15da0e2fc1663431b200d52cde174e8fdba2) → [归约算子](https://github.com/cauchy710/mini-autograd-lab/commit/abb83842a5449ac0d0ccfbc4f5acabc6b9de8fb3) → [tanh 与广播](https://github.com/cauchy710/mini-autograd-lab/commit/adbb33725e0786d2e52b242bdac547ed9efee663)**

标量引擎已经能处理 `a * a`，但第 02 章的 `x + b` 仍有个问题。两个样本加上同一个偏置，得到两个预测值。假如每个预测值都能传回一个梯度，那么只存了一份的偏置该接收什么形状的结果？

这一章保留原来的图遍历。变化集中在数值的表示方式和各个算子的局部反传。

### 5.1　打印出来都是 0.0，断言却失败了

[check6.py 初版](https://github.com/cauchy710/mini-autograd-lab/blob/26da15da0e2fc1663431b200d52cde174e8fdba2/check6.py) 中，最先出错的是下面这个检查。

```python
assert isinstance(t.grad, np.ndarray)
```

当时最让人困惑的是，终端打印的数值看上去完全正常。

```text
data:
2.0
grad:
0.0
shape: ()
dtype: float64
```

这里的 `shape` 和 `dtype` 打印的是 `t.data` 的属性。它们没有说明 `t.grad` 的类型。查看 [26da15d 的构造函数](https://github.com/cauchy710/mini-autograd-lab/blob/26da15da0e2fc1663431b200d52cde174e8fdba2/engine.py#L5-L12) 就能定位问题。`data` 已经换成了 NumPy 数组，`grad` 仍然沿用标量时期的 Python 浮点数 `0.0`。虽然 `backward()` 里的清零操作已经改过，测试在刚创建对象时就检查了它。

| 构造输入 | 数组形状 | 维数 | 元素个数 |
|---|---|---:|---:|
| `2.0` | `()` | 0 | 1 |
| `[2.0]` | `(1,)` | 1 | 1 |
| `[[2.0]]` | `(1, 1)` | 2 | 1 |

三个输入都只含一个数。若梯度也只检查元素个数，就无法区分这三种情况。于是我给张量规定了两个条件。

- `data` 是双精度数组，初始梯度用 `np.zeros_like(self.data)` 创建。
- 每次反传完成后，所有可达节点都要满足 `t.grad.shape == t.data.shape`。

[修正后的初始化](https://github.com/cauchy710/mini-autograd-lab/blob/abb83842a5449ac0d0ccfbc4f5acabc6b9de8fb3/engine.py#L4-L14) 如下。

```python
def __init__(self, data, op="", parents=()):
    self.data = np.asarray(data, dtype=np.float64)
    self.op = op
    self.parents = parents
    self.grad = np.zeros_like(self.data)
    self._backward = lambda: None
```

`backward` 里的三个细节也要一起改。入口要求 `self.data.shape == ()`，清零改成 `t.grad = np.zeros_like(t.data)`，损失处的初值改成 `self.grad = np.ones_like(self.data)`。

这里限制的是**输出为标量**。函数可以有多个输入，每个输入也可以是多维数组。对数组 $X$ 和标量损失 $L$，本项目按每个位置的偏导定义梯度，即

$$
(\nabla_X L)_{ij}=\frac{\partial L}{\partial X_{ij}},
\qquad
dL=\sum_{i,j}(\nabla_X L)_{ij}\,dX_{ij}.
$$

因此 $\nabla_X L$ 与 $X$ 同形。这个定义可以直接推广到任意维数。

### 5.2　sum 和 mean 怎样把标量梯度送回数组

设 $X$ 有 $N>0$ 个元素，先把元素用一个下标列出来。令 $s=\sum_i x_i$，$m=s/N$。微分为

$$
ds=\sum_i dx_i,\qquad dm=\frac1N\sum_i dx_i.
$$

如果从后续运算收到的上游梯度是 $g$，则 `sum` 给每个位置贡献 $g$，`mean` 给每个位置贡献 $g/N$。这也说明为什么代码里要读 `x.data.size`。对于二行三列的数组，均值的分母应该是 6。

```python
def tensor_sum(x):
    result = Tensor(x.data.sum(), op="sum", parents=(x,))

    def _backward():
        x.grad += result.grad * np.ones_like(x.data)

    result._backward = _backward
    return result


def tensor_mean(x):
    result = Tensor(x.data.mean(), op="mean", parents=(x,))
    N = x.data.size

    def _backward():
        x.grad += result.grad * np.ones_like(x.data) / N

    result._backward = _backward
    return result
```

对应的 `Tensor.sum(self)` 返回 `tensor_sum(self)`，`Tensor.mean(self)` 返回 `tensor_mean(self)`。这里的 `(x,)` 是只有一个元素的元组。漏掉逗号，`(x)` 就只是 `x` 本身，拓扑遍历时无法按预期枚举输入。

#### 一次 NoneType 错误

当时运行 `L = x.sum()`，接着调用 `L.backward()`，遇到了下面的报错。

```text
AttributeError: 'NoneType' object has no attribute 'backward'
```

最先需要检查的是上一行得到了什么。Python 函数执行到底如果没有返回语句，会隐式返回 `None`。当时的 `tensor_sum` 恰好漏掉了末尾的返回，修正后还在[这行源码](https://github.com/cauchy710/mini-autograd-lab/blob/abb83842a5449ac0d0ccfbc4f5acabc6b9de8fb3/engine.py#L109)旁留下了“漏写”的注释。

有两行相邻的代码要分别理解。

| 漏掉的语句 | 会看到什么 |
|---|---|
| `return result` | 外面拿到 `None`，调用 `backward` 时立刻报错 |
| `result._backward = _backward` | 外面拿到正常的 Tensor，但它仍使用空函数，梯度无法通过这一层 |

后者更隐蔽。即使前向值完全正确，输入端的梯度也可能是零。

#### 用一个复合函数同时检查三条规则

[check7.py](https://github.com/cauchy710/mini-autograd-lab/blob/abb83842a5449ac0d0ccfbc4f5acabc6b9de8fb3/check7.py) 先检查 `x.sum()`，再检查 `(x * x).mean()`。令

$$
X=\begin{pmatrix}1&2\\3&4\end{pmatrix},
\qquad
L=\frac14\sum_{i,j}X_{ij}^2=\frac{30}{4}=7.5.
$$

第一步，均值给四个平方项各分配 $1/4$。第二步，乘法的两个输入都是 $X$，各贡献 $X/4$。因此

$$
\nabla_X L=\frac X4+\frac X4
=\begin{pmatrix}0.5&1\\1.5&2\end{pmatrix}.
$$

这个例子同时覆盖了均值缩放、逐元素乘法和重复输入。复跑得到的矩阵与手算相同。

### 5.3　tanh 的反向传播能直接使用前向结果

[这一版的 tanh](https://github.com/cauchy710/mini-autograd-lab/blob/adbb33725e0786d2e52b242bdac547ed9efee663/engine.py#L131-L143) 逐元素作用。对单个实数 $x$，有

$$
z=\tanh x=\frac{\sinh x}{\cosh x},\qquad
\frac{dz}{dx}=\frac{\cosh^2x-\sinh^2x}{\cosh^2x}=1-z^2.
$$

于是若 $Z=\tanh X$，每个 $Z_{ij}$ 只依赖于同一位置的 $X_{ij}$。记逐元素乘法为 $\odot$，有

$$
\bar X\mathrel{+}=\bar Z\odot(1-Z\odot Z).
$$

结果已经保存在 `result.data` 中，反向时可以直接读取。

```python
def tensor_tanh(x):
    result = Tensor(np.tanh(x.data), op="tanh", parents=(x,))

    def _backward():
        x.grad += result.grad * (1 - result.data ** 2)

    result._backward = _backward
    return result
```

[check8.py](https://github.com/cauchy710/mini-autograd-lab/blob/adbb33725e0786d2e52b242bdac547ed9efee663/check8.py) 取了四个点，把激活和均值接在一起。

```python
import numpy as np
from engine import Tensor

x = Tensor([[-1., 0.], [1., 2.]])
L = x.tanh().mean()
L.backward()
expected = (1 - np.tanh(x.data) ** 2) / x.data.size
np.testing.assert_allclose(x.grad, expected)
```

实际得到

$$
\bar X\approx
\begin{pmatrix}
0.10499359 & 0.25\\
0.10499359 & 0.01766271
\end{pmatrix}.
$$

有两个位置很容易心算。零点的导数是 1，取四个元素的平均后应为 $0.25$。另两个互为相反数的输入 $-1$ 和 $1$ 应给出相同梯度，因为 $1-\tanh^2x$ 是偶函数。这个检查核对的是解析公式和组合过程。

### 5.4　广播的反向传播与 sum_to

第五讲最费时间的地方，是把一句已经理解的数学结论翻译成两段数组操作。用线性回归的语言说，多个样本共用一个 $b$，因此它们对 $b$ 的贡献应该相加。我当时不明白的是，既然只要相加，为什么还要先写一个 `while`，再写一个 `for`？

#### 先把两个样本完整算一遍

把第 02 章的数据改为列向量。令

$$
X=\begin{pmatrix}1\\3\end{pmatrix},\qquad
Y=\begin{pmatrix}2\\6\end{pmatrix},\qquad
B=\begin{pmatrix}0\end{pmatrix}.
$$

这里 $B$ 是一个 $1\times1$ 数组，唯一元素记作 $b$。前向时 `X + B` 的形状为 `(2, 1)`。写成分量就是 $p_1=x_1+b$ 和 $p_2=x_2+b$。只存了一份 $b$，两个位置都用到了它。

| 前向计算 | 前向数值 | 从损失回传到该量的梯度 |
|---|---|---|
| $P=X+B$ | $(1,3)^{\mathsf{T}}$ | $(-1,-3)^{\mathsf{T}}$ |
| $R=P-Y$ | $(-1,-3)^{\mathsf{T}}$ | $(-1,-3)^{\mathsf{T}}$ |
| $Q=R\odot R$ | $(1,9)^{\mathsf{T}}$ | $(1/2,1/2)^{\mathsf{T}}$ |
| $L=\operatorname{mean}(Q)$ | $5$ | $1$ |

从表的最下面往上读。`mean` 先给出两个 $1/2$。每个残差又在乘法里用了两次，因此 $\bar R=R$。对 $P$ 加上常量 $-Y$，回到 $P$ 的梯度保持不变。

最后到达 `P = X + B`。写出微分，能直接读出两个父节点应当收到什么。

$$
\begin{aligned}
dL
&=\bar p_1(dx_1+db)+\bar p_2(dx_2+db)\\
&=\bar p_1\,dx_1+\bar p_2\,dx_2+(\bar p_1+\bar p_2)\,db.
\end{aligned}
$$

两个 $dx_i$ 可以独立变化，$db$ 却只有一份。所以

$$
\bar X=\begin{pmatrix}-1\\-3\end{pmatrix},\qquad
\bar B=\begin{pmatrix}-4\end{pmatrix}.
$$

在 [5.2 的加法](https://github.com/cauchy710/mini-autograd-lab/blob/abb83842a5449ac0d0ccfbc4f5acabc6b9de8fb3/engine.py#L67-L74) 中，两个输入都直接执行 `grad += result.grad`。对 $X$ 成立，对 $B$ 则试图把 `(2, 1)` 的结果原地写进 `(1, 1)`。复跑这一版会出现 `non-broadcastable output operand` 错误。哪怕允许改变梯度形状，也仍然得不到上式中那个唯一的系数 $-4$。

#### 一次广播对应一个线性映射

把偏置复制到两个位置的过程记作

$$
E:\mathbb R\to\mathbb R^2,\qquad E(b)=(b,b).
$$

对任意上游梯度 $g=(g_1,g_2)$ 和偏置扰动 $h$，都有

$$
\langle g,E(h)\rangle=g_1h+g_2h=(g_1+g_2)h.
$$

于是 $E$ 的伴随映射是 $E^*(g)=g_1+g_2$。这就是反向求和的数学依据。若有更多轴，做法仍然一样，把所有依赖同一个原始元素的输出位置分为一组，将组内梯度求和。

这也解释了为什么不能在这里再平均一次。平均损失的 $1/2$ 早已由 `mean` 的反向函数处理过，再除以 2 会把 $-4$ 错算成 $-2$。

#### 同一份梯度，为什么会有三种写法

设上游梯度 `g = np.array([[-1.], [-3.]])`。以下三种形状的偏置在前向时都能加到 `(2, 1)` 上。它们期望得到的数值都为 $-4$，返回形状却不同。

| 偏置原形状 | 反向求和 | 结果形状 |
|---|---|---|
| `()` | `g.sum(axis=0).sum(axis=0)` | `()` |
| `(1,)` | `g.sum(axis=0)` | `(1,)` |
| `(1, 1)` | `g.sum(axis=0, keepdims=True)` | `(1, 1)` |

NumPy 的广播从最右边开始对齐形状。对齐过程中，输入可能缺少左侧的轴，也可能原本就有一条长度为 1 的轴。前者反向时需要让轴消失，后者需要保留该轴的位置，长度恢复为 1。这就是两段代码各自的任务。

```python
def sum_to(g, shape):
    while g.ndim > len(shape):
        g = g.sum(axis=0)

    for axis, size in enumerate(shape):
        if size == 1 and g.shape[axis] != 1:
            g = g.sum(axis=axis, keepdims=True)
    return g
```

这里的 `shape` 是**当前输入在广播前的形状**。这段函数用于已知合法的广播关系，调用者先把梯度算到输出的形状，再告诉它该还原到哪里。[实际代码](https://github.com/cauchy710/mini-autograd-lab/blob/adbb33725e0786d2e52b242bdac547ed9efee663/engine.py#L147-L157) 没有实现任意形状之间的转换。

#### 复盘补测 · 一个同时经历两段循环的例子

取 `g = np.arange(1., 13.).reshape(2, 2, 3)`，目标形状为 `(1, 3)`。可以把 `g` 看成两张表，每张两行三列。

$$
g_0=\begin{pmatrix}1&2&3\\4&5&6\end{pmatrix},
\qquad
g_1=\begin{pmatrix}7&8&9\\10&11&12\end{pmatrix}.
$$

**第一步，删掉原来没有的轴。** 当前有 3 个轴，目标只有 2 个轴。沿第 0 轴求和，将两张表对应的位置相加。

$$
g_0+g_1=
\begin{pmatrix}8&10&12\\14&16&18\end{pmatrix},
\qquad (2,2,3)\longrightarrow(2,3).
$$

现在维数相等，`while` 停止。如果缺了两条轴，第一次求和后下一条多出来的轴又会排到最左端，所以循环里始终使用 `axis=0`。

**第二步，保留原本就有的轴。** 当前形状 `(2, 3)`，目标 `(1, 3)`。第 0 轴原长为 1，需要把两行合并为一行。第 1 轴的三个位置对应不同参数，不应混合。

$$
\begin{pmatrix}8+14&10+16&12+18\end{pmatrix}
=\begin{pmatrix}22&26&30\end{pmatrix},
\qquad (2,3)\longrightarrow(1,3).
$$

若漏掉 `keepdims=True`，这一行会变成 `(3,)`，后续轴的编号也会变化。用第一列独立检查，$1+4+7+10=22$，正好是四个位置对第一个参数的总贡献。

```python
import numpy as np
from engine import sum_to

g = np.arange(1., 13.).reshape(2, 2, 3)
out = sum_to(g, (1, 3))
assert out.shape == (1, 3)
np.testing.assert_array_equal(out, [[22., 26., 30.]])
```

#### 把 sum_to 放回加法与乘法

对于加法，先把上游梯度看作每个输出位置的贡献。对于乘法，还要先乘另一个输入在该位置的值。两种运算最后都分别恢复两个输入的原始形状。

下面是 [add 和 mul 的最新改动](https://github.com/cauchy710/mini-autograd-lab/blob/adbb33725e0786d2e52b242bdac547ed9efee663/engine.py#L64-L98) 中各自的局部函数，分别放在对应运算内部。

```python
# add(a, b) 内部
def _backward():
    a.grad += sum_to(result.grad, a.data.shape)
    b.grad += sum_to(result.grad, b.data.shape)
```

```python
# mul(a, b) 内部
def _backward():
    a.grad += sum_to(result.grad * b.data, a.data.shape)
    b.grad += sum_to(result.grad * a.data, b.data.shape)
```

复盘时又用乘法做了一次检查。设 $x=(2,5)^{\mathsf{T}}$，两个位置都乘同一个 $b=3$，损失为两项之和。对 $b$ 的梯度应为 $1\cdot2+1\cdot5=7$。两个位置的局部乘数不同，所以必须先在各自位置相乘，再把结果加回来。

#### 回到仓库第一页的那个问题

**复盘补测 · 单次前向与反向**　在 [adbb337](https://github.com/cauchy710/mini-autograd-lab/tree/adbb33725e0786d2e52b242bdac547ed9efee663) 的 `engine.py` 同级目录运行下面的例子。当前引擎只定义了 Tensor 之间的加法和乘法，所以先在 NumPy 中取负目标，再包装成 Tensor。整段代码没有直接写出偏置梯度公式。

```python
import numpy as np
from engine import Tensor

x = Tensor([[1.], [3.]])
y = np.array([[2.], [6.]])
b = Tensor([[0.]])

p = x + b
r = p + Tensor(-y)
loss = (r * r).mean()
loss.backward()

assert loss.data.shape == ()
assert b.grad.shape == b.data.shape == (1, 1)
np.testing.assert_allclose(loss.data, 5.0)
np.testing.assert_allclose(p.grad, [[-1.], [-3.]])
np.testing.assert_allclose(b.grad, [[-4.]])
print(loss.data, b.grad, b.grad.shape)
```

实际输出为 `5.0 [[-4.]] (1, 1)`。这里还要留意目标的形状。若把 `y` 写成 `(2,)`，它与列向量 `(2, 1)` 相减后会得到 `(2, 2)`。程序仍可以求平均和反向传播，但每个预测已经和两个目标分别做了比较。

到这里，最初的公式 `2 * r.mean()` 可以拆开去看了。`mean` 提供 $1/2$，`r * r` 的两个输入位置提供因子 2，偏置的广播将两个样本的贡献加回唯一的 $b$。前两步决定每个位置该传多少，最后一步决定这些贡献应该归到哪个参数上。

**至此停在第五讲 5.4 节。** 这一版完成了从标量损失到张量输入的一次求导。第 02 章的六步迭代使用的是手算梯度，这里的自动微分示例只执行一次反传，尚未用引擎更新参数。


---

<a id="replay"></a>

## 附录 A　历史版本与复现索引

正文围绕设计问题组织，下表按实际提交排列。点击短提交号查看该次改动，点击文件名查看当时的完整文件。日期按北京时间记录，省略只合并 README 的提交。

| 日期 | 提交 | 该阶段的实验 | 核对点 |
|---|---|---|---|
| 12-17 | [9b682b5](https://github.com/cauchy710/mini-autograd-lab/commit/9b682b5dda11c93ab64a9dc5ebd326f5b53aefcf) | [README.md](https://github.com/cauchy710/mini-autograd-lab/blob/9b682b5dda11c93ab64a9dc5ebd326f5b53aefcf/README.md) | 提出共享偏置问题 |
| 12-17 | [f56a133](https://github.com/cauchy710/mini-autograd-lab/commit/f56a133397621094e5afcb19aeae123738fc09d1) | [demo.py](https://github.com/cauchy710/mini-autograd-lab/blob/f56a133397621094e5afcb19aeae123738fc09d1/demo.py) | 循环外 1 步，循环内 5 步 |
| 12-18 | [87f35db](https://github.com/cauchy710/mini-autograd-lab/commit/87f35db044fce8a7c5218cb6df00ee3db178c9ee) | [engine_example.py](https://github.com/cauchy710/mini-autograd-lab/blob/87f35db044fce8a7c5218cb6df00ee3db178c9ee/engine_example.py) | 两个父引用指向同一对象 |
| 12-21 | [42d11e3](https://github.com/cauchy710/mini-autograd-lab/commit/42d11e38fca7bba62187878fe13812f971a807a0) | [check.py](https://github.com/cauchy710/mini-autograd-lab/blob/42d11e38fca7bba62187878fe13812f971a807a0/check.py)、[check2.py](https://github.com/cauchy710/mini-autograd-lab/blob/42d11e38fca7bba62187878fe13812f971a807a0/check2.py) | 重复输入与跨层共享 |
| 12-22 | [4bcef4e](https://github.com/cauchy710/mini-autograd-lab/commit/4bcef4ea7e882a51d2b0d86086347f9241a4724b) | [check3.py](https://github.com/cauchy710/mini-autograd-lab/blob/4bcef4ea7e882a51d2b0d86086347f9241a4724b/check3.py) | 手动调用局部反传，注意右输入的覆盖问题 |
| 12-23 | [4d8bbc3](https://github.com/cauchy710/mini-autograd-lab/commit/4d8bbc3618031afe8343c5170772eb80ec1ba554) | [check5.py](https://github.com/cauchy710/mini-autograd-lab/blob/4d8bbc3618031afe8343c5170772eb80ec1ba554/check5.py)、[checks.py](https://github.com/cauchy710/mini-autograd-lab/blob/4d8bbc3618031afe8343c5170772eb80ec1ba554/checks.py) | 排序、共享节点、重复反传 |
| 12-23 | [26da15d](https://github.com/cauchy710/mini-autograd-lab/commit/26da15da0e2fc1663431b200d52cde174e8fdba2) | [check6.py](https://github.com/cauchy710/mini-autograd-lab/blob/26da15da0e2fc1663431b200d52cde174e8fdba2/check6.py) | 能复现梯度类型断言失败 |
| 12-23 | [abb8384](https://github.com/cauchy710/mini-autograd-lab/commit/abb83842a5449ac0d0ccfbc4f5acabc6b9de8fb3) | [check6.py](https://github.com/cauchy710/mini-autograd-lab/blob/abb83842a5449ac0d0ccfbc4f5acabc6b9de8fb3/check6.py)、[check7.py](https://github.com/cauchy710/mini-autograd-lab/blob/abb83842a5449ac0d0ccfbc4f5acabc6b9de8fb3/check7.py) | 类型已修正，平方均值为 7.5 |
| 12-28 | [adbb337](https://github.com/cauchy710/mini-autograd-lab/commit/adbb33725e0786d2e52b242bdac547ed9efee663) | [check8.py](https://github.com/cauchy710/mini-autograd-lab/blob/adbb33725e0786d2e52b242bdac547ed9efee663/check8.py)、[engine.py](https://github.com/cauchy710/mini-autograd-lab/blob/adbb33725e0786d2e52b242bdac547ed9efee663/engine.py) | 激活函数、加法和乘法的广播反传 |

两个标为“5.2讲结束”的提交内容不同。只看提交说明，容易漏掉 `grad` 从浮点数改成同形数组的过程。这里保留两个版本，便于对照。

### 在仓库里复跑 5.4 版本

使用 Python 3 和 NumPy，无需课程数据。已有仓库时，在仓库根目录选择一个尚不存在的相邻目录创建独立工作树，再运行以下脚本。

```powershell
git worktree add --detach ../mini-autograd-54 adbb337
python ../mini-autograd-54/checks.py
python ../mini-autograd-54/check6.py
python ../mini-autograd-54/check7.py
python ../mini-autograd-54/check8.py
```

这四个脚本在 5.4 版本上复跑通过。`check8.py` 主要检查 `tanh`，广播还应对照 5.4 节末尾的单次反传例子。

**版本兼容性**　 `check3.py` 是第四讲的手动调用实验。它自己设置 `L.grad = 1.0`，绕过了新版 `backward()` 对梯度数组的初始化。直接配合 `adbb337` 运行时，`sum_to` 会在读取 `g.ndim` 时收到 Python 浮点数。重现当时的实验请用 `4bcef4e`。若要在数组版上演示同一顺序，可引入 NumPy，并将该行写成 `L.grad = np.ones_like(L.data)`。

## 附录 B　可独立运行的 5.4 版引擎

没有仓库访问权限时，可把下方第一段保存为 `engine.py`，第二段保存为同一目录下的 `verify_54.py`，在装有 NumPy 的环境中执行 `python verify_54.py`。这两个文件只用来复现本篇的结果。

<details>
<summary>展开 engine.py · 来自 adbb337，保留原有实现，整理格式并省去注释</summary>

```python
import numpy as np


class Tensor:
    def __init__(self, data, op='', parents=()):
        self.data = np.asarray(data, dtype=np.float64)
        self.op = op
        self.parents = parents
        self.grad = np.zeros_like(self.data)
        self._backward = lambda: None

    def __add__(self, other):
        return add(self, other)

    def __mul__(self, other):
        return mul(self, other)

    def sum(self):
        return tensor_sum(self)

    def mean(self):
        return tensor_mean(self)

    def tanh(self):
        return tensor_tanh(self)

    def backward(self):
        if self.data.shape != ():
            raise ValueError('backward requires a scalar output')
        seen = set()
        order = []

        def visit(t):
            if id(t) in seen:
                return
            seen.add(id(t))
            for parent in t.parents:
                visit(parent)
            order.append(t)

        visit(self)
        for t in order:
            t.grad = np.zeros_like(t.data)
        self.grad = np.ones_like(self.data)
        for t in reversed(order):
            t._backward()


def add(a, b):
    data = a.data + b.data
    result = Tensor(data, op='+', parents=(a, b))

    def _backward():
        a.grad += sum_to(result.grad, a.data.shape)
        b.grad += sum_to(result.grad, b.data.shape)
        pass

    result._backward = _backward
    return result


def mul(a, b):
    data = a.data * b.data
    result = Tensor(data, op='*', parents=(a, b))

    def _backward():
        a.grad += sum_to(result.grad * b.data, a.data.shape)
        b.grad += sum_to(result.grad * a.data, b.data.shape)

    result._backward = _backward
    return result


def tensor_sum(x):
    data = x.data.sum()
    result = Tensor(data, op='sum', parents=(x,))

    def _backward():
        x.grad += result.grad * np.ones_like(x.data)

    result._backward = _backward
    return result


def tensor_mean(x):
    data = x.data.mean()
    result = Tensor(data, op='mean', parents=(x,))
    N = x.data.size

    def _backward():
        x.grad += result.grad * np.ones_like(x.data) / N

    result._backward = _backward
    return result


def tensor_tanh(x):
    data = np.tanh(x.data)
    result = Tensor(data, op='tanh', parents=(x,))

    def _backward():
        x.grad += result.grad * (1 - result.data ** 2)

    result._backward = _backward
    return result


def sum_to(g, shape):
    while g.ndim > len(shape):
        g = g.sum(axis=0)
    for axis, size in enumerate(shape):
        if size == 1 and g.shape[axis] != 1:
            g = g.sum(axis=axis, keepdims=True)
    return g
```

</details>

<details>
<summary>展开 verify_54.py · 复盘补测，独立于仓库原有脚本</summary>

```python
import numpy as np
from engine import Tensor, sum_to

# 同一节点的两条边，以及重复反传
a = Tensor(2.)
u = a * a
L = u + u
L.backward()
assert (u.grad, a.grad) == (2., 8.)
L = u * u + u
for _ in range(2):
    L.backward()
    assert (u.grad, a.grad) == (9., 36.)

# 两个叶节点的梯度
a, b = Tensor(2.), Tensor(3.)
u = a * b
v = u + a
L = u * v
L.backward()
assert (a.grad, b.grad) == (48., 28.)

# 全元素归约与 tanh
x = Tensor([[1., 2.], [3., 4.]])
x.sum().backward()
np.testing.assert_array_equal(x.grad, np.ones_like(x.data))
L = (x * x).mean()
L.backward()
np.testing.assert_allclose(L.data, 7.5)
np.testing.assert_allclose(x.grad, [[0.5, 1.], [1.5, 2.]])
z = Tensor([[-1., 0.], [1., 2.]])
z.tanh().mean().backward()
np.testing.assert_allclose(z.grad, 1 / (4 * np.cosh(z.data) ** 2))

# 相同的值，三种偏置形状
for shape in [(), (1,), (1, 1)]:
    x = Tensor([[1.], [3.]])
    b = Tensor(np.zeros(shape))
    r = x + b + Tensor([[-2.], [-6.]])
    L = (r * r).mean()
    L.backward()
    assert L.data.shape == () and L.data == 5.
    assert b.grad.shape == shape
    np.testing.assert_allclose(b.grad, np.full(shape, -4.))
    np.testing.assert_allclose(x.grad, [[-1.], [-3.]])

# 两种轴同时出现
g = np.arange(1., 13.).reshape(2, 2, 3)
np.testing.assert_array_equal(sum_to(g, (1, 3)), [[22., 26., 30.]])

# 广播乘法的两端
x, b = Tensor([[2.], [5.]]), Tensor([[3.]])
(x * b).sum().backward()
np.testing.assert_array_equal(x.grad, [[3.], [3.]])
np.testing.assert_array_equal(b.grad, [[7.]])
print("MiniAutograd 5.4 checks passed")
```

</details>

### 实现范围与参考

- 当前算子包括两个 Tensor 之间的广播加法和逐元素乘法、全元素 `sum` 与 `mean`、逐元素 `tanh`。输入为实数，数据统一使用 `float64`，从标量输出开始反传。
- 节点只保存一阶反传所需的信息。没有实现任意轴归约、通用运算符转换、高阶导数或自动检测原地修改。`sum_to` 只在形状满足广播关系时使用。
- 第 04 章参考了 Andrej Karpathy 的 [micrograd 引擎](https://github.com/karpathy/micrograd/blob/master/micrograd/engine.py) 中保存局部函数和逆序遍历的思路。本项目用 `parents` 元组保留输入位置，另用 `seen` 管理遍历，并在每次反传前清零。数组部分可对照原学习计划列出的 [MiniTorch 广播图解](https://minitorch.github.io/module2/broadcasting/)。
- 项目依据为《Python 科学计算》选题 08《手写可微张量与两层网络》。本篇记录引擎开发至 5.4 节，数值均来自文中的小算例。

[返回目录](#contents)


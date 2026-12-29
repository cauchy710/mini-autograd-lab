>本文档针对实现的代码进行完整的推导，讲解，目标是让读者可以通过本文档学会代码逻辑。

# 项目说明

本项目的上级项目是 [karpathy/micrograd: A tiny scalar-valued autograd engine and a neural net library on top of it with PyTorch-like API](https://github.com/karpathy/micrograd)

整个项目最重要的部分是 [`engine.py`](engine.py) 。它是实现反向传播功能和存储计算图的引擎。

本项目是和AI辅助完成，具体的使用情况见 [GPT 辅助实现](GPT辅助实现.md)

本篇笔记由本人完成。目的是形成一篇讲解教程，同时帮助本人回忆实现过程，并加深对于项目逻辑的理解。

# engine

六种基本运算
--

在本项目中，我们实现了六种基本运算。

| 运算    | 数学表达式               | 对应函数          |
| ----- | ------------------- | ------------- |
| 加法    | $A+B$               | `add`         |
| 逐元素乘法 | $A\odot B$          | `mul`         |
| 矩阵乘法  | $AB$                | `matmul`      |
| 求和    | $\sum_i x_i$        | `tensor_sum`  |
| 平均    | $\frac1N\sum_i x_i$ | `tensor_mean` |
| 双曲正切  | $\tanh(x)$          | `tensor_tanh` |

这六种运算足以构建要求的基础神经网络。

Tensor
--

使用过Pytorch 或者进行神经网络训练的朋友都知道，梯度法更新梯度最重要的实现部分是反向传播，而要实现反向传播，需要神经网络内部记住计算图。因而需要保存必要的信息。

具体来说，我们设计了 `Tensor` 数据类，它不仅保存数据，而且保存以下信息。

| 属性          | 含义            | 数学意义         |
| ----------- | ------------- | ------------ |
| `data`      | 当前节点的数值       | $x$          |
| `grad`      | 最终损失关于当前节点的梯度 | $\nabla_x L$ |
| `op`        | 产生当前节点的运算     | 运算类型         |
| `parents`   | 产生当前节点的输入节点   | 函数依赖关系       |
| `_backward` | 当前运算的局部反向传播规则 | 链式法则的局部实现    |

具体代码如下：
```python
class Tensor:
    def __init__(self, data, op='', parents=()):
        self.data = np.asarray(data, dtype=np.float64)

        self.op = op
        self.parents = parents
        self.grad = np.zeros_like(self.data)

        self._backward = lambda: None
```

其中：
- data 是必须提供的数值,在内部会转化为np 数组
- op 是运算符，也就是产生该对象的运算，默认值是空字符串
- parents 是父节点，也就是产生当前变量 c 的全部变量，反向传播时我们需要从c 出发把梯度传递给父节点，再继续访问父节点的父节点 ( 玩笑称为 `grandparents` ) ，这样迭代后构成整张计算图

关于这三类特征的应用，可以在[`examples/tensor_basics.py`](examples/tensor_basics.py) 中看到。

grad
---

关于`grad` ，它存储最终损失对当前变量的梯度

假设

$$
u=ab,\qquad L=u^2.
$$

那么 `u.grad` 保存的是

$$
\frac{\partial L}{\partial u}=2u.
$$

而 `a.grad` 保存的是

$$
\frac{\partial L}{\partial a}=\frac{\partial L}{\partial u}\frac{\partial u}{\partial a}=2ub.
$$

因此：

> 每个节点的 `grad` 都表示最终损失关于该节点的梯度。

`_backward` 是后向传播函数 暂时不叙述。在后向传播时再进行叙述


前向传播
=

我们之前说了，我们定义了六类基本运算，共同构成前向传播的运算。

在前向传播中，需要提及的是运算符重载。

## 运算符重载

Python中对于运算符是有自己的定义的。Python中规定了一系列特殊的方法，我们仅仅列出三个

| 运算符     | 对应的特殊方法   |
| ------- | --------- |
| `a + b` | `__add__` |
| `a - b` | `__sub__` |
| `a * b` | `__mul__` |

我们用 a+b 时 python 的调用过程实际上是计算
```
c = a.__add__(b)
```

所以我们在 Tensor 这个类中给`__add__` 方法加入定义

```
def __add__(self, other):
    return add(self, other)
```

等于是用户以后调用$\displaystyle a+b$  也就是调用`__add__` 方法时，我们就会告诉Python，*去调用 我定义的add函数吧*.  这也就是重写**运算符**.这里我们还没有讲到 `Tensor` 外部定义的`add()` 函数。先把它当成一个函数。

它的逻辑如下:

```mermaid
flowchart TD
    A["用户写下 a + b"] --> B["Python 调用 Tensor.__add__(a, b)"]
    B --> C["调用普通函数 add(a, b)"]
    C --> D["计算 a.data + b.data"]
    D --> E["创建新的 Tensor 并记录计算关系"]
    E --> F["返回结果"]
```

理解运算符重载后，我们来看基本的`add` 和`mul`  加乘函数。

add 函数
 ---

代码如下
```
def add(a, b):
    data = a.data + b.data
    result = Tensor(
        data,
        op='+',
        parents=(a, b)
    )

    def _backward():
        a.grad += sum_to(result.grad, a.data.shape)
        b.grad += sum_to(result.grad, b.data.shape)
        pass

    result._backward = _backward
    return result
```

我们拆开，`_backward()` 是反向传播的内部函数，我们先按下不表。只去看下面的类型：

```
def add(a, b):
    data = a.data + b.data
    result = Tensor(
        data,
        op='+',
        parents=(a, b)
    )
```

这是典型的数值计算，返回一个 `Tensor` 类。 给定两个变量 a,b ，返回的数值是它们两个数值的和，而符号 `op='+'` . 产生这个类的`parents` 当然就是 `(a,b)`

所以我们建立了一个计算图节点:把计算结果包装成新的Tensor，同时记录它来自哪两个节点。

```
result = Tensor(
    data,
    op='*',
    parents=(a, b)
)
```

你可以回忆一下[运算符重载](#运算符重载) ,看看`Tensor` 类中我们重定义的 `__add__` 方法，那里返回的就是这个函数.<br>

分离思想
--
实际上在上级项目中，直接在类中进行的完整重载定义，而没有在类外再进行定义函数。

我们之所有要分开，是为了把具体算子地求导规则(见[单层反向传播](#单层反向传播)) 和 整个计算图地反向传播算法(见[反向传播](#反向传播))分离开来。


`mul` 函数和类中方法的定义是完全一致的。不再表述，我们接下来进入反向传播

形成完整的计算图
=

我们先用一个例子来搞清楚反向传播是在做什么。

## 手动实现一次反向传播

[手动反传示例（原 `check.py` 和 `check2.py`）](examples/manual_backward.py)

在项目根目录新建一个文件 [`checks.py`](checks.py)，该文件专门用于验证 [`engine.py`](engine.py)。

还是考虑下面的例子
$$
u=a^2,\qquad L=u+u.
$$

计算$\displaystyle \frac{ \partial L }{ \partial a }$,计算图如下
```mermaid
flowchart BT
    A["a = 2"] -->|左操作数| U["u = 4<br/>乘法"]
    A -->|右操作数| U
    U -->|左操作数| L["L = 8<br/>加法"]
    U -->|右操作数| L
```


计算L关于u的两次反向传播$\displaystyle \frac{ \partial L }{ \partial u }=1+1=2$,每一个1 都代表对一个元素求偏导,$\displaystyle L(u,u)=u+u$.代码如下
```
# 2. 初始化最终节点的梯度
L.grad = 1.0

# 3. 加法的反向传播
u.grad += L.grad #u的第一条线
u.grad += L.grad #第二条线
```

然后再对a 求偏导，有
$$
	\frac{ \partial L }{ \partial a }=\frac{ \partial L }{ \partial u } \frac{ \partial u }{ \partial a_{1} } +  \frac{ \partial L }{ \partial u } \frac{ \partial u }{ \partial a_{2} }
$$

$\displaystyle a_{1},a_{2}$ 都是a，这里只是为了方便读者区分，本质上只有一条路径$\displaystyle \frac{ \partial L }{ \partial u }\frac{ \partial u }{ \partial a }$。代码如下：

```
# 4. 乘法的反向传播
a.grad += u.grad * a.data
a.grad += u.grad * a.data
```

完整代码如下：
```python
# 完成一次手动的反向传播
from engine import Tensor

# 1. 前向传播
a = Tensor(2.0)
u = a * a
L = u + u

# 2. 初始化最终节点的梯度
L.grad = 1.0

# 3. 加法的反向传播
u.grad += L.grad #u的第一条线
u.grad += L.grad #第二条线

# 4. 乘法的反向传播
a.grad += u.grad * a.data
a.grad += u.grad * a.data

# 5. 检查结果
print("L.grad =", L.grad)
print("u.grad =", u.grad)
print("a.grad =", a.grad)
```

我们再写一个例子，也就是[`examples/manual_backward.py` 中的第二个算例](examples/manual_backward.py)。
计算下面的计算图
```
a = Tensor(2.0)
b = Tensor(3.0)

u = a * b
L = u + a
```

$$
L=ab+a.
$$

```mermaid
flowchart BT
    B["b = 3"] --> U["u = 6"]
    A["a = 2"] --> U
    U --> L["L = 8"]
    A --> L
```

需要注意的是,同一个a参与了两层计算，每一层反向传播都要列入计算，比如第一层反向传播计算u和a的梯度。 这里a的梯度直接来源于L 的偏导
$$
	\frac{ \partial L }{ \partial a }
$$
而第二层还有一次a 的偏导的计算，这次来源于
$$
	\frac{ \partial u }{ \partial a }
$$
这两次反向传播共同构成了对a 的梯度的贡献。

## 单层反向传播

[局部反传示例（原 `check3.py`）](examples/local_backward.py)

看了上面的例子，实际上实现反向传播的思路已经明晰，我们需要意识到，我们要对于计算图的每一层都进行独立计算，使用上一层节点传来的梯度，而不是指望在这一层得到完整的梯度。

更准确地说，对于组成计算图的各类运算，诸如`add` 和`mul` 函数等，我们需要单独加载反向传播的法则，最终构成整个计算图的反向传播。


在`mul()` 函数中，看下面的代码（和我们的引擎中代码有些不同）

```
def _backward():
    a.grad += result.grad * b.data
    b.grad += result.grad * a.data
```

result 是当前计算出来的子节点。

假设最终损失为 $L$，当前运算为

$$
c=ab.
$$

根据链式法则，

$$
\begin{aligned}
\frac{\partial L}{\partial a}&\mathrel{+}=\frac{\partial L}{\partial c}\frac{\partial c}{\partial a}\\
&=\frac{\partial L}{\partial c}b,
\end{aligned}
$$

同理，

$$
\frac{\partial L}{\partial b}\mathrel{+}=\frac{\partial L}{\partial c}a.
$$

这是乘法的反向传播。

当然有一个问题：为什么要用 `+=` 。

因为$\displaystyle \frac{ \partial L }{ \partial a }$ 本身可能有其他方向的梯度，这正是我们说的，我们只能计算这一层（乘法层） 的独立梯度，比如 a完全可以通过别的路径构成L。如
$$
	L=c+u,\quad c=ab,u=a+b
$$
那么L 对于a的梯度就不止由 c来提供。这是之后拓扑排序要考虑的问题。


在我们的[`engine.py`](engine.py) 中的`mul()`反向传播函数代码是
```
def _backward():
    a.grad += sum_to(
        result.grad * b.data, a.data.shape
    )

    b.grad += sum_to(
        result.grad * a.data, b.data.shape
    )
```

`sum_to` 是用来处理numpy 数组广播的，暂时不用管。

保存规则
--
我们先去看 [`engine.py`](engine.py)   中   `__init__` 中加入后向传播的代码,还记得吗，当时五个特征我们只讲了四个,[engine](#engine) ，最后一个特征传入的是函数.

```
self._backward = lambda: None  # 后向传播函数
```

这里初始化的时候我们用一个空函数当成默认参数。

再看`mul()` 函数的最后一行

```
result._backward = _backward
return result
```

这个保存规则非常重要，这里是将我们刚刚定义的后向传播函数`_backward` 作为result 的backward值传入进去。

需要注意这两个`_backward` 是不一样的，前者是类`Tensor`的一个特征，后者则是传入的函数，其实后者可以叫别的函数名，只是为了表意清楚叫`_backward`

再注意两种表达式的区别，
```
result._backward = _backward
```

```
result._backward = _backward()
```

第一种是将函数对象保存下来，而第二种会立即执行该函数，并保存它的返回值。我们需要的是第一种，因为前向计算时(只要运行`a*b` 就会调用`mul()` 见[运算符重载](#运算符重载))，最终损失还没有构建完成，自然是无法计算最终损失对当前节点的梯度。

具体而言，比如运行代码
```
u=a*b
```
时，节点 `u` 就拥有了一个专属于自己的反向传播函数。

之后执行
```
u._backward()
```
就会调用这个函数,然后进行梯度回传。

乘法层全流程
--
现在我们已经明白整个乘法层的流程了:
- $\displaystyle a*b$ 计算时，根据[运算符重载](#运算符重载) 调用`mul(a,b)`
- 生成`result` ，同时生成一个计算图，见[自动实现反向传播](#反向传播)
- 然后`mul()` 的函数`_backward` 会传入`result` 的`result._backward` 中。

等未来执行 `c._backward()` 时就会找到对应的父节点，运行函数并更新它们的梯度。

其他层比如加法层是一样的流程。

我们现在构建完成单层的反向传播途径，但是整体的传播依然是一个大难题。我们接下来讨论如何构建完整的反向传播

反向传播
=

单层的反向传播函数已经构建完成，现在的困难在于反向传播的自动排序。

我们接下来的流程是先说明[问题所在](#问题所在)，然后直接去看`backward`的逻辑，中间我们会讲述用到的**拓扑排序**的原理。

问题所在
---
我们需要先理解为什么排序是一个大问题。[手动实现一次反向传播](#手动实现一次反向传播) 中有两点需要注意：
- 第一必须设置L的梯度初始化值
- 第二，L，u的反向传播顺序不能相反。

关于第二点需要说明，因为现在计算图很简单，所以我们可以根据计算图去判断方向，但是如果不做处理，这会是一个比较麻烦的事情，因为至少我们需要判断：
- 哪一层反向传播先计算
- 同一层反向传播，哪个变量先更新梯度
- 一个变量参与不同层计算，需要做什么处理？关于这一点，**每个节点在执行局部反向传播之前，必须已经收齐所有直接使用它的后续运算传回的梯度贡献。**



backward代码
--
我们先列出整体的代码，先不需要理解。

```
def backward(self):

    if self.data.shape != ():
        raise ValueError(
            "backward requires a scalar output"
        )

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
```

### 检查输出是否为标量

```
if self.data.shape != ():
    raise ValueError(...)
```

当前项目实现的是
$$
	L:\mathbb{R}^{n}\to \mathbb{R}
$$
我们使用反向传播的启动是`L.backward` L是损失函数，需要是一个标量。

需要注意的是，输出必须是标量，但是输入可以是任意数量变量，矩阵，高维张量。我们后面会说明我们的项目加入了`numpy` 去做更丰富的事情。实际上，我们到目前的整体分析都还没有用到`numpy`

拓扑排序
--

[拓扑排序示例（原 `check5.py`）](examples/topological_sort.py)

下面是一些图论的知识，跳过也无妨。只是还挺有意思，所以写下来。

> [!NOTE]
> **有向无环图**<br>
>**Directed Acyclic Graph，简称 DAG，有向无环图。**
>
> - 有向，表示计算存在依赖关系。
> - 无环，表示一个节点不会经过若干依赖关系最终依赖自己。

当前项目就创建了一个有向无环图，每次运算都会创建一个新对象，结果依赖已有的输入。

> **拓扑排序**
>
>有向图
>
>$$
>	G=(V,E)
>$$
>
>如果存在一个排列 $\displaystyle v_{1},v_{2},\dots v_{n}$
>满足
>
>$$
>	(v_{i},v_{j})\in E \implies i<j
>$$
>
>就称这个 排列为拓扑排序

在本项目中，约定边就是运算，方向是输入指向输出

我们通过一个例子来理解。

$$
	a=3，\quad u=a^{2} \quad v=u^{2} \quad L=v+u
$$
计算图为
```mermaid
flowchart BT
    A["a = 3"] -->|平方| U["u = 9"]
    U -->|平方| V["v = 81"]
    V --> L["L = 90"]
    U --> L
```

这样，按照拓扑排序，只要两个变量有运算关系，比如u,v
$$
	u^{2}=v
$$
这样，就一定有u 的排序大于v（v先更新，到底是谁在前谁在后只是一个定义问题，我们之前定义是运算从输入到输出为边的方向），所以之后会先更新v

这样可以保证梯度更新正确，因为对于变量 $\displaystyle x$,其后续所有运算的输出节点是 $\displaystyle C(x)$，根据拓扑排序，一定有 $\displaystyle \forall y \in C(x),x\to y,$ 这样保证了在更新 x 之前，所有后续的运算节点y的梯度已经更新了。

现在数学上已经清楚了，开始算法实现。

构造拓扑排序
--
```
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
```

这里使用了深度优先搜索(DFS) 来构造拓扑序

### DFS 是如何工作的？

```
    if id(t) in seen:
        return

    seen.add(id(t))

    for parent in t.parents:
        visit(parent)

    order.append(t)

```
访问一个节点，会先去访问它的父节点。不断地嵌套，直到有个父节点的 `id` 已经在`seen`中。

仍然看下面的例子

$$
	a=3，\quad u=a^{2} \quad v=u^{2} \quad L=v+u
$$

程序首先执行
```
visit(L)
```
由于
```
L.parents=(v,u)
```

接下来的步骤是：
- 依次访问`v`,`u`
- 访问`v` 时又因为 `u` 也是`v` 的父节点
- 所以也需要访问`u`,然后访问`u`时发现还有父节点`a`
- 访问`a`，由于它没有父节点所以把`a` 加入`order`
- 返回去，u的访问，把`u` 也加入`order` 。与此同时`u` 的id已经在`seen` 集合内部了。
- 所以再返回去,`v` 也加入`order` ，但是它的兄弟节点`u` id已经在`seen` 中了，所以不需要再加入`order`

从这个过程中我们可以看到：`order` 就是拓扑排序的序集，也将是后向传播的顺序图。

当然读者会问在第一步传播到`v,u` 时，这两个兄弟节点的顺序怎么派，事实上可以随意排序，因为拓扑排序只关注父节点（当然也关心祖父，老祖节点），`v` 和 `u` 本身也是父节点关系，所以无论第一步如何排序最终一定是`u`  排在`v` 的后面。反过来如果它们两个没有父子节点关系，那么怎么排序也不会影响。

整个执行过程如下

|执行过程|order|
|---|---|
|开始访问 L|`[]`|
|访问 v|`[]`|
|访问 u|`[]`|
|完成 a 的访问|`[a]`|
|完成 u 的访问|`[a,u]`|
|完成 v 的访问|`[a,u,v]`|
|再次遇到 u，跳过|`[a,u,v]`|
|完成 L 的访问|`[a,u,v,L]`|

最终得到
```
order = [a, u, v, L]
```

我们会加入一个反转
```
reversed(order)
```

按照反转后的顺序进行反向传播。

### 清空梯度和初始化

当然，还有一些细节问题。每一次都需要清空梯度，防止多次调用`L.backward` 梯度累计。

```
for t in order:
    t.grad = np.zeros_like(t.data)
```

同时反向传播的起点 L本身也需要梯度，作为最小辈的子节点梯度会参与所有的反向传播。

```
self.grad = np.ones_like(self.data)
```


具体执行
--
```
for t in reversed(order):
    t._backward()
```

这就用到[单层反向传播](#单层反向传播) 了，也就是我们确定好顺序后，每一层的节点会调用生成它的运算的梯度计算规则，把梯度贡献传递给它的父节点。

需要区分`backward` 和`_backward` ，一个是全局的反向传播顺序，一个是局部的反向传播规则，具体的操作如下

```mermaid
flowchart TD
    A["L.backward()"]
    B["寻找全部依赖节点"]
    C["确定反向传播顺序"]
    D["清空梯度并初始化损失梯度"]
    E["依次调用各节点的 _backward()"]
    F["得到各节点的梯度"]

    A --> B --> C --> D --> E --> F
```
现在读者应该可以完整看懂[backward代码](#backward代码)了。


总结
=
到目前为止，我们进行一个总结
```mermaid
flowchart TD
    A["Tensor 类"]
    B["保存数值与计算图信息"]
    C["运算符重载"]
    D["backward 全局反向传播"]
    E["六种基本运算"]
    F["NumPy 前向计算"]
    G["创建新的 Tensor 节点"]
    H["保存局部求导规则"]

    A --> B
    A --> C
    A --> D
    C --> E
    E --> F
    E --> G
    E --> H
    D -. 依次调用 .-> H
```

numpy数组
=

[张量基础运算检查（原 `check6.py`、`check7.py`、`check8.py`）](checks.py)

我们到现在为止还没有涉及 `numpy` 数组，但是事实上在一般神经网络训练时，用到地都是数组运算，而不是标量进行运算。

比如矩阵（或者更高维数组）
$$
X=\begin{pmatrix}1&2\\3&4\end{pmatrix}.
$$

假设最终损失函数为

$$
L:\mathbb{R}^{2\times2}\longrightarrow\mathbb{R}.
$$

那么我们定义

$$
\nabla_X L=\begin{pmatrix}
\frac{\partial L}{\partial x_{11}}&\frac{\partial L}{\partial x_{12}}\\
\frac{\partial L}{\partial x_{21}}&\frac{\partial L}{\partial x_{22}}
\end{pmatrix}.
$$


广播机制
--

广播机制是数组处理最重要的部分。对应的代码部分是`sum_to` 函数。

我们都知道 numpy 是有广播机制的，也就是两个 shape 不同的数组可以直接相加。

### 问题

具体来说，考虑一个线性规划:
$$
	XW+b,\quad X\in R^{m\times n},W\in \mathbb{R}^{n},b\in \mathbb{R}
$$
在Numpy中 b虽然是一个标量，但是可以加入$\displaystyle XW+b$中，比如
$$
	X=(1,2,3)^{T},b=3
$$
则广播机制下运算时，b 会扩展为
$$
	b'=(3,3,3)^{T}
$$
然后有
$$
	Y=X+b=(1+3,2+3,3+3)=(4,5,6)^{T}
$$
这里是逻辑上的，实际运算 Numpy 不需要真正复制三分数据。

问题出在哪里呢，反过来如果损失函数 L对于Y的梯度是
$$
	\frac{ \partial L }{ \partial Y }=(1,3,5)^{T}
$$
那么根据$\displaystyle Y=WX+b$ ，似乎有
$$
	\frac{ \partial L }{ \partial b }=(1,3,5)^{T}
$$
这显然是不对的，b是一个标量，怎么会得到一个向量梯度。

不可以直接把 `Y.grad` 直接过度到`b.grad` 原因在于在广播机制中b 实际上计算了三遍，有三份贡献，这个偏执实际上是被三个变量共同使用的,即$\displaystyle Y_{1},Y_{2},Y_{3}$


### 基本结论

我们的基本结论是

>**前向传播沿哪些维度进行了广播，反向传播就需要沿相应维度将梯度贡献求和。**

### 运算规则

**Numpy 广播遵循从右向左对齐的原则**。所以我们区分两种情况，

**case1**: 缺少左侧维度，如
```
A.shape=(3,4,5)
B.sahpe=(5,)
```

这种情况下会将B的形状补齐。

|变量|第0轴|第1轴|第2轴|
|---|--:|--:|--:|
|A|3|4|5|
|B 补齐后|1|1|5|
|输出|3|4|5|

因此按照[基本结论](#基本结论) 求梯度时需要连续两次执行
```
g = g.sum(axis=0)
```

**case2**: 原有维度为1

```
A.shape=(3,4,5)
B.shape=(3,1,5)
```

此时B扩展为
```
(3,4,5)
```

所以反向传播时需要执行的是
```
g=g.sum(axis=1,keepdims=True)
```


### 代码讲解

现在看代码 `sum_to`

```
def sum_to(g, shape):

    while g.ndim > len(shape):
        g = g.sum(axis=0)

    for axis, size in enumerate(shape):
        if size == 1 and g.shape[axis] != 1:
            g = g.sum(axis=axis, keepdims=True)

    return g
```

两个参数是

|参数|含义|
|---|---|
|`g`|尚未还原广播形状的梯度|
|`shape`|原始输入张量的形状|

上面两个循环分别解决了[运算规则](#运算规则) 的两类情况。为了理解，我们用一个同时包含两类情况的例子

```
g.shape = (2, 3, 4, 5)

shape = (3, 1, 5)
```

也就是返回的梯度形状是`(2,3,4,5)` 最终要变成`(3,1,5)` 那么首先需要把扩充的左侧维度进行求和.

也就是第一个循环
```
while g.ndim > len(shape):
    g = g.sum(axis=0)
```

在我们的例子中，
```
g.ndim = 4
len(shape) = 3
```

所以，执行一次求和，很高兴地发现，一次求和后就挑出这个循环。如果说一次求和后仍然不满足，那么就继续求和。

读者可能问，为什么是第一维度`axis=0` 求和，因为我们说了[运算规则](#运算规则) 是从右向左扩展。所以变回来时当然是不断地去除第一维度。

现在变成
```
g,ndim=len(shape)=3

g.shape=(3,4,5)

shape=(3,1,5)
```

开始第二次循环，
```
for axis, size in enumerate(shape):
        if size == 1 and g.shape[axis] != 1:
            g = g.sum(axis=axis, keepdims=True)
```

就是看哪个维度对不上，那么就进行求和

对于例子中的`shape=(3,1,5)`，可以取得

```
axis = 0, size = 3
axis = 1, size = 1
axis = 2, size = 5
```

执行过程如下

|axis|原始 size|当前 g.shape[axis]|操作|
|---|--:|--:|---|
|0|3|3|跳过|
|1|1|4|求和并保留维度|
|2|5|5|跳过|


## 逐元素求和，求积

现在加入`numpy` 后，我们的`mul` ,`sum` 部分变成了逐元素求乘积和逐项求和。

这主要是由于在numpy 语法中`*,+` 本身就是数组逐项求积和逐项求和。读者可以回忆，我们定义的`mul`, `sum` 函数本身就是重载进这两个运算符内部的。这样就不难理解转化的便利性。

我们需要说明地是 `_backward()` 部分，以加法为例

```
def _backward():
    a.grad += sum_to(result.grad, a.data.shape)
    b.grad += sum_to(result.grad, b.data.shape)
```

先计算加法地普通梯度，再分别还原两个输入的形状。实际上读者可以回忆我们在广播机制的[问题](#问题) 中引用的
$$
	Xw+b
$$
因为广播机制，加法传递给b的梯度是不正确的，所以需要先进行`sum_to` 还原。

### 乘法

关于数组的乘法我们多提一下，数组的乘法分为两种
- 逐元素乘法
- 矩阵乘法
`mul` 这个函数表示的是逐元素乘法，这种情况下，张量的前向计算和反向传播和标量是没有本质区别的，只是把运算打包成块更加便捷罢了。

而我们之前的例子，
$$
	Xw+b
$$
中的
$$
	p=Xw
$$
显然是一种矩阵表示，所以需要更强的乘法，那也是最后一种运算
[矩阵乘法](#矩阵乘法)


其他运算
--

我们六种运算只解释了 `mul()` 和`add()` 其他的运算是同样的逻辑：类内方法来调用类外函数 。

其中`matmul()` 是矩阵乘法， 在讲到`numpy` 时会稍微做些解释。

请读者接下来对照着[`engine.py`](engine.py) 代码来看

### 求和

`tensor_sum` 是求和运算

求和的梯度表示是简单的，

前向计算为

$$
y=\sum_{i,j}X_{ij}.
$$

由于

$$
\frac{\partial y}{\partial X_{ij}}=1,
$$

所以

$$
\frac{\partial L}{\partial X_{ij}}=\frac{\partial L}{\partial y}.
$$

写成矩阵即

$$
\boxed{\nabla_X L=\frac{\partial L}{\partial y}\mathbf{1}_{m\times n}}
$$

其中计算图为
```mermaid
flowchart TD
	A["矩阵X"]
	B["求和y"]
	C["损失函数L"]

A --> B
B --> C
```

然后我们来看 求和的代码
```
def tensor_sum(x):

    data = x.data.sum()

    result = Tensor(
        data,
        op='sum',
        parents=(x,)
    )

    def _backward():
        x.grad += result.grad * np.ones_like(x.data)

    result._backward = _backward

    return result
```

代码的其他部分 和 `sum,mul` 是一致的，重点看

```
    def _backward():
        x.grad += result.grad * np.ones_like(x.data)
```

这就是
$$
\boxed{\nabla_X L=\frac{\partial L}{\partial y}\mathbf{1}_{m\times n}}
$$

所以直观来说，求和只是把对和变量（y）的梯度扩张成对于分变量（x）的梯度，大小保持不变。

给一个例子来理解，

```
x = Tensor([[1, 2],
            [3, 4]])

y = x.sum()

y.backward()
```

前向计算得到

$$
y=10.
$$

反向传播得到

$$
\nabla_X y=\begin{pmatrix}1&1\\1&1\end{pmatrix}.
$$

这里前向传播将矩阵压缩为一个标量，反向传播则需要将标量梯度分配到每一个输入位置。



### 求平均

求平均实际上是一样的，代入部分如下

```

def tensor_mean(x):
    data = x.data.mean()
    result = Tensor(
        data,
        op='mean',
        parents=(x,)
    )
    N = x.data.size  # x本身是Tensor 对象，没有size,但是np有

    def _backward():
        x.grad += result.grad * np.ones_like(x.data) / N

    result._backward = _backward
    return result
```

唯一的区别是要除以元素个数$\displaystyle N$

数学上，

$$
y=\frac{1}{N}\sum_{i,j}X_{ij}.
$$

因此

$$
\boxed{\nabla_X L=\frac{1}{N}\frac{\partial L}{\partial y}\mathbf{1}_{m\times n}}
$$


### tensor_tanh

这是神经网络常用的激活函数**tanh**

我们实现的代码如下:
```
def tensor_tanh(x):
    data = np.tanh(x.data)

    result = Tensor(
        data,
        op='tanh',
        parents=(x,)
    )

    def _backward():
        x.grad += result.grad * (1 - result.data ** 2)

    result._backward = _backward

    return result
```

我们知道

$$
\tanh(x)=\frac{e^x-e^{-x}}{e^x+e^{-x}}.
$$

其导数为

$$
\tanh'(x)=1-\tanh^2(x).
$$

对于张量，激活函数逐元素作用。

$$
Y_{ij}=\tanh(X_{ij}).
$$

于是

$$
\boxed{\nabla_X L=G\odot(1-Y\odot Y)}
$$



### 其他函数

更进一步地，现在的激活函数只有`tanh()` ，如果我们想要加入`exp` 也很好做，只要在类内加入

```
def exp(self):
    return tensor_exp(self)
```

在类外定义调用函数
```
def tensor_exp(x):
    data = np.exp(x.data)

    result = Tensor(
        data,
        op='exp',
        parents=(x,)
    )

    def _backward():
        x.grad += result.grad * result.data

    result._backward = _backward

    return result
```
即可。

### 张量的链式法则

无论是数组还是张量，前向传播总可以写成一系列函数的复合，反向传播总可以由复合函数来进行求导。

所以我们先写出张量的链式法则
设

$$
Y=f(X),\qquad L=g(Y).
$$

其中

$$
X\in\mathbb{R}^{m\times n},\qquad Y\in\mathbb{R}^{p\times q}.
$$

根据多元函数链式法则，

$$
\boxed{\frac{\partial L}{\partial X_{ij}}=\sum_{k=1}^{p}\sum_{l=1}^{q}\frac{\partial L}{\partial Y_{kl}}\frac{\partial Y_{kl}}{\partial X_{ij}}}
$$

这个公式实际上就是后面全部反向传播规则的来源。

## 矩阵乘法

OK，现在来讲最后一种运算，矩阵乘法的运算。

先来看[`engine.py`](engine.py) 中完整的代码

```
def matmul(a, b):

    if a.data.ndim < 2 or b.data.ndim < 2:
        raise ValueError(
            "matmul requires at least two dimensions per input"
        )

    result = Tensor(
        a.data @ b.data,
        op='@',
        parents=(a, b)
    )

    def _backward():

        a.grad += sum_to(
            result.grad @ b.data.swapaxes(-1, -2),
            a.data.shape
        )

        b.grad += sum_to(
            a.data.swapaxes(-1, -2) @ result.grad,
            b.data.shape
        )

    result._backward = _backward

    return result
```

暂时留白。

神经网络的完整训练
=

问题分析
--

>给神经网络三个数，希望它能够预测第四个数。

这是一个回归问题。给定样本 $(x_i,y_i)$，其中 $x_i\in\mathbb R^3$，$y_i\in\mathbb R$，我们用前面实现的 `Tensor` 搭建一个两层网络，最小化训练集上的均方误差

$$
L(\theta)=\frac1N\sum_{i=1}^N\big(f_\theta(x_i)-y_i\big)^2.
$$

数据的产生
--

课程提供的是人工合成数据。三个特征独立服从标准正态分布，标签按下式生成

$$
y=1.2\tanh(x_1+0.7x_2)-0.8\tanh(x_3-0.4x_1)+\varepsilon,
\qquad \varepsilon\sim\mathcal N(0,0.03^2).
$$

训练时只给模型输入和标签，让它自己学习这三个数与第四个数之间的关系。600 个样本中，360 个用于更新参数，120 个用于选择模型，最后 120 个留作测试。

数据查询
--

打开 `data/08_autodiff/`（[数据目录说明](README.md#数据和复现命令)），每组数据都分成两个文件。以训练集为例，`train_input.npz` 存放 `ids` 和 `X`，`train_targets.npz` 存放 `ids` 和 `y`。按 ID 对齐后，前两行如下。

| ID | $x_1$ | $x_2$ | $x_3$ | $y$ |
|---:|---:|---:|---:|---:|
| 245 | -0.476098 | 1.700002 | -0.184078 | 0.702407 |
| 149 | 0.140091 | -0.054640 | -0.205890 | 0.324524 |

在项目根目录运行下面的代码即可查看。把 `"train"` 换成 `"dev"` 就可以查看开发集。

```python
import numpy as np
from train import DATA, load_split

X, y = load_split("train")
print(X.shape, y.shape)  # (360, 3) (360, 1)
with np.load(DATA / "train_input.npz") as data:
    print(data.files)
    print(data["ids"][:2], X[:2], y[:2])
```

`load_split()` 先逐行检查两个文件的 ID 是否一致，再检查数组形状。这里保留 `y` 的列维度很重要。若预测值形状为 `(360, 1)`，标签却是 `(360,)`，相减时就会广播成 `(360, 360)`，每个预测值都和全部标签相减了。

训练流程
--

执行 [`python train.py`](train.py)，程序从 `main()` 开始。它先读入训练集和开发集，分别用两个学习率调用 `train()`，再选出开发集误差最小的模型，保存后用测试集评分。下面先看一次训练用到的函数。

### 初始化参数与前向传播

```python
def init_params():
    rng = np.random.default_rng(SEED)
    return (Tensor(rng.normal(0, 0.3, (3, 8))), Tensor(np.zeros((1, 8))),
            Tensor(rng.normal(0, 0.3, (8, 1))), Tensor(np.zeros((1, 1))))


def loss_fn(X, y, W, b, V, c):
    H = (Tensor(X) @ W + b).tanh()
    P = H @ V + c
    error = P + Tensor(-y)
    return (error * error).mean()


def mse(X, y, W, b, V, c):
    pred = np.tanh(X @ W + b) @ V + c
    return np.mean((pred - y) ** 2)
```

`init_params()` 按 $W,b,V,c$ 的顺序返回四个 Tensor。两层权重随机初始化，偏置初始化为零，共有 $3\times8+8+8\times1+1=41$ 个参数。每次调用都从同一个种子开始，方便比较不同学习率。

`loss_fn()` 中，第一行将每个样本的 3 个特征映射成 8 个隐藏单元的输出，第二行得到一个预测值。由于 `Tensor` 没有实现减法，第三行用加上负数得到误差。最后将误差逐元素平方再取平均。同一个 `error` 作为乘法的两个输入，反传时两份梯度相加，正好得到平方求导中的系数 2。

`mse()` 计算相同的损失，但直接使用 NumPy。训练时需要沿计算图求导，所以用 `loss_fn()`。开发集和测试集只需要一个分数，用 `mse()` 即可。

### 一次训练是怎样完成的？

```python
def train(train_data, dev_data, lr, steps):
    params = init_params()
    history = []
    best_dev = np.inf
    for step in range(steps + 1):
        # 两个损失都对应第 step 次更新后的同一组参数。
        loss = loss_fn(*train_data, *params)
        values = [p.data for p in params]
        dev = mse(*dev_data, *values)
        history.append((step, loss.data.item(), dev))
        if dev < best_dev:
            best_dev = dev
            best_step = step
            best = [x.copy() for x in values]
        if step < steps:
            loss.backward()
            for p in params:
                p.data -= lr * p.grad
    return np.array(history), best_step, best
```

按一次循环的执行顺序来看。

1. **计算训练损失。** `*train_data` 展开为 `X, y`，`*params` 展开为 `W, b, V, c`。每次调用 `loss_fn()` 都用当前参数重新计算中间结果，建立新的计算图。
2. **记录两组误差。** `values` 取出四个参数的 NumPy 数组，交给 `mse()` 计算开发集误差。`loss.data.item()` 取出训练损失的数值。两次计算都在更新之前完成，所以 `history` 的每一行对应同一组参数。
3. **保留最佳参数。** 如果开发集误差创下新低，就记下步数并复制四个数组。后面的 `-=` 会原地修改数组，只保存引用会让历史最佳参数跟着改变。
4. **更新参数。** `loss.backward()` 先清空旧梯度，再计算全部参数的梯度。随后对每个参数执行 $p\leftarrow p-\eta\nabla_p L$。每一步都使用全部 360 个训练样本，这就是全批量梯度下降。

以学习率 0.1 为例，第一次更新前，样本 245 的预测值为 $-0.034297$，标签为 $0.702407$。更新一次后，预测值变为 $0.076713$，全体训练样本的 MSE 从 $1.298739$ 降到 $0.921434$。

这里的 `step` 表示**已经完成的更新次数**。第 0 步记录初始模型，第 3000 步只评分、不再更新。所以更新 3000 次，`history` 共有 3001 行。函数最后返回完整记录、最佳步数和该步的参数副本。

### 选择模型与最终测试

`train()` 在同一个学习率下选步数，`main()` 再比较两个学习率各自的最佳结果。下面节选主循环，省略打印语句。

```python
best_dev = np.inf
for lr in (0.01, 0.1):
    history, step, params = train(train_data, dev_data, lr, 3000)
    train_loss, dev_loss = history[step, 1:]
    if dev_loss < best_dev:
        best_dev = dev_loss
        chosen = lr, history, step, params
```

`history[step, 1:]` 取出最佳步数对应的训练和开发误差。假如第 2999 步的开发误差是全程最低值，第 3000 步训练误差继续下降，开发误差却上升了，程序仍保留第 2999 步的参数。**训练集决定参数如何更新，开发集决定保留哪一次更新的结果。**

本次实验中，两组训练都在最后一步取得了各自最低的开发误差。

| 学习率 | 最佳步数 | 训练 MSE | 开发 MSE |
|---:|---:|---:|---:|
| 0.01 | 3000 | 0.002846 | 0.002314 |
| 0.1 | 3000 | 0.000998 | 0.000924 |

```python
lr, history, step, (W, b, V, c) = chosen
path = RESULTS / "best_model.npz"
np.savez(path, W=W, b=b, V=V, c=c, lr=lr, step=step, seed=SEED)
save_curve(history, step)

# 选模结束后才读取测试数据，使用保存的参数评估。
with np.load(path) as model:
    params = [model[key] for key in ("W", "b", "V", "c")]
    rmse = np.sqrt(mse(*load_split("test"), *params))
```

第一行把选中的记录和四组参数解包。`np.savez()` 保存[模型参数、学习率、步数和随机种子](results/best_model.npz)。`save_curve()` 将选中这次训练的记录写入 [`results/loss.csv`](results/loss.csv)，再用对数纵轴绘制训练与开发损失，保存为 [`results/loss.png`](results/loss.png)。

最后重新加载模型，此时才读取测试集。对 120 个样本的均方误差开平方，得到 **测试 RMSE 为 0.03467**，接近生成数据时加入的噪声标准差 0.03。

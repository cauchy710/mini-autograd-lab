# MiniAutograd

基于 NumPy 从零实现张量自动微分与两层神经网络训练。

**[阅读完整教程 doc.md](doc.md)** · [运行第一个例子](#快速开始) · [查看实验结果](#实验结果) · [AI 使用说明](GPT辅助实现.md)

## 项目简介及课程背景

本项目是手写后

同一个变量在计算图里出现两次，梯度该算几次？偏置被整个批次共用，反向传播时怎样恢复它原来的形状？

这是《Python 科学计算》期末项目第 08 题“手写可微张量与两层网络”。项目从手动累加梯度出发，用独立解析计算和中心差分验证引擎，再用它训练一个回归网络。冻结模型在 120 个留出样本上的 **RMSE 为 0.0346707136**。

## 项目导航

| 想了解什么 | 从这里开始 |
|---|---|
| 从计算图到两层网络的推导 | [教程](doc.md) · [手动反传](doc.md#手动实现一次反向传播) · [广播机制](doc.md#广播机制) · [训练流程](doc.md#训练流程) |
| 如何实现和验证梯度 | [引擎](engine.py) · [检查脚本](checks.py) · [梯度误差表](results/gradients.csv) |
| 如何复现实验 | [训练脚本](train.py) · [逐步损失](results/loss.csv) · [最佳参数](results/best_model.npz) |
| 项目如何使用 AI | [作者说明](GPT辅助实现.md) |

## 核心功能

- `Tensor` 保存数值、父节点和局部反传函数，按逆拓扑顺序求标量损失的梯度。
- 支持广播加法、逐元素乘法、批次矩阵乘法、求和、均值和双曲正切。
- 用全批量梯度下降训练两层网络，以开发集 MSE 选模，用 Matplotlib 绘制学习曲线。

## 快速开始

在仓库根目录执行。实测环境为 Windows、Python 3.13.9，[依赖文件](requirements.txt) 固定了本次实验的 NumPy 和 Matplotlib 版本。

```sh
python -m pip install -r requirements.txt
python checks.py --basic
```

基础检查和以下示例都无需课程数据。在根目录启动 Python 后运行：

```python
from engine import Tensor

a = Tensor(2.0)
u = a * a
v = u * u
L = v + u
L.backward()
print(f"L={L.data:g}, a.grad={a.grad:g}")  # L=20, a.grad=36
```

`u` 通过平方和加法两条路径影响损失，所以它的梯度是 `2u + 1 = 9`。再乘上 `2a = 4`，得到 36。

## 项目结构

```text
.
├── README.md             项目首页
├── doc.md                教学笔记与推导
├── GPT辅助实现.md         AI 使用说明
├── engine.py             自动微分
├── checks.py             基础检查和课程验证
├── train.py              训练、选模、评估与绘图
├── requirements.txt      运行依赖
├── .gitignore            本地文件排除规则
├── examples/             五个独立示例
├── assets/images/        教程插图目录（预留）
├── results/              梯度、损失、曲线和模型
└── data/                 本地课程数据，Git 忽略
```

## 教学示例

按表中顺序在仓库根目录运行，无需手动修改 Python 导入路径。

| 命令 | 观察重点 |
|---|---|
| `python -m examples.demo` | [手算偏置梯度](examples/demo.py)，观察六次更新后的损失 |
| `python -m examples.tensor_basics` | [查看 Tensor](examples/tensor_basics.py) 的父节点和运算符重载 |
| `python -m examples.manual_backward` | [手动累加梯度](examples/manual_backward.py)，比较重复边和不同路径 |
| `python -m examples.local_backward` | [调用局部反传](examples/local_backward.py)，观察算子执行顺序 |
| `python -m examples.topological_sort` | [遍历计算图](examples/topological_sort.py)，比较拓扑顺序和反传顺序 |

## 梯度验证

[引擎](engine.py) 按节点身份做拓扑排序，每次调用标量损失的 `backward()` 都先清零，再按逆拓扑顺序沿每条父边累加梯度。以 `a = [1, -2]` 为例，`sum(a + a)` 的梯度为 `[2, 2]`，漏掉一条边就会得到 `[1, 1]`。共享中间量测试中，`a=2, u=a*a, L=u*u+u` 连续两次反传得到的 a 梯度均为 36。

对 `Y = A @ B` 和 `L = sum(Y * G)`，先计算 `G @ Bᵀ` 和 `Aᵀ @ G`。转置只交换末两轴，`sum_to` 对多出的前缀轴和被扩展的单例轴求和。课程算例输出形状为 `(2, 5, 3, 2)`。用独立的 NumPy 下标求和核验结果如下。

| 输入 | 归约轴（从 0 起） | 梯度形状 | 最大绝对误差 |
|---|---:|---|---:|
| A | 1 | (2, 1, 3, 4) | 6.66e-16 |
| B | 0 | (1, 5, 4, 2) | 8.88e-16 |

[检查脚本](checks.py) 用独立 NumPy 前向函数计算中心差分，逐一检查全部坐标，并对每组变量检查三个随机单位方向（种子 42）。下表取各组坐标和方向中的最大绝对误差。网络使用训练集前 4 个样本，覆盖全部 41 个参数。

| 步长 h | A、B | W、b、V、c |
|---:|---:|---:|
| 1e-2 | 4.19e-13 | 2.59e-5 |
| 1e-4 | 2.66e-11 | 2.59e-9 |
| 1e-6 | 2.01e-9 | 6.95e-11 |
| 1e-8 | 3.52e-7 | 6.95e-9 |

固定另一矩阵时，损失对被测矩阵呈线性，缩小步长主要放大浮点相减的舍入误差。网络含 tanh，较大步长还会带来截断误差。取 h = 1e-6 时，所有检查均低于 1e-7 的阈值。四样本单步更新后 MSE 从 0.352449 降到 0.203890。

## 神经网络训练

### 数据和复现命令

本项目使用课程提供的合成回归数据。三个输入特征独立采样自标准正态分布，目标为 `1.2 tanh(x1 + 0.7 x2) - 0.8 tanh(x3 - 0.4 x1)` 加上均值为 0、标准差为 0.03 的高斯噪声。数据沿用课程提供的固定划分。

| 数据集 | 样本数 | 用途 |
|---|---:|---|
| 训练集 `train` | 360 | 计算梯度并更新参数 |
| 验证集（开发集）`dev` | 120 | 选择学习率和最佳步数 |
| 测试集 `test` | 120 | 模型冻结后计算 RMSE |

课程原始数据暂未随仓库分发。请从课程资料包中仅取出 `08_autodiff` 目录，放在仓库根目录的 `data/` 下。

```text
data/08_autodiff/
├── operator_case.npz
├── train_input.npz
├── train_targets.npz
├── dev_input.npz
├── dev_targets.npz
├── test_input.npz
├── test_targets.npz
└── meta.json
```

每组 `*_input.npz` 保存特征 `X` 和样本编号 `ids`，对应的 `*_targets.npz` 保存标签 `y` 和 `ids`。读取时逐项核对编号，并检查形状为 `(N, 3)` 和 `(N, 1)`。`operator_case.npz` 保存批次矩阵乘法的输入 `A`、`B` 和上游梯度 `G`。`meta.json` 记录数据种子、噪声标准差和各组样本数。

安装依赖并放好数据后，在根目录运行完整实验。

```sh
python checks.py
python train.py
```

第一条命令写入 `results/gradients.csv`。第二条重新训练并覆盖 `results/best_model.npz`、`results/loss.csv` 和 `results/loss.png`，随后读取保存的模型进行测试。基础模式不会覆盖实验文件。

### 模型与选模方法

[训练脚本](train.py) 用种子 2404 初始化网络，W 和 V 取均值 0、标准差 0.3 的正态随机数，偏置为零。计算 `H = tanh(X @ W + b)`、`P = H @ V + c` 和 `mean((P - y)²)`。每步重新建图，由 Tensor 反传计算全部梯度，再做全批量梯度下降。

两次训练从相同初值开始，初始训练和开发 MSE 分别为 1.298739 和 1.556511。每次最多更新 3000 步，记录同一步的两项 MSE，以开发 MSE 最小的参数为准。

## 实验结果

| 学习率 | 最佳步数 | 训练 MSE | 开发 MSE |
|---:|---:|---:|---:|
| 0.01 | 3000 | 0.0028455967 | 0.0023135434 |
| **0.1** | **3000** | **0.0009977705** | **0.0009235408** |

保存学习率 0.1 的最佳参数后，重新加载模型并读取测试集，得到测试 RMSE 0.0346707136。损失表包含第 0 步和 3000 次更新，共 3001 条记录。下图展示入选学习率的训练与开发曲线。

![学习率 0.1 下训练集和开发集的 MSE 随更新步数变化](results/loss.png)

## 适用范围与局限

- 引擎使用 float64 实数张量，反传从标量损失开始。矩阵乘法要求两个输入都至少为二维。
- 最佳点位于训练预算末端，结论限于这两个学习率、固定初值和当前合成数据划分。测试集仅用于评价冻结后的参数。
- 教程保留了学习过程中的代码片段和矩阵乘法留白。完整的梯度验证见本页和 [checks.py](checks.py)。

## 参考资料与 AI 使用说明

项目参考了 Andrej Karpathy 的 [micrograd](https://github.com/karpathy/micrograd) 中用计算图和局部求导规则实现反向传播的思路。micrograd 以标量为基本单位，本项目用 NumPy 数组表示张量，处理批次矩阵乘法和广播梯度。

课程题目和数据来自《Python 科学计算》期末项目讲稿第 08 题。教学、规划与实现过程中的 AI 使用情况见作者的 [GPT 辅助实现说明](GPT辅助实现.md)。

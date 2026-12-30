# MiniAutograd——基于 NumPy 的自动微分引擎设计与实现

用 NumPy 从零实现 **PyTorch 风格的反向传播**，并用它训练一个 **3 → 8 → 1 的两层神经网络**。前向运算自动构建计算图，调用一次 `loss.backward()` 即可得到全部 41 个参数的梯度，无需安装 PyTorch。

**测试集 RMSE 为 0.03467**（120 个样本）。在 4 个训练样本上对全部参数做中心差分检验，步长为 `1e-6` 时，梯度最大绝对误差为 **6.95 × 10⁻¹¹**。

**[完整教程：从计算图到网络训练](doc.md)** · [自动微分引擎](engine.py) · [梯度检验](checks.py) · [训练脚本](train.py) · [AI 使用说明](GPT辅助实现.md)

## 一次参数更新

下面用全部 360 个训练样本做一次梯度下降。运行示例只需 NumPy，可用 `python -m pip install numpy` 安装。

```python
from engine import Tensor
from train import init_params, load_split

X, y = load_split("train")
W, b, V, c = init_params()

H = (Tensor(X) @ W + b).tanh()
error = H @ V + c + Tensor(-y)
loss = (error * error).mean()

loss.backward()
for p in (W, b, V, c):
    p.data -= 0.1 * p.grad
```

用更新后的参数重新计算，训练 MSE 从 **1.298739 降至 0.921434**。引擎按逆拓扑顺序累加各条路径的梯度，并沿广播轴求和，还原每个参数的形状。每次调用 `backward()` 都会先清空图中已有的梯度。

## 训练结果

网络用 3 个特征预测一个标量，隐藏层含 8 个 tanh 单元。[合成数据](data/08_autodiff/) 的目标值由两个 tanh 函数的线性组合加上标准差为 0.03 的高斯噪声生成。

两次训练从相同初值出发（种子 2404），各做 3000 次全批量更新。用 120 个验证样本选择学习率和步数，最后在独立测试集上评估一次。

| 学习率 | 最佳步数 | 训练 MSE | 验证 MSE |
|---:|---:|---:|---:|
| 0.01 | 3000 | 0.002846 | 0.002314 |
| **0.1** | **3000** | **0.000998** | **0.000924** |

![学习率为 0.1 时训练集与验证集的均方误差曲线](results/loss.png)

## 复现实验

完整训练还需要 Matplotlib 绘制损失曲线。可用 `python -m pip install numpy matplotlib` 安装依赖，然后在仓库根目录运行以下命令。完整检验和训练会覆盖 `results/` 中的对应文件。

| 命令 | 内容与输出 |
|---|---|
| `python checks.py --basic` | 无需数据，检查共享节点、梯度累加与基础算子 |
| `python checks.py` | 用解析公式和中心差分检验梯度，生成[误差表](results/gradients.csv) |
| `python train.py` | 训练并选模，保存[最佳参数](results/best_model.npz)、[损失记录](results/loss.csv)和[训练曲线](results/loss.png) |

## 项目目录

建议先读 **[doc.md](doc.md)**，再对照 **[engine.py](engine.py)** 理解梯度如何回传，最后看 **[train.py](train.py)** 如何用梯度更新网络参数。

| 核心文件 | 内容 |
|---|---|
| **[doc.md](doc.md)** | 完整教程，从手算梯度、计算图和广播推导到两层网络训练。 |
| **[engine.py](engine.py)** | 实现 Tensor 和六种算子，按逆拓扑顺序累加梯度，并将广播后的梯度还原到输入形状。 |
| **[train.py](train.py)** | 读取数据，训练两层网络，按验证误差选择最佳参数，保存模型并计算测试 RMSE。 |
| [checks.py](checks.py) | 检查共享节点和批量矩阵乘法，用中心差分核对网络参数梯度。 |
| [GPT辅助实现.md](GPT辅助实现.md) | 记录开发过程中 AI 参与的环节。 |
| [.gitignore](.gitignore) | 指定 Git 忽略的本地文件。 |

### 教学示例

在根目录用 `python -m examples.manual_backward` 运行手动反传示例。替换最后的模块名即可运行其他示例。

| 文件 | 演示内容 |
|---|---|
| [demo.py](examples/demo.py) | 手算偏置梯度，观察参数更新后损失如何变化。 |
| [tensor_basics.py](examples/tensor_basics.py) | 查看 Tensor 的数值、运算符和父节点。 |
| [manual_backward.py](examples/manual_backward.py) | 手动累加同一变量沿不同路径收到的梯度。 |
| [local_backward.py](examples/local_backward.py) | 逐个调用算子的局部反传函数，复现手算过程。 |
| [topological_sort.py](examples/topological_sort.py) | 遍历共享节点，确定反向传播的执行顺序。 |
| [`__init__.py`](examples/__init__.py) | 将示例目录标记为 Python 包。 |

### 数据与实验结果

| 文件 | 内容 |
|---|---|
| [data/08_autodiff/](data/08_autodiff/) | `*_input.npz` 保存特征与样本 ID，`*_targets.npz` 保存标签与对应 ID。前缀为 train、dev 或 test。 |
| [operator_case.npz](data/08_autodiff/operator_case.npz) | 批量矩阵乘法的输入 A、B 和上游梯度 G。 |
| [meta.json](data/08_autodiff/meta.json) | 数据生成种子、噪声标准差和各组样本数。 |
| [gradients.csv](results/gradients.csv) | 不同差分步长下的坐标和方向导数误差。 |
| [best_model.npz](results/best_model.npz) | 最佳模型的四组参数、学习率、更新步数和随机种子。 |
| [loss.csv](results/loss.csv) | 选中学习率下每一步的训练与验证 MSE。 |
| [loss.png](results/loss.png) | 两条损失曲线及验证误差最低的点。 |
| [assets/images/](assets/images/) | 教程插图目录。 |

## 实验环境

以下是本次实验使用的设备和软件版本，供复现时参考。无需安装完全相同的版本。

- 硬件：Intel Core i9-12900H，16 GB 内存，NVIDIA GeForce RTX 3060 Laptop GPU
- 系统：Windows 11
- 软件：Python 3.13.9、NumPy 2.5.5、Matplotlib 3.11.2

训练在 CPU 上运行，无需独立显卡。

## 实现范围与参考

引擎参考了 [micrograd](https://github.com/karpathy/micrograd) 的计算图设计，使用 NumPy 的 float64 数组支持张量运算。反向传播从标量损失开始，批量矩阵乘法要求两个输入至少为二维。

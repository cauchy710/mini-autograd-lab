# MiniAutograd

用 NumPy 从零实现 **PyTorch 风格的反向传播**，并用它训练一个 **3 → 8 → 1 的两层神经网络**。前向运算自动构建计算图，调用一次 `loss.backward()` 即可得到全部 41 个参数的梯度，无需安装 PyTorch。

**测试集 RMSE 为 0.03467**（120 个样本）。在 4 个训练样本上对全部参数做中心差分检验，步长为 `1e-6` 时，梯度最大绝对误差为 **6.95 × 10⁻¹¹**。

**[完整教程：从计算图到网络训练](doc.md)** · [自动微分引擎](engine.py) · [梯度检验](checks.py) · [训练脚本](train.py) · [AI 使用说明](GPT辅助实现.md)

## 一次参数更新

在仓库根目录运行 `python -m pip install -r requirements.txt` 安装依赖。下面用全部 360 个训练样本做一次梯度下降。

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

在仓库根目录运行以下命令。完整检验和训练会覆盖 `results/` 中的对应文件。

| 命令 | 内容与输出 |
|---|---|
| `python checks.py --basic` | 无需数据，检查共享节点、梯度累加与基础算子 |
| `python checks.py` | 用解析公式和中心差分检验梯度，生成[误差表](results/gradients.csv) |
| `python train.py` | 训练并选模，保存[最佳参数](results/best_model.npz)、[损失记录](results/loss.csv)和[训练曲线](results/loss.png) |

## 从示例读懂反向传播

先运行 `python -m examples.manual_backward`，再对照下面的实现，观察手算的每一步如何交给引擎完成。

[手动累加梯度](examples/manual_backward.py) → [调用局部反传函数](examples/local_backward.py) → [按拓扑顺序遍历计算图](examples/topological_sort.py)

另有两个独立示例可查看 [Tensor 的内部结构](examples/tensor_basics.py) 和[单参数梯度下降](examples/demo.py)。

引擎参考了 [micrograd](https://github.com/karpathy/micrograd) 的计算图设计，使用 NumPy 的 float64 数组支持张量运算。反向传播从标量损失开始，批量矩阵乘法要求两个输入至少为二维。

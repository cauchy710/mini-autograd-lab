from pathlib import Path

import numpy as np

from engine import Tensor

ROOT = Path(__file__).resolve().parent  # 得到当前文件所在文件夹
DATA = ROOT / "data" / "08_autodiff"
if not DATA.is_dir():
    DATA = ROOT / "data" / "data" / "08_autodiff"
RESULTS = ROOT / "results"
SEED = 2404


def load_split(split):
    n = {"train": 360, "dev": 120, "test": 120}[split]
    # 确定样本量
    with (
        np.load(DATA / f"{split}_input.npz") as inputs,
        np.load(DATA / f"{split}_targets.npz") as targets,
    ):
        ids = inputs["ids"]
        if ids.shape != (n,) or not np.array_equal(ids, targets["ids"]):
            raise ValueError(f"{split}: input and target IDs do not match")
        # 确定标签和输入 ID 一致。

        X, y = inputs["X"], targets["y"]
    if X.shape != (n, 3) or y.shape != (n, 1):
        raise ValueError(f"{split}: invalid shapes {X.shape}, {y.shape}")
    return X, y


def init_params():
    rng = np.random.default_rng(SEED)  # 随机数生成器对象
    return (
        Tensor(rng.normal(0, 0.3, (3, 8))),
        Tensor(np.zeros((1, 8))),
        Tensor(rng.normal(0, 0.3, (8, 1))),
        Tensor(np.zeros((1, 1))),
    )


def loss_fn(X, y, W, b, V, c):
    H = (Tensor(X) @ W + b).tanh()
    P = H @ V + c
    error = P + Tensor(-y)
    return (error * error).mean()


def mse(X, y, W, b, V, c):
    pred = np.tanh(X @ W + b) @ V + c
    return np.mean((pred - y) ** 2)


def train(train_data, dev_data, lr, steps):
    params = init_params()
    history = []
    best_dev = np.inf
    # 到目前为止最小的验证集损失。
    for step in range(steps + 1):
        # 两个损失都对应第 step 次更新后的同一组参数。
        loss = loss_fn(*train_data, *params)
        values = [p.data for p in params]
        dev = mse(*dev_data, *values)  # 当前参数下验证集上的损失。
        history.append((step, loss.data.item(), dev))
        if dev < best_dev:
            best_dev = dev
            best_step = step
            best = [x.copy() for x in values]  # 复制数组，避免后续更新改变最佳参数。
        if step < steps:
            loss.backward()
            for p in params:
                p.data -= lr * p.grad
    return np.array(history), best_step, best


def save_curve(history, step):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    np.savetxt(
        RESULTS / "loss.csv",
        history,
        delimiter=",",
        header="step,train_mse,dev_mse",
        comments="",
        fmt=("%d", "%.12g", "%.12g"),
    )
    fig, ax = plt.subplots(figsize=(8, 4.5), layout="constrained")
    ax.semilogy(history[:, 0], history[:, 1], label="Train")
    ax.semilogy(history[:, 0], history[:, 2], label="Dev", linestyle="--")
    ax.scatter(
        step, history[step, 2], color="black", label=f"Best dev (step {step})", zorder=3
    )
    ax.set(
        xlabel="Full-batch updates",
        ylabel="MSE (log scale)",
        title="Two-layer regression",
    )
    ax.grid(alpha=0.2)
    ax.legend()
    fig.savefig(RESULTS / "loss.png", dpi=150)
    plt.close(fig)


def main():
    train_data = load_split("train")
    dev_data = load_split("dev")
    RESULTS.mkdir(exist_ok=True)
    best_dev = np.inf
    for lr in (0.01, 0.1):
        history, step, params = train(train_data, dev_data, lr, 3000)
        train_loss, dev_loss = history[step, 1:]
        print(f"lr={lr} step={step} train={train_loss:.10f} dev={dev_loss:.10f}")
        if dev_loss < best_dev:
            best_dev = dev_loss
            chosen = lr, history, step, params

    lr, history, step, (W, b, V, c) = chosen
    path = RESULTS / "best_model.npz"
    np.savez(path, W=W, b=b, V=V, c=c, lr=lr, step=step, seed=SEED)
    save_curve(history, step)

    # 选模结束后才读取测试数据，使用保存的参数评估。
    with np.load(path) as model:
        params = [model[key] for key in ("W", "b", "V", "c")]
        rmse = np.sqrt(mse(*load_split("test"), *params))
    print(f"Selected lr={lr} step={step} test RMSE={rmse:.10f}")


if __name__ == "__main__":
    main()

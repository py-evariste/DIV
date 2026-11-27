"""
训练 1D-CNN（同学 3）

流程：读取数据 (X, y) → 按 trial 划分 Train / Validation / Test
      → 建立 1D-CNN → 训练 → 记录 Train/Val Loss → 保存最好的模型

用法（在项目根目录运行）：
    python classification/train.py
    python classification/train.py --data data/processed/processed_dataset.npz --epochs 150 --augment

输出：
    data/models/cnn_ssvep.pt        模型权重 + 划分信息（evaluate.py 用同一个测试集）
    results/training_curve.png      Loss / Accuracy 曲线
    results/training_history.json   每个 epoch 的数值
"""

import sys
if hasattr(sys.stdout, "reconfigure"):
    # 中文 Windows 下把输出重定向到文件/管道时，避免 ✅ ⚠ µ 等符号报 UnicodeEncodeError
    sys.stdout.reconfigure(errors="replace")
    sys.stderr.reconfigure(errors="replace")
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import matplotlib
matplotlib.use("Agg")   # 只保存图片，不弹窗
import matplotlib.pyplot as plt

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "preprocessing"))
sys.path.insert(0, str(REPO / "classification"))

import config                          # noqa: E402
from dataset import split_by_trial     # noqa: E402
from model import SSVEPNet, normalize, count_parameters   # noqa: E402


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--data", default=str(REPO / "data" / "processed" / "processed_dataset.npz"))
    p.add_argument("--out", default=str(REPO / "data" / "models" / "cnn_ssvep.pt"))
    p.add_argument("--epochs", type=int, default=150)
    p.add_argument("--batch", type=int, default=32)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--patience", type=int, default=15, help="验证集 loss 连续多少轮不下降就提前停止")
    p.add_argument("--test-ratio", type=float, default=0.25)
    p.add_argument("--val-ratio", type=float, default=0.2)
    p.add_argument("--augment", action="store_true", help="训练时随机加高斯噪声，提高抗噪能力")
    p.add_argument("--seed", type=int, default=0)
    return p.parse_args()


def load_data(path):
    d = np.load(path)
    # 兼容两种文件：simulation/preprocess.py 输出 (data, label)，preprocessing/dataset.py 输出 (X, y)
    X = d["data"] if "data" in d else d["X"]
    y = d["label"] if "label" in d else d["y"]
    trial_id = d["trial_id"]
    return X, y, trial_id


def accuracy(logits, y):
    return (logits.argmax(1) == y).float().mean().item()


def run_epoch(model, X, y, loss_fn, optimizer=None, batch=32, augment=False, rng=None):
    """训练（optimizer 不为 None）或验证一个 epoch，返回平均 loss 和准确率"""
    training = optimizer is not None
    model.train(training)
    idx = rng.permutation(len(X)) if training else np.arange(len(X))
    total_loss, total_correct = 0.0, 0

    for s in range(0, len(X), batch):
        b = idx[s:s + batch]
        xb = X[b]
        if training and augment:
            # 数据增强：加入 0~1 倍信号标准差的高斯噪声（数据已标准化，标准差约为 1）
            scale = rng.uniform(0, 1.0, size=(len(b), 1, 1)).astype(np.float32)
            xb = normalize(xb + scale * rng.standard_normal(xb.shape).astype(np.float32))
        xb = torch.from_numpy(xb)
        yb = torch.from_numpy(y[b])

        with torch.set_grad_enabled(training):
            logits = model(xb)
            loss = loss_fn(logits, yb)
            if training:
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()

        total_loss += loss.item() * len(b)
        total_correct += (logits.argmax(1) == yb).sum().item()

    return total_loss / len(X), total_correct / len(X)


def main():
    args = parse_args()
    rng = np.random.default_rng(args.seed)
    torch.manual_seed(args.seed)

    # ---------- 1. 读取数据 ----------
    X, y, trial_id = load_data(args.data)
    # 数据来源（原始录制文件），旧版数据文件里没有
    with np.load(args.data) as d:
        source = str(d["source"]) if "source" in d else None
    print(f"数据：X {X.shape}，{len(np.unique(trial_id))} 个 trial，每类窗口数 {np.bincount(y).tolist()}")

    # ---------- 2. 按 trial 划分 Train / Val / Test ----------
    # 同一个 trial 切出的窗口高度重叠，必须整体分到同一边，否则准确率虚高
    Xtr, ytr, ttr, Xte, yte, tte = split_by_trial(X, y, trial_id, args.test_ratio, seed=args.seed)
    Xtr, ytr, ttr, Xva, yva, tva = split_by_trial(Xtr, ytr, ttr, args.val_ratio, seed=args.seed + 1)
    print(f"Train {len(Xtr)} 窗口 / {len(np.unique(ttr))} trial，"
          f"Val {len(Xva)} / {len(np.unique(tva))}，Test {len(Xte)} / {len(np.unique(tte))}")

    Xtr, Xva = normalize(Xtr), normalize(Xva)
    ytr, yva = ytr.astype(np.int64), yva.astype(np.int64)

    # ---------- 3. 建立 1D-CNN ----------
    model = SSVEPNet(n_channels=X.shape[1], n_classes=len(config.FREQS))
    print(f"模型参数量：{count_parameters(model)}")
    loss_fn = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr, weight_decay=1e-4)

    # ---------- 4. 训练，记录 Train / Val Loss ----------
    history = {"train_loss": [], "val_loss": [], "train_acc": [], "val_acc": []}
    best_val, best_state, best_epoch, wait = np.inf, None, 0, 0

    for epoch in range(1, args.epochs + 1):
        tr_loss, tr_acc = run_epoch(model, Xtr, ytr, loss_fn, optimizer, args.batch, args.augment, rng)
        va_loss, va_acc = run_epoch(model, Xva, yva, loss_fn, None, args.batch, rng=rng)
        for k, v in zip(history, (tr_loss, va_loss, tr_acc, va_acc)):
            history[k].append(v)

        if epoch % 5 == 0 or epoch == 1:
            print(f"epoch {epoch:3d}  train loss {tr_loss:.3f} acc {tr_acc:.3f}  |  "
                  f"val loss {va_loss:.3f} acc {va_acc:.3f}")

        # 早停：保存验证集 loss 最低的模型
        if va_loss < best_val - 1e-4:
            best_val, best_epoch, wait = va_loss, epoch, 0
            best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
        else:
            wait += 1
            if wait >= args.patience:
                print(f"验证集 loss 连续 {args.patience} 轮没有下降，在第 {epoch} 轮停止")
                break

    # ---------- 5. 保存模型 ----------
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    torch.save({
        "state_dict": best_state,
        "model_args": {"n_channels": int(X.shape[1]), "n_classes": len(config.FREQS)},
        "freqs": config.FREQS,
        "data_path": str(args.data),
        "source": source,
        "seed": args.seed,
        "test_ratio": args.test_ratio,
        "test_trials": np.unique(tte).tolist(),
        "best_epoch": best_epoch,
        "augment": args.augment,
    }, out)
    print(f"✅ 已保存最佳模型（第 {best_epoch} 轮，val loss {best_val:.3f}）：{out}")

    # ---------- 6. 画 Loss / Accuracy 曲线 ----------
    results = REPO / "results"
    results.mkdir(exist_ok=True)
    with open(results / "training_history.json", "w", encoding="utf-8") as f:
        json.dump(history, f, indent=1)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4))
    epochs = np.arange(1, len(history["train_loss"]) + 1)
    ax1.plot(epochs, history["train_loss"], label="Train")
    ax1.plot(epochs, history["val_loss"], label="Validation")
    ax1.axvline(best_epoch, color="gray", ls=":", label=f"best epoch {best_epoch}")
    ax1.set_xlabel("Epoch"); ax1.set_ylabel("Loss"); ax1.set_title("Loss"); ax1.legend()
    ax2.plot(epochs, history["train_acc"], label="Train")
    ax2.plot(epochs, history["val_acc"], label="Validation")
    ax2.set_ylim(0, 1.05)
    ax2.set_xlabel("Epoch"); ax2.set_ylabel("Accuracy"); ax2.set_title("Accuracy"); ax2.legend()
    plt.tight_layout()
    plt.savefig(results / "training_curve.png", dpi=120)
    print(f"✅ 训练曲线：{results / 'training_curve.png'}")


if __name__ == "__main__":
    main()

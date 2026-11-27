"""
模型评估 + 抗噪实验（同学 4）

流程：加载模型 → 输入 X_test → 得到预测 → 和真实标签对比 → 输出评测指标
同时用 CCA 在同一个测试集上做对比，并测试不同高斯噪声水平下的准确率。

用法（在项目根目录运行，先运行 classification/train.py）：
    python classification/evaluate.py
    python classification/evaluate.py --model data/models/cnn_ssvep.pt

输出（results/ 文件夹）：
    confusion_cnn.png / confusion_cca.png   干净测试集上的混淆矩阵
    confusion_cnn_high.png                  高噪声下 CNN 的混淆矩阵
    noise_robustness.png                    准确率随噪声变化的对比曲线
    evaluation_report.md                    实验对比报告（表格）
    evaluation_metrics.json                 所有数值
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
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "preprocessing"))
sys.path.insert(0, str(REPO / "classification"))

import config                                   # noqa: E402
from dataset import split_by_trial              # noqa: E402
from preprocessing import preprocess_dataset    # noqa: E402
from cca import CCAClassifier, confusion_matrix  # noqa: E402
from model import SSVEPNet, normalize           # noqa: E402

# 噪声水平：噪声标准差 = 系数 × 该窗口信号本身的标准差
NOISE_LEVELS = {"clean": 0.0, "low": 0.5, "medium": 1.0, "high": 2.0, "very high": 4.0}
N_REPEATS = 3   # 每个噪声水平重复几次（随机噪声不同），取平均


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--model", default=str(REPO / "data" / "models" / "cnn_ssvep.pt"))
    p.add_argument("--data", default=None, help="默认使用训练时记录的数据文件")
    return p.parse_args()


# ------------------------------------------------------------
# 指标
# ------------------------------------------------------------

def metrics(y_true, y_pred, n_classes):
    """Accuracy、每类 Precision / Recall / F1，以及宏平均"""
    cm = confusion_matrix(y_true, y_pred, n_classes)
    tp = np.diag(cm).astype(float)
    precision = np.divide(tp, cm.sum(axis=0), out=np.zeros(n_classes), where=cm.sum(axis=0) > 0)
    recall = np.divide(tp, cm.sum(axis=1), out=np.zeros(n_classes), where=cm.sum(axis=1) > 0)
    f1 = np.divide(2 * precision * recall, precision + recall,
                   out=np.zeros(n_classes), where=(precision + recall) > 0)
    return {
        "accuracy": float(tp.sum() / cm.sum()),
        "precision": float(precision.mean()),
        "recall": float(recall.mean()),
        "f1": float(f1.mean()),
        "per_class": {
            f"{f}Hz": {"precision": float(p), "recall": float(r), "f1": float(s)}
            for f, p, r, s in zip(config.FREQS, precision, recall, f1)
        },
        "confusion": cm.tolist(),
    }


def plot_confusion(cm, title, path):
    cm = np.asarray(cm)
    labels = [f"{f} Hz" for f in config.FREQS]
    fig, ax = plt.subplots(figsize=(5.2, 4.6))
    im = ax.imshow(cm, cmap="Blues")
    ax.set_xticks(range(len(labels)), labels)
    ax.set_yticks(range(len(labels)), labels)
    ax.set_xlabel("Predicted")
    ax.set_ylabel("Real")
    ax.set_title(title)
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            ax.text(j, i, cm[i, j], ha="center", va="center",
                    color="white" if cm[i, j] > cm.max() / 2 else "black")
    fig.colorbar(im, ax=ax, fraction=0.046)
    plt.tight_layout()
    plt.savefig(path, dpi=120)
    plt.close(fig)


# ------------------------------------------------------------
# 预测
# ------------------------------------------------------------

def predict_cnn(model, X):
    model.eval()
    with torch.no_grad():
        logits = model(torch.from_numpy(normalize(X)))
    return logits.argmax(1).numpy()


def add_noise(X, factor, rng):
    """加高斯噪声后重新做预处理（模拟真实采集里混入的宽带噪声）"""
    if factor == 0:
        return X
    std = X.std(axis=-1, keepdims=True)
    noisy = X + factor * std * rng.standard_normal(X.shape)
    return preprocess_dataset(noisy, fs=config.FS)


def rel(path):
    """报告里显示相对项目根目录的路径"""
    try:
        return Path(path).resolve().relative_to(REPO).as_posix()
    except ValueError:
        return str(path)


def source_text(source):
    """报告里的数据来源：原始文件名 + 仿真 / 真实"""
    if not source:
        return "未记录（旧版数据文件，重新运行 simulation/preprocess.py 后会记录）"
    kind = "仿真数据" if "simulated" in source.replace("\\", "/").split("/") else "真实录制数据"
    return f"{source}（{kind}）"


def main():
    args = parse_args()

    # ---------- 1. 加载模型 ----------
    ckpt = torch.load(args.model, map_location="cpu", weights_only=False)
    model = SSVEPNet(**ckpt["model_args"])
    model.load_state_dict(ckpt["state_dict"])
    print(f"已加载模型：{args.model}（第 {ckpt['best_epoch']} 轮）")

    # ---------- 2. 取出和训练时完全相同的测试集 ----------
    data_path = args.data or ckpt["data_path"]
    d = np.load(data_path)
    X = d["data"] if "data" in d else d["X"]
    y = d["label"] if "label" in d else d["y"]
    trial_id = d["trial_id"]
    source = str(d["source"]) if "source" in d else None
    print(f"数据来源：{source_text(source)}")
    if source and ckpt.get("source") and source != ckpt["source"]:
        print(f"⚠ 数据来源和训练时不一致（训练用的是 {ckpt['source']}），模型可能不是用这份数据训练的")
    _, _, _, Xte, yte, tte = split_by_trial(X, y, trial_id, ckpt["test_ratio"], seed=ckpt["seed"])
    if sorted(np.unique(tte).tolist()) != sorted(ckpt["test_trials"]):
        print("⚠ 测试集和训练时记录的不一致，请确认数据文件没有变化")
    print(f"测试集：{len(Xte)} 个窗口，{len(np.unique(tte))} 个 trial")

    n_classes = len(config.FREQS)
    cca = CCAClassifier()
    results = REPO / "results"
    results.mkdir(exist_ok=True)

    # ---------- 3. 干净测试集上的指标 ----------
    clean = {
        "CNN": metrics(yte, predict_cnn(model, Xte), n_classes),
        "CCA": metrics(yte, cca.predict(Xte), n_classes),
    }
    plot_confusion(clean["CNN"]["confusion"], "1D-CNN (clean test set)", results / "confusion_cnn.png")
    plot_confusion(clean["CCA"]["confusion"], "CCA (clean test set)", results / "confusion_cca.png")

    # ---------- 4. 抗噪实验 ----------
    rng = np.random.default_rng(123)
    noise = {name: {"CNN": [], "CCA": []} for name in NOISE_LEVELS}
    high_cm = np.zeros((n_classes, n_classes), dtype=int)
    for name, factor in NOISE_LEVELS.items():
        repeats = 1 if factor == 0 else N_REPEATS
        for _ in range(repeats):
            Xn = add_noise(Xte, factor, rng)
            p_cnn = predict_cnn(model, Xn)
            noise[name]["CNN"].append(float((p_cnn == yte).mean()))
            noise[name]["CCA"].append(float((cca.predict(Xn) == yte).mean()))
            if name == "high":
                high_cm += confusion_matrix(yte, p_cnn, n_classes)
        print(f"噪声 {name:9s}（{factor:.1f}×）  CNN {np.mean(noise[name]['CNN']):.3f}   "
              f"CCA {np.mean(noise[name]['CCA']):.3f}")
    plot_confusion(high_cm, "1D-CNN (high noise, 2.0x)", results / "confusion_cnn_high.png")

    # 准确率随噪声变化的曲线
    fig, ax = plt.subplots(figsize=(6.5, 4))
    xs = list(NOISE_LEVELS.values())
    for name, marker in (("CNN", "o"), ("CCA", "s")):
        ys = [np.mean(noise[k][name]) for k in NOISE_LEVELS]
        ax.plot(xs, ys, marker=marker, label=name)
    ax.axhline(1 / n_classes, color="gray", ls=":", label="chance (25%)")
    ax.set_xticks(xs, [f"{k}\n{v:g}x" for k, v in NOISE_LEVELS.items()])
    ax.set_ylim(0, 1.05)
    ax.set_ylabel("Accuracy")
    ax.set_title("Noise robustness (2 s windows)")
    ax.legend()
    plt.tight_layout()
    plt.savefig(results / "noise_robustness.png", dpi=120)
    plt.close(fig)

    # ---------- 5. 保存数值和报告 ----------
    summary = {"clean": clean, "noise": {k: {m: float(np.mean(v)) for m, v in d_.items()}
                                         for k, d_ in noise.items()},
               "noise_levels": NOISE_LEVELS, "model": args.model, "data": str(data_path),
               "source": source,
               "n_test_windows": int(len(Xte)), "n_test_trials": int(len(np.unique(tte)))}
    with open(results / "evaluation_metrics.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=1, ensure_ascii=False)

    lines = [
        "# 模型评估与抗噪实验报告",
        "",
        f"- 数据：`{rel(data_path)}`",
        f"- 数据来源：{source_text(source)}",
        f"- 测试集：{len(Xte)} 个 2 秒窗口，来自 {len(np.unique(tte))} 个 trial（按 trial 划分，和训练集不重叠）",
        f"- CNN 模型：`{rel(args.model)}`（第 {ckpt['best_epoch']} 轮，训练时数据增强：{'是' if ckpt['augment'] else '否'}）",
        "",
        "## 1. 干净测试集",
        "",
        "| 方法 | Accuracy | Precision | Recall | F1 |",
        "| :--- | ---: | ---: | ---: | ---: |",
    ]
    for m in ("CNN", "CCA"):
        r = clean[m]
        lines.append(f"| {m} | {r['accuracy']:.3f} | {r['precision']:.3f} | {r['recall']:.3f} | {r['f1']:.3f} |")
    lines += ["", "### CNN 每类指标", "", "| 频率 | Precision | Recall | F1 |", "| :--- | ---: | ---: | ---: |"]
    for f, r in clean["CNN"]["per_class"].items():
        lines.append(f"| {f} | {r['precision']:.3f} | {r['recall']:.3f} | {r['f1']:.3f} |")
    lines += ["", "### CNN 混淆矩阵（行 = 真实，列 = 预测）", "",
              "| 真实 \\ 预测 | " + " | ".join(f"{f} Hz" for f in config.FREQS) + " |",
              "| :--- |" + " ---: |" * n_classes]
    for f, row in zip(config.FREQS, clean["CNN"]["confusion"]):
        lines.append(f"| **{f} Hz** | " + " | ".join(str(v) for v in row) + " |")
    lines += ["", "## 2. 噪声敏感性", "",
              "噪声标准差 = 系数 × 每个窗口信号本身的标准差，加噪后重新滤波；每个水平重复 "
              f"{N_REPEATS} 次取平均。", "",
              "| 噪声水平 | 系数 | CNN Accuracy | CCA Accuracy |", "| :--- | ---: | ---: | ---: |"]
    for k, v in NOISE_LEVELS.items():
        lines.append(f"| {k} | {v:g}× | {summary['noise'][k]['CNN']:.3f} | {summary['noise'][k]['CCA']:.3f} |")
    lines += ["", "图：`confusion_cnn.png`、`confusion_cca.png`、`confusion_cnn_high.png`、"
              "`noise_robustness.png`、`training_curve.png`", ""]
    (results / "evaluation_report.md").write_text("\n".join(lines), encoding="utf-8")

    print(f"\n干净测试集  CNN acc {clean['CNN']['accuracy']:.3f}  F1 {clean['CNN']['f1']:.3f}  |  "
          f"CCA acc {clean['CCA']['accuracy']:.3f}  F1 {clean['CCA']['f1']:.3f}")
    print(f"✅ 报告和图表已保存到 {results}")


if __name__ == "__main__":
    main()

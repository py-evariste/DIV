"""
Classification SSVEP par CCA / 用 CCA 识别 SSVEP

原理：为每个候选频率构造参考信号（基频和谐波的 sin、cos），
计算一段 EEG 和每组参考信号的典型相关系数，系数最大的频率就是答案。
不需要训练，可以直接用在真实数据上。

用法（在仿真或真实数据集上评估）：
    python cca.py ../data/processed/dataset.npz
"""

import sys
from pathlib import Path
import numpy as np

import config


def reference_signals(freq, n_samples, fs=config.FS, n_harmonics=config.N_HARMONICS):
    """
    Signaux de référence / 参考信号
    返回形状 (2*n_harmonics, n_samples)：sin(2πhft), cos(2πhft), h = 1..n_harmonics
    """
    t = np.arange(n_samples) / fs
    refs = []
    for h in range(1, n_harmonics + 1):
        refs.append(np.sin(2 * np.pi * h * freq * t))
        refs.append(np.cos(2 * np.pi * h * freq * t))
    return np.array(refs)


def canonical_corr(X, Y):
    """
    Plus grande corrélation canonique entre X et Y.
    计算 X 和 Y 之间最大的典型相关系数。
    X: (通道数, 采样点数)    Y: (参考信号数, 采样点数)
    """
    Xc = X - X.mean(axis=1, keepdims=True)
    Yc = Y - Y.mean(axis=1, keepdims=True)
    # QR 分解后，两组正交基之间夹角的余弦就是典型相关系数
    qx, _ = np.linalg.qr(Xc.T)
    qy, _ = np.linalg.qr(Yc.T)
    s = np.linalg.svd(qx.T @ qy, compute_uv=False)
    return float(np.clip(s[0], 0, 1))


class CCAClassifier:
    """
    Classifieur CCA / CCA 分类器

    threshold：四个系数都低于阈值时返回 None（用户没看任何方块 → 鼠标不动）。
    """

    def __init__(self, freqs=config.FREQS, fs=config.FS,
                 n_harmonics=config.N_HARMONICS, threshold=None):
        self.freqs = list(freqs)
        self.fs = fs
        self.n_harmonics = n_harmonics
        self.threshold = threshold
        self._refs = {}

    def _get_refs(self, n_samples):
        if n_samples not in self._refs:
            self._refs[n_samples] = [
                reference_signals(f, n_samples, self.fs, self.n_harmonics)
                for f in self.freqs
            ]
        return self._refs[n_samples]

    def scores(self, eeg):
        """Coefficients pour chaque fréquence / 每个频率的相关系数"""
        refs = self._get_refs(eeg.shape[-1])
        return np.array([canonical_corr(eeg, r) for r in refs])

    def predict_one(self, eeg):
        """
        Retourne l'indice de classe (0..3) ou None.
        返回类别下标 0~3；低于阈值返回 None。
        """
        sc = self.scores(eeg)
        k = int(np.argmax(sc))
        if self.threshold is not None and sc[k] < self.threshold:
            return None
        return k

    def predict(self, X):
        """X: (N, 通道数, 采样点数) → (N,) 类别下标"""
        return np.array([int(np.argmax(self.scores(x))) for x in X])


def confusion_matrix(y_true, y_pred, n_classes):
    cm = np.zeros((n_classes, n_classes), dtype=int)
    for t, p in zip(y_true, y_pred):
        cm[t, p] += 1
    return cm


if __name__ == "__main__":
    default = Path(__file__).resolve().parents[1] / "data" / "processed" / "dataset.npz"
    path = sys.argv[1] if len(sys.argv) > 1 else default
    d = np.load(path)
    # 兼容两种文件：dataset.py 输出 (X, y)，simulation/preprocess.py 输出 (data, label)
    X = d["X"] if "X" in d else d["data"]
    y = d["y"] if "y" in d else d["label"]

    clf = CCAClassifier()
    y_pred = clf.predict(X)

    acc = (y_pred == y).mean()
    cm = confusion_matrix(y, y_pred, len(config.FREQS))

    print(f"CCA 准确率：{acc:.3f}（{len(y)} 个 {config.WINDOW_SEC:g} 秒窗口）")
    print("混淆矩阵（行=真实，列=预测）：")
    header = "        " + "".join(f"{f:>6}Hz" for f in config.FREQS)
    print(header)
    for f, row in zip(config.FREQS, cm):
        print(f"{f:>5}Hz " + "".join(f"{v:>8}" for v in row))

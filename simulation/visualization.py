import sys
if hasattr(sys.stdout, "reconfigure"):
    # 中文 Windows 下把输出重定向到文件/管道时，避免 ✅ ⚠ µ 等符号报 UnicodeEncodeError
    sys.stdout.reconfigure(errors="replace")
    sys.stderr.reconfigure(errors="replace")
import numpy as np
from pathlib import Path
import matplotlib.pyplot as plt
from scipy.signal import welch

#加载处理好的数据
REPO = Path(__file__).resolve().parents[1]
data_file = np.load(REPO / "data" / "processed" / "processed_dataset.npz")
X = data_file["data"]     # (窗口数, 2, 500)
y = data_file["label"]    # 0~3
fs = 250
freqs = [10, 12, 15, 18]

# 每个频率一张子图：把这一类所有窗口的 O1 功率谱取平均
fig, axes = plt.subplots(2, 2, figsize=(10, 7), sharex=True)
for k, (ax, f_target) in enumerate(zip(axes.flat, freqs)):
    f, psd = welch(X[y == k, 0, :], fs=fs, nperseg=X.shape[-1], axis=-1)
    ax.plot(f, psd.mean(axis=0))
    ax.axvline(f_target, color='r', ls='--', label=f"{f_target}Hz")
    ax.axvline(2 * f_target, color='r', ls=':', label=f"{2*f_target}Hz (2nd harmonic)")
    ax.set_xlim(0, 45)
    ax.set_title(f"Target {f_target} Hz (O1)")
    ax.legend(fontsize=8)
for ax in axes[1]:
    ax.set_xlabel("Frequency (Hz)")
for ax in axes[:, 0]:
    ax.set_ylabel("PSD")
fig.suptitle("Power Spectrum Density")
plt.tight_layout()
plt.savefig(REPO / "data" / "processed" / "psd.png", dpi=120)
plt.show()
print("✅频谱图绘制完成（data/processed/psd.png），观察：红色虚线位置有没有峰值")

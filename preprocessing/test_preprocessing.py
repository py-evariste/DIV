import numpy as np
import matplotlib.pyplot as plt

from preprocessing import preprocess_eeg


# ==========================================
# 参数
# ==========================================

# 采样率：250 Hz
FS = 250

# 信号长度：2 秒
DURATION = 2

# 创建时间轴
t = np.arange(
    0,
    DURATION,
    1 / FS
)


# ==========================================
# 临时测试 EEG 信号
# ==========================================

# 固定随机种子，保证每次运行结果一致
np.random.seed(42)


# O1 通道
# 10 Hz：主要 SSVEP 频率
# 20 Hz：二次谐波
# 随机噪声：模拟 EEG 中的噪声
o1 = (
    1.0 * np.sin(2 * np.pi * 10 * t)
    + 0.3 * np.sin(2 * np.pi * 20 * t)
    + 0.8 * np.random.randn(len(t))
)


# O2 通道
# 使用略微不同的振幅和相位
# 模拟 O1 和 O2 两个通道之间的差异
o2 = (
    0.9 * np.sin(2 * np.pi * 10 * t + 0.3)
    + 0.25 * np.sin(2 * np.pi * 20 * t)
    + 0.8 * np.random.randn(len(t))
)


# 合并 O1 和 O2
# 数据形状：(2 个通道, 500 个采样点)
eeg = np.stack([o1, o2])


print("EEG brut :")
print(eeg.shape)


# ==========================================
# EEG 预处理
# ==========================================

processed = preprocess_eeg(
    eeg,
    fs=FS
)


print("EEG prétraité :")
print(processed.shape)


# ==========================================
# 可视化
# ==========================================

plt.figure(figsize=(10, 5))


# 绘制原始 O1 信号
plt.plot(
    t,
    eeg[0],
    label="O1 brut",
    alpha=0.5
)


# 绘制预处理后的 O1 信号
plt.plot(
    t,
    processed[0],
    label="O1 prétraité"
)


# X 轴：时间
plt.xlabel("Temps (s)")

# Y 轴：幅值
plt.ylabel("Amplitude")

# 图的标题
plt.title("Prétraitement du signal EEG")

# 显示图例
plt.legend()

# 自动调整图的布局
plt.tight_layout()

# 显示图像
plt.show()
# ==========================================
# Analyse fréquentielle FFT
# FFT 频谱分析
# ==========================================

# 计算原始 O1 信号的 FFT
fft_raw = np.fft.rfft(eeg[0])

# 计算预处理后 O1 信号的 FFT
fft_processed = np.fft.rfft(processed[0])

# 生成对应的频率坐标
frequencies = np.fft.rfftfreq(
    len(eeg[0]),
    d=1 / FS
)

# 计算 FFT 幅值
amplitude_raw = np.abs(fft_raw)
amplitude_processed = np.abs(fft_processed)


# ==========================================
# 绘制频谱
# ==========================================

plt.figure(figsize=(10, 5))

# 原始 EEG 的频谱
plt.plot(
    frequencies,
    amplitude_raw,
    label="O1 brut",
    alpha=0.5
)

# 预处理后 EEG 的频谱
plt.plot(
    frequencies,
    amplitude_processed,
    label="O1 prétraité"
)

# 只观察 0–60 Hz
plt.xlim(0, 60)

plt.xlabel("Fréquence (Hz)")
plt.ylabel("Amplitude")

plt.title(
    "Spectre fréquentiel du signal EEG"
)

plt.legend()
plt.tight_layout()

plt.show()
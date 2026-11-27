"""
实时查看脑电（对应参考项目的 Code/computer/plot_data.py）

读 enobio_to_lsl.py 发出的 LSL 流，所以可以和 record_session.py
同时运行。上半部分是最近 5 秒的波形（已做 1~45 Hz 带通，方便看），
下半部分是最近 4 秒的功率谱，红色虚线标出 10/12/15/18 Hz：
盯着某个方块时，对应频率上应该出现一个尖峰。

用途：
    1. 检查电极接触：波形应该在几十 µV 以内上下波动，不应该是一条直线或巨大的方波
    2. 检查 50 Hz 干扰：功率谱 50 Hz 处不应该特别高（本图只画到 45 Hz，看波形是否有密集的抖动）
    3. 检查 SSVEP：运行 stimulus/SSVEP.py，盯着一个方块，看功率谱的尖峰

用法（先运行 enobio_to_lsl.py）：
    python acquisition/live_view.py
"""

import sys
if hasattr(sys.stdout, "reconfigure"):
    # 中文 Windows 下把输出重定向到文件/管道时，避免 ✅ ⚠ µ 等符号报 UnicodeEncodeError
    sys.stdout.reconfigure(errors="replace")
    sys.stderr.reconfigure(errors="replace")
import sys
from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation
from scipy.signal import butter, sosfiltfilt, welch
from pylsl import StreamInlet, resolve_byprop

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "preprocessing"))
import config   # noqa: E402

SHOW_SEC = 5
PSD_SEC = 4


def main():
    plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]   # 中文标题
    print("查找 EnobioEEG 流（先运行 enobio_to_lsl.py）...")
    streams = resolve_byprop("name", "EnobioEEG", timeout=10) or resolve_byprop("type", "EEG", timeout=2)
    if not streams:
        print("❌ 没找到 EEG 流")
        return
    inlet = StreamInlet(streams[0])
    info = inlet.info()
    fs = int(info.nominal_srate())
    n_ch = info.channel_count()
    names = []
    ch = info.desc().child("channels").child("channel")
    for _ in range(n_ch):
        names.append(ch.child_value("label") or f"CH{len(names) + 1}")
        ch = ch.next_sibling()
    print(f"✅ {info.name()}：{names}，{fs} Hz")

    buf = np.zeros((n_ch, fs * SHOW_SEC))
    sos = butter(4, [1, 45], btype="bandpass", fs=fs, output="sos")
    t = np.arange(buf.shape[1]) / fs - SHOW_SEC

    fig, (ax_wave, ax_psd) = plt.subplots(2, 1, figsize=(10, 8))
    wave_lines = [ax_wave.plot(t, buf[i] + 0, lw=0.8, label=names[i])[0] for i in range(n_ch)]
    ax_wave.set_xlabel("time (s)")
    ax_wave.set_ylabel("µV (1–45 Hz, offset per channel)")
    ax_wave.legend(loc="upper left")
    psd_lines = [ax_psd.semilogy([1], [1], label=names[i])[0] for i in range(n_ch)]
    for f in config.FREQS:
        ax_psd.axvline(f, color="r", ls="--", lw=0.8)
    ax_psd.set_xlim(3, 45)
    ax_psd.set_xlabel("frequency (Hz)")
    ax_psd.set_ylabel("PSD (µV²/Hz)")
    ax_psd.legend(loc="upper right")
    title = fig.suptitle("")

    def update(_):
        nonlocal buf
        data, ts = inlet.pull_chunk(timeout=0.0, max_samples=fs * SHOW_SEC)
        if ts:
            new = np.asarray(data).T
            buf = np.concatenate([buf, new], axis=1)[:, -fs * SHOW_SEC:]
        shown = sosfiltfilt(sos, buf, axis=-1)
        spread = max(20.0, 4 * np.std(shown))
        for i, line in enumerate(wave_lines):
            line.set_ydata(shown[i] - i * spread)
        ax_wave.set_ylim(-(n_ch - 0.5) * spread, 0.5 * spread)
        f, p = welch(buf[:, -fs * PSD_SEC:], fs=fs, nperseg=fs * 2, axis=-1)
        for i, line in enumerate(psd_lines):
            line.set_data(f, p[i] + 1e-12)
        band = (f >= 3) & (f <= 45)
        ax_psd.set_ylim(p[:, band].min() * 0.5 + 1e-12, p[:, band].max() * 2 + 1e-12)
        # 在 4 个刺激频率里找功率最大的，给个提示
        k = int(np.argmax([p[:, np.argmin(abs(f - fr))].mean() for fr in config.FREQS]))
        title.set_text(f"峰值最强的刺激频率：{config.FREQS[k]} Hz")
        return wave_lines + psd_lines + [title]

    _anim = FuncAnimation(fig, update, interval=200, blit=False, cache_frame_data=False)
    plt.tight_layout()
    plt.show()


if __name__ == "__main__":
    main()

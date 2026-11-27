import sys
if hasattr(sys.stdout, "reconfigure"):
    # 中文 Windows 下把输出重定向到文件/管道时，避免 ✅ ⚠ µ 等符号报 UnicodeEncodeError
    sys.stdout.reconfigure(errors="replace")
    sys.stderr.reconfigure(errors="replace")
import numpy as np
from pathlib import Path

OUT = Path(__file__).resolve().parents[1] / "data" / "simulated" / "sim_raw_eeg.npz"
OUT.parent.mkdir(parents=True, exist_ok=True)

# =========参数，和刺激程序 SSVEP_offline_acquire.py 保持一致=========
fs = 250          #采样率
cue_dur = 1       #提示红框1秒
stim_dur = 6      #单次刺激6秒
rest_dur = 2      #休息2秒
n_repeat = 10     #每个频率10次 → 40个trial
ch_names = ["O1", "O2"]   #只用 O1/O2 两个通道
n_chan = len(ch_names)
# trigger：1=10Hz，2=12Hz，3=15Hz，4=18Hz
trigger_codes = {1:10, 2:12, 3:15, 4:18}

rng = np.random.default_rng(42)

# 随机顺序：每一轮4个频率各一次，轮内打乱（和刺激程序一样）
codes = []
for _ in range(n_repeat):
    block = [1, 2, 3, 4]
    rng.shuffle(block)
    codes += block

# 总时长：开头留2秒 + 每个trial(提示+刺激+休息)
lead = 2
total_time = lead + len(codes) * (cue_dur + stim_dur + rest_dur)
n_samples = int(fs * total_time)
t = np.arange(n_samples) / fs

# 时间戳：模拟 LSL 时钟（从一个任意的起点开始）
t0 = 1000.0
eeg_ts = t0 + t

# ========= 背景噪声（单位：微伏 µV）=========
# 白噪声 + 1/f 风格的低频漂移 + 10Hz 左右的 alpha 节律 + 50Hz 工频干扰
eeg = 4.0 * rng.standard_normal((n_chan, n_samples))
eeg += np.cumsum(rng.standard_normal((n_chan, n_samples)), axis=1) * 0.05   #低频漂移
alpha_amp = 1.5 * (1 + 0.5 * np.sin(2 * np.pi * 0.1 * t))
eeg += alpha_amp * np.sin(2 * np.pi * 9.5 * t + rng.uniform(0, 2*np.pi, (n_chan, 1)))
eeg += 3.0 * np.sin(2 * np.pi * 50 * t)

# ========= 每个trial加入 SSVEP 响应 =========
marker_codes, marker_ts = [], []
start_t = lead
for code in codes:
    freq = trigger_codes[code]
    stim_start = start_t + cue_dur
    stim_end = stim_start + stim_dur
    i0, i1 = int(stim_start * fs), int(stim_end * fs)

    # 视觉延迟约 0.1 秒后才出现响应
    lag = int(0.1 * fs)
    tt = t[i0 + lag:i1]
    # 基频 + 二倍频，O1/O2 相位略有不同
    for ch in range(n_chan):
        phase = 0.3 * ch
        eeg[ch, i0 + lag:i1] += (1.5 * np.sin(2 * np.pi * freq * tt + phase)
                                 + 0.6 * np.sin(2 * np.pi * 2 * freq * tt + phase))

    # trigger：开始=code，结束=0
    marker_codes += [code, 0]
    marker_ts += [eeg_ts[i0], eeg_ts[i1]]

    start_t = stim_end + rest_dur

# 实验结束标记
marker_codes.append(99)
marker_ts.append(eeg_ts[-1])

# 保存：格式和 record_session.py 录制的真实数据完全一样
np.savez(OUT, eeg=eeg, eeg_ts=eeg_ts,
         marker_codes=np.asarray(marker_codes), marker_ts=np.asarray(marker_ts),
         fs=fs, ch_names=np.asarray(ch_names))
print(f"✅模拟EEG原始数据生成完成，文件：{OUT}")
print(f"EEG {eeg.shape}，一共 {len(codes)} 个trial，顺序：{codes}")

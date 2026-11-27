"""
Construction du dataset / 构建数据集

输入：一场实验的录制文件（record_session.py 或 simulate_EEG.py 生成）
处理：
    1. 对整段连续 EEG 做预处理（先滤波再切，避免短窗口的边缘效应）
    2. 按 trigger 找到每个 trial（1~4 开始，到下一个 marker（0、99 或下一个 1~4）结束，最长 6 s）
    3. 每个 trial 去掉开头 0.5 s，再按 2 s 窗口、0.5 s 步长滑动切片
输出：
    X        (窗口数, 通道数, 500)
    y        (窗口数,)  类别 0~3，对应 FREQS = [10, 12, 15, 18]
    trial_id (窗口数,)  这个窗口来自第几个 trial，划分训练/测试集时要用

用法：
    python dataset.py ../data/simulated/sim_raw_eeg.npz ../data/processed/dataset.npz
"""

import sys
if hasattr(sys.stdout, "reconfigure"):
    # 中文 Windows 下把输出重定向到文件/管道时，避免 ✅ ⚠ µ 等符号报 UnicodeEncodeError
    sys.stdout.reconfigure(errors="replace")
    sys.stderr.reconfigure(errors="replace")
import sys
from pathlib import Path
import numpy as np

import config
from preprocessing import preprocess_eeg

DATA_DIR = Path(__file__).resolve().parents[1] / "data"

# trial 结束时间的容差（秒）：刺激程序在最后一帧翻转后才发 0，
# 所以 0 比 6.0 s 早约 1 帧（240 Hz 下约 4 ms），不加容差每个 trial 会少切一个窗口
END_TOL_SEC = 0.01


def find_trials(marker_codes, marker_ts, stim_duration=config.STIM_DURATION):
    """
    Trouver les essais à partir des triggers.
    根据 trigger 找出每个 trial 的 (开始时间, 结束时间, 频率)。
    """
    trials = []
    for i, code in enumerate(marker_codes):
        if code not in config.TRIGGER_TO_FREQ:
            continue
        start = marker_ts[i]
        # 结束时间：后面第一个 marker（0 = 闪烁结束，99 = 按 Esc 中途退出，或下一个 trial 的 1~4），
        # 但最长不超过标准刺激时长；后面没有 marker 就用标准刺激时长
        end = start + stim_duration
        if i + 1 < len(marker_codes):
            end = min(end, marker_ts[i + 1])
        trials.append((start, end, config.TRIGGER_TO_FREQ[code]))
    return trials


def make_windows(eeg, eeg_ts, trials, fs=config.FS,
                 window_sec=config.WINDOW_SEC, step_sec=config.STEP_SEC,
                 skip_sec=config.SKIP_SEC):
    """
    Découper chaque essai en fenêtres glissantes.
    把每个 trial 切成滑动窗口。
    """
    win = int(round(window_sec * fs))
    step = int(round(step_sec * fs))

    X, y, trial_id = [], [], []
    for k, (start, end, freq) in enumerate(trials):
        # LSL 时间 → 采样点下标
        i0 = np.searchsorted(eeg_ts, start + skip_sec)
        i1 = np.searchsorted(eeg_ts, end + END_TOL_SEC)
        for s in range(i0, i1 - win + 1, step):
            X.append(eeg[:, s:s + win])
            y.append(config.FREQS.index(freq))
            trial_id.append(k)

    if not X:
        raise ValueError(f"❌ 所有 trial（共 {len(trials)} 个）都太短，切不出 {window_sec:g} s 的窗口")
    return np.stack(X), np.asarray(y), np.asarray(trial_id)


def build_dataset(session_file):
    """
    Charger un enregistrement et produire (X, y, trial_id).
    读取一个录制文件，返回 (X, y, trial_id)。
    """
    d = np.load(session_file)
    fs = float(d["fs"])
    if int(round(fs)) != config.FS:
        print(f"⚠ 录制采样率 {fs} 和 config.FS={config.FS} 不一致")

    # 按通道名取出 config.CH_NAMES 里的通道（例如 enobio_to_lsl.py --raw 录的是 CH1~CH8）
    eeg = d["eeg"]
    if "ch_names" in d:
        names = [str(c) for c in d["ch_names"]]
        missing = [c for c in config.CH_NAMES if c not in names]
        if missing:
            raise ValueError(f"❌ 录制文件里没有通道 {missing}，文件里的通道是 {names}。"
                             f"录制时 enobio_to_lsl.py 不要加 --raw")
        eeg = eeg[[names.index(c) for c in config.CH_NAMES]]

    # 先对整段连续信号预处理
    eeg = preprocess_eeg(eeg, fs=fs)

    trials = find_trials(d["marker_codes"], d["marker_ts"])
    if not trials:
        raise ValueError(f"❌ 没有找到 trigger 1~4（文件里的 marker：{np.unique(d['marker_codes']).tolist()}），"
                         f"检查 record_session.py 是否收到了刺激程序的 marker")
    return make_windows(eeg, d["eeg_ts"], trials, fs=int(round(fs)))


def source_name(session_file):
    """数据来源：录制文件相对项目根目录的路径（在项目外就用原路径）"""
    try:
        return Path(session_file).resolve().relative_to(DATA_DIR.parent).as_posix()
    except ValueError:
        return str(session_file)


def split_by_trial(X, y, trial_id, test_ratio=0.25, seed=0):
    """
    Séparer train / test par essai.
    按 trial 划分训练集 / 测试集：同一个 trial 切出的窗口只会在一边，
    否则相邻窗口高度重叠，测试准确率会虚高。
    每个类别按比例抽取测试 trial。
    """
    rng = np.random.default_rng(seed)
    test_trials = []
    for c in np.unique(y):
        ids = np.unique(trial_id[y == c])
        rng.shuffle(ids)
        n_test = max(1, int(round(len(ids) * test_ratio)))
        test_trials.extend(ids[:n_test])

    test_mask = np.isin(trial_id, test_trials)
    return (X[~test_mask], y[~test_mask], trial_id[~test_mask],
            X[test_mask], y[test_mask], trial_id[test_mask])


if __name__ == "__main__":
    src = sys.argv[1] if len(sys.argv) > 1 else DATA_DIR / "simulated" / "sim_raw_eeg.npz"
    dst = sys.argv[2] if len(sys.argv) > 2 else DATA_DIR / "processed" / "dataset.npz"

    X, y, trial_id = build_dataset(src)
    Path(dst).parent.mkdir(parents=True, exist_ok=True)
    # source：记录数据来自哪个录制文件（data/simulated/... 是仿真数据），evaluate.py 会写进报告
    np.savez(dst, X=X, y=y, trial_id=trial_id, freqs=np.asarray(config.FREQS),
             source=source_name(src))
    print(f"✅ 数据集已保存 {dst}")
    print(f"X {X.shape}，{len(np.unique(trial_id))} 个 trial，"
          f"每类窗口数 {np.bincount(y, minlength=len(config.FREQS)).tolist()}")

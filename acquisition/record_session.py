"""
录制一场实验：同时接收 EEG 流和 trigger 流，保存成一个 .npz 文件。

运行顺序：
    1. 打开 NIC 连上 Enobio，再运行 python acquisition/enobio_to_lsl.py（没有设备时先开 fake_nic.py）
    2. python acquisition/record_session.py s01   （开始录制，s01 是受试者编号）
    3. 运行 SSVEP_offline_acquire.py     （刺激程序，先等按空格，结束时发送 99）
    （第 2、3 步顺序可以互换：录制脚本会一直等刺激程序出现）
收到 trigger 99（实验结束）或按 Ctrl+C 时停止并保存。
文件已存在时不会覆盖，自动改名为 session_s01_2.npz、session_s01_3.npz ...
录制中超过 2 秒没收到 EEG 会报警，保存时列出 EEG 中断的时间段和受影响的 trial。

两个流的时间戳都来自 LSL 时钟，所以可以直接对齐，后面由 preprocessing/dataset.py 切分。

输出文件格式（和 simulation/simulate_EEG.py 生成的仿真数据完全一样）：
    eeg          (通道数, 采样点数)
    eeg_ts       (采样点数,)   每个采样点的 LSL 时间
    marker_codes (标记数,)     0=结束, 1~4=目标频率, 99=实验结束
    marker_ts    (标记数,)     每个标记的 LSL 时间
    fs           采样率
    ch_names     通道名

依赖：pip install pylsl numpy
"""

import sys
if hasattr(sys.stdout, "reconfigure"):
    # 中文 Windows 下把输出重定向到文件/管道时，避免 ✅ ⚠ µ 等符号报 UnicodeEncodeError
    sys.stdout.reconfigure(errors="replace")
    sys.stderr.reconfigure(errors="replace")
import sys
import time
from pathlib import Path
import numpy as np
from pylsl import StreamInlet, resolve_byprop

END_CODE = 99
NO_EEG_WARN_SEC = 2.0     # 超过这么久没收到 EEG 就报警


def find_stream(stream_type, hint, name=None):
    """一直找到为止。每次只等 1 秒，这样 Ctrl+C 能马上生效；每 10 秒提醒一次。
    给了 name 就按名字找（NIC 自己也可能开着一个 EEG 类型的 LSL 流，避免录错）。"""
    t_hint = time.monotonic()
    while True:
        if name:
            found = resolve_byprop("name", name, timeout=1)
        else:
            found = resolve_byprop("type", stream_type, timeout=1)
        if found:
            return found[0]
        if time.monotonic() - t_hint >= 10:
            print(hint)
            t_hint = time.monotonic()


def free_name(raw_dir, subject):
    """不覆盖已有文件：session_s01.npz 已存在就用 session_s01_2.npz，依此类推。"""
    out_file = raw_dir / f"session_{subject}.npz"
    k = 2
    while out_file.exists():
        out_file = raw_dir / f"session_{subject}_{k}.npz"
        k += 1
    return out_file


def report_gaps(eeg_ts, fs, codes, mk_ts):
    """保存时检查 EEG 时间轴上的中断（相邻采样间隔 > 3 个采样周期），列出受影响的 trial。"""
    ts = np.asarray(eeg_ts)
    idx = np.flatnonzero(np.diff(ts) > 3 / fs)
    if len(idx) == 0:
        return
    print(f"!!!!!! 警告：EEG 有 {len(idx)} 处中断（这段时间没有脑电数据）：")
    # trial = 1~4 开始到下一个 0（或下一个标记）结束
    trials = []
    for i, (c, t) in enumerate(zip(codes, mk_ts)):
        if 1 <= c <= 4:
            t_end = mk_ts[i + 1] if i + 1 < len(mk_ts) else ts[-1]
            trials.append((len(trials) + 1, c, t, t_end))
    for i in idx:
        g0, g1 = ts[i], ts[i + 1]
        hit = [f"第 {n} 个(trigger {c})" for n, c, t0, t1 in trials if t0 < g1 and t1 > g0]
        print(f"   中断 {g1 - g0:.1f} 秒：录制第 {g0 - ts[0]:.1f} ~ {g1 - ts[0]:.1f} 秒"
              f"（LSL 时间 {g0:.3f} ~ {g1:.3f}）"
              + (f"，受影响的 trial：{'、'.join(hit)}" if hit else ""))
    print("   受影响的 trial 数据不完整，切窗口前最好去掉，或者重录")


def main():
    subject = sys.argv[1] if len(sys.argv) > 1 else "test"
    raw_dir = Path(__file__).resolve().parents[1] / "data" / "raw"
    raw_dir.mkdir(parents=True, exist_ok=True)

    try:
        print("查找 EEG 流 ...")
        eeg_inlet = StreamInlet(find_stream(
            "EEG", "   还没找到 EnobioEEG 流：先运行 python acquisition/enobio_to_lsl.py（没有设备时先开 fake_nic.py）",
            name="EnobioEEG"))
        eeg_inlet.open_stream()   # 立刻开始缓存 EEG
        print("查找 trigger 流（请启动刺激程序）...")
        mk_inlet = StreamInlet(find_stream(
            "Markers", "   还在等 trigger 流：请启动刺激程序 SSVEP_offline_acquire.py（Ctrl+C 退出）",
            name="SSVEP_trigger"))   # 按名字找：NIC2 开了 LSL 时还会有一个 "<名字>-Markers" 流
        mk_inlet.open_stream()
    except KeyboardInterrupt:
        print("已取消，没有录制任何数据")
        return

    info = eeg_inlet.info()
    fs = info.nominal_srate()
    n_ch = info.channel_count()
    ch_names = []
    ch = info.desc().child("channels").child("channel")
    for _ in range(n_ch):
        ch_names.append(ch.child_value("label") or f"EEG{len(ch_names)+1}")
        ch = ch.next_sibling()
    print(f"✅ EEG：{n_ch} 通道 {ch_names}，{fs} Hz，开始录制（Ctrl+C 可提前结束）")

    eeg_chunks, eeg_ts = [], []
    codes, mk_ts = [], []

    t_last_eeg = time.monotonic()
    no_eeg = False

    try:
        while True:
            data, ts = eeg_inlet.pull_chunk(timeout=0.1)
            if ts:
                if no_eeg:
                    gap = ts[0] - eeg_ts[-1] if eeg_ts else time.monotonic() - t_last_eeg
                    print(f"✅ EEG 恢复（中断约 {gap:.1f} 秒）")
                    no_eeg = False
                eeg_chunks.append(np.asarray(data))
                eeg_ts.extend(ts)
                t_last_eeg = time.monotonic()
            elif not no_eeg and time.monotonic() - t_last_eeg > NO_EEG_WARN_SEC:
                print(f"!!!!!! 警告：已经 {NO_EEG_WARN_SEC:.0f} 秒没有收到 EEG！检查 enobio_to_lsl.py 的窗口（NIC 停了？蓝牙断了？）"
                      "，断开期间的 trial 没有脑电数据")
                no_eeg = True

            sample, t = mk_inlet.pull_sample(timeout=0.0)
            while sample is not None:
                codes.append(int(sample[0]))
                mk_ts.append(t)
                print(f"trigger {sample[0]} @ {t:.3f}")
                if sample[0] == END_CODE:
                    raise KeyboardInterrupt
                sample, t = mk_inlet.pull_sample(timeout=0.0)
    except KeyboardInterrupt:
        pass

    # 把剩余的 EEG 数据也收下来
    data, ts = eeg_inlet.pull_chunk(timeout=0.5)
    if ts:
        eeg_chunks.append(np.asarray(data))
        eeg_ts.extend(ts)

    if not eeg_chunks:
        print("没有收到任何 EEG 数据，不保存。检查 enobio_to_lsl.py 是否在正常推送")
        return
    report_gaps(eeg_ts, fs, codes, mk_ts)
    out_file = free_name(raw_dir, subject)
    if out_file.name != f"session_{subject}.npz":
        print(f"注意：session_{subject}.npz 已存在，不覆盖，改存为 {out_file.name}")
    eeg = np.concatenate(eeg_chunks).T
    np.savez(out_file, eeg=eeg, eeg_ts=np.asarray(eeg_ts),
             marker_codes=np.asarray(codes), marker_ts=np.asarray(mk_ts),
             fs=fs, ch_names=np.asarray(ch_names))
    print(f"✅ 已保存 {out_file}：EEG {eeg.shape}，{len(codes)} 个 trigger")


if __name__ == "__main__":
    main()

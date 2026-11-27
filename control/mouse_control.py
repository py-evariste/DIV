"""
在线 SSVEP 鼠标控制：实时读 EEG → 每 0.25 秒用最近 2 秒做 CCA → 移动 Windows 鼠标

盯着哪个闪烁方块，鼠标就往那个方向移动（方向见 config.FREQ_TO_DIRECTION）：
    10 Hz → 右    12 Hz → 上    15 Hz → 下    18 Hz → 左
不看任何方块（最大相关系数低于阈值，或者和第二名差得不够多）时，鼠标不动。
为了防止误动，连续 --confirm 次判断成同一个方向才开始移动。

数据来源：
    默认           直接读 NIC2 自己的 LSL 流 "NIC-EEG"（NIC2 → Protocol Settings → 打开 LSL，outlet 名填 NIC）
    --from-lsl X   NIC2 里 outlet 名不是 NIC 时用，读 "X-EEG"
    --tcp          读旧版 NIC 的 TCP 服务器（NIC2 2.1.4.4 的 TCP 需要证书 + API Key，见 --tls/--api-key，实验性）
    --source bridge  读 enobio_to_lsl.py 转出来的 "EnobioEEG"（同时要录制时用）
    需要 pip install pylsl（--tcp 模式不需要）

用法：
    1. NIC2 连上 Enobio 并开始 streaming（没设备时：python acquisition/fake_nic.py --freq 12 --amp 6）
    2. 打开刺激界面：& "c:\\Program Files\\PsychoPy\\python.exe" stimulus/SSVEP_online.py
    3. python control/mouse_control.py --calibrate   # 先看相关系数，帮你选阈值
       python control/mouse_control.py --dry-run     # 只打印判断，不动鼠标
       python control/mouse_control.py               # 正式控制鼠标
    Ctrl+C 停止。
调参：
    --threshold  最大相关系数要超过它才算“在看”（默认 config.ONLINE_THRESHOLD）
    --margin     第一名比第二名至少高多少（默认 config.ONLINE_MARGIN）
    --confirm    连续几次相同判断才移动（默认 config.ONLINE_CONFIRM）
    --speed      每次更新移动多少像素（默认 config.ONLINE_SPEED_PX；每秒 4 次更新）
建议先用 --calibrate：不看方块时记下最大相关系数的典型值，盯着方块时再记一次，
阈值取两者中间。
"""

import sys
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(errors="replace")
    sys.stderr.reconfigure(errors="replace")
import argparse
import ctypes
import socket
import time
from collections import deque
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "preprocessing"))
sys.path.insert(0, str(REPO / "acquisition"))
import config                                                     # noqa: E402
from cca import CCAClassifier                                      # noqa: E402
from preprocessing import preprocess_eeg                           # noqa: E402
from enobio_to_lsl import make_reader, add_source_args, select_channels, Decimator, LSL_NAME   # noqa: E402

DIR_VEC = {"right": (1, 0), "left": (-1, 0), "up": (0, -1), "down": (0, 1)}   # 屏幕坐标 y 向下


# ---------------- 鼠标（Windows user32，不需要额外安装库） ----------------
class Mouse:
    def __init__(self, dry_run=False):
        self.dry_run = dry_run
        self.user32 = ctypes.windll.user32 if hasattr(ctypes, "windll") else None
        if self.user32:
            # 让高 DPI 缩放下的坐标也是真实像素
            try:
                ctypes.windll.shcore.SetProcessDpiAwareness(2)
            except Exception:
                pass
            self.w = self.user32.GetSystemMetrics(0)
            self.h = self.user32.GetSystemMetrics(1)

    def pos(self):
        class POINT(ctypes.Structure):
            _fields_ = [("x", ctypes.c_long), ("y", ctypes.c_long)]
        p = POINT()
        self.user32.GetCursorPos(ctypes.byref(p))
        return p.x, p.y

    def move(self, dx, dy):
        if self.dry_run or self.user32 is None:
            return None
        x, y = self.pos()
        nx = min(max(x + dx, 0), self.w - 1)
        ny = min(max(y + dy, 0), self.h - 1)
        self.user32.SetCursorPos(int(nx), int(ny))
        return nx, ny


# ---------------- EEG 来源：都返回 (n, len(channels)) µV、config.FS 的新采样 ----------------
class LslSource:
    """读 enobio_to_lsl.py 转出来的 "EnobioEEG"（250 Hz，µV，带通道名），按名字挑 channels。"""

    def __init__(self, name, channels):
        from pylsl import StreamInlet, resolve_byprop
        print(f"查找 LSL 流 \"{name}\"（先运行 acquisition/enobio_to_lsl.py）...")
        while True:
            found = resolve_byprop("name", name, timeout=2)
            if found:
                break
            print("   还没找到，继续等 ...")
        self.inlet = StreamInlet(found[0], max_buflen=10)
        info = self.inlet.info()
        if int(info.nominal_srate()) != config.FS:
            raise SystemExit(f"流的采样率是 {info.nominal_srate()} Hz，需要 {config.FS} Hz")
        self.n = info.channel_count()
        labels, ch = [], info.desc().child("channels").child("channel")
        for _ in range(self.n):
            labels.append(ch.child_value("label") or "")
            ch = ch.next_sibling()
        low = [l.lower() for l in labels]
        missing = [c for c in channels if c.lower() not in low]
        if missing:
            raise SystemExit(f"{name} 里没有通道 {missing}（它有 {labels}）")
        self.idx = [low.index(c.lower()) for c in channels]
        print(f"✅ 已连接 {name}，使用 {channels}")

    def read(self):
        data, _ = self.inlet.pull_chunk(timeout=0.05)
        return np.asarray(data, dtype=float).reshape(-1, self.n)[:, self.idx]


class NicSource:
    """直接读 NIC2 的 LSL 流 NIC-EEG（默认），或 TCP（--tcp）。按电极名挑 channels。"""

    def __init__(self, args, channels):
        self.reader, fs_in = make_reader(args)
        if fs_in % config.FS:
            raise SystemExit(f"输入采样率 {fs_in} Hz 不是 FS={config.FS} 的整数倍")
        self.dec = Decimator(fs_in // config.FS)
        n_ch = getattr(self.reader, "n_channels", args.channels)
        self.idx = select_channels(channels, getattr(self.reader, "labels", []), n_ch)
        self.n_out = len(channels)

    def read(self):
        x = self.reader.read()
        if len(x) == 0:
            return np.zeros((0, self.n_out))
        return self.dec.feed(x[:, self.idx])

# ---------------- 判断逻辑（单独拿出来，方便测试） ----------------
class Decider:
    """CCA 分数 → 方向（或 None）。连续 confirm 次相同才输出。"""

    def __init__(self, threshold, margin, confirm):
        self.clf = CCAClassifier()
        self.threshold, self.margin, self.confirm = threshold, margin, confirm
        self.history = deque(maxlen=confirm)

    def step(self, window):
        """window: (2, n) µV 原始数据 → (scores, 本次判断的频率或 None, 确认后的方向或 None)"""
        eeg = preprocess_eeg(window)
        sc = self.clf.scores(eeg)
        order = np.argsort(sc)[::-1]
        best, second = sc[order[0]], sc[order[1]]
        freq = config.FREQS[order[0]] if (best >= self.threshold and best - second >= self.margin) else None
        self.history.append(freq)
        confirmed = None
        if freq is not None and len(self.history) == self.confirm and len(set(self.history)) == 1:
            confirmed = config.FREQ_TO_DIRECTION[freq]
        return sc, freq, confirmed


def parse_args():
    p = argparse.ArgumentParser(description="在线 SSVEP 鼠标控制")
    p.add_argument("--source", choices=["nic", "bridge"], default="nic",
                   help="nic（默认）：直接读 NIC2 的 LSL 流 NIC-EEG（或加 --tcp 读 TCP）；"
                        "bridge：读 enobio_to_lsl.py 转出来的 EnobioEEG 流")
    add_source_args(p)
    p.add_argument("--use", dest="channels_used", default=None, metavar="O1,Oz,O2",
                   help="在线 CCA 用哪些电极（逗号分隔），默认 config.ONLINE_CHANNELS（6 个枕区通道）")
    p.add_argument("--threshold", type=float, default=config.ONLINE_THRESHOLD)
    p.add_argument("--margin", type=float, default=config.ONLINE_MARGIN)
    p.add_argument("--confirm", type=int, default=config.ONLINE_CONFIRM)
    p.add_argument("--speed", type=int, default=config.ONLINE_SPEED_PX)
    p.add_argument("--window", type=float, default=config.WINDOW_SEC, help="CCA 窗口长度（秒）")
    p.add_argument("--update", type=float, default=config.ONLINE_UPDATE_SEC, help="多久判断一次（秒）")
    p.add_argument("--dry-run", action="store_true", help="只打印判断，不动鼠标")
    p.add_argument("--calibrate", action="store_true", help="只打印四个相关系数，帮助选阈值")
    p.add_argument("--duration", type=float, default=0, help="运行多少秒后自动停止（0 = 一直运行）")
    return p.parse_args()


def main():
    args = parse_args()
    channels = [c.strip() for c in args.channels_used.split(",")] if args.channels_used else config.ONLINE_CHANNELS
    src = LslSource(LSL_NAME, channels) if args.source == "bridge" else NicSource(args, channels)
    if args.threshold is None:
        args.threshold = round(0.30 + 0.02 * len(channels), 2)   # 通道越多，不看时的基线越高
        print(f"阈值按通道数自动设为 {args.threshold}（{len(channels)} 通道；可用 --threshold 改）")
    mouse = Mouse(dry_run=args.dry_run or args.calibrate)
    decider = Decider(args.threshold, args.margin, args.confirm)

    n_win = int(round(args.window * config.FS))
    buf = np.zeros((0, len(channels)))
    n_new = 0
    n_update = int(round(args.update * config.FS))
    print(f"CCA 通道：{channels}")
    print(f"窗口 {args.window} 秒，每 {args.update} 秒判断一次；阈值 {args.threshold}，差距 {args.margin}，"
          f"连续 {args.confirm} 次确认，速度 {args.speed} 像素/次"
          + ("（只打印，不动鼠标）" if mouse.dry_run else ""))
    print(f"先缓冲 {args.window} 秒数据 ...")

    t_start = time.monotonic()
    counts = {d: 0 for d in DIR_VEC}
    try:
        while True:
            if args.duration and time.monotonic() - t_start > args.duration:
                break
            x = src.read()
            if len(x) == 0:
                continue
            buf = np.vstack([buf, x])[-n_win:]
            n_new += len(x)
            if len(buf) < n_win or n_new < n_update:
                continue
            n_new = 0

            sc, freq, direction = decider.step(buf.T)
            scores = "  ".join(f"{f}Hz={s:.2f}" for f, s in zip(config.FREQS, sc))
            if args.calibrate:
                print(f"{scores}   最大 {sc.max():.2f}")
                continue
            if direction:
                dx, dy = DIR_VEC[direction]
                pos = mouse.move(dx * args.speed, dy * args.speed)
                counts[direction] += 1
                print(f"{scores}  → {direction:5s}" + (f"  鼠标 {pos}" if pos else ""))
            else:
                state = "等待确认" if freq else "不动"
                print(f"{scores}  · {state}")
    except KeyboardInterrupt:
        pass
    print("已停止。各方向移动次数：" + "  ".join(f"{d}={n}" for d, n in counts.items()))


if __name__ == "__main__":
    main()

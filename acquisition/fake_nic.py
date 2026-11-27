"""
模拟 NIC2：没有戴 Enobio 时，用来测试整条流程。

两种模式，和真软件一样：
    默认（LSL）：像 NIC2 打开 LSL 后那样，发出 LSL 流 "NIC-EEG"（N 通道，500 Hz，float32，单位 nV，
                 流描述里不写单位，用来测试自动判断单位）。需要 pip install pylsl。
    --tcp      ：像旧版 NIC 那样，在 TCP 端口（默认 1234）上按 500 Hz 发送 N 个 int32（大端，nV）；
                 加 --with-markers 时每个采样后面多一个 trigger 列。不需要 pylsl。

模拟信号（每个通道相对耳夹参考）：背景噪声 + alpha 节律 + 50 Hz 工频，
按 config.ENOBIO_LAYOUT 的电极位置加正在注视频率的 SSVEP（基频 + 二倍频；Oz 最强，顶枕区较弱）。
LSL 模式下流里写上通道名（O1、Oz、O2 ...），加 --no-labels 则不写。

用法：
    python acquisition/fake_nic.py                     # 模拟 NIC2 的 LSL，一直注视 10 Hz
    python acquisition/fake_nic.py --freq 15 --amp 6
    python acquisition/fake_nic.py --freq 0            # 不注视任何方块
    python acquisition/fake_nic.py --follow-markers    # 跟着 PsychoPy 的 trigger 切换频率
    python acquisition/fake_nic.py --tcp               # 模拟旧版 NIC 的 TCP
然后另开终端：
    python control/mouse_control.py --dry-run          # 或 python acquisition/enobio_to_lsl.py
    （--tcp 模式时两者都加 --tcp）
"""

import sys
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(errors="replace")
    sys.stderr.reconfigure(errors="replace")
import argparse
import socket
import time
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "preprocessing"))
import config                                   # noqa: E402

BLOCK = 20                 # 每次发 20 个采样（40 ms），和官方 MATLAB 示例的 Ns 一样


def parse_args():
    p = argparse.ArgumentParser(description="模拟 NIC2（LSL）/ NIC（TCP）")
    p.add_argument("--tcp", action="store_true", help="模拟旧版 NIC 的 TCP 服务器，而不是 NIC2 的 LSL")
    p.add_argument("--outlet", default=config.NIC2_LSL_OUTLET, help="LSL 模式：outlet 名（发出 <名字>-EEG）")
    p.add_argument("--no-labels", action="store_true", help="LSL 模式：流里不写通道名（测试按顺序找通道）")
    p.add_argument("--port", type=int, default=config.NIC_PORT, help="TCP 模式：端口")
    p.add_argument("--channels", type=int, default=config.ENOBIO_N_CHANNELS)
    p.add_argument("--freq", type=float, default=10.0, help="模拟注视的频率，0 表示不注视")
    p.add_argument("--amp", type=float, default=3.0, help="SSVEP 幅度（µV）")
    p.add_argument("--noise", type=float, default=8.0, help="背景噪声标准差（µV）")
    p.add_argument("--with-markers", action="store_true", help="TCP 模式：每个采样后面加一列 trigger")
    p.add_argument("--follow-markers", action="store_true",
                   help="跟着刺激程序的 LSL trigger 流 SSVEP_trigger（1~4 → 对应频率，0 → 不注视）切换频率")
    return p.parse_args()


class Generator:
    def __init__(self, args):
        self.args = args
        self.fs = config.ENOBIO_FS
        self.rng = np.random.default_rng()
        # SSVEP 在各电极上的相对强度（Oz 最强，往两侧和顶部逐渐变弱），按 config.ENOBIO_LAYOUT 的顺序放
        weights = {"oz": 1.2, "o1": 1.0, "o2": 0.95, "poz": 0.7, "pz": 0.4, "po3": 0.6, "po4": 0.6, "po7": 0.5, "po8": 0.5}
        self.ssvep_w = np.zeros(args.channels)
        for i, name in enumerate(config.ENOBIO_LAYOUT[: args.channels]):
            self.ssvep_w[i] = weights.get(name.lower(), 0.0)
        self.freq = args.freq
        self.n = 0
        self.mk_inlet = None
        if args.follow_markers:
            from pylsl import StreamInlet, resolve_byprop
            print("等待 trigger 流 SSVEP_trigger（启动 SSVEP_offline_acquire.py）...")
            self.mk_inlet = StreamInlet(resolve_byprop("name", "SSVEP_trigger", timeout=60)[0])

    def block(self):
        """下一块 (BLOCK, N) 信号，单位 nV。"""
        if self.mk_inlet is not None:
            code, _ = self.mk_inlet.pull_sample(timeout=0.0)
            if code is not None:
                c = int(code[0])
                if c in config.TRIGGER_TO_FREQ:
                    self.freq = config.TRIGGER_TO_FREQ[c]
                elif c == 0:
                    self.freq = 0
                print(f"   trigger {c} → 注视 {self.freq} Hz")
        a = self.args
        t = (self.n + np.arange(BLOCK)) / self.fs
        common = 10 * np.sin(2 * np.pi * 10.5 * t + 0.3) + 20 * np.sin(2 * np.pi * 50 * t)
        x = self.rng.normal(0, a.noise, (BLOCK, a.channels)) + common[:, None]
        if self.freq > 0:
            s = a.amp * (np.sin(2 * np.pi * self.freq * t) + 0.5 * np.sin(2 * np.pi * 2 * self.freq * t + 0.7))
            x += s[:, None] * self.ssvep_w[None, :]
        self.n += BLOCK
        return np.round(x * 1000)          # µV → nV


def paced(gen):
    """按真实时间 500 Hz 的节奏产生数据块。"""
    t0 = time.perf_counter()
    n0 = gen.n
    while True:
        yield gen.block()
        wait = t0 + (gen.n - n0) / gen.fs - time.perf_counter()
        if wait > 0:
            time.sleep(wait)


def run_lsl(args, gen):
    from pylsl import StreamInfo, StreamOutlet
    name = f"{args.outlet}-EEG"
    info = StreamInfo(name, "EEG", args.channels, gen.fs, "float32", "fake-nic2")
    if not args.no_labels:
        chans = info.desc().append_child("channels")
        for i in range(args.channels):
            lab = config.ENOBIO_LAYOUT[i] if i < len(config.ENOBIO_LAYOUT) else f"CH{i + 1}"
            chans.append_child("channel").append_child_value("label", lab)
    print(f"模拟 NIC2 LSL 流 \"{name}\"：{args.channels} 通道，{gen.fs} Hz，单位 nV，注视 {args.freq} Hz")
    outlet = StreamOutlet(info, chunk_size=BLOCK)
    for blk in paced(gen):
        outlet.push_chunk(blk.astype(np.float32).tolist())


def run_tcp(args, gen):
    srv = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    srv.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    srv.bind(("127.0.0.1", args.port))
    srv.listen(1)
    print(f"模拟 NIC TCP 在 127.0.0.1:{args.port}，{args.channels} 通道，{gen.fs} Hz，注视 {args.freq} Hz")
    while True:
        conn, addr = srv.accept()
        print(f"✅ 客户端已连接 {addr}")
        try:
            for cols in paced(gen):
                if args.with_markers:
                    cols = np.hstack([cols, np.zeros((BLOCK, 1))])
                conn.sendall(cols.astype(">i4").tobytes())     # int32 大端（hstack 会变回小端，所以最后再转）
        except (ConnectionError, OSError):
            print("客户端断开，等待重新连接 ...")
            conn.close()


def main():
    args = parse_args()
    gen = Generator(args)
    try:
        run_tcp(args, gen) if args.tcp else run_lsl(args, gen)
    except KeyboardInterrupt:
        pass


if __name__ == "__main__":
    main()

"""
Enobio（经 NIC / NIC2 软件）→ LSL EEG 流

NIC2（2.1.x）设置：
    方式 A，LSL（默认，推荐）：Protocol Settings → 打开 LSL（2.1 起默认关闭），outlet 名填 NIC，
        NIC2 会建 NIC-EEG / NIC-Markers / NIC-Accelerometer / NIC-Quality 四个流，
        本脚本默认读 NIC-EEG（outlet 名不同就加 --from-lsl 名字）。单位按流描述判断，没写就按数值大小判断。
    方式 B，TCP（加 --tcp）：NIC2 2.1.4.4 的 TCP 需要服务器证书 + API Key，没配置时报
        "TCP server could not be started"。--tls / --cafile / --api-key 是实验性支持（认证格式没公开）。
        旧版 NIC 1.x 和 fake_nic.py 用普通 TCP：--tcp 即可。

本脚本读出原始 EEG，按电极名挑出 config.BRIDGE_CHANNELS（默认 6 个枕区通道 O1 Oz O2 PO3 Pz PO4；
NIC2 流里有通道名就按名字找，没有就按 config.ENOBIO_LAYOUT 的顺序），
nV 换算成 µV，500 Hz 降到 250 Hz（config.FS），再发成 LSL 流
"EnobioEEG"（类型 EEG）。录下来的文件里有通道名，dataset.py 离线时按 config.CH_NAMES 挑 O1/O2。

旧版 NIC 的 TCP 服务器（默认端口 1234，见 NIC 1.4.6 手册 p44-45）发出的字节流（和 E:\\Matlab Tools 里两个官方 MATLAB 脚本一致）：
    每个采样 = N 个 int32（大端，单位 nV），N = 通道数（Enobio 8 → 8，Enobio 20 → 20）
    采样一个接一个连续发送，500 Hz
    如果在 NIC 的高级设置里勾了 “TCP 流包含 markers”，每个采样后面多一个 int32（trigger），
    这时要加 --with-markers，否则通道会错位。

用法（先打开 NIC2，连上 Enobio，开始 streaming）：
    python acquisition/enobio_to_lsl.py                       # 读 NIC2 的 LSL 流 NIC-EEG（默认）
    python acquisition/enobio_to_lsl.py --raw                 # 不按电极名，发出全部通道 CH1..CHN
    python acquisition/enobio_to_lsl.py --tcp                 # 旧版 NIC 的 TCP（config 里的 NIC_HOST/NIC_PORT）
    python acquisition/enobio_to_lsl.py --tcp --with-markers --channels 20
没有设备时：先运行 python acquisition/fake_nic.py（模拟 NIC2 的 LSL 流），再运行本脚本。

注意：如果 NIC 里同时打开了它自己的 LSL 输出，电脑上会有两个 EEG 流。
record_session.py 和 live_view.py 会优先找名字是 "EnobioEEG" 的流，所以不冲突。

依赖：pip install pylsl numpy
"""

import sys
if hasattr(sys.stdout, "reconfigure"):
    # 中文 Windows 下把输出重定向到文件/管道时，避免 ✅ ⚠ µ 等符号报 UnicodeEncodeError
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

LSL_NAME = "EnobioEEG"


# ---------------- 解析 NIC 字节流（不依赖 pylsl，方便单独测试） ----------------
class NicParser:
    """把 TCP 收到的任意长度字节块拼起来，切成完整的采样。

    feed(bytes) → (n, N) 的 float 数组，单位 µV；不完整的尾巴留到下一次。
    """

    def __init__(self, n_channels, with_markers=False):
        self.n_channels = n_channels
        self.n_cols = n_channels + (1 if with_markers else 0)
        self.sample_bytes = 4 * self.n_cols
        self.buf = b""
        self.last_triggers = np.zeros(0, dtype=np.int64)

    def feed(self, data):
        self.buf += data
        n = len(self.buf) // self.sample_bytes
        if n == 0:
            return np.zeros((0, self.n_channels))
        raw = np.frombuffer(self.buf[: n * self.sample_bytes], dtype=">i4").reshape(n, self.n_cols)
        self.buf = self.buf[n * self.sample_bytes:]
        if self.n_cols > self.n_channels:
            self.last_triggers = raw[:, -1].astype(np.int64)
        return raw[:, : self.n_channels].astype(np.float64) / 1000.0   # nV → µV


class NicLslReader:
    """读 NIC2 自己发出的 LSL EEG 流（NIC2 的 Protocol Settings 里开 LSL，给 outlet 起名，
    NIC2 会建 "<名字>-EEG"、"<名字>-Markers"、"<名字>-Accelerometer"、"<名字>-Quality" 四个流）。

    read() → (n, N) µV，采样率是 NIC2 的原始采样率（Enobio 500 Hz）。
    单位：先看流描述里的 unit；没写的话看数值大小（几千以上按 nV 处理）。
    """

    def __init__(self, name, timeout=None):
        from pylsl import StreamInlet, resolve_byprop
        full = name if name.endswith("-EEG") else f"{name}-EEG"
        print(f"查找 NIC2 的 LSL 流 \"{full}\"（NIC2 → Protocol Settings → 打开 LSL，outlet 名填 \"{name}\"）...")
        t0 = time.monotonic()
        while True:
            found = resolve_byprop("name", full, timeout=2)
            if found:
                break
            if timeout and time.monotonic() - t0 > timeout:
                raise SystemExit(f"没找到 LSL 流 \"{full}\"")
            print("   还没找到，继续等 ...")
        self.inlet = StreamInlet(found[0], max_buflen=10)
        info = self.inlet.info()
        self.fs = int(round(info.nominal_srate()))
        self.n_channels = info.channel_count()
        units, self.labels = [], []
        ch = info.desc().child("channels").child("channel")
        for _ in range(self.n_channels):
            units.append((ch.child_value("unit") or "").lower())
            self.labels.append(ch.child_value("label") or "")
            ch = ch.next_sibling()
        if any(self.labels):
            print(f"   NIC2 通道名：{self.labels}")
        u = units[0] if units else ""
        if "nano" in u or u == "nv":
            self.scale = 1e-3
        elif "micro" in u or u in ("uv", "µv"):
            self.scale = 1.0
        else:
            self.scale = None          # 等第一批数据再判断
        print(f"✅ 已连接 {full}：{self.n_channels} 通道，{self.fs} Hz，单位 \"{u or '未写明'}\"")

    def read(self, timeout=0.05):
        data, _ = self.inlet.pull_chunk(timeout=timeout)
        x = np.asarray(data, dtype=float).reshape(-1, self.n_channels)
        if self.scale is None:
            # 流里没写单位：先攒 0.5 秒数据，按数值大小判断（EEG 在 µV 下一般 < 几百，nV 下是几千以上）
            self._pending = np.vstack([getattr(self, "_pending", np.zeros((0, self.n_channels))), x])
            if len(self._pending) < 250:
                return np.zeros((0, self.n_channels))
            x, self._pending = self._pending, None
            self.scale = 1e-3 if np.median(np.abs(x)) > 2000 else 1.0
            print(f"   流里没写单位，按数值大小判断为 {'nV' if self.scale < 1 else 'µV'}")
        return x * self.scale


def select_channels(names, labels, n_channels):
    """找出电极 names（如 ["O1", "O2"]）在原始数据里的列号（从 0 开始）。

    优先按 LSL 流里的通道名（NIC2 一般会写电极位置）；流里没有通道名、或者缺了某个电极，
    就按 config.ENOBIO_LAYOUT 的顺序（NIC2 协议里通道 1..8 的位置）。
    """
    low = [(l or "").strip().lower() for l in labels]
    if any(low) and all(n.lower() in low for n in names):
        idx, how = [low.index(n.lower()) for n in names], "按 NIC2 通道名"
    else:
        layout = [c.lower() for c in config.ENOBIO_LAYOUT]
        missing = [n for n in names if n.lower() not in layout]
        if missing:
            raise SystemExit(f"电极 {missing} 不在 config.ENOBIO_LAYOUT {config.ENOBIO_LAYOUT} 里")
        idx, how = [layout.index(n.lower()) for n in names], "按 config.ENOBIO_LAYOUT 顺序"
        if any(low):
            print(f"!!!!!! NIC2 的通道名 {labels} 和需要的 {names} 对不上，改按 config.ENOBIO_LAYOUT 的顺序。"
                  f"请核对 NIC2 协议里的电极位置")
    if max(idx) >= n_channels:
        raise SystemExit(f"需要第 {max(idx) + 1} 个通道，但数据只有 {n_channels} 个通道")
    print("   使用通道：" + "  ".join(f"{n}=ch{i + 1}" for n, i in zip(names, idx)) + f"（{how}）")
    return idx


class Decimator:
    """整数倍降采样：每 factor 个点取平均（简单的低通 + 抽取）。

    500 → 250 Hz 时，两点平均在 125 Hz 处为零，对 6–45 Hz 的 SSVEP 几乎没有影响
    （18 Hz 衰减不到 0.5 dB，36 Hz 二倍频约 1.8 dB，CCA 只看相关性，不受影响）。
    """

    def __init__(self, factor):
        self.factor = factor
        self.rest = None

    def feed(self, x):
        if self.factor == 1:
            return x
        if self.rest is not None and len(self.rest):
            x = np.vstack([self.rest, x])
        n = len(x) // self.factor * self.factor
        self.rest = x[n:]
        if n == 0:
            return np.zeros((0, x.shape[1]))
        return x[:n].reshape(-1, self.factor, x.shape[1]).mean(axis=1)


# ---------------- 主程序 ----------------
def add_source_args(p):
    """数据来源参数（enobio_to_lsl.py 和 control/mouse_control.py 共用）。"""
    g = p.add_argument_group("数据来源（默认读 NIC2 的 LSL 流）")
    g.add_argument("--from-lsl", metavar="OUTLET", default=config.NIC2_LSL_OUTLET,
                   help=f"NIC2 里填的 LSL outlet 名，读 \"<OUTLET>-EEG\"（默认 {config.NIC2_LSL_OUTLET}）")
    g.add_argument("--tcp", action="store_true", help="改用 NIC 的 TCP 服务器（旧版 NIC，或 fake_nic.py）")
    g.add_argument("--host", default=config.NIC_HOST, help="TCP：NIC 所在电脑的 IP")
    g.add_argument("--port", type=int, default=config.NIC_PORT, help="TCP：端口")
    g.add_argument("--channels", type=int, default=config.ENOBIO_N_CHANNELS, help="TCP：Enobio 通道数（8 或 20）")
    g.add_argument("--with-markers", action="store_true", help="TCP：流里包含 markers 列")
    g.add_argument("--tls", action="store_true",
                   help="TCP：用 TLS 连接（NIC2 2.1.4.4 的 Server Certificate）。实验性")
    g.add_argument("--cafile", default=None, help="TCP+TLS：NIC2 里 DOWNLOAD 下来的服务器证书，用来校验")
    g.add_argument("--api-key", default=None,
                   help="TCP：NIC2 的 API Key，连上后作为第一行发送。实验性：NIC2 没公开认证格式")
    return p


def parse_args():
    p = argparse.ArgumentParser(description="Enobio (NIC2 LSL / NIC TCP) → LSL \"EnobioEEG\"")
    add_source_args(p)
    p.add_argument("--raw", action="store_true", help="发出全部通道 CH1..CHN，不挑 O1/O2")
    p.add_argument("--name", default=LSL_NAME, help="输出的 LSL 流名称")
    return p.parse_args()


class TcpReader:
    """连 NIC/NIC2 的 TCP 服务器（原始 EEG，二进制），断线自动重连。read() → (n, N) µV。"""

    def __init__(self, host, port, n_channels, with_markers, tls=False, cafile=None, api_key=None):
        self.addr, self.n_channels, self.with_markers = (host, port), n_channels, with_markers
        self.tls, self.cafile, self.api_key = tls, cafile, api_key
        self.n_samples, self.warned = 0, False
        self._connect()

    def _open(self):
        s = socket.create_connection(self.addr, timeout=5)
        if self.tls:
            import ssl
            if self.cafile:
                ctx = ssl.create_default_context(cafile=self.cafile)
                ctx.check_hostname = False          # NIC2 的证书一般是自签名、按 IP 连接
            else:
                ctx = ssl.create_default_context()
                ctx.check_hostname = False
                ctx.verify_mode = ssl.CERT_NONE     # 没给证书就不校验（只在本机/可信局域网用）
                print("   注意：TLS 没有校验服务器证书（可以用 --cafile 指定 NIC2 里 DOWNLOAD 的证书）")
            s = ctx.wrap_socket(s, server_hostname=self.addr[0])
            print(f"   TLS 握手成功：{s.version()}")
        if self.api_key:
            s.sendall((self.api_key.strip() + "\n").encode())
        return s

    def _connect(self):
        host, port = self.addr
        while True:
            try:
                self.sock = self._open()
                self.sock.settimeout(0.05)
                break
            except OSError as e:
                print(f"   连不上 NIC {host}:{port}（{e}）：NIC 打开了吗？TCP Server 开了吗？Enobio 在 streaming 吗？2 秒后重试 ...")
                time.sleep(2)
        self.parser = NicParser(self.n_channels, self.with_markers)
        self.t_last = time.monotonic()
        print(f"✅ 已连接 NIC {host}:{port}")

    def read(self):
        try:
            data = self.sock.recv(65536)
        except socket.timeout:
            if time.monotonic() - self.t_last > 2:
                print("!!!!!! 2 秒没有收到数据：NIC 里 Enobio 还在 streaming 吗？")
                self.t_last = time.monotonic()
            return np.zeros((0, self.n_channels))
        except OSError:
            data = b""
        if not data:
            print("!!!!!! NIC 连接断开，重连 ...")
            self.sock.close()
            time.sleep(1)
            self._connect()
            return np.zeros((0, self.n_channels))
        self.t_last = time.monotonic()
        x = self.parser.feed(data)
        self.n_samples += len(x)
        # 头几秒检查数值：EEG 不会到 ±100 mV，太大说明每个采样的列数不对（格式设置不一致）
        # 另外，nV 整数的 EEG 几乎不会正好是 0；很多 0 说明 markers 列（大多是 0）被当成了通道
        if (not self.warned and len(x) >= 20 and self.n_samples < 5000
                and (np.median(np.abs(x)) > 1e5 or np.mean(x == 0) > 0.05)):
            print("!!!!!! 数据看起来不对（数值异常或很多 0），像是列错位了。检查 NIC2 的 TCP Server 设置（齿轮）：\n"
                  "       用二进制（不要勾 ASCII）、不要勾 timestamps；勾了 markers 就加 --with-markers；\n"
                  "       通道数和 --channels 一致。或者改用 NIC2 的 LSL：--from-lsl <outlet 名>")
            self.warned = True
        return x

    def close(self):
        self.sock.close()


def make_reader(args):
    """根据参数返回原始 EEG 读取器：NIC2 的 LSL 流（默认）或 TCP（--tcp）。返回 (reader, fs)。"""
    if args.tcp:
        return (TcpReader(args.host, args.port, args.channels, args.with_markers,
                          args.tls, args.cafile, args.api_key), config.ENOBIO_FS)
    r = NicLslReader(args.from_lsl)
    return r, r.fs


def main():
    args = parse_args()
    from pylsl import StreamInfo, StreamOutlet, local_clock   # 只有真正运行时才需要 pylsl

    reader, fs_in = make_reader(args)
    n_ch = getattr(reader, "n_channels", args.channels)
    if fs_in % config.FS:
        raise SystemExit(f"输入采样率 {fs_in} Hz 不是 FS={config.FS} 的整数倍")
    factor = fs_in // config.FS

    if args.raw:
        labels, idx = [f"CH{i + 1}" for i in range(n_ch)], list(range(n_ch))
    else:
        labels = list(config.BRIDGE_CHANNELS)
        idx = select_channels(labels, getattr(reader, "labels", []), n_ch)

    info = StreamInfo(args.name, "EEG", len(labels), config.FS, "float32", f"enobio-{n_ch}")
    chans = info.desc().append_child("channels")
    for lab in labels:
        c = chans.append_child("channel")
        c.append_child_value("label", lab)
        c.append_child_value("unit", "microvolts")
        c.append_child_value("type", "EEG")
    info.desc().append_child_value("manufacturer", "Neuroelectrics")
    outlet = StreamOutlet(info, chunk_size=10, max_buffered=360)
    print(f"LSL 流 \"{args.name}\"：{labels}，{config.FS} Hz（输入 {fs_in} Hz ÷ {factor}）")

    dec = Decimator(factor)
    dt = 1.0 / config.FS
    t_next = None          # 下一个输出采样的 LSL 时间（按采样数均匀递增）
    n_out, t_report, n_report = 0, time.monotonic(), 0
    try:
        while True:
            x = reader.read()
            if len(x) == 0:
                continue
            y = dec.feed(x[:, idx])
            if len(y) == 0:
                continue

            # 时间戳：按采样数均匀排，和到达时间差太多（> 0.2 s，例如卡顿或重连）就重新对齐
            now = local_clock()
            if t_next is None or abs(t_next + (len(y) - 1) * dt - now) > 0.2:
                t_next = now - (len(y) - 1) * dt
            ts = t_next + np.arange(len(y)) * dt
            t_next = ts[-1] + dt
            outlet.push_chunk(y.astype(np.float32).tolist(), ts.tolist())

            n_out += len(y)
            n_report += len(y)
            el = time.monotonic() - t_report
            if el >= 5:
                rms = np.sqrt(np.mean(y ** 2, axis=0))
                print(f"   {n_report / el:6.1f} Hz | 最近一块 RMS(µV)："
                      + "  ".join(f"{lab}={r:.1f}" for lab, r in zip(labels, rms)))
                t_report, n_report = time.monotonic(), 0
    except KeyboardInterrupt:
        print(f"已停止，共发送 {n_out} 个采样")


if __name__ == "__main__":
    main()

# ============================================================
# Paramètres communs du projet / 项目统一参数
# 所有脚本都从这里读取，改参数只改这一处
# ============================================================

# 采样率 / fréquence d'échantillonnage
# Enobio 原始是 500 Hz，enobio_to_lsl.py 两点平均降到 250 Hz 再发出去，
# 这样 2 秒窗口仍是 500 个点，后面的预处理、CCA、CNN 都不用改
FS = 250

# 通道 / canaux
# 离线数据集 / CNN 用的通道（dataset.py 按名字从录制文件里挑；CNN 的输入是这几个通道）
# 在线 CCA 用的通道见下面的 ONLINE_CHANNELS（默认全部 6 个）
CH_NAMES = ["O1", "O2"]

# 刺激频率（Hz）和对应的 trigger 编号、鼠标方向
# trigger 1~4 与 SSVEP_offline_acquire.py 一致
FREQS = [10, 12, 15, 18]
TRIGGER_TO_FREQ = {1: 10, 2: 12, 3: 15, 4: 18}
FREQ_TO_DIRECTION = {10: "right", 12: "up", 15: "down", 18: "left"}

# 每个 trial 的刺激时长（秒）
STIM_DURATION = 6

# 切窗口 / fenêtres
WINDOW_SEC = 2.0     # 窗口长度：2 秒 → 500 个采样点
STEP_SEC = 0.5       # 滑动步长
SKIP_SEC = 0.5       # 去掉每个 trial 开头 0.5 秒（视觉反应延迟）

# 预处理 / prétraitement
LOWCUT = 6
HIGHCUT = 45
NOTCH_FREQ = 50

# CCA
N_HARMONICS = 2      # 使用基频 + 二倍频（18Hz×2=36Hz，在 45Hz 带通以内）

# 在线鼠标控制 / contrôle en ligne（control/mouse_control.py）
# 阈值要按每个人的实际信号调：先运行 mouse_control.py --calibrate
ONLINE_UPDATE_SEC = 0.25   # 每 0.25 秒判断一次（窗口长度用上面的 WINDOW_SEC）
# 最大 CCA 相关系数低于阈值 → 认为没在看方块，鼠标不动。
# 通道越多，“不看时”的相关系数基线越高（模拟：2 通道约 0.2–0.26，6 通道约 0.25–0.41，8 通道约 0.3–0.45），
# 所以默认阈值随通道数变：0.30 + 0.02 × 通道数（2 通道 0.34，6 通道 0.42，8 通道 0.46）。填数字则固定用这个值。
ONLINE_THRESHOLD = None
ONLINE_MARGIN = 0.05       # 第一名至少比第二名高这么多
ONLINE_CONFIRM = 2         # 连续 2 次判断相同才移动（防止误动）
ONLINE_SPEED_PX = 25       # 每次移动的像素数（每秒 4 次 → 100 像素/秒）


# ============================================================
# 采集硬件 / matériel d'acquisition : Neuroelectrics Enobio 8 + NIC2 2.1.4.4
# 手册：NIC2 2.1.2 手册 p21-22、p43（LSL/TCP）；旧版 NIC-User-Manual-1_4_6.pdf（ref/）p44-49
# ============================================================

# 默认数据来源：NIC2 自己的 LSL 流 "<NIC2_LSL_OUTLET>-EEG"
# （NIC2 → Protocol Settings → 打开 LSL，outlet 名填 NIC → 生成 NIC-EEG）
# NIC2 2.1.4.4 的 TCP 加了证书 + API Key，直接开会报 "TCP server could not be started"，所以默认走 LSL
NIC2_LSL_OUTLET = "NIC"

# NIC 的 TCP 服务器（备选，加 --tcp 才用；NIC 里 "TCP Server" 设置显示的地址和端口）
# NIC 和本程序在同一台电脑上就用 127.0.0.1
NIC_HOST = "127.0.0.1"
NIC_PORT = 1234

# Enobio 型号的通道数：Enobio 8 → 8，Enobio 20 → 20（要和 NIC 里设置的一致）
ENOBIO_N_CHANNELS = 8
ENOBIO_FS = 500              # Enobio 固定 500 Hz，enobio_to_lsl.py 降采样到上面的 FS

# 电极布局 / montage
# Enobio 每个通道都是“电极 - 参考”（参考是耳夹上的 CMS/DRL），不用做双极换算。
# NIC2 协议 "SSVEP_Mouse" 里通道 1..6 依次放在下面这些位置（全部在枕区/顶枕区，SSVEP 最强的地方）。
# 只有 6 个能打凝胶的电极，所以 Enobio 8 的 ch7、ch8 不用（NIC2 仍会发 8 个通道，程序忽略后两个）。
# CMS/DRL 用 Sticktrode 贴在乳突上。
# 如果 NIC2 的 LSL 流里带了通道名，程序优先按通道名找；没带才按这里的顺序。
# 改了 NIC2 里的电极顺序，就改这里。
ENOBIO_LAYOUT = ["O1", "Oz", "O2", "PO3", "Pz", "PO4"]   # 帽子上没有 POz 孔，用 Pz（按名字找时不分大小写，PZ 也行）

# 在线 CCA 用哪些通道：通道越多一般 SSVEP 越稳（CCA 自动给每个通道找权重）
ONLINE_CHANNELS = list(ENOBIO_LAYOUT)
# enobio_to_lsl.py 转发 / record_session.py 录制的通道（录全 8 个，离线时 dataset.py 再按 CH_NAMES 挑）
BRIDGE_CHANNELS = list(ENOBIO_LAYOUT)

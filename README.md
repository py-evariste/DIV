# IA_projet_NIC — SSVEP 无接触鼠标控制（Enobio 版）

SSVEP 脑机接口：屏幕上 4 个方块以 10/12/15/18 Hz 闪烁，盯着哪个方块，鼠标就往哪个方向移动
（10 Hz 右、12 Hz 上、15 Hz 下、18 Hz 左，见 `preprocessing/config.py`）。

采集设备：**Neuroelectrics Enobio 8** + **NIC2 2.1.4.4**（数据经 NIC2 的 LSL 流读取）。
本项目从 `ssvep-mouse-bci`（原来用 jwmke/eeg + Pico W）移植过来，只换了采集层，
预处理、CCA、CNN、刺激程序保持不变。电脑端全部在 Windows 上运行。

参考资料在 `ref/`：`NIC-User-Manual-1_4_6.pdf`（p44-45 TCP，p46-49 LSL，p50 .easy 文件格式）、
`NIC_QuickStart_Guide.pdf`，都是旧版 NIC 1.x 的。NIC2 的说明见 NIC2 2.1.2 手册
（p21–22 Protocol Settings，p43 Data streaming，p59 文件格式）。

## 数据流


```
Enobio ─蓝牙─→ NIC2（Protocol Settings 打开 LSL，outlet 名 NIC）─LSL "NIC-EEG"（500 Hz）─┐
   ├→ control/mouse_control.py（6 个枕区通道，nV→µV，500→250 Hz，CCA）─→ 移动 Windows 鼠标
   └→ acquisition/enobio_to_lsl.py（同样的转换）─LSL "EnobioEEG"（250 Hz，µV）─→
          ├→ record_session.py ─→ data/raw/session_xx.npz
          └→ live_view.py（实时波形 + 频谱）
   stimulus/SSVEP_offline_acquire.py ─LSL trigger "SSVEP_trigger"─┘
   data/raw → preprocessing/（滤波、切窗口、CCA）→ classification/（1D-CNN）
```

## 目录结构

```
acquisition/
  enobio_to_lsl.py     读 NIC2 的 NIC-EEG（或 --tcp 读旧版 NIC 的 TCP）→ LSL 流 "EnobioEEG"（6 个枕区通道，µV，250 Hz）
  fake_nic.py          模拟 NIC2：发出假的 NIC-EEG 流（--freq 选注视频率；--tcp 模拟旧版 NIC 的 TCP）
  record_session.py    同时录 EnobioEEG 和 SSVEP_trigger → data/raw/session_<编号>.npz（不覆盖已有文件）
  live_view.py         实时波形 + 功率谱
stimulus/              PsychoPy 刺激界面（SSVEP.py 调试用；SSVEP_online.py 在线控制用，显示鼠标指针；
                       SSVEP_offline_acquire.py 离线采集范式，40 个 trial）
control/
  mouse_control.py     在线控制：实时 EEG → CCA → 移动 Windows 鼠标（--calibrate / --dry-run）
preprocessing/
  config.py            统一参数：250 Hz、窗口、滤波 + Enobio 参数（LSL outlet 名、电极布局 ENOBIO_LAYOUT、在线用的通道）
  preprocessing.py     去趋势 + 6–45 Hz 带通 + 50 Hz 陷波
  dataset.py           按 trigger 切 trial → (N, 2, 500)
  cca.py               免训练 CCA 分类器
simulation/            仿真数据，格式和真实录制一样
classification/        1D-CNN（PyTorch）：model.py、train.py、evaluate.py
docs/ssvep.md          原项目的三个月规划（硬件部分以本 README 为准）
```

## NIC2（2.1.4.4）设置

**用 LSL（默认，推荐）**
1. NIC2 → Protocol Settings → Data streaming：打开 **LSL**（2.1 起默认关闭），outlet 名填 **`NIC`**。
2. NIC2 会建 `NIC-EEG`、`NIC-Markers`、`NIC-Accelerometer`、`NIC-Quality` 四个流，程序默认读 `NIC-EEG`。
   outlet 名填了别的，就给程序加 `--from-lsl 名字`。
3. 单位按流描述判断，没写就按数值大小自动判断 nV/µV（程序会打印判断结果）。
4. NIC2 的 `NIC-Markers` 不会和刺激程序的 `SSVEP_trigger` 搞混：录制按名字找 trigger 流。
5. 需要 `pip install pylsl`。

**TCP（备选，不推荐）**：NIC2 2.1.4.4 的 TCP 加了“服务器证书 + API Key”，
没配置时会报 “TCP server could not be started”。程序有实验性的 `--tcp --tls --cafile 证书 --api-key KEY`，
但 NIC2 没公开 API Key 的认证格式，不保证能连上。旧版 NIC 1.x 和 `fake_nic.py --tcp` 用普通 `--tcp` 即可。

建议在 My Devices 里打开 50 Hz 工频滤波（line noise filter），程序里也有 50 Hz 陷波。

## 电极设置

1. Enobio 的每个通道都是“电极 − 参考”，参考是耳夹上的 CMS/DRL，不用做双极换算。
2. NIC2 协议 **SSVEP_Mouse**，6 个能打凝胶的电极全部放在枕区/顶枕区（SSVEP 最强的地方），通道 1..6 依次是（Enobio 8 的 ch7、ch8 不用，CMS/DRL 用 Sticktrode 贴乳突）：

   | ch1 | ch2 | ch3 | ch4 | ch5 | ch6 |
   | --- | --- | --- | --- | --- | --- |
   | O1 | Oz | O2 | PO3 | Pz | PO4 |

   这个顺序写在 `preprocessing/config.py` 的 `ENOBIO_LAYOUT`。程序优先按 NIC2 LSL 流里的通道名找电极，
   流里没有通道名才按这个顺序；启动时会打印“使用通道：O1=ch1 ...（按 NIC2 通道名 / 按顺序）”，请核对一下。
3. 在线 CCA 默认用全部 6 个通道（`ONLINE_CHANNELS`），也可以 `--use O1,Oz,O2` 只用一部分。
   离线数据集和 CNN 仍然用 `CH_NAMES`（O1、O2）；录制时 6 个通道都会存下来。

## 在线控制鼠标

`control/mouse_control.py` 每 0.25 秒取最近 2 秒 EEG，预处理后做 CCA（免训练），
最大相关系数超过阈值、并且比第二名高出一定差距、连续 2 次判断一致，才把鼠标往对应方向移动。
不看方块时鼠标不动。鼠标用 Windows 自带的 user32 移动，不需要额外安装库。

```
# 1. NIC2 连上 Enobio，打开 LSL（outlet 名 NIC），开始 streaming
#    没设备时：python acquisition/fake_nic.py --freq 12 --amp 6
# 2. 刺激界面（显示鼠标指针）
& "c:\Program Files\PsychoPy\python.exe" stimulus/SSVEP_online.py
# 3. 先校准阈值：不看方块 30 秒、再盯着每个方块各 30 秒，看最大相关系数
python control/mouse_control.py --calibrate
# 4. 只打印判断，不动鼠标（0.5 只是例子，用你校准出来的值）
python control/mouse_control.py --dry-run --threshold 0.5
# 5. 正式控制
python control/mouse_control.py --threshold 0.5
```

参数默认值在 `config.py` 的 `ONLINE_*`：阈值按通道数自动定（0.30 + 0.02 × 通道数，6 通道 0.42，8 通道 0.46）、差距 0.05、连续 2 次、25 像素/次。
通道越多，不看方块时的相关系数基线越高，所以阈值也要更高。
阈值因人而异，一定要先 `--calibrate`：取“不看时的最大值”和“盯着时的值”中间。
同时还要录制或看 live_view 时：先开 `enobio_to_lsl.py`，再用 `mouse_control.py --source bridge`。

模拟测试结果（fake_nic，弱信号：SSVEP 3 µV、噪声 8 µV，每个频率 15 秒）：
6 通道 + 自动阈值（0.42）时，10/12/15/18 Hz 分别 29–42 次移向右/上/下/左，没有一次方向错，不注视时 0 次误动；
同样的信号只用 O1、O2 两个通道，大部分时候判断不出来（0–3 次）。
NIC-EEG 直连、经 EnobioEEG 中转、TCP 三条路径都测过；NIC2 流里没有通道名时按顺序找通道也测过。

## 离线采集和训练

依赖：`pip install numpy scipy matplotlib pylsl torch`，刺激程序用 PsychoPy。

```
python acquisition/enobio_to_lsl.py           # 读 NIC-EEG，每 5 秒打印一次采样率和 O1/O2 的 RMS
python acquisition/live_view.py               # 先看信号：盯着闪烁方块时频谱上应有尖峰
python acquisition/record_session.py s01
& "c:\Program Files\PsychoPy\python.exe" stimulus/SSVEP_offline_acquire.py
python simulation/preprocess.py data/raw/session_s01.npz
python preprocessing/cca.py data/processed/processed_dataset.npz
python classification/train.py --augment
python classification/evaluate.py
```
没有设备时把第一步换成 `python acquisition/fake_nic.py --follow-markers` + `python acquisition/enobio_to_lsl.py`。

仿真验证（不需要 LSL）：
```
python simulation/simulate_EEG.py
python simulation/preprocess.py
python preprocessing/cca.py data/processed/processed_dataset.npz
python classification/train.py --augment
python classification/evaluate.py
```
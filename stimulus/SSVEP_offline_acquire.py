import sys
if hasattr(sys.stdout, "reconfigure"):
    # 中文 Windows 下把输出重定向到文件/管道时，避免 ✅ ⚠ µ 等符号报 UnicodeEncodeError
    sys.stdout.reconfigure(errors="replace")
    sys.stderr.reconfigure(errors="replace")
from psychopy import visual, core, event
import csv
import random
import numpy as np
from datetime import datetime
from pylsl import StreamInfo, StreamOutlet, local_clock

# ========== 屏幕设置 ==========
win = visual.Window(fullscr=True, size=(1920,1080), color="gray", monitor="test")

# 测量屏幕刷新率，闪烁按实际刷新率计算（60/120/144/240Hz 都可以）
# 测不出来或测出的值不像正常刷新率（比如关了垂直同步测出 1000Hz），不能乱猜，直接退出
COMMON_RATES = (59.94, 60, 75, 90, 120, 144, 165, 240)
actual = win.getActualFrameRate(nIdentical=20, nMaxFrames=240)
if actual is None or not any(abs(actual - r) <= 0.05 * r for r in COMMON_RATES):
    err = "❌ 屏幕刷新率测量失败（测得：%s），实验不开始。\n请关掉其他程序、接上电源、确认显示器刷新率和垂直同步后重新运行。" % (
        "无" if actual is None else f"{actual:.1f}Hz")
    print(err)
    visual.TextStim(win, text=err, color="white", height=0.06).draw()
    win.flip()
    core.wait(5)
    win.close()
    core.quit()
REFRESH = round(actual)
print(f"✅ 屏幕刷新率 {REFRESH}Hz（测得 {actual:.2f}Hz）")

# 记录每帧间隔，用来统计掉帧：间隔超过 1.5 帧就算掉了一帧
win.recordFrameIntervals = True
win.refreshThreshold = 1.5 / REFRESH

# 4个白色方块，对应频率和鼠标方向
# trigger：1=10Hz(右)，2=12Hz(上)，3=15Hz(下)，4=18Hz(左)
stim_list = [
    {"name":"10Hz", "freq":10, "code":1, "pos":(0.6,0)},
    {"name":"12Hz", "freq":12, "code":2, "pos":(0,0.6)},
    {"name":"15Hz", "freq":15, "code":3, "pos":(0,-0.6)},
    {"name":"18Hz", "freq":18, "code":4, "pos":(-0.6,0)},
]
for s in stim_list:
    s["stim"] = visual.Rect(win, pos=s["pos"], size=(0.3,0.3), fillColor="white")
    # 红框：提示受试者当前要盯哪个方块
    s["cue"] = visual.Rect(win, pos=s["pos"], size=(0.36,0.36), lineColor="red",
                           lineWidth=6, fillColor=None)

# ========== LSL Trigger 流 ==========
# 0=trial结束，1~4=目标频率，99=整场实验结束
info = StreamInfo('SSVEP_trigger', 'Markers', 1, 0, 'int32', 'myuid1234')
outlet = StreamOutlet(info)

# ========== 实验参数，可以自己修改 ==========
cue_duration = 1    #先显示红框1秒，让受试者把视线移过去
stim_duration = 6   #单个刺激闪烁6秒
rest_duration = 2   #试次之间休息2秒
n_repeat = 10       #每个频率10次，总共 4*10=40个trial


def luminance(freq, frameN):
    # 正弦调制，保证 10/12/15/18Hz 在 60Hz 屏幕上都准确
    # 透明度 0~1，背景是灰色，所以方块在 灰色~白色 之间变化（透明度 0 时和背景一样）
    return 0.5 * (1 + np.sin(2 * np.pi * freq * frameN / REFRESH))


def quit_experiment():
    # 发送 99 后等 0.5 秒，让 LSL 把最后的 marker 发出去再退出
    outlet.push_sample([99])
    core.wait(0.5)
    win.close()
    core.quit()


def check_escape(flickering=False):
    if 'escape' in event.getKeys():
        if flickering:
            outlet.push_sample([0])   # 闪烁中途退出，先补发结束标记
        quit_experiment()


# 日志文件：时间用 LSL 时钟，和 EEG 流在同一时间轴上
from pathlib import Path
RAW_DIR = Path(__file__).resolve().parents[1] / "data" / "raw"
RAW_DIR.mkdir(parents=True, exist_ok=True)
# 文件名带时间，每次运行单独一个日志，不会覆盖上一次
log_filename = RAW_DIR / f"SSVEP_log_{datetime.now().strftime('%Y%m%d_%H%M%S')}.csv"
with open(log_filename, "w", newline="", encoding="utf-8") as f:
    writer = csv.writer(f)
    writer.writerow(["trial","target_freq","code","start_lsl_time","end_lsl_time","dropped_frames"])

# 随机顺序：每一轮里4个频率各出现一次，轮内打乱
trial_order = []
for repeat in range(n_repeat):
    block = stim_list[:]
    random.shuffle(block)
    trial_order += block

# ========== 等待开始 ==========
msg = visual.TextStim(win, text=f"屏幕刷新率 {actual:.1f}Hz\n\n按空格开始，按 ESC 退出", color="white")
msg.draw()
win.flip()
keys = event.waitKeys(keyList=["space", "escape"])
if "escape" in keys:
    quit_experiment()
event.clearEvents()   # 清掉之前的按键，避免开始后被误判为 ESC
total_dropped = 0

# ========== 实验主循环 ==========
for trial_count, target in enumerate(trial_order, start=1):

    # 提示阶段：方块不闪，目标显示红框
    cue_timer = core.CountdownTimer(cue_duration)
    while cue_timer.getTime() > 0:
        for s in stim_list:
            s["stim"].opacity = 1
            s["stim"].draw()
        target["cue"].draw()
        win.flip()
        check_escape()

    # 刺激阶段：4个方块同时闪烁（和在线控制鼠标时一样），目标保留红框
    # trigger 在第一帧真正显示时发送，时间更准
    start_time = {}
    win.callOnFlip(outlet.push_sample, [target["code"]])
    win.callOnFlip(lambda: start_time.setdefault("t", local_clock()))

    dropped_before = win.nDroppedFrames
    frameN = 0
    n_frames = int(stim_duration * REFRESH)
    while frameN < n_frames:
        for s in stim_list:
            s["stim"].opacity = luminance(s["freq"], frameN)
            s["stim"].draw()
        target["cue"].draw()
        win.flip()
        frameN +=1
        check_escape(flickering=True)

    # 刺激结束，发送trigger=0
    outlet.push_sample([0])
    end_time = local_clock()
    # 掉帧会让实际闪烁频率变低，每个trial都报告一下
    dropped = win.nDroppedFrames - dropped_before
    total_dropped += dropped
    print(f"trial {trial_count}/{len(trial_order)} {target['name']}：掉帧 {dropped} 帧"
          + ("" if dropped == 0 else "  ⚠ 实际频率会偏低"))
    with open(log_filename, "a", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow([trial_count, target["name"], target["code"], start_time["t"], end_time, dropped])

    # 休息阶段（方块消失）
    rest_timer = core.CountdownTimer(rest_duration)
    while rest_timer.getTime()>0:
        win.flip()
        check_escape()

# 整场结束
print(f"实验结束，共掉帧 {total_dropped} 帧，日志：{log_filename}")
quit_experiment()

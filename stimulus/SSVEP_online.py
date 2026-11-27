"""
在线控制用的刺激界面：和 SSVEP.py 一样的 4 个闪烁方块，但显示 Windows 鼠标指针，
这样 control/mouse_control.py 移动鼠标时能直接在屏幕上看到指针在动。

方块位置和方向一致：右 10 Hz、上 12 Hz、下 15 Hz、左 18 Hz（和 config.FREQ_TO_DIRECTION 对应）。
用法：& "c:\\Program Files\\PsychoPy\\python.exe" stimulus/SSVEP_online.py
按 Esc 退出。
"""

import sys
if hasattr(sys.stdout, "reconfigure"):
    # 中文 Windows 下把输出重定向到文件/管道时，避免 ✅ ⚠ µ 等符号报 UnicodeEncodeError
    sys.stdout.reconfigure(errors="replace")
    sys.stderr.reconfigure(errors="replace")
from psychopy import visual, core, event
import numpy as np

# 创建窗口，全屏显示（调试时可以改成 fullscr=False 用窗口模式）
win = visual.Window(fullscr=True, size=(1920,1080), color="gray", monitor="test")
win.mouseVisible = True   # 显示鼠标指针，看得到 mouse_control.py 把它往哪边移
hint = visual.TextStim(win, text="盯着一个方块，鼠标往那个方向移动    Esc 退出", pos=(0, -0.92), height=0.04, color="black", font="Microsoft YaHei")

# 检查实际刷新率
# 测量屏幕刷新率，闪烁按实际刷新率计算（60/120/144/240Hz 都可以）
# 测不出来或测出的值不像正常刷新率（比如关了垂直同步测出 1000Hz），不能乱猜，直接退出
COMMON_RATES = (59.94, 60, 75, 90, 120, 144, 165, 240)
actual = win.getActualFrameRate(nIdentical=20, nMaxFrames=240)
if actual is None or not any(abs(actual - r) <= 0.05 * r for r in COMMON_RATES):
    err = "❌ 屏幕刷新率测量失败（测得：%s），不能开始闪烁。\n请关掉其他程序、接上电源、确认显示器刷新率和垂直同步后重新运行。" % (
        "无" if actual is None else f"{actual:.1f}Hz")
    print(err)
    visual.TextStim(win, text=err, color="white", height=0.06).draw()
    win.flip()
    core.wait(5)
    win.close()
    core.quit()
REFRESH = round(actual)
print(f"✅ 屏幕刷新率 {REFRESH}Hz（测得 {actual:.2f}Hz）")

# 4个闪烁方块：位置和频率
stim_right = visual.Rect(win, pos=(0.6,0), size=(0.3,0.3), fillColor="white")
stim_up = visual.Rect(win, pos=(0,0.6), size=(0.3,0.3), fillColor="white")
stim_down = visual.Rect(win, pos=(0,-0.6), size=(0.3,0.3), fillColor="white")
stim_left = visual.Rect(win, pos=(-0.6,0), size=(0.3,0.3), fillColor="white")


def luminance(freq, frameN):
    # 正弦调制：透明度在 0~1 之间按 freq 变化
    # 背景是灰色，所以方块在 灰色~白色 之间变化（透明度 0 时和背景一样）
    # 18Hz 在 60Hz 屏幕上不是整数帧，用正弦采样也能得到准确频率
    return 0.5 * (1 + np.sin(2 * np.pi * freq * frameN / REFRESH))


frameN = 0
while True:
    stim_right.opacity = luminance(10, frameN)   #10Hz
    stim_up.opacity = luminance(12, frameN)      #12Hz
    stim_down.opacity = luminance(15, frameN)    #15Hz
    stim_left.opacity = luminance(18, frameN)    #18Hz

    stim_right.draw()
    stim_up.draw()
    stim_down.draw()
    stim_left.draw()
    hint.draw()
    win.flip()
    frameN +=1

    # 检测ESC退出
    keys = event.getKeys()
    if 'escape' in keys:
        break

win.close()
core.quit()

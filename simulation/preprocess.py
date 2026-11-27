import sys
if hasattr(sys.stdout, "reconfigure"):
    # 中文 Windows 下把输出重定向到文件/管道时，避免 ✅ ⚠ µ 等符号报 UnicodeEncodeError
    sys.stdout.reconfigure(errors="replace")
    sys.stderr.reconfigure(errors="replace")
import sys
from pathlib import Path
import numpy as np

REPO = Path(__file__).resolve().parents[1]

# 使用 preprocessing/ 里统一的预处理和切窗口代码，不再单独维护一套 MNE 流程
sys.path.insert(0, str(REPO / "preprocessing"))
from dataset import build_dataset, source_name  # noqa: E402

# 输入：仿真数据或 record_session.py 录制的真实数据
raw_file = Path(sys.argv[1]) if len(sys.argv) > 1 else REPO / "data" / "simulated" / "sim_raw_eeg.npz"
out_file = REPO / "data" / "processed" / "processed_dataset.npz"
out_file.parent.mkdir(parents=True, exist_ok=True)

# 预处理（去趋势 + 6~45Hz 带通 + 50Hz 陷波）→ 按 trigger 切 trial → 2 秒滑动窗口
X, y, trial_id = build_dataset(raw_file)

#保存处理好的数据集（source 记录来自哪个原始文件，仿真和真实数据共用同一个输出文件，靠它区分）
np.savez(out_file, data=X, label=y, trial_id=trial_id, source=source_name(raw_file))
print(f"✅预处理完成，输出 {out_file}")
print(f"数据来源：{source_name(raw_file)}")
print(f"数据集形状 X:{X.shape}，trial 数:{len(np.unique(trial_id))}，"
      f"每类窗口数:{np.bincount(y).tolist()}（标签 0~3 = 10/12/15/18Hz）")

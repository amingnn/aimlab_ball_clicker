"""Aim Lab 小球检测器的集中配置。"""

from __future__ import annotations


ROI: tuple[int, int, int, int] | None = None  # None 使用所选显示器的完整区域，否则使用绝对屏幕坐标。

# mss 的 0 表示所有显示器，1、2、3……表示物理显示器。
# 不建议使用 0，否则另一块屏幕也会进入检测区域。
MONITOR_INDEX = 2  # mss 物理显示器编号，从 1 开始；0 表示全部显示器。

# 缩小图像检测，再把坐标还原到原图；数值越小越快，但小目标更容易漏检。
DETECT_SCALE = 0.25  # 检测图像缩放比例，越小越快，但小目标越容易漏检。
MAX_DETECTION_FPS = 40  # 检测循环频率上限，1 表示每秒最多处理一帧。

# 覆盖 #19D6C2 和 #22F9E1 两种青绿色目标的 HSV 范围。
HSV_LOW = (75, 80, 100)  # HSV 颜色下限。
HSV_HIGH = (100, 255, 255)  # HSV 颜色上限。

MIN_AREA = 80  # 目标轮廓允许的最小面积。
MAX_AREA = 100_000  # 目标轮廓允许的最大面积。
MIN_CIRCULARITY = 0.55  # 目标轮廓允许的最小圆形度。
MIN_ASPECT_RATIO = 0.65  # 目标宽高比下限。
MAX_ASPECT_RATIO = 1.35  # 目标宽高比上限。
MORPH_KERNEL_SIZE = 3  # 形态学开闭运算的核尺寸。

# None 表示使用所选显示器的屏幕中心；手动值使用截图区域内坐标。
AIM_CENTER: tuple[int, int] | None = None  # None 自动使用当前 ROI 中心，否则使用 ROI 内坐标。

# 相对鼠标移动与 Aim Lab 灵敏度有关。
MOUSE_GAIN = 1.2  # 相对鼠标移动比例，越小越平滑但需要更多轮修正。
DEADZONE = 20  # 目标中心进入该像素范围后点击。
CLICK_DELAY = 0.05  # 点击后的最小延迟，单位为秒。
REARM_DISTANCE = 35  # 与上一个目标的最小距离，超过后允许点击新目标。

# 是否启动后直接执行自动移动和点击。
START_ARMED = False  # 是否启动后立即允许自动移动和点击。

# 调试窗口会影响游戏焦点；需要查看 ROI 和函数耗时面板时开启。
SHOW_DEBUG = False  # 是否显示 OpenCV 调试窗口。
# None 表示按截图原尺寸显示，避免缩放导致预览模糊。
DEBUG_SIZE: tuple[int, int] | None = None  # None 按原始 ROI 尺寸显示，否则缩放到指定尺寸。
DEBUG_TIMING = True  # 是否记录并显示函数耗时，单位为毫秒。
# None 表示双屏时自动放到非游戏显示器；单屏时放到当前显示器。
DEBUG_MONITOR_INDEX: int | None = None  # None 自动放到非游戏显示器，否则指定显示器编号。

# 日志同时输出到终端和项目目录下的 log 文件夹。
LOG_DIRECTORY = "log"  # 日志目录，相对于项目目录。
LOG_FILENAME = "aimlab.log"  # 日志文件名。
LOG_LEVEL = "DEBUG"  # Loguru 最低记录级别。
LOG_ROTATION = "10 MB"  # 单个日志文件达到该大小后滚动保存。
LOG_RETENTION = "7 days"  # 滚动日志保留时间。
LOG_DEBUG_INTERVAL = 1.0  # 函数耗时 DEBUG 汇总间隔，单位为秒。

# Windows 虚拟键码和鼠标事件常量。
F8_VK = 0x77  # F8 的 Windows 虚拟键码。
F9_VK = 0x78  # F9 的 Windows 虚拟键码。
Q_VK = 0x51  # Q 的 Windows 虚拟键码。
ESC_VK = 0x1B  # Esc 的 Windows 虚拟键码。
MOUSEEVENTF_MOVE = 0x0001  # Windows 相对鼠标移动事件。
MOUSEEVENTF_LEFTDOWN = 0x0002  # Windows 鼠标左键按下事件。
MOUSEEVENTF_LEFTUP = 0x0004  # Windows 鼠标左键抬起事件。
WINDOW_NAME = "AimLab Debug"  # OpenCV 调试窗口标题。
MAX_MOUSE_STEP = 120  # ?????????????????????
TARGET_LOCK_DISTANCE = 180  # ?????????????????

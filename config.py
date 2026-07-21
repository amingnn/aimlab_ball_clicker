"""Aim Lab 小球检测器的集中配置。"""

from __future__ import annotations


# 1920×1080 画面中央的半尺寸 ROI；坐标使用绝对屏幕坐标。
ROI: tuple[int, int, int, int] | None = (480, 270, 960, 540)

# mss 的 0 表示所有显示器，1、2、3……表示物理显示器。
# 不建议使用 0，否则另一块屏幕也会进入检测区域。
MONITOR_INDEX = 2

# 缩小图像检测，再把坐标还原到原图；数值越小越快，但小目标更容易漏检。
DETECT_SCALE = 0.75
MAX_DETECTION_FPS = 30

# 覆盖 #19D6C2 和 #22F9E1 两种青绿色目标的 HSV 范围。
HSV_LOW = (75, 80, 100)
HSV_HIGH = (100, 255, 255)

MIN_AREA = 80
MAX_AREA = 100_000
MIN_CIRCULARITY = 0.55
MIN_ASPECT_RATIO = 0.65
MAX_ASPECT_RATIO = 1.35
MORPH_KERNEL_SIZE = 3

# None 表示使用所选显示器的屏幕中心；手动值使用截图区域内坐标。
AIM_CENTER: tuple[int, int] | None = None

# 相对鼠标移动与 Aim Lab 灵敏度有关。
MOUSE_GAIN = 0.50
DEADZONE = 8
CLICK_DELAY = 0.01
REARM_DISTANCE = 35

# 是否启动后直接执行自动移动和点击。
START_ARMED = True

# 调试窗口会影响游戏焦点；需要查看 ROI 和函数耗时面板时开启。
SHOW_DEBUG = True
# None 表示按截图原尺寸显示，避免缩放导致预览模糊。
DEBUG_SIZE: tuple[int, int] | None = None
DEBUG_TIMING = True
# None 表示双屏时自动放到非游戏显示器；单屏时放到当前显示器。
DEBUG_MONITOR_INDEX: int | None = None

# 日志同时输出到终端和项目目录下的 log 文件夹。
LOG_DIRECTORY = "log"
LOG_FILENAME = "aimlab.log"
LOG_LEVEL = "DEBUG"
LOG_ROTATION = "10 MB"
LOG_RETENTION = "7 days"
LOG_DEBUG_INTERVAL = 1.0

# Windows 虚拟键码和鼠标事件常量。
F8_VK = 0x77
F9_VK = 0x78
Q_VK = 0x51
ESC_VK = 0x1B
MOUSEEVENTF_MOVE = 0x0001
MOUSEEVENTF_LEFTDOWN = 0x0002
MOUSEEVENTF_LEFTUP = 0x0004
WINDOW_NAME = "AimLab Debug"

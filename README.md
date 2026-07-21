# Aim Lab 小球检测器

一个尽量精简的 Windows 示例项目：使用 `mss` 截取屏幕，OpenCV HSV 找色定位 Aim Lab 青绿色小球，并通过相对鼠标移动让准星靠近目标后点击。

## 安装

需要安装 [uv](https://docs.astral.sh/uv/)。在项目目录执行：

```powershell
uv sync
```

## 运行

```powershell
uv run main.py
```

使用 `config.py` 中的 `MONITOR_INDEX` 选择物理显示器。Aim Lab 在第二块屏幕时设置为：

```python
MONITOR_INDEX = 2
```

`mss` 的显示器编号从 1 开始，`0` 代表所有显示器，不建议用于本项目。

`ROI = None` 时会完整截取所选显示器，预览画面也会显示完整 ROI。需要手动裁剪时，编辑 `config.py`：

```python
ROI = (left, top, width, height)
```

多显示器时，`left` 和 `top` 使用 Windows 虚拟桌面的绝对屏幕坐标；左侧显示器的 `left` 可能是负数。

## 颜色参数

默认目标颜色接近：

- `RGB(25, 214, 194)`，即 `#19D6C2`
- `RGB(34, 249, 225)`，即 `#22F9E1`

对应的 HSV 范围为：

```python
HSV_LOW = (75, 80, 100)
HSV_HIGH = (100, 255, 255)
```

如果实际画面颜色不同，优先调整这两个参数；其次再调整 `MIN_AREA`、`MIN_CIRCULARITY` 和宽高比范围。

## 操作

- `F8`：开启/关闭自动瞄准点击，默认启动即开启。
- `F9`：全局退出，即使游戏窗口处于焦点也能退出。
- `Q` 或 `Esc`：退出，支持全局按键和调试窗口按键。
- 每个目标只点击一次，目标消失后才会允许点击下一个目标。

程序会根据“目标中心 - 准星中心”的偏移发送相对鼠标移动，准星进入目标附近后执行一次左键点击。`MOUSE_GAIN` 控制每次移动的比例，`DEADZONE` 控制点击范围：

```python
MOUSE_GAIN = 0.50
DEADZONE = 8
```

调试窗口由 `config.py` 控制；开启后会显示检测框、ROI 边框和每个函数最近一次耗时（单位 ms）：

```python
SHOW_DEBUG = True
DEBUG_TIMING = True
DEBUG_MONITOR_INDEX = None
```

双显示器时，`DEBUG_MONITOR_INDEX = None` 会把调试窗口放到非游戏显示器，减少抢焦点问题；窗口状态栏使用英文以避免 OpenCV 默认字体不支持中文造成乱码。点击窗口右上角关闭按钮也会结束主循环。

日志使用 Loguru，同时输出到终端和项目目录下的 `log/aimlab.log`；DEBUG 日志会按间隔汇总函数耗时和主循环耗时，避免每帧刷屏。

默认检测频率为 30 FPS，目标是减少屏幕采集对游戏帧率的影响；检测使用 75% 缩放图像，最终坐标会还原到原画面。

手动 ROI 时，`left` 和 `top` 仍然使用 Windows 虚拟桌面的绝对坐标；ROI 内的准星中心会自动换算。

## 测试

```powershell
uv run pytest
```

测试使用合成的青绿色圆形图片验证颜色检测、目标中心坐标和多目标选择逻辑。

请仅在 Aim Lab 等个人测试环境中使用，并先保持自动点击关闭状态完成识别调参。

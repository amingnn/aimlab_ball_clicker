# Aim Lab 小球检测器

一个尽量精简的 Windows 示例项目：使用 `mss` 截取屏幕，OpenCV HSV 找色定位 Aim Lab 青绿色小球，并通过相对鼠标移动让准星靠近目标后点击。

默认不需要 YOLO。只有在本地放入适合 Aim Lab 的模型并主动打开 `main.py` 中的 `USE_YOLO = True` 时，才会使用 YOLO；程序不会自动下载通用模型。

## 安装

需要安装 [uv](https://docs.astral.sh/uv/)。在项目目录执行：

```powershell
uv sync
```

如果要启用本地 YOLO 模型：

```powershell
uv sync --extra yolo
```

## 运行

```powershell
uv run main.py
```

默认使用主显示器全屏作为 ROI。为了降低延迟并减少误检，建议先编辑 `main.py`：

```python
ROI = (left, top, width, height)
```

多显示器时，`left` 和 `top` 使用 Windows 的绝对屏幕坐标。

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
- `Q` 或 `Esc`：调试窗口开启时退出。
- 每个目标只点击一次，目标消失后才会允许点击下一个目标。

程序会根据“目标中心 - 准星中心”的偏移发送相对鼠标移动，准星进入目标附近后执行一次左键点击。`MOUSE_GAIN` 控制每次移动的比例，`DEADZONE` 控制点击范围：

```python
MOUSE_GAIN = 0.50
DEADZONE = 8
```

调试窗口默认关闭，避免抢走 Aim Lab 的输入焦点。需要查看检测框时设置：

```python
SHOW_DEBUG = True
```

默认检测频率为 30 FPS，目标是减少屏幕采集对游戏帧率的影响；检测使用 75% 缩放图像，最终坐标会还原到原画面。

自动裁剪时，程序会把真实屏幕中心转换为 ROI 内的准星中心，不会因为顶部和底部裁剪不对称而产生固定偏移。

## 可选 YOLO

将自定义模型放到：

```text
models/best.pt
```

然后将 `main.py` 中的：

```python
USE_YOLO = True
```

并执行：

```powershell
uv sync --extra yolo
uv run main.py
```

YOLO 加载或推理失败时会回退到 OpenCV 找色。

## 测试

```powershell
uv run pytest
```

测试使用合成的青绿色圆形图片验证颜色检测、目标中心坐标和多目标选择逻辑。

请仅在 Aim Lab 等个人测试环境中使用，并先保持自动点击关闭状态完成识别调参。

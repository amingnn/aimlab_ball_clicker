# Aim Lab Ball Clicker

一个精简的 Windows Aim Lab 小球检测器：固定使用 `dxcam` 截屏，OpenCV HSV 找色，移动鼠标准星后点击目标。

## 安装

```powershell
uv sync
```

项目核心只有两个文件：

- `main.py`：检测、调试窗口、鼠标输入和日志。
- `config.yaml`：唯一配置文件。

不提供截图后端切换、旧输入策略或 Web 配置面板。

## 运行

```powershell
uv run main.py
```

编辑 `config.yaml` 后重启程序。`ROI` 使用 Windows 虚拟桌面的绝对坐标 `[left, top, width, height]`；`AIM_CENTER` 使用 ROI 内坐标，设置为 `null` 时使用 ROI 中心。

默认目标颜色接近：

- `RGB(25, 214, 194)`，即 `#19D6C2`
- `RGB(34, 249, 225)`，即 `#22F9E1`

如果实际颜色不同，优先调整 `HSV_LOW` 和 `HSV_HIGH`，然后再调整面积、圆形度和宽高比。

## 操作

- `F8`：开启/关闭自动移动和点击。
- `F9`、`Q` 或 `Esc`：停止程序。
- `SHOW_DEBUG: true`：显示 OpenCV 调试窗口。
- 日志固定写入 `log/aimlab.log`，同时输出到终端。

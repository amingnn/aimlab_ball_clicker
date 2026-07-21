"""Aim Lab 青色目标检测器。

默认流程是屏幕截取加 HSV 找色。Aim Lab 属于第一人称视角，命中目标需要
根据准星与目标的相对位置移动鼠标后再点击，不能只把 Windows 鼠标光标
直接放到目标坐标上。
"""

from __future__ import annotations

import ctypes
import os
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import cv2
import mss
import numpy as np


# ------------------------------ 配置参数 ------------------------------

PROJECT_DIR = Path(__file__).resolve().parent
MODEL_PATH = PROJECT_DIR / "models" / "best.pt"

# None 表示使用主显示器。为了降低延迟，也可以手动指定，例如：
# ROI = (0, 0, 1920, 1080)
ROI: tuple[int, int, int, int] | None = None

# ROI 为 None 时，自动去掉顶部 HUD 和底部武器区域。
# 默认 1920x1080 屏幕大约截取 y=80 到 y=960 的游戏区域。
AUTO_CROP_TOP = 80
AUTO_CROP_BOTTOM = 120

# 先在较小图像上检测，再把坐标还原到原始截图。
# 0.75 对约 75 像素的小球仍然足够清晰，同时可以减少像素处理量。
DETECT_SCALE = 0.75
# 30 FPS 足够跟踪 Aim Lab 小球，也能避免屏幕采集长期占满 CPU 核心。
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

# Aim Lab 通常使用屏幕中心准星。None 表示使用截图区域的中心。
AIM_CENTER: tuple[int, int] | None = None

# 相对鼠标移动量与游戏灵敏度有关。
# 准星移动过头就减小，移动不够就增大。
MOUSE_GAIN = 0.50
DEADZONE = 8
CLICK_DELAY = 0.01
REARM_DISTANCE = 35

# 默认启动自动瞄准点击，因为本项目就是用于点击 Aim Lab 目标。
# 如果希望先手动确认，可以改为 False，再按 F8 开启。
START_ARMED = True

# 调试窗口可能抢走游戏焦点，因此默认关闭。
SHOW_DEBUG = False
DEBUG_SIZE = (960, 540)

# YOLO 需要主动开启，并且只加载本地自定义模型。
USE_YOLO = False
YOLO_CONFIDENCE = 0.35
YOLO_CLASS_ID = 0

F8_VK = 0x77  # 切换自动瞄准和点击
F9_VK = 0x78  # 全局停止，即使游戏处于焦点状态也有效
MOUSEEVENTF_MOVE = 0x0001
MOUSEEVENTF_LEFTDOWN = 0x0002
MOUSEEVENTF_LEFTUP = 0x0004
WINDOW_NAME = "AimLab 检测器"


@dataclass(frozen=True, slots=True)
class Target:
    """保存目标在截图区域中的坐标和筛选信息。"""

    center: tuple[int, int]
    bbox: tuple[int, int, int, int]
    area: float
    score: float
    source: str


def color_mask(frame: np.ndarray) -> np.ndarray:
    """根据配置的目标颜色创建并清理二值遮罩。"""

    if frame.ndim != 3 or frame.shape[2] not in (3, 4):
        raise ValueError("输入必须是 BGR 或 BGRA 图像")

    # mss 返回 BGRA，而 OpenCV 没有 BGRA 直接转 HSV 的常量。
    # 前三个通道本来就是 BGR，因此直接取前三个通道，避免完整转换。
    bgr = frame[:, :, :3] if frame.shape[2] == 4 else frame
    hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
    mask = cv2.inRange(
        hsv,
        np.array(HSV_LOW, dtype=np.uint8),
        np.array(HSV_HIGH, dtype=np.uint8),
    )
    kernel = np.ones((MORPH_KERNEL_SIZE, MORPH_KERNEL_SIZE), dtype=np.uint8)
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)
    return cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)


def find_color_targets(frame: np.ndarray) -> list[Target]:
    """在图像中找出所有符合条件的圆形颜色候选目标。"""

    candidates: list[Target] = []
    contours, _ = cv2.findContours(
        color_mask(frame), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
    )
    for contour in contours:
        area = float(cv2.contourArea(contour))
        if not MIN_AREA <= area <= MAX_AREA:
            continue

        perimeter = float(cv2.arcLength(contour, True))
        if perimeter == 0:
            continue
        circularity = 4.0 * np.pi * area / (perimeter * perimeter)
        if circularity < MIN_CIRCULARITY:
            continue

        x, y, width, height = cv2.boundingRect(contour)
        aspect_ratio = width / height if height else 0.0
        if not MIN_ASPECT_RATIO <= aspect_ratio <= MAX_ASPECT_RATIO:
            continue

        moments = cv2.moments(contour)
        if moments["m00"] == 0:
            continue
        center = (
            int(moments["m10"] / moments["m00"]),
            int(moments["m01"] / moments["m00"]),
        )
        candidates.append(
            Target(
                center=center,
                bbox=(x, y, width, height),
                area=area,
                score=area * circularity,
                source="HSV",
            )
        )
    return candidates


def find_color_target(frame: np.ndarray) -> Target | None:
    """返回面积和圆形度综合评分最高的颜色目标。"""

    return max(find_color_targets(frame), key=lambda target: target.score, default=None)


def load_yolo_model() -> Any | None:
    """只有主动开启且存在本地模型时才加载 YOLO。"""

    if not USE_YOLO:
        return None
    if not MODEL_PATH.is_file():
        print(f"YOLO 未启用：找不到模型 {MODEL_PATH}")
        return None

    try:
        from ultralytics import YOLO
    except ImportError:
        print("YOLO 未启用：请运行 uv sync --extra yolo 安装可选依赖")
        return None

    try:
        return YOLO(str(MODEL_PATH))
    except Exception as exc:  # 外部模型或运行环境异常
        print(f"YOLO 未启用：加载模型失败 {MODEL_PATH}：{exc}")
        return None


def find_yolo_targets(frame: np.ndarray, model: Any) -> list[Target]:
    """使用本地 YOLO 模型返回目标框。"""

    if frame.shape[2] == 4:
        frame = cv2.cvtColor(frame, cv2.COLOR_BGRA2BGR)
    try:
        results = model.predict(source=frame, conf=YOLO_CONFIDENCE, verbose=False)
    except Exception as exc:  # 外部运行环境异常
        print(f"YOLO 推理失败，改用 HSV 找色：{exc}")
        return []

    candidates: list[Target] = []
    for result in results:
        boxes = getattr(result, "boxes", None)
        if boxes is None:
            continue
        for index in range(len(boxes)):
            class_id = int(boxes.cls[index].item()) if boxes.cls is not None else 0
            if class_id != YOLO_CLASS_ID:
                continue

            x1, y1, x2, y2 = [int(value) for value in boxes.xyxy[index].tolist()]
            width, height = max(0, x2 - x1), max(0, y2 - y1)
            if width == 0 or height == 0:
                continue
            candidates.append(
                Target(
                    center=(x1 + width // 2, y1 + height // 2),
                    bbox=(x1, y1, width, height),
                    area=float(width * height),
                    score=float(boxes.conf[index].item()),
                    source="YOLO",
                )
            )
    return candidates


def find_targets(frame: np.ndarray, model: Any | None = None) -> list[Target]:
    """优先使用 YOLO 结果，否则使用 HSV 找色结果。"""

    scale = min(max(DETECT_SCALE, 0.25), 1.0)
    detection_frame = frame
    if scale != 1.0:
        detection_frame = cv2.resize(
            frame,
            dsize=None,
            fx=scale,
            fy=scale,
            interpolation=cv2.INTER_AREA,
        )

    if model is not None:
        targets = find_yolo_targets(detection_frame, model)
        if targets:
            return [_restore_target(target, scale) for target in targets]
    return [_restore_target(target, scale) for target in find_color_targets(detection_frame)]


def _restore_target(target: Target, scale: float) -> Target:
    """把缩放图像中的目标坐标还原到原始截图坐标。"""

    if scale == 1.0:
        return target
    x, y, width, height = target.bbox
    return Target(
        center=(round(target.center[0] / scale), round(target.center[1] / scale)),
        bbox=(
            round(x / scale),
            round(y / scale),
            round(width / scale),
            round(height / scale),
        ),
        area=target.area / (scale * scale),
        score=target.score,
        source=target.source,
    )


def choose_target(
    targets: list[Target], aim_center: tuple[int, int]
) -> Target | None:
    """优先选择距离当前准星最近的目标。"""

    if not targets:
        return None
    return min(
        targets,
        key=lambda target: (
            (target.center[0] - aim_center[0]) ** 2
            + (target.center[1] - aim_center[1]) ** 2,
            -target.score,
        ),
    )


def resolve_region(capture: Any) -> dict[str, int]:
    """把 ROI 配置转换为 mss 可以使用的区域字典。"""

    if ROI is None:
        monitor = capture.monitors[1]
        top = min(AUTO_CROP_TOP, int(monitor["height"]) // 4)
        bottom = min(AUTO_CROP_BOTTOM, int(monitor["height"]) // 4)
        return {
            "left": int(monitor["left"]),
            "top": int(monitor["top"]) + top,
            "width": int(monitor["width"]),
            "height": int(monitor["height"]) - top - bottom,
        }

    left, top, width, height = ROI
    if width <= 0 or height <= 0:
        raise ValueError("ROI 的宽度和高度必须大于零")
    return {"left": left, "top": top, "width": width, "height": height}


def capture_frame(capture: Any, region: dict[str, int]) -> np.ndarray:
    """截取一帧 mss BGRA 图像，避免不必要的颜色复制。"""

    return np.asarray(capture.grab(region), dtype=np.uint8)


def key_down(vk_code: int) -> bool:
    """读取 Windows 全局按键状态。"""

    return os.name == "nt" and bool(ctypes.windll.user32.GetAsyncKeyState(vk_code) & 0x8000)


def resolve_aim_center(capture: Any, region: dict[str, int]) -> tuple[int, int]:
    """计算真实屏幕中心在当前截图区域中的坐标。"""

    if AIM_CENTER is not None:
        return AIM_CENTER
    if ROI is None:
        monitor = capture.monitors[1]
        screen_center = (
            int(monitor["left"]) + int(monitor["width"]) // 2,
            int(monitor["top"]) + int(monitor["height"]) // 2,
        )
        return (
            screen_center[0] - region["left"],
            screen_center[1] - region["top"],
        )
    return region["width"] // 2, region["height"] // 2


def move_mouse_relative(dx: int, dy: int) -> None:
    """向当前游戏窗口发送相对鼠标移动。"""

    if os.name != "nt":
        raise RuntimeError("鼠标控制目前只支持 Windows")
    ctypes.windll.user32.mouse_event(MOUSEEVENTF_MOVE, int(dx), int(dy), 0, 0)


def left_click() -> None:
    """发送一次鼠标左键点击。"""

    if os.name != "nt":
        raise RuntimeError("鼠标控制目前只支持 Windows")
    user32 = ctypes.windll.user32
    user32.mouse_event(MOUSEEVENTF_LEFTDOWN, 0, 0, 0, 0)
    user32.mouse_event(MOUSEEVENTF_LEFTUP, 0, 0, 0, 0)


def scaled_mouse_delta(
    target_center: tuple[int, int], aim_center: tuple[int, int]
) -> tuple[int, int]:
    """把屏幕偏移量转换为不会被舍入成零的相对鼠标增量。"""

    raw_dx = target_center[0] - aim_center[0]
    raw_dy = target_center[1] - aim_center[1]
    dx = int(round(raw_dx * MOUSE_GAIN))
    dy = int(round(raw_dy * MOUSE_GAIN))
    if raw_dx and dx == 0:
        dx = 1 if raw_dx > 0 else -1
    if raw_dy and dy == 0:
        dy = 1 if raw_dy > 0 else -1
    return dx, dy


def draw_debug(
    frame: np.ndarray,
    targets: list[Target],
    selected: Target | None,
    armed: bool,
    fps: float,
) -> np.ndarray:
    """绘制可选的小尺寸调试预览。"""

    view = (
        cv2.cvtColor(frame, cv2.COLOR_BGRA2BGR)
        if frame.shape[2] == 4
        else frame.copy()
    )
    for target in targets:
        x, y, width, height = target.bbox
        is_selected = target == selected
        color = (0, 255, 0) if is_selected else (255, 180, 0)
        thickness = 2 if is_selected else 1
        cv2.rectangle(view, (x, y), (x + width, y + height), color, thickness)
        cv2.circle(view, target.center, 4, (255, 0, 255), -1)

    status = "已开启" if armed else "安全模式"
    cv2.putText(
        view,
        f"{status} | 目标数={len(targets)} | FPS={fps:.0f} | F8切换 | F9停止",
        (12, 28),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.7,
        (0, 0, 255) if armed else (0, 255, 0),
        2,
    )

    height, width = view.shape[:2]
    scale = min(DEBUG_SIZE[0] / width, DEBUG_SIZE[1] / height, 1.0)
    if scale < 1.0:
        view = cv2.resize(view, (int(width * scale), int(height * scale)))
    return view


def run() -> int:
    """持续检测，直到按下 Q、Esc 或 F9。"""

    if os.name != "nt":
        print("本项目需要 Windows 才能使用 F8、F9 和鼠标控制。")
        return 1

    armed = START_ARMED
    can_click = True
    last_clicked_center: tuple[int, int] | None = None
    last_click_time = 0.0
    previous_f8 = False
    previous_time = time.perf_counter()
    fps = 0.0

    try:
        with mss.MSS() as capture:
            region = resolve_region(capture)
            aim_center = resolve_aim_center(capture, region)
            model = load_yolo_model()
            print(f"截图区域：{region}")
            print(f"准星中心：{aim_center}")
            print(f"检测缩放/FPS：{DETECT_SCALE:.2f}/{MAX_DETECTION_FPS}")
            print(f"检测方式：{'YOLO，失败时回退 HSV' if model else 'HSV 找色'}")
            print(f"自动点击：{'开启' if armed else '关闭'} | F8 切换 | F9 停止")

            if SHOW_DEBUG:
                cv2.namedWindow(WINDOW_NAME, cv2.WINDOW_NORMAL | cv2.WINDOW_KEEPRATIO)
                cv2.resizeWindow(WINDOW_NAME, *DEBUG_SIZE)

            while True:
                loop_start = time.perf_counter()
                if key_down(F9_VK):
                    break

                f8_now = key_down(F8_VK)
                if f8_now and not previous_f8:
                    armed = not armed
                    print(f"自动点击：{'开启' if armed else '关闭'}")
                previous_f8 = f8_now

                frame = capture_frame(capture, region)
                targets = find_targets(frame, model)
                selected = choose_target(targets, aim_center)

                if not targets:
                    can_click = True
                    last_clicked_center = None
                elif not can_click and last_clicked_center is not None:
                    moved_to_another_target = min(
                        (
                            (target.center[0] - last_clicked_center[0]) ** 2
                            + (target.center[1] - last_clicked_center[1]) ** 2
                        )
                        for target in targets
                    ) > REARM_DISTANCE**2
                    cooldown_finished = time.perf_counter() - last_click_time > CLICK_DELAY
                    if moved_to_another_target and cooldown_finished:
                        can_click = True
                        last_clicked_center = None

                if armed and can_click and selected is not None:
                    dx_raw = selected.center[0] - aim_center[0]
                    dy_raw = selected.center[1] - aim_center[1]
                    if max(abs(dx_raw), abs(dy_raw)) > DEADZONE:
                        dx, dy = scaled_mouse_delta(selected.center, aim_center)
                        move_mouse_relative(dx, dy)
                    else:
                        left_click()
                        can_click = False
                        last_clicked_center = selected.center
                        last_click_time = time.perf_counter()
                        print(f"点击目标：{selected.center}，当前候选数：{len(targets)}")
                        time.sleep(CLICK_DELAY)

                now = time.perf_counter()
                frame_time = now - previous_time
                previous_time = now
                instant_fps = 1.0 / frame_time if frame_time > 0 else 0.0
                fps = instant_fps if fps == 0 else fps * 0.9 + instant_fps * 0.1

                if SHOW_DEBUG:
                    cv2.imshow(
                        WINDOW_NAME,
                        draw_debug(frame, targets, selected, armed, fps),
                    )
                    key = cv2.waitKey(1) & 0xFF
                    if key in (ord("q"), 27):
                        break
                else:
                    time.sleep(0.001)

                frame_budget = 1.0 / MAX_DETECTION_FPS
                remaining = frame_budget - (time.perf_counter() - loop_start)
                if remaining > 0:
                    time.sleep(remaining)
    except KeyboardInterrupt:
        print("已停止。")
    except Exception as exc:
        print(f"程序错误：{exc}")
        return 1
    finally:
        cv2.destroyAllWindows()

    return 0


if __name__ == "__main__":
    raise SystemExit(run())

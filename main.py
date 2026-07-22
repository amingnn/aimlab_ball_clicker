"""Aim Lab 青色目标检测器。

默认流程是屏幕截取加 HSV 找色。Aim Lab 属于第一人称视角，命中目标需要
根据准星与目标的相对位置移动鼠标后再点击，不能只把 Windows 鼠标光标
直接放到目标坐标上。
"""

from __future__ import annotations

import ctypes
import math
import sys
import time
from dataclasses import dataclass
from functools import wraps
from pathlib import Path
from typing import Any

import cv2
import mss
import numpy as np
from loguru import logger

import config


# 运行保护常量：不改动 config.py 中用户已有的调参。
MAX_MOUSE_STEP = 120
TARGET_LOCK_DISTANCE = 180


@dataclass(frozen=True, slots=True)
class Target:
    """保存目标在截图区域中的坐标和筛选信息。"""

    center: tuple[int, int]
    bbox: tuple[int, int, int, int]
    area: float
    score: float
    source: str


_DEBUG_TIMINGS: dict[str, float] = {}


def setup_logging() -> None:
    """配置终端和项目日志文件两个 Loguru 输出目标。"""

    log_directory = Path(__file__).resolve().parent / config.LOG_DIRECTORY
    log_directory.mkdir(parents=True, exist_ok=True)
    log_file = log_directory / config.LOG_FILENAME
    log_format = (
        "<green>{time:YYYY-MM-DD HH:mm:ss.SSS}</green> | "
        "<level>{level: <8}</level> | {message}"
    )

    logger.remove()
    logger.add(sys.stderr, level=config.LOG_LEVEL, format=log_format, colorize=True)
    logger.add(
        log_file,
        level=config.LOG_LEVEL,
        format="{time:YYYY-MM-DD HH:mm:ss.SSS} | {level: <8} | {message}",
        rotation=config.LOG_ROTATION,
        retention=config.LOG_RETENTION,
        encoding="utf-8",
    )
    logger.info("日志文件：{}", log_file)


def log_debug_timings(loop_ms: float) -> None:
    """按 DEBUG 级别汇总输出函数和主循环最近耗时，单位为毫秒。"""

    if not config.DEBUG_TIMING:
        return
    details = " | ".join(
        f"{name}={duration:.2f} ms"
        for name, duration in sorted(_DEBUG_TIMINGS.items())
    )
    logger.debug("函数耗时：{} | loop={:.2f} ms", details, loop_ms)


def debug_timed(function):
    """记录函数最近一次耗时，供调试画面的毫秒面板使用。"""

    @wraps(function)
    def timed_function(*args, **kwargs):
        if not config.DEBUG_TIMING:
            return function(*args, **kwargs)
        started = time.perf_counter()
        try:
            return function(*args, **kwargs)
        finally:
            _DEBUG_TIMINGS[function.__name__] = (
                time.perf_counter() - started
            ) * 1000

    return timed_function


@debug_timed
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
        np.array(config.HSV_LOW, dtype=np.uint8),
        np.array(config.HSV_HIGH, dtype=np.uint8),
    )
    kernel = np.ones(
        (config.MORPH_KERNEL_SIZE, config.MORPH_KERNEL_SIZE), dtype=np.uint8
    )
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)
    return cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)


@debug_timed
def find_color_targets(frame: np.ndarray) -> list[Target]:
    """在图像中找出所有符合条件的圆形颜色候选目标。"""

    candidates: list[Target] = []
    contours, _ = cv2.findContours(
        color_mask(frame), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
    )
    for contour in contours:
        area = float(cv2.contourArea(contour))
        if not config.MIN_AREA <= area <= config.MAX_AREA:
            continue

        perimeter = float(cv2.arcLength(contour, True))
        if perimeter == 0:
            continue
        circularity = 4.0 * np.pi * area / (perimeter * perimeter)
        if circularity < config.MIN_CIRCULARITY:
            continue

        x, y, width, height = cv2.boundingRect(contour)
        aspect_ratio = width / height if height else 0.0
        if not config.MIN_ASPECT_RATIO <= aspect_ratio <= config.MAX_ASPECT_RATIO:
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


@debug_timed
def find_color_target(frame: np.ndarray) -> Target | None:
    """返回面积和圆形度综合评分最高的颜色目标。"""

    return max(find_color_targets(frame), key=lambda target: target.score, default=None)


@debug_timed
def find_targets(frame: np.ndarray) -> list[Target]:
    """缩放图像后使用 HSV 找出所有目标，并还原目标坐标。"""

    scale = min(max(config.DETECT_SCALE, 0.25), 1.0)
    detection_frame = frame
    if scale != 1.0:
        detection_frame = cv2.resize(
            frame,
            dsize=None,
            fx=scale,
            fy=scale,
            interpolation=cv2.INTER_AREA,
        )
    return [_restore_target(target, scale) for target in find_color_targets(detection_frame)]


@debug_timed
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

@debug_timed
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


@debug_timed
def choose_locked_target(
    targets: list[Target],
    aim_center: tuple[int, int],
    locked_center: tuple[int, int] | None,
) -> Target | None:
    """优先保持当前目标，避免多个目标接近时来回切换。"""

    if locked_center is not None and targets:
        locked_target = min(
            targets,
            key=lambda target: (
                (target.center[0] - locked_center[0]) ** 2
                + (target.center[1] - locked_center[1]) ** 2
            ),
        )
        locked_distance = math.hypot(
            locked_target.center[0] - locked_center[0],
            locked_target.center[1] - locked_center[1],
        )
        if locked_distance <= TARGET_LOCK_DISTANCE:
            return locked_target
    return choose_target(targets, aim_center)


@debug_timed
def resolve_region(capture: Any) -> dict[str, int]:
    """把 ROI 配置转换为 mss 可以使用的区域字典。"""

    if config.ROI is None:
        monitor = selected_monitor(capture)
        return {
            "left": int(monitor["left"]),
            "top": int(monitor["top"]),
            "width": int(monitor["width"]),
            "height": int(monitor["height"]),
        }

    left, top, width, height = config.ROI
    if width <= 0 or height <= 0:
        raise ValueError("ROI 的宽度和高度必须大于零")
    return {"left": left, "top": top, "width": width, "height": height}


@debug_timed
def selected_monitor(capture: Any) -> dict[str, int]:
    """返回配置的物理显示器，并给出清晰的索引错误提示。"""

    monitor_count = len(capture.monitors) - 1
    if not 1 <= config.MONITOR_INDEX <= monitor_count:
        raise ValueError(
            f"MONITOR_INDEX={config.MONITOR_INDEX} 无效，可用物理显示器索引为 1 到 {monitor_count}"
        )
    return capture.monitors[config.MONITOR_INDEX]


@debug_timed
def capture_frame(capture: Any, region: dict[str, int]) -> np.ndarray:
    """截取一帧 mss BGRA 图像，避免不必要的颜色复制。"""

    return np.asarray(capture.grab(region), dtype=np.uint8)


@debug_timed
def key_down(vk_code: int) -> bool:
    """读取 Windows 全局按键状态。"""

    return bool(ctypes.windll.user32.GetAsyncKeyState(vk_code) & 0x8000)


@debug_timed
def resolve_aim_center(capture: Any, region: dict[str, int]) -> tuple[int, int]:
    """计算真实屏幕中心在当前截图区域中的坐标。"""

    if config.AIM_CENTER is not None:
        return config.AIM_CENTER
    monitor = selected_monitor(capture)
    screen_center = (
        int(monitor["left"]) + int(monitor["width"]) // 2,
        int(monitor["top"]) + int(monitor["height"]) // 2,
    )
    return (
        screen_center[0] - region["left"],
        screen_center[1] - region["top"],
    )


@debug_timed
def move_mouse_relative(dx: int, dy: int) -> None:
    """向当前游戏窗口发送相对鼠标移动。"""

    ctypes.windll.user32.mouse_event(config.MOUSEEVENTF_MOVE, int(dx), int(dy), 0, 0)


@debug_timed
def left_click() -> None:
    """发送一次鼠标左键点击。"""

    user32 = ctypes.windll.user32
    user32.mouse_event(config.MOUSEEVENTF_LEFTDOWN, 0, 0, 0, 0)
    user32.mouse_event(config.MOUSEEVENTF_LEFTUP, 0, 0, 0, 0)


@debug_timed
def scaled_mouse_delta(
    target_center: tuple[int, int], aim_center: tuple[int, int]
) -> tuple[int, int]:
    """把屏幕偏移量转换为不会被舍入成零的相对鼠标增量。"""

    raw_dx = target_center[0] - aim_center[0]
    raw_dy = target_center[1] - aim_center[1]
    dx = int(round(raw_dx * config.MOUSE_GAIN))
    dy = int(round(raw_dy * config.MOUSE_GAIN))
    if raw_dx and dx == 0:
        dx = 1 if raw_dx > 0 else -1
    if raw_dy and dy == 0:
        dy = 1 if raw_dy > 0 else -1
    step_length = math.hypot(dx, dy)
    if step_length > MAX_MOUSE_STEP:
        scale = MAX_MOUSE_STEP / step_length
        dx = int(dx * scale)
        dy = int(dy * scale)
    return dx, dy


@debug_timed
def draw_debug(
    frame: np.ndarray,
    targets: list[Target],
    selected: Target | None,
    armed: bool,
    fps: float,
    region: dict[str, int],
) -> np.ndarray:
    """绘制调试预览、ROI 边框和函数耗时面板。"""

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

    # OpenCV 自带字体不支持中文，因此调试叠字使用 ASCII，避免显示方框乱码。
    status = "ARMED" if armed else "SAFE"
    height, width = view.shape[:2]
    cv2.rectangle(view, (0, 0), (width - 1, height - 1), (255, 255, 0), 2)
    cv2.putText(
        view,
        f"{status} | targets={len(targets)} | FPS={fps:.0f} | F8 toggle | F9/Q/ESC stop",
        (12, 28),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.7,
        (0, 0, 255) if armed else (0, 255, 0),
        2,
    )

    cv2.putText(
        view,
        f"ROI x={region['left']} y={region['top']} w={region['width']} h={region['height']}",
        (12, 54),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.55,
        (255, 255, 0),
        1,
    )

    if config.DEBUG_TIMING:
        timing_lines = [
            f"{name}: {duration:.2f} ms"
            for name, duration in sorted(_DEBUG_TIMINGS.items())
        ]
        panel_bottom = min(height - 1, 66 + 16 * len(timing_lines))
        panel_width = min(width - 1, 430)
        panel = view.copy()
        cv2.rectangle(panel, (0, 62), (panel_width, panel_bottom), (0, 0, 0), -1)
        cv2.addWeighted(panel, 0.60, view, 0.40, 0, view)
        for index, line in enumerate(timing_lines):
            cv2.putText(
                view,
                line,
                (12, 80 + index * 16),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.42,
                (220, 220, 220),
                1,
            )

    if config.DEBUG_SIZE is not None:
        scale = min(config.DEBUG_SIZE[0] / width, config.DEBUG_SIZE[1] / height, 1.0)
        if scale < 1.0:
            view = cv2.resize(
                view,
                (int(width * scale), int(height * scale)),
                interpolation=cv2.INTER_AREA,
            )
    return view


@debug_timed
def open_debug_window(capture: Any, region: dict[str, int]) -> None:
    """创建并定位调试窗口，避免多屏时窗口跑到不可见区域。"""

    position = (region["left"] + 20, region["top"] + 20)
    monitor_count = len(capture.monitors) - 1
    debug_monitor_index = config.DEBUG_MONITOR_INDEX
    if debug_monitor_index is None and monitor_count > 1:
        debug_monitor_index = next(
            (
                index
                for index in range(1, monitor_count + 1)
                if index != config.MONITOR_INDEX
            ),
            None,
        )
    if debug_monitor_index is not None:
        if not 1 <= debug_monitor_index <= monitor_count:
            raise ValueError(
                f"DEBUG_MONITOR_INDEX={debug_monitor_index} 无效，可用显示器索引为 1 到 {monitor_count}"
            )
        debug_monitor = capture.monitors[debug_monitor_index]
        position = (
            int(debug_monitor["left"]) + 20,
            int(debug_monitor["top"]) + 20,
        )

    cv2.namedWindow(
        config.WINDOW_NAME,
        cv2.WINDOW_NORMAL | cv2.WINDOW_KEEPRATIO,
    )
    if config.DEBUG_SIZE is not None:
        cv2.resizeWindow(config.WINDOW_NAME, *config.DEBUG_SIZE)
    cv2.moveWindow(config.WINDOW_NAME, *position)


@debug_timed
def debug_window_closed() -> bool:
    """判断用户是否点击了调试窗口的关闭按钮。"""

    try:
        return cv2.getWindowProperty(config.WINDOW_NAME, cv2.WND_PROP_VISIBLE) < 1
    except cv2.error:
        return True


@debug_timed
def run() -> int:
    """持续检测，直到按下 Q、Esc 或 F9。"""

    setup_logging()
    armed = config.START_ARMED
    can_click = True
    last_clicked_center: tuple[int, int] | None = None
    locked_target_center: tuple[int, int] | None = None
    last_click_time = 0.0
    previous_f8 = False
    previous_time = time.perf_counter()
    previous_timing_log = 0.0
    fps = 0.0

    try:
        with mss.MSS() as capture:
            region = resolve_region(capture)
            aim_center = resolve_aim_center(capture, region)
            logger.info("截图区域：{}", region)
            logger.info(
                "显示器索引：{}",
                config.MONITOR_INDEX if config.ROI is None else "ROI",
            )
            logger.info("准星中心：{}", aim_center)
            logger.info(
                "检测缩放/FPS：{:.2f}/{}",
                config.DETECT_SCALE,
                config.MAX_DETECTION_FPS,
            )
            logger.info("检测方式：HSV 找色")
            logger.info(
                "自动点击：{} | F8 切换 | F9 停止",
                "开启" if armed else "关闭",
            )

            if config.SHOW_DEBUG:
                open_debug_window(capture, region)

            while True:
                loop_start = time.perf_counter()
                if (
                    key_down(config.F9_VK)
                    or key_down(config.Q_VK)
                    or key_down(config.ESC_VK)
                ):
                    break

                f8_now = key_down(config.F8_VK)
                if f8_now and not previous_f8:
                    armed = not armed
                    logger.info("自动点击：{}", "开启" if armed else "关闭")
                previous_f8 = f8_now

                frame = capture_frame(capture, region)
                targets = find_targets(frame)
                selected = choose_locked_target(
                    targets,
                    aim_center,
                    locked_target_center,
                )
                if selected is None:
                    locked_target_center = None
                else:
                    locked_target_center = selected.center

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
                        ) > config.REARM_DISTANCE**2
                    cooldown_finished = (
                        time.perf_counter() - last_click_time > config.CLICK_DELAY
                    )
                    if moved_to_another_target and cooldown_finished:
                        can_click = True
                        last_clicked_center = None

                if armed and can_click and selected is not None:
                    dx_raw = selected.center[0] - aim_center[0]
                    dy_raw = selected.center[1] - aim_center[1]
                    if max(abs(dx_raw), abs(dy_raw)) > config.DEADZONE:
                        dx, dy = scaled_mouse_delta(selected.center, aim_center)
                        move_mouse_relative(dx, dy)
                    else:
                        left_click()
                        can_click = False
                        last_clicked_center = selected.center
                        last_click_time = time.perf_counter()
                        logger.info(
                            "点击目标：{}，当前候选数：{}",
                            selected.center,
                            len(targets),
                        )
                        time.sleep(config.CLICK_DELAY)

                now = time.perf_counter()
                frame_time = now - previous_time
                previous_time = now
                instant_fps = 1.0 / frame_time if frame_time > 0 else 0.0
                fps = instant_fps if fps == 0 else fps * 0.9 + instant_fps * 0.1

                if config.SHOW_DEBUG:
                    cv2.imshow(
                        config.WINDOW_NAME,
                        draw_debug(frame, targets, selected, armed, fps, region),
                    )
                    key = cv2.waitKey(1) & 0xFF
                    if key in (ord("q"), 27):
                        break
                    if debug_window_closed():
                        break
                else:
                    time.sleep(0.001)

                timing_now = time.perf_counter()
                if timing_now - previous_timing_log >= config.LOG_DEBUG_INTERVAL:
                    log_debug_timings((timing_now - loop_start) * 1000)
                    previous_timing_log = timing_now

                frame_budget = 1.0 / config.MAX_DETECTION_FPS
                remaining = frame_budget - (time.perf_counter() - loop_start)
                if remaining > 0:
                    time.sleep(remaining)
    except KeyboardInterrupt:
        logger.info("已停止。")
    except Exception:
        logger.exception("程序错误")
        return 1
    finally:
        cv2.destroyAllWindows()

    return 0


if __name__ == "__main__":
    raise SystemExit(run())

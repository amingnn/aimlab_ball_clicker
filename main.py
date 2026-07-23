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
from ctypes import wintypes

import cv2
import numpy as np
from loguru import logger
import yaml


CONFIG_FILE = Path(__file__).resolve().with_name("config.yaml")
MOUSEEVENTF_MOVE = 0x0001
MOUSEEVENTF_LEFTDOWN = 0x0002
MOUSEEVENTF_LEFTUP = 0x0004
INPUT_MOUSE = 0
F8_VK = 0x77
F9_VK = 0x78
Q_VK = 0x51
ESC_VK = 0x1B
WINDOW_NAME = "AimLab Debug"
CLICK_LOG_INTERVAL = 0.25
LOG_DEBUG_INTERVAL = 1.0
MIN_CLICK_INTERVAL = 0.03


class Config(dict[str, Any]):
    """Attribute-style access to the single YAML configuration object."""

    def __getattr__(self, name: str) -> Any:
        try:
            return self[name]
        except KeyError as error:
            raise AttributeError(name) from error


CONFIG_DEFAULTS: dict[str, Any] = {
    "ROI": [300, 100, 1320, 980],
    "DXCAM_OUTPUT_INDEX": 0,
    "AIM_CENTER": None,
    "DETECT_SCALE": 0.25,
    "DETECT_INTERPOLATION": "nearest",
    "FALLBACK_FULL_RESOLUTION": True,
    "MAX_DETECTION_FPS": 40,
    "HSV_LOW": [78, 201, 169],
    "HSV_HIGH": [105, 240, 255],
    "MIN_AREA": 80,
    "MAX_AREA": 100_000,
    "MIN_CIRCULARITY": 0.55,
    "MIN_ASPECT_RATIO": 0.65,
    "MAX_ASPECT_RATIO": 1.35,
    "MORPH_KERNEL_SIZE": 3,
    "CLICK_ENABLED": True,
    "MOUSE_GAIN": 1.3,
    "DEADZONE": 20,
    "CLICK_DELAY": 0.0,
    "CLICK_HOLD_TIME": 0.005,
    "REARM_DISTANCE": 35,
    "MAX_MOUSE_STEP": 80,
    "TARGET_LOCK_DISTANCE": 150,
    "MIN_TARGET_SHIFT_AFTER_MOVE": 8,
    "FAST_MOVE_REFRESH_PIXELS": 1,
    "MAX_SAME_FRAME_MOVE_RETRIES": 1,
    "SAME_TARGET_MOVE_INTERVAL": 0.025,
    "MAX_CLICK_RETRIES": 2,
    "EMPTY_TARGET_STOP_SECONDS": 2.0,
    "AUTO_STOP_SECONDS": 75.0,
    "START_ARMED": False,
    "SHOW_DEBUG": True,
    "DEBUG_SIZE": None,
    "DEBUG_TIMING": True,
    "LOG_LEVEL": "DEBUG",
}


def load_config() -> Config:
    """Load the only project configuration file and reject unknown fields."""

    try:
        with CONFIG_FILE.open("r", encoding="utf-8") as config_file:
            values = yaml.safe_load(config_file) or {}
    except FileNotFoundError as error:
        raise RuntimeError(f"缺少配置文件：{CONFIG_FILE}") from error
    except yaml.YAMLError as error:
        raise RuntimeError(f"配置文件 YAML 格式错误：{error}") from error
    if not isinstance(values, dict):
        raise ValueError("config.yaml 顶层必须是对象")
    unknown = set(values) - set(CONFIG_DEFAULTS)
    if unknown:
        raise ValueError(f"config.yaml 存在多余字段：{sorted(unknown)}")
    merged = {**CONFIG_DEFAULTS, **values}
    return Config(merged)


config = load_config()
_CONFIG_MTIME_NS = CONFIG_FILE.stat().st_mtime_ns


def reload_config() -> bool:
    """Reload YAML values; region and window changes still require a restart."""

    global config, _CONFIG_MTIME_NS
    try:
        mtime_ns = CONFIG_FILE.stat().st_mtime_ns
    except FileNotFoundError as error:
        raise RuntimeError(f"缺少配置文件：{CONFIG_FILE}") from error
    if mtime_ns == _CONFIG_MTIME_NS:
        return False
    next_config = load_config()
    if next_config == config:
        _CONFIG_MTIME_NS = mtime_ns
        return False
    config = next_config
    _CONFIG_MTIME_NS = mtime_ns
    return True


@dataclass(frozen=True, slots=True)
class Target:
    """保存目标在截图区域中的坐标和筛选信息。"""

    center: tuple[int, int]
    bbox: tuple[int, int, int, int]
    area: float
    score: float
    source: str


_DEBUG_TIMINGS: dict[str, float] = {}


class _MouseInput(ctypes.Structure):
    """保存 Windows SendInput 所需的鼠标输入结构。"""

    _fields_ = [
        ("dx", wintypes.LONG),
        ("dy", wintypes.LONG),
        ("mouseData", wintypes.DWORD),
        ("dwFlags", wintypes.DWORD),
        ("time", wintypes.DWORD),
        ("dwExtraInfo", ctypes.c_size_t),
    ]


class _Input(ctypes.Structure):
    """保存 Windows SendInput 的通用输入结构。"""

    _fields_ = [
        ("type", wintypes.DWORD),
        ("mi", _MouseInput),
    ]


def setup_logging() -> None:
    """配置终端和项目日志文件两个 Loguru 输出目标。"""

    log_directory = Path(__file__).resolve().parent / "log"
    log_directory.mkdir(parents=True, exist_ok=True)
    log_file = log_directory / "aimlab.log"
    log_format = (
        "<green>{time:YYYY-MM-DD HH:mm:ss.SSS}</green> | "
        "<level>{level: <8}</level> | {message}"
    )
    log_level = str(config.LOG_LEVEL).upper()
    valid_levels = {"TRACE", "DEBUG", "INFO", "SUCCESS", "WARNING", "ERROR", "CRITICAL"}
    if log_level not in valid_levels:
        raise ValueError(
            f"LOG_LEVEL 必须是 {sorted(valid_levels)} 之一，当前为 {config.LOG_LEVEL!r}"
        )

    logger.remove()
    logger.add(sys.stderr, level=log_level, format=log_format, colorize=True)
    logger.add(
        log_file,
        level=log_level,
        format="{time:YYYY-MM-DD HH:mm:ss.SSS} | {level: <8} | {message}",
        rotation="10 MB",
        retention="7 days",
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


class _DxcamCapture:
    """把 dxcam 包装为按渲染帧顺序提供图像的截图源。"""

    def __init__(self, camera: Any) -> None:
        self.camera = camera
        self.output_size = (int(camera.width), int(camera.height))
        self.frame_is_new = False
        self.last_ticks: Any = None
        self.last_frame: np.ndarray | None = None

    def get_latest_frame(self) -> np.ndarray:
        """等待下一张新帧，避免同一画面被重复用于鼠标移动。"""

        deadline = time.perf_counter() + 0.02
        while time.perf_counter() < deadline:
            frame = self.camera.get_latest_frame()
            ticks = self.camera.latest_frame_ticks
            if frame is not None and ticks != self.last_ticks:
                self.frame_is_new = True
                self.last_ticks = ticks
                self.last_frame = frame
                return frame
            time.sleep(0.0005)

        if self.last_frame is None:
            raise RuntimeError("dxcam 未能返回有效帧")
        self.frame_is_new = False
        return self.last_frame

    def stop(self) -> None:
        """停止 dxcam 后台捕获线程。"""

        self.camera.stop()


@debug_timed
def create_capture_source(
    region: dict[str, int],
    full_frame: bool = False,
) -> _DxcamCapture:
    """Create a dxcam source for the ROI or the full selected output."""

    try:
        import dxcam

        camera = dxcam.create(
            output_idx=config.DXCAM_OUTPUT_INDEX,
            output_color="BGRA",
        )
        capture_region = (
            (0, 0, camera.width, camera.height)
            if full_frame
            else (
                region["left"],
                region["top"],
                region["left"] + region["width"],
                region["top"] + region["height"],
            )
        )
        camera.start(
            target_fps=240,
            region=capture_region,
            video_mode=True,
        )
        deadline = time.perf_counter() + 1.0
        while time.perf_counter() < deadline:
            if camera.get_latest_frame() is not None:
                source = _DxcamCapture(camera)
                source.last_ticks = camera.latest_frame_ticks
                source.last_frame = camera.get_latest_frame()
                logger.info(
                    "截图后端：dxcam，输出编号：{}，范围：{}，按新帧同步",
                    config.DXCAM_OUTPUT_INDEX,
                    "全屏" if full_frame else "ROI",
                )
                return source
            time.sleep(0.001)
        raise RuntimeError("dxcam 启动后没有返回有效帧")
    except ImportError as error:
        raise RuntimeError("缺少 dxcam 依赖，请先安装项目依赖") from error


@debug_timed
def close_capture_source(source: Any) -> None:
    """Stop the dxcam capture source."""

    stop = getattr(source, "stop", None)
    if callable(stop):
        stop()


@debug_timed
def color_mask(frame: np.ndarray) -> np.ndarray:
    """根据配置的目标颜色创建并清理二值遮罩。"""

    if frame.ndim != 3 or frame.shape[2] not in (3, 4):
        raise ValueError("输入必须是 BGR 或 BGRA 图像")

    # dxcam returns BGRA; the first three channels are already BGR.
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

        x, y, width, height = cv2.boundingRect(contour)
        aspect_ratio = width / height if height else 0.0
        strict_shape = (
            circularity >= config.MIN_CIRCULARITY
            and config.MIN_ASPECT_RATIO <= aspect_ratio <= config.MAX_ASPECT_RATIO
        )
        if not strict_shape:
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
        interpolation = (
            cv2.INTER_NEAREST
            if config.DETECT_INTERPOLATION == "nearest"
            else cv2.INTER_AREA
        )
        detection_frame = cv2.resize(
            frame,
            dsize=None,
            fx=scale,
            fy=scale,
            interpolation=interpolation,
        )
    targets = find_color_targets(detection_frame)
    if (
        not targets
        and scale != 1.0
        and config.FALLBACK_FULL_RESOLUTION
    ):
        # 缩小图可能因插值或轮廓圆形度不足漏掉小球，仅在空结果时补一次原图检测。
        return find_color_targets(frame)
    return [_restore_target(target, scale) for target in targets]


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


def choose_locked_target(
    targets: list[Target],
    aim_center: tuple[int, int],
    locked_center: tuple[int, int] | None,
    allow_fallback: bool = True,
    lock_distance: float | None = None,
) -> Target | None:
    """优先保持当前目标，避免多个目标接近时来回切换。"""

    if locked_center is not None and targets:
        max_distance = (
            config.TARGET_LOCK_DISTANCE
            if lock_distance is None
            else lock_distance
        )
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
        if locked_distance <= max_distance:
            return locked_target
        if (
            not allow_fallback
            and math.hypot(
                locked_target.center[0] - aim_center[0],
                locked_target.center[1] - aim_center[1],
            )
            <= config.DEADZONE
        ):
            # 高速移动可能让目标一帧跨过锁定半径，但已经到达准星附近。
            return locked_target
        return None if not allow_fallback else choose_target(targets, aim_center)
    return choose_target(targets, aim_center)


def resolve_region() -> dict[str, int]:
    """Convert the absolute ROI to a dxcam region."""

    left, top, width, height = config.ROI
    if width <= 0 or height <= 0:
        raise ValueError("ROI 的宽度和高度必须大于零")
    return {"left": int(left), "top": int(top), "width": int(width), "height": int(height)}


@debug_timed
def capture_frame(capture: _DxcamCapture) -> np.ndarray:
    """Capture one BGRA frame from dxcam."""

    frame = capture.get_latest_frame()
    if frame is None:
        raise RuntimeError("dxcam 尚未返回首帧")
    return frame


@debug_timed
def crop_roi(frame: np.ndarray, region: dict[str, int]) -> np.ndarray:
    """Crop the configured ROI from a full-output frame."""

    left = region["left"]
    top = region["top"]
    right = left + region["width"]
    bottom = top + region["height"]
    frame_height, frame_width = frame.shape[:2]
    if left < 0 or top < 0 or right > frame_width or bottom > frame_height:
        raise ValueError(
            f"ROI {left, top, right, bottom} 超出当前输出范围 {frame_width}x{frame_height}"
        )
    roi = frame[top:bottom, left:right]
    if roi.shape[0] != region["height"] or roi.shape[1] != region["width"]:
        raise ValueError("ROI 裁剪结果尺寸不正确")
    return roi


def key_down(vk_code: int) -> bool:
    """读取 Windows 全局按键状态。"""

    return bool(ctypes.windll.user32.GetAsyncKeyState(vk_code) & 0x8000)


def resolve_aim_center(
    region: dict[str, int],
    output_size: tuple[int, int] | None = None,
) -> tuple[int, int]:
    """Resolve the crosshair center in local ROI coordinates."""

    if config.AIM_CENTER is not None:
        return tuple(config.AIM_CENTER)
    if output_size is not None:
        return (
            output_size[0] // 2 - region["left"],
            output_size[1] // 2 - region["top"],
        )
    return (region["width"] // 2, region["height"] // 2)


@debug_timed
def move_mouse_relative(dx: int, dy: int) -> None:
    """使用 SendInput 向当前游戏窗口发送一条相对鼠标移动。"""

    user32 = ctypes.windll.user32
    user32.SendInput.argtypes = (
        wintypes.UINT,
        ctypes.POINTER(_Input),
        ctypes.c_int,
    )
    user32.SendInput.restype = wintypes.UINT
    event = _Input(
        INPUT_MOUSE,
        _MouseInput(
            int(dx),
            int(dy),
            0,
            MOUSEEVENTF_MOVE,
            0,
            0,
        ),
    )
    sent = user32.SendInput(1, ctypes.byref(event), ctypes.sizeof(_Input))
    if sent != 1:
        raise ctypes.WinError()


@debug_timed
def left_click() -> None:
    """发送一次鼠标左键点击。"""

    user32 = ctypes.windll.user32
    user32.SendInput.argtypes = (
        wintypes.UINT,
        ctypes.POINTER(_Input),
        ctypes.c_int,
    )
    user32.SendInput.restype = wintypes.UINT
    down = _Input(
        INPUT_MOUSE,
        _MouseInput(0, 0, 0, MOUSEEVENTF_LEFTDOWN, 0, 0),
    )
    sent = user32.SendInput(1, ctypes.byref(down), ctypes.sizeof(_Input))
    if sent != 1:
        raise ctypes.WinError()
    if config.CLICK_HOLD_TIME > 0:
        time.sleep(config.CLICK_HOLD_TIME)
    up = _Input(
        INPUT_MOUSE,
        _MouseInput(0, 0, 0, MOUSEEVENTF_LEFTUP, 0, 0),
    )
    sent = user32.SendInput(1, ctypes.byref(up), ctypes.sizeof(_Input))
    if sent != 1:
        raise ctypes.WinError()


@debug_timed
def scaled_mouse_delta(target_center: tuple[int, int], aim_center: tuple[int, int]) -> tuple[int, int]:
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
    if step_length > config.MAX_MOUSE_STEP:
        scale = config.MAX_MOUSE_STEP / step_length
        dx = int(dx * scale)
        dy = int(dy * scale)
    return dx, dy


@debug_timed
def click_target(
    target_center: tuple[int, int],
    candidate_count: int,
    click_count: int,
    last_click_log_time: float,
) -> tuple[float, int, float]:
    """执行一次点击并更新点击统计，避免点击分支重复实现。"""

    left_click()
    clicked_at = time.perf_counter()
    click_count += 1
    if clicked_at - last_click_log_time >= CLICK_LOG_INTERVAL:
        logger.info(
            "点击目标：{}，候选数：{}，累计点击：{}",
            target_center,
            candidate_count,
            click_count,
        )
        last_click_log_time = clicked_at
    return clicked_at, click_count, last_click_log_time


@debug_timed
def visual_update_ready(
    previous_center: tuple[int, int] | None,
    selected: Target | None,
    waited_frames: int,
) -> bool:
    """判断鼠标移动后的目标画面是否已经更新，避免对旧截图重复拉枪。"""

    if previous_center is None or selected is None:
        return True
    shift = math.hypot(
        selected.center[0] - previous_center[0],
        selected.center[1] - previous_center[1],
    )
    return shift >= config.FAST_MOVE_REFRESH_PIXELS


@debug_timed
def move_target_is_fresh(
    current_center: tuple[int, int],
    previous_center: tuple[int, int] | None,
    last_move_time: float = -math.inf,
    move_retries: int = 0,
) -> bool:
    """判断目标是否可再次移动，限制同一画面的重复移动次数。"""

    if previous_center is None:
        return True
    shift = math.hypot(
        current_center[0] - previous_center[0],
        current_center[1] - previous_center[1],
    )
    if shift >= max(
        config.MIN_TARGET_SHIFT_AFTER_MOVE,
        config.FAST_MOVE_REFRESH_PIXELS,
    ):
        return True
    return (
        move_retries < config.MAX_SAME_FRAME_MOVE_RETRIES
        and time.perf_counter() - last_move_time
        >= config.SAME_TARGET_MOVE_INTERVAL
    )


@debug_timed
def draw_debug(
    frame: np.ndarray,
    targets: list[Target],
    selected: Target | None,
    armed: bool,
    fps: float,
    region: dict[str, int],
    full_output: bool = False,
    aim_center: tuple[int, int] | None = None,
) -> np.ndarray:
    """绘制调试预览、ROI 边框和函数耗时面板。"""

    view = (
        cv2.cvtColor(frame, cv2.COLOR_BGRA2BGR)
        if frame.shape[2] == 4
        else frame.copy()
    )
    offset_x = region["left"] if full_output else 0
    offset_y = region["top"] if full_output else 0
    for target in targets:
        x, y, width, height = target.bbox
        x += offset_x
        y += offset_y
        center = (
            target.center[0] + offset_x,
            target.center[1] + offset_y,
        )
        is_selected = target == selected
        color = (0, 255, 0) if is_selected else (255, 180, 0)
        thickness = 2 if is_selected else 1
        cv2.rectangle(view, (x, y), (x + width, y + height), color, thickness)
        cv2.circle(view, center, 4, (255, 0, 255), -1)

    # OpenCV 自带字体不支持中文，因此调试叠字使用 ASCII，避免显示方框乱码。
    status = "ARMED" if armed else "SAFE"
    height, width = view.shape[:2]
    cv2.rectangle(view, (0, 0), (width - 1, height - 1), (255, 255, 0), 2)
    if full_output:
        cv2.rectangle(
            view,
            (region["left"], region["top"]),
            (
                region["left"] + region["width"] - 1,
                region["top"] + region["height"] - 1,
            ),
            (0, 255, 255),
            3,
        )
    if aim_center is not None:
        aim_x = aim_center[0] + offset_x
        aim_y = aim_center[1] + offset_y
        cv2.drawMarker(
            view,
            (aim_x, aim_y),
            (0, 0, 255),
            cv2.MARKER_CROSS,
            24,
            2,
        )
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
def open_debug_window() -> None:
    """Create the native OpenCV debug window."""

    cv2.namedWindow(
        WINDOW_NAME,
        cv2.WINDOW_NORMAL | cv2.WINDOW_KEEPRATIO,
    )
    if config.DEBUG_SIZE is not None:
        cv2.resizeWindow(WINDOW_NAME, *config.DEBUG_SIZE)


def debug_window_closed() -> bool:
    """判断用户是否点击了调试窗口的关闭按钮。"""

    try:
        return cv2.getWindowProperty(WINDOW_NAME, cv2.WND_PROP_VISIBLE) < 1
    except cv2.error:
        return True


@debug_timed
def run() -> int:
    """持续检测，直到按下 Q、Esc 或 F9。"""

    setup_logging()
    armed = config.START_ARMED
    locked_target_center: tuple[int, int] | None = None
    last_click_time = -math.inf
    previous_f8 = False
    previous_time = time.perf_counter()
    previous_timing_log = 0.0
    fps = 0.0
    empty_target_since: float | None = None
    armed_since = time.perf_counter() if armed else None
    click_count = 0
    last_click_log_time = -math.inf
    can_click = True
    last_clicked_center: tuple[int, int] | None = None
    click_retry_count = 0
    last_move_target_center: tuple[int, int] | None = None
    last_move_time = -math.inf
    same_frame_move_retries = 0
    frame_source: _DxcamCapture | None = None
    exit_code = 0
    try:
        region = resolve_region()
        show_debug = bool(config.SHOW_DEBUG)
        frame_source = create_capture_source(region, full_frame=show_debug)
        aim_center = resolve_aim_center(region, frame_source.output_size)
        logger.info("截图区域：{}", region)
        logger.info("dxcam 输出编号：{}", config.DXCAM_OUTPUT_INDEX)
        logger.info("准星中心：{}", aim_center)
        logger.info(
            "检测缩放/FPS：{:.2f}/{}",
            config.DETECT_SCALE,
            config.MAX_DETECTION_FPS,
        )
        logger.info("检测方式：HSV 找色")
        logger.info(
            "鼠标点击：{}",
            "开启" if config.CLICK_ENABLED else "关闭（仅移动）",
        )
        logger.info(
            "自动点击：{} | F8 切换 | F9 停止",
            "开启" if armed else "关闭",
        )

        if show_debug:
            open_debug_window()

        while True:
                loop_start = time.perf_counter()
                if reload_config():
                    logger.info("已重新加载 config.yaml；ROI 和调试窗口等启动参数需重启生效。")
                if (
                    key_down(F9_VK)
                    or key_down(Q_VK)
                    or key_down(ESC_VK)
                ):
                    break

                f8_now = key_down(F8_VK)
                if f8_now and not previous_f8:
                    armed = not armed
                    armed_since = time.perf_counter() if armed else None
                    logger.info("自动点击：{}", "开启" if armed else "关闭")
                previous_f8 = f8_now

                if not config.CLICK_ENABLED:
                    can_click = True
                    last_clicked_center = None
                    click_retry_count = 0

                if frame_source is None:
                    raise RuntimeError("dxcam 截图源未初始化")
                frame = capture_frame(frame_source)
                if frame_source.frame_is_new:
                    same_frame_move_retries = 0
                detection_frame = crop_roi(frame, region) if show_debug else frame
                targets = find_targets(detection_frame)
                selection_now = time.perf_counter()
                click_interval = max(float(config.CLICK_DELAY), MIN_CLICK_INTERVAL)
                click_cooldown_active = (
                    not can_click
                    and last_click_time != -math.inf
                    and selection_now - last_click_time < click_interval
                )
                selected = choose_locked_target(
                    targets,
                    aim_center,
                    locked_target_center,
                    allow_fallback=locked_target_center is None,
                    lock_distance=(
                        config.TARGET_LOCK_DISTANCE
                        if can_click or click_cooldown_active
                        else config.REARM_DISTANCE
                    ),
                )
                if (
                    selected is None
                    and not can_click
                    and locked_target_center is not None
                    and not click_cooldown_active
                ):
                    # 点击后的旧目标已经消失，才允许开始寻找下一个目标。
                    locked_target_center = None
                    selected = choose_target(targets, aim_center)
                if (
                    click_cooldown_active
                    and selected is not None
                    and last_clicked_center is not None
                    and math.hypot(
                        selected.center[0] - last_clicked_center[0],
                        selected.center[1] - last_clicked_center[1],
                    )
                    > config.REARM_DISTANCE
                ):
                    selected = None
                if selected is not None:
                    locked_target_center = selected.center

                # 移动和点击前保持当前目标；点击后也保持锁定，直到旧目标消失。
                # 如果移动中目标暂时无法匹配，保持等待，避免跳到另一个目标。
                if not targets:
                    if not can_click:
                        locked_target_center = None
                    can_click = True
                    last_clicked_center = None
                    click_retry_count = 0
                    last_move_target_center = None
                    same_frame_move_retries = 0
                elif (
                    not can_click
                    and last_clicked_center is not None
                    and selected is not None
                ):
                    # 只比较当前锁定目标，避免画面中的旧球阻塞新球。
                    moved_to_another_target = math.hypot(
                        selected.center[0] - last_clicked_center[0],
                        selected.center[1] - last_clicked_center[1],
                    ) > config.REARM_DISTANCE
                    cooldown_finished = (
                        time.perf_counter() - last_click_time
                        >= click_interval
                    )
                    if moved_to_another_target and cooldown_finished:
                        can_click = True
                        last_clicked_center = None
                        click_retry_count = 0

                now = time.perf_counter()
                if targets:
                    empty_target_since = None
                elif empty_target_since is None:
                    empty_target_since = now
                elif (
                    armed
                    and now - empty_target_since >= config.EMPTY_TARGET_STOP_SECONDS
                ):
                    logger.info("连续无目标超过 {:.1f} 秒，退出检测。", config.EMPTY_TARGET_STOP_SECONDS)
                    break

                if (
                    armed
                    and armed_since is not None
                    and now - armed_since >= config.AUTO_STOP_SECONDS
                ):
                    logger.info("自动运行达到 {:.1f} 秒，退出检测。", config.AUTO_STOP_SECONDS)
                    break

                if (
                    armed
                    and selected is not None
                ):
                    dx_raw = selected.center[0] - aim_center[0]
                    dy_raw = selected.center[1] - aim_center[1]
                    distance = max(abs(dx_raw), abs(dy_raw))
                    can_retry_click = (
                        not can_click
                        and last_clicked_center is not None
                        and click_retry_count < config.MAX_CLICK_RETRIES
                        and time.perf_counter() - last_click_time >= click_interval
                    )
                    if (
                        can_click
                        and distance > config.DEADZONE
                        and move_target_is_fresh(
                            selected.center,
                            last_move_target_center,
                            last_move_time,
                            same_frame_move_retries,
                        )
                    ):
                        dx, dy = scaled_mouse_delta(selected.center, aim_center)
                        logger.debug(
                            "移动目标：target={} aim={} raw=({}, {}) move=({}, {})",
                            selected.center,
                            aim_center,
                            dx_raw,
                            dy_raw,
                            dx,
                            dy,
                        )
                        move_mouse_relative(dx, dy)
                        same_target = (
                            last_move_target_center is not None
                            and math.hypot(
                                selected.center[0] - last_move_target_center[0],
                                selected.center[1] - last_move_target_center[1],
                            )
                            < max(
                                config.MIN_TARGET_SHIFT_AFTER_MOVE,
                                config.FAST_MOVE_REFRESH_PIXELS,
                            )
                        )
                        same_frame_move_retries = (
                            same_frame_move_retries + 1 if same_target else 0
                        )
                        last_move_target_center = selected.center
                        last_move_time = time.perf_counter()
                    elif config.CLICK_ENABLED and distance <= config.DEADZONE and (
                        can_click or can_retry_click
                    ):
                        (
                            last_click_time,
                            click_count,
                            last_click_log_time,
                        ) = click_target(
                            selected.center,
                            len(targets),
                            click_count,
                            last_click_log_time,
                        )
                        if can_click:
                            can_click = False
                            last_clicked_center = selected.center
                            click_retry_count = 0
                            locked_target_center = selected.center
                        else:
                            click_retry_count += 1
                        time.sleep(click_interval)

                now = time.perf_counter()
                frame_time = now - previous_time
                previous_time = now
                instant_fps = 1.0 / frame_time if frame_time > 0 else 0.0
                fps = instant_fps if fps == 0 else fps * 0.9 + instant_fps * 0.1

                if show_debug:
                    debug_view = draw_debug(
                        frame,
                        targets,
                        selected,
                        armed,
                        fps,
                        region,
                        full_output=True,
                        aim_center=aim_center,
                    )
                    cv2.imshow(WINDOW_NAME, debug_view)
                    key = cv2.waitKey(1) & 0xFF
                    if key in (ord("q"), 27):
                        break
                    if debug_window_closed():
                        break
                else:
                    time.sleep(0.001)

                timing_now = time.perf_counter()
                if timing_now - previous_timing_log >= LOG_DEBUG_INTERVAL:
                    log_debug_timings((timing_now - loop_start) * 1000)
                    previous_timing_log = timing_now

                frame_budget = (
                    1.0 / config.MAX_DETECTION_FPS
                    if config.MAX_DETECTION_FPS > 0
                    else 0.0
                )
                remaining = frame_budget - (time.perf_counter() - loop_start)
                if remaining > 0:
                    time.sleep(remaining)
    except KeyboardInterrupt:
        logger.info("已停止。")
    except Exception:
        exit_code = 1
        logger.exception("程序错误")
    finally:
        close_capture_source(frame_source)
        cv2.destroyAllWindows()

    return exit_code


if __name__ == "__main__":
    raise SystemExit(run())

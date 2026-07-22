from __future__ import annotations

import cv2
import numpy as np
import config

from main import (
    find_color_target,
    choose_locked_target,
    resolve_aim_center,
    resolve_region,
    scaled_mouse_delta,
)
from main import Target


def cyan_circle_frame(
    *, width: int = 320, height: int = 240, center: tuple[int, int] = (160, 120)
) -> np.ndarray:
    """创建一张使用 RGB(25, 214, 194) 的 BGR 测试图片。"""

    frame = np.zeros((height, width, 3), dtype=np.uint8)
    cv2.circle(frame, center, 24, (194, 214, 25), -1)
    return frame


def test_find_color_target_returns_circle_center() -> None:
    target = find_color_target(cyan_circle_frame(center=(90, 70)))

    assert target is not None
    assert target.source == "HSV"
    assert abs(target.center[0] - 90) <= 1
    assert abs(target.center[1] - 70) <= 1


def test_find_color_target_ignores_non_matching_colors() -> None:
    frame = np.zeros((240, 320, 3), dtype=np.uint8)
    cv2.circle(frame, (160, 120), 24, (0, 0, 255), -1)

    assert find_color_target(frame) is None


def test_find_color_target_prefers_larger_valid_candidate() -> None:
    frame = cyan_circle_frame(center=(80, 120))
    cv2.circle(frame, (240, 120), 12, (194, 214, 25), -1)

    target = find_color_target(frame)

    assert target is not None
    assert abs(target.center[0] - 80) <= 1
    assert abs(target.center[1] - 120) <= 1


def test_scaled_mouse_delta_points_toward_target() -> None:
    dx, dy = scaled_mouse_delta((200, 80), (100, 120))

    assert dx > 0
    assert dy < 0


def test_scaled_mouse_delta_limits_large_move() -> None:
    dx, dy = scaled_mouse_delta((1000, 1000), (0, 0))

    assert (dx * dx + dy * dy) ** 0.5 <= config.MAX_MOUSE_STEP


def test_locked_target_does_not_switch_to_nearer_target() -> None:
    locked = Target((100, 100), (90, 90, 20, 20), 300, 300, "HSV")
    nearer_to_aim = Target((160, 100), (150, 90, 20, 20), 300, 300, "HSV")

    selected = choose_locked_target(
        [locked, nearer_to_aim],
        aim_center=(160, 100),
        locked_center=locked.center,
    )

    assert selected == locked


def test_full_monitor_region_keeps_real_screen_center(monkeypatch) -> None:
    class FakeCapture:
        monitors = [
            {},
            {"left": 0, "top": 0, "width": 1920, "height": 1080},
        ]

    region = {"left": 0, "top": 0, "width": 1920, "height": 1080}
    monkeypatch.setattr(config, "MONITOR_INDEX", 1)
    monkeypatch.setattr(config, "ROI", None)

    assert resolve_aim_center(FakeCapture(), region) == (960, 540)


def test_none_roi_captures_the_full_selected_monitor(monkeypatch) -> None:
    class FakeCapture:
        monitors = [
            {},
            {"left": -1920, "top": 20, "width": 1920, "height": 1080},
        ]

    monkeypatch.setattr(config, "MONITOR_INDEX", 1)
    monkeypatch.setattr(config, "ROI", None)

    assert resolve_region(FakeCapture()) == {
        "left": -1920,
        "top": 20,
        "width": 1920,
        "height": 1080,
    }


def test_asymmetric_roi_keeps_real_screen_center(monkeypatch) -> None:
    class FakeCapture:
        monitors = [
            {},
            {"left": 0, "top": 0, "width": 1920, "height": 1080},
        ]

    region = {"left": 300, "top": 100, "width": 1320, "height": 980}
    monkeypatch.setattr(config, "MONITOR_INDEX", 1)
    monkeypatch.setattr(config, "ROI", (300, 100, 1320, 980))

    assert resolve_aim_center(FakeCapture(), region) == (660, 440)


def test_second_monitor_uses_its_absolute_screen_coordinates(monkeypatch) -> None:
    class FakeCapture:
        monitors = [
            {"left": -1920, "top": 0, "width": 3840, "height": 1440},
            {"left": 0, "top": 0, "width": 1920, "height": 1080},
            {"left": 1920, "top": -100, "width": 2560, "height": 1440},
        ]

    monkeypatch.setattr(config, "MONITOR_INDEX", 2)
    monkeypatch.setattr(config, "ROI", None)

    assert resolve_region(FakeCapture()) == {
        "left": 1920,
        "top": -100,
        "width": 2560,
        "height": 1440,
    }


def test_invalid_monitor_index_has_actionable_error(monkeypatch) -> None:
    class FakeCapture:
        monitors = [{}, {"left": 0, "top": 0, "width": 1920, "height": 1080}]

    monkeypatch.setattr(config, "MONITOR_INDEX", 2)
    monkeypatch.setattr(config, "ROI", None)

    try:
        resolve_region(FakeCapture())
    except ValueError as exc:
        assert "MONITOR_INDEX=2" in str(exc)
    else:
        raise AssertionError("应当提示无效的显示器索引")

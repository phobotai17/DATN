"""Visual polygon zone editor helpers and color-coded overlay renderer."""
from __future__ import annotations

import json
from copy import deepcopy
from pathlib import Path

import cv2
import numpy as np

from src.traffic_analytics import camera_profile, validate_profile

ZONE_PRESET_NAMES = [
    "NEAR_ENTRY",
    "NEAR_EXIT",
    "FAR_ENTRY",
    "FAR_EXIT",
    "CORE",
    "LEFT_SIDE",
    "RIGHT_SIDE",
]

# Distinct BGR colors for OpenCV drawing (matching semantic intersection roles).
_FALLBACK_BGR = [
    (60, 220, 60),    # green
    (235, 160, 40),   # sky blue
    (55, 75, 240),    # red-orange
    (210, 60, 210),   # magenta
    (40, 185, 250),   # amber
    (220, 210, 40),   # cyan
    (120, 120, 255),  # coral
    (180, 240, 100),  # mint
]


def zone_color_bgr(name: str, index: int = 0) -> tuple[int, int, int]:
    upper = (name or "").upper()
    if "ENTRY" in upper or upper.endswith("_IN"):
        return (60, 220, 60)
    if "EXIT" in upper or upper.endswith("_OUT"):
        return (235, 160, 40)
    if "CORE" in upper or "INTERSECTION" in upper:
        return (55, 75, 240)
    if "LEFT" in upper:
        return (210, 60, 210)
    if "RIGHT" in upper:
        return (40, 185, 250)
    if "PARK" in upper or "CURB" in upper:
        return (0, 165, 255)
    return _FALLBACK_BGR[index % len(_FALLBACK_BGR)]


def _polygon_centroid(poly: np.ndarray) -> tuple[int, int]:
    pts = poly.astype(np.float32)
    m = cv2.moments(pts)
    if abs(m["m00"]) > 1e-5:
        return int(round(m["m10"] / m["m00"])), int(round(m["m01"] / m["m00"]))
    mean = pts.mean(axis=0)
    return int(round(float(mean[0]))), int(round(float(mean[1])))


def _draw_outlined_label(canvas: np.ndarray, text: str, center: tuple[int, int], color: tuple[int, int, int]):
    h, w = canvas.shape[:2]
    font = cv2.FONT_HERSHEY_SIMPLEX
    scale = max(0.5, min(1.0, w / 1280.0 * 0.72))
    thickness = max(1, int(round(scale * 2.4)))
    (tw, th), _ = cv2.getTextSize(text, font, scale, thickness)
    x = int(np.clip(center[0] - tw // 2, 6, max(6, w - tw - 6)))
    y = int(np.clip(center[1] + th // 2, th + 6, max(th + 6, h - 6)))
    cv2.putText(canvas, text, (x, y), font, scale, (10, 10, 10), thickness + 3, cv2.LINE_AA)
    cv2.putText(canvas, text, (x, y), font, scale, color, thickness, cv2.LINE_AA)


def _iter_profile_polygons(profile: dict) -> list[tuple[str, str, np.ndarray]]:
    """Return list of (kind, name, polygon_np) from any valid camera profile."""
    items: list[tuple[str, str, np.ndarray]] = []
    if not isinstance(profile, dict):
        return items
    if profile.get("intersection_polygon"):
        items.append(("intersection", "CORE", np.asarray(profile["intersection_polygon"], dtype=np.float32)))
    zones = profile.get("zones", {})
    if isinstance(zones, list):
        for z in zones:
            if isinstance(z, dict) and z.get("zone_id") and z.get("polygon"):
                items.append(("zones", str(z["zone_id"]), np.asarray(z["polygon"], dtype=np.float32)))
    elif isinstance(zones, dict):
        for name, poly in zones.items():
            items.append(("zones", str(name), np.asarray(poly, dtype=np.float32)))
    for kind in ("entry_gates", "exit_gates", "parking_zones"):
        mapping = profile.get(kind, {})
        if isinstance(mapping, dict):
            for name, poly in mapping.items():
                items.append((kind, str(name), np.asarray(poly, dtype=np.float32)))
    return items


def draw_zones_overlay(
    frame_bgr: np.ndarray,
    profile: dict | None,
    *,
    draft_points: list[list[int]] | None = None,
    draft_name: str = "",
    fill_alpha: float = 0.14,
) -> np.ndarray:
    """Render colored zone polygons with crisp centered labels (and optional draft vertices)."""
    canvas = frame_bgr.copy()
    h, w = canvas.shape[:2]
    line_thickness = max(2, int(round(min(w, h) / 420.0)))

    if profile:
        overlay = canvas.copy()
        raw_polys = _iter_profile_polygons(profile)
        seen_keys: set[tuple[str, bytes]] = set()
        polys = []
        for kind, name, poly in raw_polys:
            if poly.ndim != 2 or poly.shape[1] != 2 or len(poly) < 3:
                continue
            pts = np.round(poly).astype(np.int32)
            key = (name, pts.tobytes())
            if key in seen_keys:
                continue
            seen_keys.add(key)
            polys.append((kind, name, poly, pts))
        for idx, (kind, name, poly, pts) in enumerate(polys):
            color = zone_color_bgr(name, idx)
            cv2.fillPoly(overlay, [pts], color)
        if fill_alpha > 0 and polys:
            cv2.addWeighted(overlay, fill_alpha, canvas, 1.0 - fill_alpha, 0, canvas)
        for idx, (kind, name, poly, pts) in enumerate(polys):
            color = zone_color_bgr(name, idx)
            cv2.polylines(canvas, [pts], True, color, line_thickness, cv2.LINE_AA)
            label = name if kind in ("zones", "intersection") else f"{name}"
            _draw_outlined_label(canvas, label, _polygon_centroid(poly), color)

    if draft_points:
        draft_color = zone_color_bgr(draft_name, 0) if draft_name else (0, 255, 255)
        pts = np.asarray(draft_points, dtype=np.int32)
        if len(pts) >= 2:
            cv2.polylines(canvas, [pts], len(pts) >= 3, draft_color, line_thickness, cv2.LINE_AA)
        radius = max(4, line_thickness * 2 + 1)
        for i, (px, py) in enumerate(pts):
            cv2.circle(canvas, (int(px), int(py)), radius + 2, (10, 10, 10), -1, cv2.LINE_AA)
            cv2.circle(canvas, (int(px), int(py)), radius, draft_color, -1, cv2.LINE_AA)
            cv2.putText(
                canvas,
                str(i + 1),
                (int(px) + radius + 3, max(16, int(py) - 4)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.5,
                (255, 255, 255),
                2,
                cv2.LINE_AA,
            )
    return canvas


def grab_reference_frame(source) -> tuple[np.ndarray, int, int]:
    """Read the first frame from an image path, video path, webcam index, or stream URL."""
    if isinstance(source, (str, Path)):
        p = Path(source)
        if p.is_file() and p.suffix.lower() in {".jpg", ".jpeg", ".png", ".bmp", ".webp"}:
            img = cv2.imread(str(p))
            if img is None:
                raise ValueError("Không đọc được ảnh khung hình.")
            h, w = img.shape[:2]
            return img, w, h
    if isinstance(source, int):
        cap = cv2.VideoCapture(source)
    else:
        src_str = str(source)
        if src_str.startswith(("rtsp://", "rtsps://", "http://", "https://")):
            cap = cv2.VideoCapture(src_str, cv2.CAP_FFMPEG, [
                cv2.CAP_PROP_OPEN_TIMEOUT_MSEC, 5000,
                cv2.CAP_PROP_READ_TIMEOUT_MSEC, 5000,
            ])
        else:
            cap = cv2.VideoCapture(src_str)
    try:
        if not cap.isOpened():
            raise ValueError("Không mở được nguồn video để lấy khung hình.")
        ok, frame = cap.read()
        if not ok or frame is None:
            raise ValueError("Không đọc được khung hình đầu tiên từ nguồn video.")
        h, w = frame.shape[:2]
        return frame, w, h
    finally:
        cap.release()


def normalize_editable_profile(profile: dict | None, frame_size: tuple[int, int]) -> dict:
    """Ensure a profile dict has frame_size and a zones container ready for editing."""
    w, h = int(frame_size[0]), int(frame_size[1])
    if not profile:
        return {"frame_size": [w, h], "zones": {}}
    p = deepcopy(profile)
    p.setdefault("frame_size", [w, h])
    p.setdefault("zones", {})
    return p


def add_polygon_to_profile(
    profile: dict | None,
    frame_size: tuple[int, int],
    *,
    kind: str,
    name: str,
    points: list[list[int]],
) -> dict:
    """Insert or replace a polygon in the profile and validate when zones exist."""
    clean_name = (name or "").strip()
    if not clean_name:
        raise ValueError("Nhập tên vùng trước khi lưu (ví dụ: NEAR_ENTRY, CORE).")
    if len(points) < 3:
        raise ValueError("Mỗi vùng đa giác cần ít nhất 3 điểm.")
    if kind not in ("zones", "entry_gates", "exit_gates", "parking_zones"):
        raise ValueError(f"Loại vùng không hợp lệ: {kind}")

    w, h = int(frame_size[0]), int(frame_size[1])
    clamped = [[int(np.clip(round(x), 0, w - 1)), int(np.clip(round(y), 0, h - 1))] for x, y in points]
    if abs(cv2.contourArea(np.asarray(clamped, dtype=np.float32))) < 1:
        raise ValueError("Đa giác có diện tích quá nhỏ hoặc các điểm thẳng hàng.")

    updated = normalize_editable_profile(profile, (w, h))
    updated["frame_size"] = [w, h]

    if kind == "zones" and isinstance(updated.get("zones"), list):
        # Convert list-based profile zones to dict if user edits manually without entry_line metadata.
        zones_dict = {z["zone_id"]: z["polygon"] for z in updated["zones"] if isinstance(z, dict) and z.get("zone_id")}
        updated["zones"] = zones_dict
        updated.pop("schema_version", None)
        updated.pop("intersection_polygon", None)

    updated.setdefault(kind, {})
    updated[kind][clean_name] = clamped

    if updated.get("zones"):
        validate_profile(updated)
    return updated


def delete_polygon_from_profile(profile: dict | None, target: str) -> dict:
    """Remove a polygon identified by 'kind:name' (or plain name)."""
    if not profile or not target:
        return profile or {}
    updated = deepcopy(profile)
    if ":" in target:
        kind, name = target.split(":", 1)
    else:
        kind, name = "zones", target
    if kind == "zones" and isinstance(updated.get("zones"), list):
        updated["zones"] = [z for z in updated["zones"] if z.get("zone_id") != name]
    elif isinstance(updated.get(kind), dict):
        updated[kind].pop(name, None)
        if kind != "zones" and not updated[kind]:
            updated.pop(kind, None)
    return updated


def _convert_notebook_profile(data: dict) -> dict:
    """Convert Colab/notebook normalized-coordinate profile into pixel-coordinate TrafficAnalytics profile."""
    zones = data.get("zones")
    if not isinstance(zones, dict) or not zones or not all(isinstance(v, dict) and "polygon" in v for v in zones.values()):
        return data
    size = data.get("frame_size") or [640, 360]
    w, h = float(size[0]), float(size[1])
    if all(np.all((np.asarray(z["polygon"], float) >= 0) &
                  (np.asarray(z["polygon"], float) <= 1)) for z in zones.values()):
        converted = camera_profile(data, int(w), int(h))
        for role in ("entry", "exit"):
            gates = {k: converted["zones"][k] for k, z in zones.items() if z.get("role") == role}
            if gates:
                converted.setdefault(role + "_gates", gates)
        return converted
    px_zones, entry_gates, exit_gates, directions = {}, {}, {}, {}
    for name, spec in zones.items():
        raw_poly = spec["polygon"]
        is_norm = all(0.0 <= float(pt[0]) <= 1.0 and 0.0 <= float(pt[1]) <= 1.0 for pt in raw_poly)
        poly = [
            [
                int(np.clip(round(float(pt[0]) * w if is_norm else float(pt[0])), 0, int(w) - 1)),
                int(np.clip(round(float(pt[1]) * h if is_norm else float(pt[1])), 0, int(h) - 1)),
            ]
            for pt in raw_poly
        ]
        px_zones[name] = poly
        role = (spec.get("role") or "").lower()
        if role == "entry":
            entry_gates[name] = poly
        elif role == "exit":
            exit_gates[name] = poly
        if spec.get("vector") is not None:
            directions[name] = [float(spec["vector"][0]), float(spec["vector"][1])]
    converted = {"frame_size": [int(round(w)), int(round(h))], "zones": px_zones}
    if entry_gates:
        converted["entry_gates"] = entry_gates
    if exit_gates:
        converted["exit_gates"] = exit_gates
    if directions:
        converted["directions"] = directions
    return converted


def parse_profile_json(text: str) -> dict:
    """Parse and validate a camera profile JSON string (supports pixel and normalized Colab formats)."""
    raw = (text or "").strip().removeprefix("\ufeff").strip()
    if not raw:
        raise ValueError("Tệp JSON trống.")
    data = json.loads(raw)
    if isinstance(data, dict):
        data = _convert_notebook_profile(data)
    return validate_profile(data)


def summarize_profile_zones(profile: dict | None) -> tuple[list[list], list[str]]:
    """Return (table_rows, dropdown_choices) describing configured polygons."""
    rows: list[list] = []
    choices: list[str] = []
    if not profile:
        return rows, choices
    kind_labels = {
        "zones": "Vùng mật độ (zones)",
        "entry_gates": "Cổng vào (entry_gates)",
        "exit_gates": "Cổng ra (exit_gates)",
        "parking_zones": "Vùng đỗ lề (parking_zones)",
        "intersection": "Nút giao (intersection_polygon)",
    }
    for kind, name, poly in _iter_profile_polygons(profile):
        rows.append([name, kind_labels.get(kind, kind), int(len(poly))])
        if kind != "intersection":
            choices.append(f"{kind}:{name}")
    return rows, choices

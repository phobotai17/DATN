"""Local Gradio dashboard for the Person B traffic pipeline."""

import argparse
import asyncio
import json
import os
import tempfile
from pathlib import Path
from uuid import UUID, uuid4

import cv2
from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import StreamingResponse
import gradio as gr
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import uvicorn

from src.crossing_csv import CLASSES, DIRECTIONS, read_events
from src.flow_candles import flow_candles
from src.forecast_truth import read_count_labels
from src.gate_discovery import propose_gates
from src.realtime import RealtimeSession
from src.zone_editor import (
    ZONE_PRESET_NAMES,
    add_polygon_to_profile,
    delete_polygon_from_profile,
    draw_zones_overlay,
    grab_reference_frame,
    normalize_editable_profile,
    parse_profile_json,
    summarize_profile_zones,
)

ROOT = Path(__file__).resolve().parent
DEMO = ROOT / "data/goi_ban_giao_B/demo/clip_ngc.mp4"
MODELS_DIR = ROOT / "data/goi_ban_giao_B/models"
VIDEO_EXTENSIONS = {".mp4", ".mov", ".avi", ".mkv", ".webm"}
IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
UPLOAD, LOCAL, CAMERA, WEBCAM, DEMO_SOURCE = (
    "Tải video", "Video trên máy", "Camera RTSP/HTTP", "Webcam", "Video demo"
)
ZONE_KIND_CHOICES = [
    ("Vùng mật độ (zones)", "zones"),
    ("Cổng vào (entry_gates)", "entry_gates"),
    ("Cổng ra (exit_gates)", "exit_gates"),
    ("Vùng đỗ lề (parking_zones)", "parking_zones"),
]
ALERT_LABELS = {
    "wrong_way": "Đi ngược chiều",
    "lane_encroachment": "Nghi lấn làn",
    "zone_wrong_way": "Đi ngược chiều (vùng)",
    "abrupt_turn": "Rẽ / chuyển hướng đột ngột",
    "relative_speed": "Tốc độ cao bất thường",
    "relative_slow": "Di chuyển chậm bất thường",
}
workers = {}
last_ui_state = {}


def available_models():
    if not MODELS_DIR.is_dir():
        return []
    files = sorted(
        [*MODELS_DIR.glob("*.engine"), *MODELS_DIR.glob("*.pt")],
        key=lambda p: (p.suffix.lower() != ".engine", p.name.lower()),
    )
    return [(f"{p.name} ({'TensorRT FP16' if p.suffix.lower() == '.engine' else 'PyTorch'})", str(p)) for p in files]


def available_profiles():
    candidates = [
        *sorted((ROOT / "configs/zones").glob("*.json")),
        ROOT / "evals/demo_profile.json",
        ROOT / "docs/intersection_profile.example.json",
        *sorted((ROOT / "results/realtime").glob("*/camera_profile.json")),
    ]
    return [(p.relative_to(ROOT).as_posix(), str(p)) for p in candidates if p.is_file()]


def load_profile_preset(preset_path):
    if not preset_path or not Path(preset_path).is_file():
        return gr.skip()
    return Path(preset_path).read_text(encoding="utf-8-sig")


def load_uploaded_profile_json(json_file):
    if not json_file:
        return gr.skip()
    try:
        text = Path(json_file).read_text(encoding="utf-8-sig")
        validated = parse_profile_json(text)
        return json.dumps(validated, ensure_ascii=False, indent=2)
    except (ValueError, OSError, KeyError, json.JSONDecodeError) as error:
        raise gr.Error(f"File JSON cấu hình vùng không hợp lệ: {error}") from error


def _resolve_video_source(kind, upload, path, webcam, camera_url):
    if kind == LOCAL:
        folder = Path(os.environ.get("TRAFFIC_VIDEO_DIR") or ROOT).resolve()
        cleaned = (path or "").strip().strip('"').strip()
        if not cleaned:
            raise ValueError("Nhập đường dẫn tệp video.")
        local = Path(cleaned)
        resolved = (folder / local).resolve()
        if not local.is_absolute() and not resolved.is_relative_to(folder):
            raise ValueError("Đường dẫn tương đối phải nằm trong thư mục video.")
        if resolved.suffix.lower() not in VIDEO_EXTENSIONS or not resolved.is_file():
            raise ValueError("Không tìm thấy tệp video được hỗ trợ.")
        return str(resolved), True
    if kind == CAMERA:
        source = (camera_url or os.environ.get("TRAFFIC_CAMERA_URL", "")).strip()
        if not source.startswith(("rtsp://", "rtsps://", "http://", "https://")):
            raise ValueError("Nhập URL RTSP/HTTP hợp lệ (hoặc đặt biến môi trường TRAFFIC_CAMERA_URL).")
        return source, False
    if kind == WEBCAM:
        if webcam is None or webcam < 0 or webcam != int(webcam):
            raise ValueError("Số webcam phải là số nguyên không âm.")
        return int(webcam), False
    if kind in (DEMO_SOURCE, UPLOAD):
        video = DEMO if kind == DEMO_SOURCE else Path(upload or "")
        if video.suffix.lower() not in VIDEO_EXTENSIONS or not video.is_file():
            raise ValueError("Chọn một tệp MP4, MOV, AVI, MKV hoặc WebM.")
        return str(video), True
    raise ValueError("Chọn nguồn video được hỗ trợ.")


def _render_kpi_html(fps=0.0, p95=0.0, crossing_total=0, intersection_total=None, alert_count=0, forecast_val=None, forecast_method=""):
    inter_str = f"{intersection_total} xe" if intersection_total is not None else f"{crossing_total} lượt"
    fc_str = f"{forecast_val:.1f} xe" if forecast_val is not None else "—"
    fc_sub = forecast_method or "Đang chờ"
    alert_cls = "kpi-card kpi-alert" if alert_count > 0 else "kpi-card"
    return f"""
    <div class="kpi-grid">
      <div class="kpi-card"><div class="kpi-label">Tốc độ phân tích</div><div class="kpi-val">{fps:.1f} FPS</div></div>
      <div class="kpi-card"><div class="kpi-label">Độ trễ P95</div><div class="kpi-val">{p95:.0f} ms</div></div>
      <div class="kpi-card"><div class="kpi-label">Nút giao / Qua vạch</div><div class="kpi-val">{inter_str}</div></div>
      <div class="{alert_cls}"><div class="kpi-label">Cảnh báo</div><div class="kpi-val">{alert_count}</div></div>
      <div class="kpi-card kpi-accent"><div class="kpi-label">Dự báo 180s</div><div class="kpi-val">{fc_str}</div><div class="kpi-sub">{fc_sub}</div></div>
    </div>
    """


def _format_alerts_df(alerts_raw):
    if not alerts_raw:
        return pd.DataFrame(columns=["Giây", "Loại cảnh báo", "Mã xe", "Vùng", "Chi tiết"])
    rows = []
    for item in alerts_raw:
        raw_type = item.get("type") or item.get("event") or "unknown"
        label = ALERT_LABELS.get(raw_type, raw_type)
        detail = item.get("detail")
        if not detail:
            parts = []
            if item.get("angle_deg") is not None:
                parts.append(f"Góc {item['angle_deg']}°")
            if item.get("speed") is not None:
                unit = item.get("speed_unit", "")
                parts.append(f"Tốc độ {item['speed']:.1f} {unit}".strip())
            if item.get("peer_median") is not None:
                parts.append(f"TB lân cận {item['peer_median']:.1f}")
            detail = " · ".join(parts) if parts else label
        rows.append({
            "Giây": round(float(item.get("time_s", 0.0)), 2),
            "Loại cảnh báo": label,
            "Mã xe": item.get("track_id"),
            "Vùng": item.get("zone", ""),
            "Chi tiết": detail,
        })
    return pd.DataFrame(rows).sort_values("Giây", ascending=False)


def release_worker(token):
    last_ui_state.pop(token, None)
    worker = workers.pop(token, None)
    if worker:
        worker.stop()


def discover_gate_profile(traj_file, width, height, clusters):
    default_traj = ROOT / "results/realtime/camchinh-20261203-092336-790458/trajectories.csv"
    csv_path = Path(traj_file) if traj_file else default_traj
    if not csv_path.is_file():
        raise gr.Error("Chọn file trajectories.csv (hoặc chạy phiên để xuất file).")
    try:
        log = pd.read_csv(csv_path)
        w, h = int(width), int(height)
        result = propose_gates(log, (w, h), clusters=int(clusters))
        zones = {
            name: [[round(x, 1), round(y, 1)] for x, y in poly]
            for name, poly in result.get("entry_gates", {}).items()
        }
        profile_obj = {
            "frame_size": [w, h],
            "zones": zones,
            "entry_gates": result.get("entry_gates", {}),
            "exit_gates": result.get("exit_gates", {}),
        }
        msg = (f"Đã đề xuất {len(result.get('entry_gates', {}))} cổng vào, "
               f"{len(result.get('exit_gates', {}))} cổng ra từ {result.get('usable_tracks', 0)} track hợp lệ.")
        return json.dumps(profile_obj, ensure_ascii=False, indent=2), msg
    except (ValueError, OSError, KeyError) as error:
        raise gr.Error(f"Không đề xuất được cổng: {error}") from error


# ---------------------------------------------------------------------------
# Visual Zone Editor callbacks
# ---------------------------------------------------------------------------

def _render_editor_outputs(editor_state, draft_name="", message=""):
    frame_bgr = editor_state.get("frame_bgr")
    profile = editor_state.get("profile")
    draft = editor_state.get("draft", [])
    if frame_bgr is not None:
        rendered_bgr = draw_zones_overlay(frame_bgr, profile, draft_points=draft, draft_name=draft_name)
        preview_rgb = cv2.cvtColor(rendered_bgr, cv2.COLOR_BGR2RGB)
    else:
        preview_rgb = None
    rows, choices = summarize_profile_zones(profile)
    zones_table = pd.DataFrame(rows, columns=["Tên vùng", "Loại", "Số đỉnh"])
    json_text = json.dumps(profile, ensure_ascii=False, indent=2) if profile else ""
    delete_update = gr.update(choices=choices, value=choices[0] if choices else None)
    return editor_state, preview_rgb, zones_table, delete_update, json_text, message


def _load_frame_into_editor(frame_bgr, w, h, editor_state, existing_profile_text, draft_name):
    state = dict(editor_state or {})
    state["frame_bgr"] = frame_bgr
    state["frame_size"] = (w, h)
    state["draft"] = []
    profile = state.get("profile")
    if not profile and (existing_profile_text or "").strip():
        try:
            parsed = json.loads(existing_profile_text.strip().removeprefix("\ufeff"))
            if isinstance(parsed, dict):
                profile = parsed
        except Exception:
            profile = None
    state["profile"] = normalize_editable_profile(profile, (w, h))
    state["profile"]["frame_size"] = [w, h]
    msg = f"Đã nạp khung hình {w}×{h} px. Nhấp chuột lên ảnh để chấm đỉnh đa giác hoặc tải file JSON."
    return _render_editor_outputs(state, draft_name=draft_name, message=msg)


def editor_grab_from_realtime(kind, upload, path, webcam, camera_url, editor_state, profile_text, draft_name):
    try:
        source, _ = _resolve_video_source(kind, upload, path, webcam, camera_url)
        frame_bgr, w, h = grab_reference_frame(source)
        return _load_frame_into_editor(frame_bgr, w, h, editor_state, profile_text, draft_name)
    except (ValueError, OSError) as error:
        raise gr.Error(str(error)) from error


def editor_upload_media(media_file, editor_state, profile_text, draft_name):
    if not media_file:
        return gr.skip(), gr.skip(), gr.skip(), gr.skip(), gr.skip(), gr.skip()
    try:
        frame_bgr, w, h = grab_reference_frame(media_file)
        return _load_frame_into_editor(frame_bgr, w, h, editor_state, profile_text, draft_name)
    except (ValueError, OSError) as error:
        raise gr.Error(str(error)) from error


def editor_canvas_click(editor_state, draft_name, evt: gr.SelectData):
    state = dict(editor_state or {})
    if state.get("frame_bgr") is None:
        raise gr.Error("Hãy nạp khung hình từ nguồn video hoặc tải ảnh trước khi chấm điểm.")
    x, y = int(evt.index[0]), int(evt.index[1])
    draft = list(state.get("draft", []))
    draft.append([x, y])
    state["draft"] = draft
    msg = f"Đã chấm điểm #{len(draft)} tại ({x}, {y}). Cần tối thiểu 3 điểm rồi bấm 'Lưu vùng này'."
    return _render_editor_outputs(state, draft_name=draft_name, message=msg)


def editor_undo_point(editor_state, draft_name):
    state = dict(editor_state or {})
    draft = list(state.get("draft", []))
    if draft:
        removed = draft.pop()
        state["draft"] = draft
        msg = f"Đã hoàn tác điểm ({removed[0]}, {removed[1]}). Còn {len(draft)} điểm nháp."
    else:
        msg = "Chưa có điểm nháp để hoàn tác."
    return _render_editor_outputs(state, draft_name=draft_name, message=msg)


def editor_clear_draft(editor_state, draft_name):
    state = dict(editor_state or {})
    state["draft"] = []
    return _render_editor_outputs(state, draft_name=draft_name, message="Đã xóa các điểm nháp hiện tại.")


def editor_save_polygon(editor_state, zone_name, zone_kind):
    state = dict(editor_state or {})
    if state.get("frame_size") is None:
        raise gr.Error("Hãy nạp khung hình tham chiếu trước.")
    try:
        updated = add_polygon_to_profile(
            state.get("profile"),
            state["frame_size"],
            kind=zone_kind,
            name=zone_name,
            points=state.get("draft", []),
        )
        state["profile"] = updated
        state["draft"] = []
        msg = f"Đã lưu vùng '{zone_name.strip()}' ({zone_kind})."
        return _render_editor_outputs(state, draft_name=zone_name, message=msg)
    except (ValueError, KeyError) as error:
        raise gr.Error(str(error)) from error


def editor_delete_polygon(editor_state, target, draft_name):
    state = dict(editor_state or {})
    if not target:
        return _render_editor_outputs(state, draft_name=draft_name, message="Chọn vùng cần xóa.")
    state["profile"] = delete_polygon_from_profile(state.get("profile"), target)
    return _render_editor_outputs(state, draft_name=draft_name, message=f"Đã xóa vùng '{target}'.")


def editor_clear_all(editor_state, draft_name):
    state = dict(editor_state or {})
    size = state.get("frame_size") or (1920, 1080)
    state["profile"] = {"frame_size": [int(size[0]), int(size[1])], "zones": {}}
    state["draft"] = []
    return _render_editor_outputs(state, draft_name=draft_name, message="Đã xóa toàn bộ các vùng đã vẽ.")


def editor_load_json_file(json_file, editor_state, draft_name):
    if not json_file:
        return gr.skip(), gr.skip(), gr.skip(), gr.skip(), gr.skip(), gr.skip()
    try:
        text = Path(json_file).read_text(encoding="utf-8-sig")
        parsed = parse_profile_json(text)
    except (ValueError, OSError, KeyError, json.JSONDecodeError) as error:
        raise gr.Error(f"JSON không hợp lệ: {error}") from error
    state = dict(editor_state or {})
    state["profile"] = parsed
    state["draft"] = []
    if state.get("frame_size") is None:
        state["frame_size"] = tuple(int(v) for v in parsed["frame_size"])
    size_note = ""
    if state.get("frame_bgr") is not None and tuple(int(v) for v in parsed["frame_size"]) != tuple(state["frame_size"]):
        size_note = f" (Lưu ý: frame_size JSON là {parsed['frame_size']}, khung hình hiện tại là {list(state['frame_size'])})"
    msg = f"Đã tải cấu hình từ {Path(json_file).name}.{size_note}"
    return _render_editor_outputs(state, draft_name=draft_name, message=msg)


def editor_load_preset(preset_path, editor_state, draft_name):
    if not preset_path or not Path(preset_path).is_file():
        return gr.skip(), gr.skip(), gr.skip(), gr.skip(), gr.skip(), gr.skip()
    return editor_load_json_file(preset_path, editor_state, draft_name)


def editor_sync_from_json_text(json_text, editor_state, draft_name):
    try:
        parsed = parse_profile_json(json_text)
    except (ValueError, KeyError, json.JSONDecodeError) as error:
        raise gr.Error(f"JSON không hợp lệ: {error}") from error
    state = dict(editor_state or {})
    state["profile"] = parsed
    state["draft"] = []
    if state.get("frame_size") is None:
        state["frame_size"] = tuple(int(v) for v in parsed["frame_size"])
    return _render_editor_outputs(state, draft_name=draft_name, message="Đã đồng bộ cấu hình từ JSON lên ảnh.")


def editor_apply_to_realtime(editor_state, json_text):
    raw = (json_text or "").strip()
    if not raw and editor_state and editor_state.get("profile"):
        raw = json.dumps(editor_state["profile"], ensure_ascii=False, indent=2)
    try:
        validated = parse_profile_json(raw)
    except (ValueError, KeyError, json.JSONDecodeError) as error:
        raise gr.Error(f"Cấu hình chưa hợp lệ để áp dụng (cần ít nhất 1 vùng trong 'zones'): {error}") from error
    formatted = json.dumps(validated, ensure_ascii=False, indent=2)
    return formatted, "Đã áp dụng cấu hình vùng sang tab 'Thời gian thực'. Bạn có thể chuyển sang tab đó và bấm Bắt đầu."


def editor_export_json(editor_state, json_text):
    raw = (json_text or "").strip()
    if not raw and editor_state and editor_state.get("profile"):
        raw = json.dumps(editor_state["profile"], ensure_ascii=False, indent=2)
    if not raw:
        raise gr.Error("Chưa có cấu hình vùng nào để xuất JSON.")
    try:
        parsed = json.loads(raw.removeprefix("\ufeff"))
    except json.JSONDecodeError as error:
        raise gr.Error(f"JSON không hợp lệ: {error}") from error
    out_dir = Path(tempfile.gettempdir()) / "datn_zone_exports"
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / "camera_profile.json"
    out_path.write_text(json.dumps(parsed, ensure_ascii=False, indent=2), encoding="utf-8")
    return str(out_path), f"Đã xuất tệp JSON: {out_path.name}"


# ---------------------------------------------------------------------------
# Realtime session & analytics callbacks
# ---------------------------------------------------------------------------

def start_session(kind, upload, path, webcam, camera_url, skip, model_path, wrongway_enabled, profile_text, labels, token, tracker="bytetrack"):
    previous = workers.get(token)
    if previous and previous.thread.is_alive():
        raise gr.Error("Dừng phiên hiện tại trước khi mở nguồn mới.")
    try:
        profile_text = (profile_text or "").strip().removeprefix("\ufeff").strip()
        profile = parse_profile_json(profile_text) if profile_text else None
        if labels:
            with open(labels, encoding="utf-8-sig") as handle:
                counts = read_count_labels(handle)
        else:
            counts = None
        options = dict(profile=profile, frame_skip=skip, count_labels=counts, export_trajectories=True,
                       model_path=model_path or None, wrongway_enabled=bool(wrongway_enabled),
                       botsort=tracker == "botsort")
        source, replay = _resolve_video_source(kind, upload, path, webcam, camera_url)
        worker = RealtimeSession(source, ROOT, replay=replay, **options)
        release_worker(token)
        token = uuid4()
        last_ui_state[token] = {}
        workers[token] = worker.start()
    except (ValueError, KeyError, TypeError, OSError, json.JSONDecodeError) as error:
        raise gr.Error(str(error)) from error
    image = f'<img src="/traffic-preview/{token}" alt="Video giao thông có chú thích">'
    return (token, image, _render_kpi_html(), "Đang khởi động", "", None,
            pd.DataFrame(), pd.DataFrame(), pd.DataFrame(), None, None, None,
            gr.Timer(value=2, active=True), gr.update(interactive=False), gr.update(interactive=True))


def stop_session(token):
    worker = workers.get(token)
    if worker and worker.thread.is_alive():
        worker.stop()
        return "Đang yêu cầu dừng…"
    return gr.skip()


async def traffic_preview(token: UUID, request: Request):
    worker = workers.get(token)
    if worker is None:
        raise HTTPException(404)

    async def jpeg_frames():
        last_frame = None
        while not await request.is_disconnected():
            state = worker.snapshot()
            frame = state.get("frame")
            if frame is not None and frame is not last_frame:
                ok, jpeg = await asyncio.to_thread(cv2.imencode, ".jpg", frame,
                                                   [cv2.IMWRITE_JPEG_QUALITY, 75])
                last_frame = frame
                if ok:
                    yield b"--frame\r\nContent-Type: image/jpeg\r\n\r\n" + jpeg.tobytes() + b"\r\n"
            if not worker.thread.is_alive():
                break
            await asyncio.sleep(.02)

    return StreamingResponse(jpeg_frames(), media_type="multipart/x-mixed-replace; boundary=frame",
                             headers={"Cache-Control": "no-store"})


def session_status(token):
    worker = workers.get(token)
    if worker is None:
        return (gr.skip(),) * 13
    cache = last_ui_state.setdefault(token, {})
    state = worker.snapshot()
    crossings = state.get("crossings", {})
    status = state.get("error") or state["status"]
    details = [
        f'Thời gian nguồn: {state["time_s"]:.1f} giây · Tốc độ phân tích: {state.get("processed_fps", 0):.1f} FPS',
        f'Độ trễ xử lý: {state.get("latency_ms", 0):.0f} ms · P95: {state.get("p95_ms", 0):.0f} ms',
        f'Bỏ {state.get("skipped", 0)} khung, rơi {state.get("dropped", 0)} khung',
        f'Qua vạch: {crossings.get("toward", 0)} về phía camera, {crossings.get("away", 0)} ra xa',
    ]
    if state.get("intersection"):
        counts = state["intersection"]
        details.append(f'{counts["total"]} xe trong nút giao ({counts["unknown_origin"]} chưa rõ làn vào)')
    if state.get("forecast_samples"):
        details.append(f'MAE dự báo: {state["forecast_mae"]:.2f} xe ({state["forecast_samples"]} mẫu)')
    details_text = "\n".join(details)

    status_out = status if status != cache.get("status") else gr.skip()
    cache["status"] = status
    details_out = details_text if details_text != cache.get("details") else gr.skip()
    cache["details"] = details_text

    active = worker.thread.is_alive()
    history_rows = state.get("zone_history", [])
    history_len = len(history_rows)
    prev_len = cache.get("history_len", 0)
    should_redraw_chart = history_len > 0 and (
        prev_len == 0 or (history_len - prev_len >= 5) or (not active and history_len != prev_len)
    )
    if should_redraw_chart:
        history = pd.DataFrame(history_rows)
        chart = px.line(history, x="time_s", y="total", color="zone",
                        labels={"time_s": "Giây từ đầu video", "total": "Số xe hiện diện",
                                "zone": "Vùng"})
        chart.update_layout(height=420, uirevision="keep", margin=dict(l=40, r=20, t=24, b=40))
        cache["history_len"] = history_len
        chart_out = chart
    else:
        chart_out = gr.skip()

    zones_raw = state.get("zones", [])
    zones_sig = json.dumps(zones_raw, sort_keys=True, default=str)
    if zones_sig != cache.get("zones_sig"):
        cache["zones_sig"] = zones_sig
        zones_df = pd.DataFrame(zones_raw)
        if not zones_df.empty:
            if "time_s" in zones_df.columns:
                zones_df["time_s"] = zones_df["time_s"].round(1)
            zones_df = zones_df.rename(columns={
                "zone": "Vùng", "total": "Tổng xe", "time_s": "Giây",
                "stopped": "Đang dừng", "parked": "Đỗ lề",
                "xe_may": "Xe máy", "xe_hoi": "Ô tô", "xe_tai": "Xe tải", "bus": "Xe buýt",
                "car": "Ô tô", "motorbike": "Xe máy", "truck": "Xe tải", "bicycle": "Xe đạp",
            })
        zones_out = zones_df
    else:
        zones_out = gr.skip()

    alerts_raw = state.get("alerts", [])
    alerts_sig = json.dumps(alerts_raw, sort_keys=True, default=str)
    if alerts_sig != cache.get("alerts_sig"):
        cache["alerts_sig"] = alerts_sig
        alerts_out = _format_alerts_df(alerts_raw)
    else:
        alerts_out = gr.skip()

    forecast = state.get("forecast") or {}
    forecast_sig = json.dumps(forecast, sort_keys=True, default=str)
    if forecast_sig != cache.get("forecast_sig"):
        cache["forecast_sig"] = forecast_sig
        method = forecast.get("method", "Baseline 60s (warmup)")
        forecast_out = pd.DataFrame(
            [(zone, forecast["target"], round(value, 1), method) for zone, value in forecast.get("values", {}).items()],
            columns=["Vùng", "Mốc dự báo (giây)", "Số xe dự báo", "Phương pháp"],
        )
    else:
        forecast_out = gr.skip()

    fc_vals = list((forecast.get("values") or {}).values())
    fc_total = sum(fc_vals) if fc_vals else None
    kpi_html = _render_kpi_html(
        fps=state.get("processed_fps", 0.0),
        p95=state.get("p95_ms", 0.0),
        crossing_total=crossings.get("toward", 0) + crossings.get("away", 0),
        intersection_total=(state.get("intersection") or {}).get("total"),
        alert_count=len(alerts_raw),
        forecast_val=fc_total,
        forecast_method=forecast.get("method", ""),
    )
    kpi_out = kpi_html if kpi_html != cache.get("kpi_html") else gr.skip()
    cache["kpi_html"] = kpi_html

    if active:
        download = trajectory_download = intersection_events_download = gr.skip()
    else:
        evidence = Path(state["evidence_csv"]) if state.get("evidence_csv") else None
        ev_path = str(evidence) if evidence and evidence.is_file() else None
        download = ev_path if ev_path and ev_path != cache.get("ev_path") else gr.skip()
        cache["ev_path"] = ev_path

        trajectory = Path(state["trajectory_csv"]) if state.get("trajectory_csv") else None
        tr_path = str(trajectory) if trajectory and trajectory.is_file() else None
        trajectory_download = tr_path if tr_path and tr_path != cache.get("tr_path") else gr.skip()
        cache["tr_path"] = tr_path

        intersection_events = Path(state["intersection_events_csv"]) if state.get("intersection_events_csv") else None
        ie_path = str(intersection_events) if intersection_events and intersection_events.is_file() else None
        intersection_events_download = ie_path if ie_path and ie_path != cache.get("ie_path") else gr.skip()
        cache["ie_path"] = ie_path

    return (kpi_out, status_out, details_out, chart_out, zones_out, alerts_out,
            forecast_out, download, trajectory_download, intersection_events_download,
            gr.skip() if active else gr.Timer(active=False),
            gr.skip() if active else gr.update(interactive=True),
            gr.skip() if active else gr.update(interactive=False))


def analyze_csv(upload, start_text, minutes, confirmed, direction, classes):
    try:
        events = read_events(upload or ROOT / "data/demo_crossings_5min.csv")
        if upload:
            if not confirmed:
                raise ValueError("Xác nhận khoảng ghi liên tục trước khi tính dự báo.")
            start = pd.Timestamp(start_text or events.timestamp.min().floor("min"))
            if pd.isna(start) or start.tzinfo is not None or start != start.floor("min"):
                raise ValueError("Thời điểm bắt đầu phải là giờ địa phương và tròn phút.")
            source = "CSV đã tải"
        else:
            start, minutes, source = pd.Timestamp("2026-11-11 08:00:00"), 5, "Dữ liệu mô phỏng"
        end = start + pd.Timedelta(minutes=minutes)
        if not events.timestamp.between(start, end, inclusive="left").all():
            raise ValueError("Có sự kiện nằm ngoài khoảng ghi đã chọn.")
    except (ValueError, OSError, TypeError, AttributeError) as error:
        raise gr.Error(str(error)) from error
    selected = events[events.class_name.isin(classes)]
    if direction != "all":
        selected = selected[selected.direction.eq(direction)]
    samples = selected.groupby(selected.timestamp.dt.floor("10s")).size()
    samples = samples.reindex(pd.date_range(start, periods=minutes * 6, freq="10s"), fill_value=0)
    rate = len(selected) / minutes
    chart = flow_candles(samples, 6)
    chart.add_trace(go.Scatter(x=pd.date_range(end, periods=5, freq="min"), y=[rate / 6] * 5,
                               mode="lines+markers", name="Dự báo cơ sở", line={"dash": "dash"}))
    chart.update_yaxes(title="Lượt qua vạch / 10 giây", rangemode="tozero")
    by_class = selected.groupby([selected.timestamp.dt.floor("min"), "class_name"]).size().unstack(fill_value=0)
    by_class = by_class.reindex(index=pd.date_range(start, periods=minutes, freq="min"),
                                columns=list(CLASSES), fill_value=0).fillna(0).rename(columns=CLASSES)
    bars = px.bar(by_class, barmode="stack", labels={"index": "Phút", "value": "Lượt qua vạch", "variable": "Loại xe"})
    summary = f"{source} | {len(selected)} lượt qua vạch | {rate:.1f} lượt/phút | Dự báo 5 phút tới: {rate * 5:.1f} lượt"
    return summary, chart, bars, selected


def historical_counts(source, measure, seconds, include_partial):
    try:
        if source == "mock":
            table = pd.read_csv(ROOT / "data/mock_traffic_data.csv", parse_dates=["timestamp"])
            table = table.set_index("timestamp")[list(CLASSES)].resample("5min").sum().reset_index()
            axis = "timestamp"
        else:
            table = pd.read_csv(ROOT / f"data/person_a_prepared/{measure}_{seconds}s.csv")
            if not include_partial:
                table = table[table.complete_interval]
            axis = "time_s"
        chart = px.bar(table, x=axis, y=list(CLASSES), barmode="stack",
                       labels={axis: "Thời gian", "value": "Số xe / khoảng", "variable": "Loại xe"})
        return chart, table
    except (OSError, ValueError, KeyError) as error:
        raise gr.Error(f"Không đọc được dữ liệu: {error}") from error


def saved_alerts(position):
    path = ROOT / "data/tuan4/data/wrongway_alerts_final.csv"
    try:
        return pd.read_csv(path).query("time_s <= @position").sort_values("time_s").drop_duplicates(
            ["track_id", "time_s"]
        )
    except (OSError, ValueError, KeyError) as error:
        raise gr.Error(f"Không đọc được cảnh báo: {error}") from error


def saved_forecast(mode, events_file, horizon, model):
    try:
        if mode == "ConDwell-GRU (Thực nghiệm 12m/3m)":
            bench_dir = ROOT / "results/realtime/camchinh-20261203-092336-790458/benchmark_12m_3m"
            summary = pd.read_csv(bench_dir / "summary.csv")
            preds = pd.read_csv(bench_dir / "predictions.csv")
            if "actual" in preds.columns and "prediction" in preds.columns:
                x_col = "origin_s" if "origin_s" in preds.columns else preds.columns[0]
                chart = px.line(preds, x=x_col, y=["actual", "prediction"],
                                labels={x_col: "Thời gian (giây)", "value": "Số xe hiện diện"})
            else:
                chart = px.bar(summary.head(10), x="model", y="mean_absolute_error",
                               labels={"model": "Mô hình", "mean_absolute_error": "MAE"})
            return summary, chart, "Đang hiển thị kết quả thực nghiệm 12m/3m."
        if mode == "Chạy ConDwell-GRU trên CSV sự kiện":
            from src.condwell_service import run_condwell_offline

            default_ev = ROOT / "results/realtime/camchinh-20261203-092336-790458/intersection_events.csv"
            csv_path = Path(events_file) if events_file else default_ev
            metrics_df, pred_df, status = run_condwell_offline(csv_path)
            chart = px.line(pred_df, x="target_min", y=["actual", "prediction"],
                            labels={"target_min": "Phút mục tiêu", "value": "Tổng số xe hiện diện"})
            return metrics_df, chart, status
        folder = ROOT / "results/mock_forecast"
        metrics = pd.read_csv(folder / "metrics.csv")
        predictions = pd.read_csv(folder / "test_predictions.csv", parse_dates=["target_timestamp"])
        selected = predictions.query("horizon_minutes == @horizon and model == @model").sort_values("target_timestamp")
        chart = px.line(selected, x="target_timestamp", y=["actual", "prediction"],
                        labels={"target_timestamp": "Thời gian mô phỏng", "value": "Số xe / 5 phút"})
        return metrics.query("horizon_minutes == @horizon and model == @model"), chart, "Đang hiển thị dữ liệu mô phỏng."
    except (OSError, ValueError, KeyError) as error:
        raise gr.Error(f"Không đọc/chạy được kết quả dự báo: {error}") from error


def build_dashboard():
    profile_choices = available_profiles()
    model_choices = available_models()

    with gr.Blocks(title="Giám sát giao thông | DATN", delete_cache=(3600, 86400)) as dashboard:
        gr.HTML("""
        <div class="app-header">
          <div class="app-title">Hệ thống Giám sát & Dự báo Giao thông Nút giao</div>
          <div class="app-subtitle">YOLOv8 + ByteTrack · Phân tích vùng nút giao · ConDwell-GRU (180s)</div>
        </div>
        """)

        with gr.Tab("Thời gian thực"):
            token = gr.State(delete_callback=release_worker)
            timer = gr.Timer(2, active=False)
            with gr.Row(equal_height=False):
                with gr.Column(scale=1, min_width=310):
                    sources = [UPLOAD, LOCAL, CAMERA, WEBCAM] + ([DEMO_SOURCE] if DEMO.is_file() else [])
                    kind = gr.Dropdown(sources, value=UPLOAD, label="Nguồn video")
                    upload = gr.File(label="Video đầu vào", file_types=sorted(VIDEO_EXTENSIONS))
                    path = gr.Textbox(label="Đường dẫn video trên máy", visible=False)
                    webcam = gr.Number(label="Số webcam trên máy chạy ứng dụng", value=0, precision=0, visible=False)
                    camera = gr.Textbox(
                        value=os.environ.get("TRAFFIC_CAMERA_URL", ""),
                        label="URL Camera RTSP/HTTP",
                        placeholder="rtsp://user:pass@ip:port/stream",
                        visible=False,
                    )
                    kind.change(
                        lambda source: tuple(gr.update(visible=source == value) for value in (UPLOAD, LOCAL, WEBCAM, CAMERA)),
                        kind, [upload, path, webcam, camera], queue=False,
                    )

                    with gr.Row():
                        start = gr.Button("Bắt đầu", variant="primary")
                        stop = gr.Button("Dừng", interactive=False)

                    with gr.Accordion("Cấu hình nhận diện & vùng (Zone)", open=True):
                        model_select = gr.Dropdown(
                            model_choices,
                            value=model_choices[0][1] if model_choices else None,
                            label="Mô hình nhận diện (PyTorch / TensorRT FP16)",
                        )
                        with gr.Row():
                            skip = gr.Dropdown([("Tự động", None), ("0", 0), ("1", 1), ("2", 2), ("3", 3)],
                                               value=None, label="Bỏ khung hình")
                            tracker = gr.Dropdown([("ByteTrack + Class Voting", "bytetrack"), ("BoT-SORT + Class Voting", "botsort")],
                                                  value="bytetrack", label="Theo dõi phương tiện")
                            wrongway_chk = gr.Checkbox(value=False, label="Phát hiện ngược chiều và lấn làn")
                        profile_upload = gr.File(label="Tải lên file cấu hình vùng (.json)", file_types=[".json"])
                        profile_preset = gr.Dropdown(
                            profile_choices, value=None, label="Hoặc chọn cấu hình mẫu (1-click)",
                        )
                        profile = gr.Textbox(
                            label="JSON cấu hình vùng (chỉnh trực tiếp hoặc vẽ ở tab 'Cấu hình vùng')",
                            lines=5,
                            placeholder='{"frame_size": [1920, 1080], "zones": {...}}',
                        )
                        profile_upload.change(load_uploaded_profile_json, profile_upload, profile, queue=False)
                        profile_preset.change(load_profile_preset, profile_preset, profile, queue=False)
                        labels = gr.File(label="Nhãn dự báo độc lập (tùy chọn, .csv)", file_types=[".csv"])

                    with gr.Accordion("Tự động đề xuất cổng vào/ra (K-Means)", open=False):
                        gate_traj = gr.File(label="File trajectories.csv (để trống dùng mẫu)", file_types=[".csv"])
                        with gr.Row():
                            gate_w = gr.Number(value=1920, precision=0, label="Rộng (px)")
                            gate_h = gr.Number(value=1080, precision=0, label="Cao (px)")
                            gate_k = gr.Slider(2, 9, value=2, step=1, label="Số cổng mỗi loại")
                        gate_btn = gr.Button("Đề xuất cổng")
                        gate_status = gr.Textbox(label="Kết quả đề xuất cổng", interactive=False)
                        gate_btn.click(discover_gate_profile, [gate_traj, gate_w, gate_h, gate_k],
                                       [profile, gate_status], queue=False)

                with gr.Column(scale=3):
                    preview = gr.HTML(
                        '<div class="preview-empty">Chọn nguồn video (và cấu hình vùng nếu cần), sau đó bấm <b>Bắt đầu</b>.</div>',
                        css_template="""
                        img, .preview-empty {
                            display: block; width: 100%; aspect-ratio: 16 / 9;
                            object-fit: contain; background: #102027; border-radius: 10px;
                        }
                        .preview-empty { display: grid; place-items: center; color: #d5e5ea; font-size: 15px; }
                        """,
                    )
                    kpi_cards = gr.HTML(_render_kpi_html(), elem_classes=["stable-kpi"])
                    with gr.Row():
                        status = gr.Textbox(value="Chưa bắt đầu", label="Trạng thái", interactive=False, scale=1)
                        with gr.Accordion("Chi tiết phiên", open=False):
                            details = gr.Textbox(label="Chỉ số phiên", lines=4, max_lines=8, interactive=False,
                                                 elem_classes=["stable-details"])

            with gr.Tabs():
                with gr.Tab("Lưu lượng"):
                    history = gr.Plot(label="Số xe hiện diện", elem_classes=["stable-plot"])
                    zones = gr.Dataframe(label="Theo vùng", interactive=False, elem_classes=["stable-table"])
                with gr.Tab("Cảnh báo"):
                    alerts = gr.Dataframe(label="Dấu hiệu cần kiểm tra", interactive=False, elem_classes=["stable-table"])
                    evidence = gr.File(label="Tải CSV cảnh báo của phiên", interactive=False)
                with gr.Tab("Hành trình"):
                    trajectory = gr.File(label="Tải CSV hành trình sau khi phiên kết thúc", interactive=False)
                    intersection_events = gr.File(label="Tải CSV sự kiện xe vào và ra (cần cấu hình làn)", interactive=False)
                with gr.Tab("Dự báo (ConDwell-GRU)"):
                    gr.Markdown("Dự báo số xe hiện diện ở chân trời **180 giây** bằng **ConDwell-GRU** (tự động fallback về trung bình 60s trong giai đoạn warmup hoặc khi chưa cấu hình lane).")
                    forecast = gr.Dataframe(interactive=False, elem_classes=["stable-table"])

            outputs = [kpi_cards, status, details, history, zones, alerts, forecast, evidence, trajectory, intersection_events, timer, start, stop]
            start.click(start_session, [kind, upload, path, webcam, camera, skip, model_select, wrongway_chk, profile, labels, token, tracker],
                        [token, preview, *outputs], concurrency_limit=1)
            stop.click(stop_session, token, status, queue=False)
            timer.tick(session_status, token, outputs, queue=False, show_progress="hidden")

        with gr.Tab("Cấu hình vùng (Zone)"):
            editor_state = gr.State(value={"frame_bgr": None, "frame_size": None, "profile": None, "draft": []})
            gr.Markdown(
                "Vẽ vùng đa giác trực tiếp trên khung hình camera (**NEAR_ENTRY, NEAR_EXIT, FAR_ENTRY, FAR_EXIT, CORE, LEFT_SIDE, RIGHT_SIDE...**) "
                "hoặc tải tệp **JSON** để xem trước, chỉnh sửa và áp dụng sang tab **Thời gian thực**."
            )
            with gr.Row(equal_height=False):
                with gr.Column(scale=1, min_width=320):
                    with gr.Group():
                        gr.Markdown("**1. Khung hình tham chiếu**")
                        grab_btn = gr.Button("Lấy khung hình từ nguồn video đang chọn", variant="secondary")
                        editor_media = gr.File(
                            label="Hoặc tải ảnh / video làm nền vẽ vùng",
                            file_types=sorted(IMAGE_EXTENSIONS | VIDEO_EXTENSIONS),
                        )

                    with gr.Group():
                        gr.Markdown("**2. Tải cấu hình JSON có sẵn**")
                        editor_json_upload = gr.File(label="Tải lên file JSON vùng (.json)", file_types=[".json"])
                        editor_preset = gr.Dropdown(profile_choices, value=None, label="Hoặc chọn cấu hình mẫu")

                    with gr.Group():
                        gr.Markdown("**3. Vẽ vùng thủ công trên ảnh**")
                        zone_name_input = gr.Dropdown(
                            choices=ZONE_PRESET_NAMES,
                            value="NEAR_ENTRY",
                            allow_custom_value=True,
                            label="Tên vùng (chọn nhanh hoặc gõ tên bất kỳ)",
                        )
                        zone_kind_input = gr.Dropdown(
                            choices=ZONE_KIND_CHOICES,
                            value="zones",
                            label="Loại vùng",
                        )
                        with gr.Row():
                            undo_pt_btn = gr.Button("Hoàn tác điểm", size="sm")
                            clear_draft_btn = gr.Button("Xóa nháp", size="sm")
                        save_zone_btn = gr.Button("Lưu vùng này", variant="primary")

                    with gr.Group():
                        gr.Markdown("**4. Quản lý & Áp dụng**")
                        with gr.Row():
                            delete_zone_select = gr.Dropdown(choices=[], value=None, label="Vùng cần xóa", scale=2)
                            delete_zone_btn = gr.Button("Xóa vùng", size="sm", scale=1)
                        clear_all_btn = gr.Button("Xóa tất cả vùng", size="sm")
                        apply_zone_btn = gr.Button("Áp dụng sang tab Thời gian thực", variant="primary")
                        export_json_btn = gr.Button("Xuất file JSON cấu hình")
                        exported_json_file = gr.File(label="Tải xuống camera_profile.json", interactive=False)

                with gr.Column(scale=3):
                    zone_canvas = gr.Image(
                        type="numpy",
                        interactive=False,
                        label="Khung hình cấu hình vùng — Nhấp chuột trực tiếp lên ảnh để chấm đỉnh đa giác (tối thiểu 3 điểm)",
                        elem_classes=["zone-canvas"],
                    )
                    editor_status = gr.Textbox(
                        value="Bấm 'Lấy khung hình từ nguồn video đang chọn' hoặc tải ảnh/video lên để bắt đầu vẽ vùng.",
                        label="Hướng dẫn / Trạng thái",
                        interactive=False,
                    )
                    with gr.Row():
                        with gr.Column(scale=1):
                            editor_zones_table = gr.Dataframe(
                                value=pd.DataFrame(columns=["Tên vùng", "Loại", "Số đỉnh"]),
                                label="Các vùng đã cấu hình",
                                interactive=False,
                            )
                        with gr.Column(scale=1):
                            editor_json_box = gr.Textbox(
                                label="JSON cấu hình hiện tại (có thể sửa tay)",
                                lines=10,
                            )
                            sync_json_btn = gr.Button("Cập nhật ảnh từ JSON trên", size="sm")

            editor_outputs = [editor_state, zone_canvas, editor_zones_table, delete_zone_select, editor_json_box, editor_status]
            grab_btn.click(
                editor_grab_from_realtime,
                [kind, upload, path, webcam, camera, editor_state, profile, zone_name_input],
                editor_outputs,
                queue=False,
            )
            editor_media.change(
                editor_upload_media,
                [editor_media, editor_state, profile, zone_name_input],
                editor_outputs,
                queue=False,
            )
            zone_canvas.select(
                editor_canvas_click,
                [editor_state, zone_name_input],
                editor_outputs,
                queue=False,
            )
            undo_pt_btn.click(editor_undo_point, [editor_state, zone_name_input], editor_outputs, queue=False)
            clear_draft_btn.click(editor_clear_draft, [editor_state, zone_name_input], editor_outputs, queue=False)
            save_zone_btn.click(editor_save_polygon, [editor_state, zone_name_input, zone_kind_input], editor_outputs, queue=False)
            delete_zone_btn.click(editor_delete_polygon, [editor_state, delete_zone_select, zone_name_input], editor_outputs, queue=False)
            clear_all_btn.click(editor_clear_all, [editor_state, zone_name_input], editor_outputs, queue=False)
            editor_json_upload.change(editor_load_json_file, [editor_json_upload, editor_state, zone_name_input], editor_outputs, queue=False)
            editor_preset.change(editor_load_preset, [editor_preset, editor_state, zone_name_input], editor_outputs, queue=False)
            sync_json_btn.click(editor_sync_from_json_text, [editor_json_box, editor_state, zone_name_input], editor_outputs, queue=False)
            apply_zone_btn.click(editor_apply_to_realtime, [editor_state, editor_json_box], [profile, editor_status], queue=False)
            export_json_btn.click(editor_export_json, [editor_state, editor_json_box], [exported_json_file, editor_status], queue=False)

        with gr.Tab("Phân tích CSV"):
            gr.Markdown("Phân tích sự kiện qua một vạch đếm. Dự báo cơ sở dùng lưu lượng trung bình trong khoảng đã ghi.")
            with gr.Row():
                csv_upload = gr.File(label="CSV sự kiện qua vạch (tùy chọn)", file_types=[".csv"])
                direction = gr.Dropdown([("Tất cả", "all"), *((label, key) for key, label in DIRECTIONS.items())],
                                        value="all", label="Hướng đi")
                classes = gr.Dropdown([(label, key) for key, label in CLASSES.items()], value=list(CLASSES),
                                      multiselect=True, label="Loại xe")
            with gr.Accordion("Khoảng ghi của CSV tải lên", open=False):
                csv_start = gr.Textbox(label="Bắt đầu ghi (giờ địa phương, tròn phút; có thể suy từ CSV)")
                minutes = gr.Dropdown([3, 4, 5], value=5, label="Số phút ghi liên tục")
                confirmed = gr.Checkbox(label="Xác nhận khoảng ghi liên tục")
            run_csv = gr.Button("Phân tích", variant="primary")
            csv_status = gr.Textbox(label="Kết quả", interactive=False)
            with gr.Row():
                candles = gr.Plot(label="Lưu lượng qua vạch")
                bars = gr.Plot(label="Lưu lượng theo loại xe")
            events = gr.Dataframe(label="Sự kiện qua vạch", interactive=False)
            run_csv.click(analyze_csv, [csv_upload, csv_start, minutes, confirmed, direction, classes],
                          [csv_status, candles, bars, events])

        with gr.Tab("Dữ liệu đã lưu"):
            with gr.Tab("Lưu lượng lịch sử"):
                with gr.Row():
                    hist_sources = [("Log thành viên A", "real")]
                    if (ROOT / "data/mock_traffic_data.csv").is_file():
                        hist_sources.append(("Dữ liệu mô phỏng (5 phút)", "mock"))
                    source = gr.Dropdown(hist_sources, value="real", label="Nguồn")
                    measure = gr.Dropdown([("Xe qua vạch", "crossings"), ("Xe hiện diện", "observed")],
                                          value="crossings", label="Phương pháp đếm")
                    seconds = gr.Dropdown([10, 60, 300], value=10, label="Khoảng của log thực tế (giây)")
                    partial = gr.Checkbox(value=True, label="Gồm khoảng chưa đủ thời lượng")
                source.change(
                    lambda value: tuple(gr.update(interactive=value == "real") for _ in range(3)),
                    inputs=source, outputs=[measure, seconds, partial], queue=False,
                )
                load_history = gr.Button("Xem lưu lượng")
                historical_chart = gr.Plot()
                historical_table = gr.Dataframe(interactive=False)
                load_history.click(historical_counts, [source, measure, seconds, partial],
                                   [historical_chart, historical_table])
            with gr.Tab("Cảnh báo đã ghi"):
                gr.Markdown("Cảnh báo tự động từ bản ghi. Cần đối chiếu video để xác nhận.")
                position = gr.Number(value=0, minimum=0, label="Xem đến giây thứ")
                load_alerts = gr.Button("Xem cảnh báo")
                saved_table = gr.Dataframe(interactive=False)
                load_alerts.click(saved_alerts, position, saved_table)
            with gr.Tab("Thử nghiệm dự báo"):
                gr.Markdown("Đánh giá **ConDwell-GRU** trên dữ liệu thực tế hoặc xem kết quả thực nghiệm đã lưu.")
                fc_modes = []
                if (ROOT / "results/realtime/camchinh-20261203-092336-790458/benchmark_12m_3m/summary.csv").is_file():
                    fc_modes.append("ConDwell-GRU (Thực nghiệm 12m/3m)")
                fc_modes.append("Chạy ConDwell-GRU trên CSV sự kiện")
                table_path = ROOT / "results/mock_forecast/test_predictions.csv"
                if table_path.is_file():
                    fc_modes.append("Dữ liệu mô phỏng")
                forecast_mode = gr.Dropdown(fc_modes, value=fc_modes[0], label="Nguồn đánh giá")
                events_upload = gr.File(label="File intersection_events.csv (để trống dùng mẫu camchinh; khuyến nghị >= 20 phút)", file_types=[".csv"],
                                        visible=(fc_modes[0] == "Chạy ConDwell-GRU trên CSV sự kiện"))
                with gr.Row():
                    horizon = gr.Dropdown([15, 30], value=15, label="Tầm dự báo mô phỏng (phút)", visible=False)
                    models = sorted(pd.read_csv(table_path, usecols=["model"]).model.unique()) if table_path.is_file() else []
                    model = gr.Dropdown(models, value=models[0] if models else None, label="Mô hình mô phỏng", visible=False)
                forecast_mode.change(
                    lambda m: (
                        gr.update(visible=m == "Chạy ConDwell-GRU trên CSV sự kiện"),
                        gr.update(visible=m == "Dữ liệu mô phỏng"),
                        gr.update(visible=m == "Dữ liệu mô phỏng"),
                    ),
                    inputs=forecast_mode, outputs=[events_upload, horizon, model], queue=False,
                )
                load_forecast = gr.Button("Xem / Chạy dự báo", variant="primary")
                forecast_eval_status = gr.Textbox(label="Trạng thái", interactive=False)
                metrics = gr.Dataframe(interactive=False)
                prediction_chart = gr.Plot()
                load_forecast.click(saved_forecast, [forecast_mode, events_upload, horizon, model],
                                    [metrics, prediction_chart, forecast_eval_status])
    return dashboard.queue(max_size=12)


DASHBOARD_CSS = """
html, body, .gradio-container { overflow-anchor: none !important; }
.app-header {
  display: flex; flex-direction: column; gap: 2px;
  padding: 12px 16px; border-radius: 10px;
  background: linear-gradient(135deg, #0f3d3e 0%, #155e63 100%);
  color: #f4fbfb; margin-bottom: 6px;
}
.app-title { font-size: 20px; font-weight: 700; letter-spacing: -0.01em; }
.app-subtitle { font-size: 13px; color: #cce7e8; }
.stable-plot { min-height: 440px !important; contain: layout; }
.stable-table { min-height: 240px !important; contain: layout; }
.stable-details { min-height: 110px !important; }
.stable-kpi { min-height: 82px !important; }
.zone-canvas img { cursor: crosshair !important; }
.kpi-grid { display: grid; grid-template-columns: repeat(auto-fit, minmax(140px, 1fr)); gap: 10px; }
.kpi-card {
  background: #f5fafa; border: 1px solid #cde2e2; border-left: 4px solid #157a7e;
  border-radius: 8px; padding: 10px 12px;
}
.kpi-card.kpi-alert { border-left-color: #d9483b; background: #fff6f5; }
.kpi-card.kpi-accent { border-left-color: #2563eb; background: #f4f8ff; }
.kpi-label { font-size: 12px; color: #4a6668; font-weight: 500; }
.kpi-val { font-size: 20px; font-weight: 700; color: #0f3d3e; font-variant-numeric: tabular-nums; }
.kpi-sub { font-size: 11px; color: #5b797b; margin-top: 2px; }
"""


def create_app():
    server = FastAPI()
    server.add_api_route("/traffic-preview/{token}", traffic_preview, methods=["GET"])
    return gr.mount_gradio_app(server, build_dashboard(), path="/",
                               theme=gr.themes.Soft(primary_hue="teal"), css=DASHBOARD_CSS, footer_links=[])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", type=int, default=7860)
    args = parser.parse_args()
    uvicorn.run(create_app(), host="127.0.0.1", port=args.port)

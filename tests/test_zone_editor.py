"""Tests for visual zone editor helpers and overlay renderer."""
import json
import unittest

import numpy as np

from src.zone_editor import (
    add_polygon_to_profile,
    delete_polygon_from_profile,
    draw_zones_overlay,
    parse_profile_json,
    summarize_profile_zones,
    zone_color_bgr,
)


def test_add_delete_and_summarize_zones():
    profile = None
    profile = add_polygon_to_profile(
        profile, (640, 360), kind="zones", name="NEAR_ENTRY",
        points=[[280, 120], [420, 120], [580, 350], [410, 350]],
    )
    profile = add_polygon_to_profile(
        profile, (640, 360), kind="zones", name="CORE",
        points=[[120, 40], [320, 40], [390, 120], [115, 120]],
    )
    rows, choices = summarize_profile_zones(profile)
    assert len(rows) == 2
    assert choices == ["zones:NEAR_ENTRY", "zones:CORE"]

    # Round-trip JSON validation
    parsed = parse_profile_json(json.dumps(profile))
    assert set(parsed["zones"].keys()) == {"NEAR_ENTRY", "CORE"}

    # Overlay rendering preserves shape and modifies pixels
    frame = np.zeros((360, 640, 3), dtype=np.uint8)
    rendered = draw_zones_overlay(frame, parsed, draft_points=[[10, 10], [50, 10], [30, 50]], draft_name="LEFT_SIDE")
    assert rendered.shape == frame.shape
    assert rendered.sum() > 0

    # Delete a zone
    after = delete_polygon_from_profile(profile, "zones:CORE")
    assert list(after["zones"].keys()) == ["NEAR_ENTRY"]


def test_semantic_zone_colors_are_distinct():
    colors = {zone_color_bgr(n) for n in ("NEAR_ENTRY", "NEAR_EXIT", "CORE", "LEFT_SIDE", "RIGHT_SIDE")}
    assert len(colors) == 5


def test_add_polygon_rejects_fewer_than_three_points():
    try:
        add_polygon_to_profile(None, (640, 360), kind="zones", name="CORE", points=[[10, 10], [20, 20]])
    except ValueError:
        return
    raise AssertionError("Expected ValueError for fewer than 3 points")


def test_dashboard_inline_zone_editor_draw_export_and_reload():
    from pathlib import Path
    from types import SimpleNamespace
    import gradio_dashboard as gd

    frame = np.zeros((360, 640, 3), dtype=np.uint8)
    state, canvas_upd, preview_upd, table, del_upd, json_text, msg = gd._load_frame_into_editor(
        frame, 640, 360, {}, "", "NEAR_ENTRY", source_name="cam_demo"
    )
    assert canvas_upd["visible"] is True
    assert preview_upd["visible"] is False
    assert json_text == ""
    assert table.empty

    # Click 4 points on the preview canvas and undo the 4th
    for pt in ([100, 100], [300, 100], [320, 260], [120, 260]):
        state, *_ = gd.editor_canvas_click(state, "NEAR_ENTRY", SimpleNamespace(index=pt))
    assert len(state["draft"]) == 4

    state, *_ = gd.editor_undo_point(state, "NEAR_ENTRY")
    assert len(state["draft"]) == 3

    # Save polygon
    state, canvas_upd, preview_upd, table, del_upd, json_text, msg = gd.editor_save_polygon(
        state, "NEAR_ENTRY", "zones"
    )
    assert len(table) == 1
    assert "NEAR_ENTRY" in json.loads(json_text)["zones"]
    assert state["draft"] == []

    # Export JSON for future reuse
    export_upd, export_msg = gd.editor_export_json(state, json_text)
    exported_path = Path(export_upd["value"])
    assert exported_path.is_file()
    assert exported_path.name == "zones_cam_demo.json"
    assert export_upd["visible"] is True

    # Reload exported JSON into a fresh state
    fresh_state = {"frame_bgr": frame, "frame_size": (640, 360), "profile": None, "draft": []}
    reloaded_state, _, _, reloaded_table, _, reloaded_json, _ = gd.editor_load_json_file(
        str(exported_path), fresh_state, "NEAR_ENTRY"
    )
    assert len(reloaded_table) == 1
    assert "NEAR_ENTRY" in json.loads(reloaded_json)["zones"]

    # Delete polygon leaves empty JSON text (safe for starting session without zones)
    cleared_state, _, _, cleared_table, _, cleared_json, _ = gd.editor_delete_polygon(
        reloaded_state, "zones:NEAR_ENTRY", "NEAR_ENTRY"
    )
    assert cleared_table.empty
    assert cleared_json == ""


def test_dashboard_builds_without_binding_errors():
    import gradio_dashboard as gd

    demo = gd.build_dashboard()
    assert demo is not None


class ZoneEditorTests(unittest.TestCase):
    def test_add_delete_and_summarize(self):
        test_add_delete_and_summarize_zones()

    def test_colors(self):
        test_semantic_zone_colors_are_distinct()

    def test_min_points(self):
        test_add_polygon_rejects_fewer_than_three_points()

    def test_inline_draw_export_reload(self):
        test_dashboard_inline_zone_editor_draw_export_and_reload()

    def test_build_dashboard(self):
        test_dashboard_builds_without_binding_errors()

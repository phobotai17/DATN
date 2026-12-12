"""Tests for visual zone editor helpers and overlay renderer."""
import json

import numpy as np
import pytest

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
    with pytest.raises(ValueError):
        add_polygon_to_profile(None, (640, 360), kind="zones", name="CORE", points=[[10, 10], [20, 20]])

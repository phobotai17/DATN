"""Append confirmed intersection crossings without emitting per-frame rows."""

import csv

import cv2
import numpy as np


FIELDS = ("time_s", "event", "track_id", "vehicle_class", "entry_time_s",
          "exit_time_s", "entry_lane_id", "exit_lane_id", "dwell_s")


def supports_intersection_events(profile) -> bool:
    """Return True if profile defines an intersection core boundary (list or dict format)."""
    if not isinstance(profile, dict):
        return False
    zones = profile.get("zones")
    if isinstance(zones, list):
        return bool(profile.get("intersection_polygon")) and any(
            isinstance(z, dict) and z.get("entry_lane_id") for z in zones
        )
    if isinstance(zones, dict):
        return bool(profile.get("intersection_polygon")) or any(
            str(k).upper() == "CORE" for k in zones
        )
    return False


class IntersectionEvents:
    def __init__(self, stream, profile, max_gap_s=1.5):
        self.stream = stream
        self.writer = csv.DictWriter(stream, FIELDS)
        self.writer.writeheader()
        stream.flush()

        zones = profile.get("zones")
        boundary_pts = profile.get("intersection_polygon")
        if boundary_pts is None and isinstance(zones, dict):
            boundary_pts = next(
                (poly for k, poly in zones.items() if str(k).upper() == "CORE"),
                None,
            )
        if boundary_pts is None:
            raise ValueError("IntersectionEvents requires intersection_polygon or a CORE zone.")
        self.boundary = np.asarray(boundary_pts, dtype=np.float32)

        if isinstance(zones, list):
            self.entry_lanes = {zone["zone_id"]: zone.get("entry_lane_id") for zone in zones}
            self.entry_gates = {}
            raw_exits = profile.get("exit_gates", {})
        elif isinstance(zones, dict):
            self.entry_lanes = {}
            raw_entries = profile.get("entry_gates") or {
                k: v for k, v in zones.items()
                if "ENTRY" in str(k).upper() or str(k).upper().endswith("_IN")
            }
            self.entry_gates = {lane: np.asarray(shape, dtype=np.float32) for lane, shape in raw_entries.items()}
            raw_exits = profile.get("exit_gates") or {
                k: v for k, v in zones.items()
                if "EXIT" in str(k).upper() or str(k).upper().endswith("_OUT")
            }
        else:
            self.entry_lanes = {}
            self.entry_gates = {}
            raw_exits = profile.get("exit_gates", {})

        self.exit_gates = {lane: np.asarray(shape, dtype=np.float32)
                           for lane, shape in raw_exits.items()}
        self.max_gap_s = max_gap_s
        self.tracks = {}
        self.rows = []

    def update(self, timestamp, tracks):
        self.tracks = {tid: state for tid, state in self.tracks.items()
                       if timestamp - state["seen"] <= self.max_gap_s}
        changed = False
        for track in tracks:
            tid = track["track_id"]
            point = (float(track["x"]), float(track["y"]))
            distance = cv2.pointPolygonTest(self.boundary, point, True)
            state = self.tracks.setdefault(tid, {"inside": None, "entry": None, "lane": None})
            state["seen"] = timestamp
            if track.get("origin_zone_id"):
                state["lane"] = self.entry_lanes.get(track["origin_zone_id"])
            elif self.entry_gates:
                for lane_name, gate_poly in self.entry_gates.items():
                    if cv2.pointPolygonTest(gate_poly, point, False) >= 0:
                        state["lane"] = lane_name
                        break
            if abs(distance) < 2:
                continue
            inside = distance > 0
            previous = state["inside"]
            if previous is not None and previous != inside:
                exit_lane = None
                if inside:
                    state["entry"] = timestamp
                else:
                    gates = [lane for lane, polygon in self.exit_gates.items()
                             if any(cv2.pointPolygonTest(polygon, p, False) >= 0
                                    for p in (state["point"], point))]
                    exit_lane = gates[0] if len(gates) == 1 else None
                entry = state["entry"]
                entry_lane_id = state["lane"] or ("unknown" if self.entry_gates else None)
                row = dict(
                    time_s=timestamp, event="enter" if inside else "exit", track_id=tid,
                    vehicle_class=track["loai"], entry_time_s=entry,
                    exit_time_s=None if inside else timestamp, entry_lane_id=entry_lane_id,
                    exit_lane_id=exit_lane,
                    dwell_s=timestamp - entry if not inside and entry is not None else None,
                )
                self.writer.writerow(row)
                self.rows.append(row)
                changed = True
                if not inside:
                    state["entry"] = state["lane"] = None
            state["point"], state["inside"] = point, inside
        if changed:
            self.stream.flush()

"""Export observed vehicle visits and GRU evaluation data from a fixed camera video."""
import argparse
from collections import Counter
from contextlib import ExitStack
import csv
from importlib.util import module_from_spec, spec_from_file_location
import json
import math
from pathlib import Path
from tempfile import TemporaryDirectory

import cv2
import numpy as np

from src.origin_zones import polygon
from src.video_analysis import ROOT, closing_capture, inference_device, video_info
from src.visit_forecast import Visit, VisitSession


# Edges are indexed from each vertex to the next, wrapping at the end.
VIDEO2H = {
    "frame_size": [640, 360],
    "intersection_polygon": [[124, 151], [406, 191], [411, 97], [264, 38], [144, 35]],
    "entry_edges": {"0": "near", "2": "right", "3": "far", "4": "left"},
    "shared_gate_edge": 4,
    # An optional final pair pins the divider at the junction and farther away.
    # Drawn from the first frame. The left approach uses a shared gate.
    "lane_overlay": {
        "Near": [[122, 151], [405, 192], [103, 325], [577, 325],
                 [297.5, 177], [418.5, 325]],
        "Right": [[375, 84], [411, 126], [493, 110], [477, 157]],
        "Far": [[144, 35], [264, 38], [137, 3], [224, 3]],
    },
}
PACKAGE = ROOT / "data/goi_ban_giao_B"


def lane_geometry(approaches, size):
    """Build the same polygons for visualization and track classification."""
    colors = [(255, 200, 65), (100, 225, 100), (190, 100, 255), (70, 175, 255)]
    lanes = []
    for index, (name, geometry) in enumerate(approaches.items()):
        anchors = np.asarray(geometry, dtype=float)
        if (anchors.shape not in {(4, 2), (6, 2)} or not np.isfinite(anchors).all()
                or (anchors < 0).any() or (anchors >= size).any()):
            raise ValueError(f"Invalid lane anchors for {name}")
        inner_a, inner_b, outer_a, outer_b = anchors[:4]
        inner_middle, outer_middle = (inner_a + inner_b) / 2, (outer_a + outer_b) / 2
        if len(anchors) == 6:
            inner_middle, outer_middle = anchors[4:]
        polygons = (
            [inner_a, inner_middle, outer_middle, outer_a],
            [inner_middle, inner_b, outer_b, outer_middle],
        )
        color = colors[index % len(colors)]
        for direction, vertices in zip(("IN", "OUT"), polygons):
            points = np.asarray(vertices, dtype=np.float32)
            if not cv2.isContourConvex(points):
                raise ValueError(f"Invalid lane polygon for {name} {direction}")
            lanes.append((f"L{len(lanes) + 1}", name, direction, color, points))
    return lanes


def draw_lane_overlay(frame, lanes):
    """Draw the configured lanes over a two-times frame preview."""
    view = cv2.resize(frame, None, fx=2, fy=2, interpolation=cv2.INTER_LINEAR)
    fill = view.copy()
    guides = [(lane, name, direction, color, np.rint(points * 2).astype(np.int32))
              for lane, name, direction, color, points in lanes]
    for _, _, _, color, points in guides:
        cv2.fillConvexPoly(fill, points, color)
    cv2.addWeighted(fill, .30, view, .70, 0, dst=view)
    for lane, _, direction, color, points in guides:
        cv2.polylines(view, [points], True, color, 3, cv2.LINE_AA)
        inner = points[:2].mean(axis=0)
        outer = points[2:].mean(axis=0)
        start, end = (outer, inner) if direction == "IN" else (inner, outer)
        delta = end - start
        cv2.arrowedLine(view, tuple((start + .18 * delta).astype(int)),
                        tuple((start + .78 * delta).astype(int)), color, 4, cv2.LINE_AA,
                        tipLength=.23)
        label = tuple(((inner + outer) / 2 + [-20, 8]).astype(int))
        cv2.putText(view, lane, label, cv2.FONT_HERSHEY_SIMPLEX, .72,
                    (20, 20, 20), 5, cv2.LINE_AA)
        cv2.putText(view, lane, label, cv2.FONT_HERSHEY_SIMPLEX, .72,
                    (255, 255, 255), 2, cv2.LINE_AA)

    panel = np.full((view.shape[0], 340, 3), (28, 26, 23), dtype=np.uint8)
    font = cv2.FONT_HERSHEY_SIMPLEX
    cv2.putText(panel, f"{len(lanes)} LANE GUIDES", (20, 46), font, .72,
                (255, 255, 255), 2, cv2.LINE_AA)
    for index, (_, name, _, color, _) in enumerate(lanes[::2]):
        y = 105 + 105 * index
        cv2.rectangle(panel, (21, y - 17), (37, y), color, -1)
        cv2.putText(panel, name.upper(), (50, y), font, .75, color, 2, cv2.LINE_AA)
        cv2.putText(panel, f"L{index * 2 + 1}  IN     L{index * 2 + 2}  OUT",
                    (50, y + 32), font, .61, (235, 235, 235), 1, cv2.LINE_AA)
    cv2.putText(panel, "Yellow outline: counting area", (20, 556), font, .53,
                (0, 220, 255), 1, cv2.LINE_AA)
    cv2.putText(panel, "Draft lane guides", (20, 596), font, .57, (220, 220, 220), 1, cv2.LINE_AA)
    return view, panel


def entry_origin(before, after, boundary, entry_edges):
    motion = after - before
    edges = np.roll(boundary, -1, axis=0) - boundary
    offset = boundary - before
    cross = lambda a, b: a[..., 0] * b[..., 1] - a[..., 1] * b[..., 0]
    with np.errstate(divide="ignore", invalid="ignore"):
        fraction = cross(offset, edges) / cross(motion, edges)
        along = cross(offset, motion) / cross(motion, edges)
    hits = np.flatnonzero((fraction >= 0) & (fraction <= 1) & (along >= 0) & (along <= 1))
    if hits.size:
        return entry_edges.get(int(hits[np.argmax(fraction[hits])]), "unknown")
    return "unknown"


def export(args, tracker_factory=None, camera_profile=None):
    fps, total_frames, size = video_info(args.video)
    profile = json.loads(args.profile.read_text(encoding="utf-8-sig")) if args.profile else (camera_profile or VIDEO2H)
    if tuple(profile["frame_size"]) != tuple(size):
        raise ValueError("Profile frame_size must match the decoded video.")
    boundary = polygon(profile["intersection_polygon"], size)
    lanes = lane_geometry(profile.get("lane_overlay", {}), size)
    lane_gates = {label: name.casefold() for label, name, _, _, _ in lanes}
    entry_edges = {int(edge): name for edge, name in profile["entry_edges"].items()}
    if ((not entry_edges and not profile.get("zones")) or any(edge < 0 or edge >= len(boundary) for edge in entry_edges)
            or any(not isinstance(name, str) or not name.strip() or name in {"unknown", "total"}
                   for name in entry_edges.values())):
        raise ValueError("Specify valid boundary edge indices and origin names.")
    channels = [*dict.fromkeys(entry_edges.values()), "unknown"]
    notebook_zones = profile.get("zones", {})
    if notebook_zones:
        channels = [*dict.fromkeys(z["arm"].lower() for z in notebook_zones.values() if "arm" in z), "unknown"]
        lane_gates = {key: z["arm"].lower() for key, z in notebook_zones.items() if "arm" in z}
    shared_gate_edge = profile.get("shared_gate_edge")
    if shared_gate_edge is not None and shared_gate_edge not in entry_edges:
        raise ValueError("The shared gate must be a named boundary edge.")
    group = {name: index for index, name in enumerate(channels)}
    out = args.out
    out.mkdir(parents=True)
    (out / "camera_profile.json").write_text(json.dumps(profile, indent=2), encoding="utf-8")

    with ExitStack() as stack:
        capture = stack.enter_context(closing_capture(args.video, cv2))
        ok, frame = capture.read()
        if not ok:
            raise RuntimeError("Could not decode the first video frame.")
        overlay = frame.copy()
        points = boundary.astype(np.int32)
        if notebook_zones:
            for name, z in notebook_zones.items():
                points = np.rint(np.array(z["polygon"]) * size).astype(np.int32)
                color = {"core": (0,0,255), "entry": (0,200,0), "exit": (255,120,0), "side": (0,200,255)}[z["role"]]
                cv2.polylines(overlay, [points], True, color, 1)
                cv2.putText(overlay, name, tuple(points.mean(0).astype(int)), cv2.FONT_HERSHEY_SIMPLEX, .35, color, 1)
            a, b = np.rint(np.array(profile["count_line"]) * size).astype(int)
            cv2.line(overlay, a, b, (0,255,255), 2)
        elif lanes:
            overlay, panel = draw_lane_overlay(frame, lanes)
            points *= 2
            cv2.polylines(overlay, [points], True, (0, 220, 255), 2, cv2.LINE_AA)
            if shared_gate_edge is not None:
                a, b = points[shared_gate_edge], points[(shared_gate_edge + 1) % len(points)]
                color = (70, 175, 255)
                cv2.line(overlay, a, b, (25, 25, 25), 10, cv2.LINE_AA)
                cv2.line(overlay, a, b, color, 5, cv2.LINE_AA)
                midpoint = (a + b) // 2
                cv2.putText(overlay, "LEFT GATE", tuple(midpoint + [-150, 0]),
                            cv2.FONT_HERSHEY_SIMPLEX, .65, color, 2, cv2.LINE_AA)
                cv2.putText(panel, "LEFT GATE", (20, 420), cv2.FONT_HERSHEY_SIMPLEX,
                            .75, color, 2, cv2.LINE_AA)
                cv2.putText(panel, "Shared line: IN / OUT", (20, 453), cv2.FONT_HERSHEY_SIMPLEX,
                            .61, (235, 235, 235), 1, cv2.LINE_AA)
            overlay = np.hstack([overlay, panel])
        else:
            cv2.polylines(overlay, [points], True, (0, 220, 255), 2)
            for edge, name in entry_edges.items():
                a, b = points[edge], points[(edge + 1) % len(points)]
                cv2.line(overlay, a, b, (0, 230, 0), 2)
                cv2.putText(overlay, name, (a + b) // 2, cv2.FONT_HERSHEY_SIMPLEX,
                            .55, (255, 255, 255), 2)
        ok, encoded = cv2.imencode(".jpg", overlay)
        if not ok:
            raise RuntimeError("Could not encode the profile preview.")
        (out / "zones_preview.jpg").write_bytes(encoded.tobytes())
        if args.preview_only:
            return

        device = inference_device() if args.device == "auto" else args.device
        if tracker_factory is not None:
            pipe = tracker_factory(profile, fps, size, device)
        else:
            spec = spec_from_file_location("person_a_pipeline", PACKAGE / "src/traffic_pipeline.py")
            module = module_from_spec(spec)
            spec.loader.exec_module(module)
            temp = Path(stack.enter_context(TemporaryDirectory()))
            pipe = module.TrafficPipeline(str(PACKAGE / "models/best_v2.pt"),
                                         cfg={"device": device, "half": device.startswith("cuda"),
                                              "stride": args.stride, "imgsz": (384, 640),
                                              "wrongway_enabled": False},
                                         tracker_yaml=str(temp / "tracker.yaml"))
            pipe._setup_fps(fps)
        tracks_csv = csv.writer(stack.enter_context((out / "trajectories.csv").open("w", newline="", encoding="utf-8")))
        tracks_csv.writerow(["frame", "time_s", "track_id", "class", "confidence", "x", "y", "inside", "origin", "lane"])

        active, previous, visits = {}, {}, []
        events = []
        limit = min(total_frames, math.ceil(args.seconds * fps)) if args.seconds else total_frames
        decoded = processed = 0
        while ok and decoded < limit:
            frame_index = decoded
            decoded += 1
            if frame_index % args.stride == 0:
                t = frame_index / fps
                processed += 1
                rows = pipe.process_frame(frame, frame_index, annotate=False)["tracks"]
                current = {}
                for row in rows:
                    track = row["track_id"]
                    point = np.array([(row["x1"] + row["x2"]) / 2, row["y2"]])
                    xy = tuple(point)
                    inside = cv2.pointPolygonTest(boundary, xy, False) >= 0
                    lane = next((label for label, _, _, _, poly in lanes
                                 if cv2.pointPolygonTest(poly, xy, False) >= 0), "")
                    if notebook_zones:
                        lane = row["zone"] or ""
                        inside = lane == "CORE"
                    prior = previous.get(track)
                    origin = "unknown"
                    if inside:
                        if track not in active:
                            entered = prior is not None and not prior[1]
                            if entered:
                                origin = (lane_gates.get(prior[2], "unknown") if notebook_zones else
                                          entry_origin(prior[0], point, boundary, entry_edges))
                                events.append((t, track, origin, "enter", origin, prior[2]))
                            active[track] = (t, origin, entered)
                        origin = active[track][1]
                    elif track in active:
                        start, origin, entered = active.pop(track)
                        visits.append((track, origin, start, t, entered, True))
                        gate = (lane_gates.get(lane, "unknown") if notebook_zones else
                                entry_origin(point, prior[0], boundary, entry_edges))
                        events.append((t, track, origin, "exit", gate, lane))
                    current[track] = (point, inside, lane)
                    tracks_csv.writerow([frame_index, t, track, row["loai"], row["conf"],
                                         *point, int(inside), origin, lane])
                for track in list(active.keys() - current.keys()):
                    start, origin, entered = active.pop(track)
                    visits.append((track, origin, start, t, entered, False))
                previous = current
            if decoded % max(1, round(fps * 60)) == 0:
                print(f"{decoded / fps:.0f}s / {limit / fps:.0f}s, {processed} frames tracked", flush=True)
            if decoded < limit:
                ok, frame = capture.read()
        if decoded < limit:
            raise RuntimeError(f"Video decode stopped at frame {decoded} of {limit}.")
        duration = decoded / fps
        visits.extend((track, origin, start, duration, entered, False)
                      for track, (start, origin, entered) in active.items())

    visits.sort(key=lambda row: (row[2], row[0]))
    write_csv(out / "visits.csv", ["track_id", "origin", "start_s", "end_s", "observed_entry", "observed_exit"],
              ((*row[:4], int(row[4]), int(row[5])) for row in visits))
    events = [(time, track, origin, event, gate, lane if lane_gates.get(lane) == gate else "")
              for time, track, origin, event, gate, lane in sorted(events)]
    write_csv(out / "intersection_events.csv", ["time_s", "track_id", "origin", "event", "gate", "lane"],
              events)
    gate_counts = Counter((int(time // 60), gate, event) for time, _, _, event, gate, _ in events)
    write_csv(out / "gate_counts.csv", ["minute", "gate", "arrivals", "departures"],
              ((minute, gate, gate_counts[minute, gate, "enter"], gate_counts[minute, gate, "exit"])
               for minute in range(math.ceil(duration / 60)) for gate in channels))
    minutes = int(duration // 60)
    stop = minutes * 60
    session = VisitSession([Visit(str(track), group[origin], start, min(end, stop), entered, exited and end < stop)
                            for track, origin, start, end, entered, exited in visits if start < stop],
                           minutes, len(channels))
    minute_fields = ["minute", "channel", "occupancy_mean", "arrivals", "departures"]
    summary_rows = []
    target_rows = []
    for name in [*channels, "total"]:
        indices = slice(None) if name == "total" else slice(group[name], group[name] + 1)
        occupancy = session.minutes[:, indices].sum(axis=1)
        arrivals, departures = np.split(session.flows, 2, axis=1)
        summary_rows.extend((m, name, occupancy[m], int(arrivals[m, indices].sum()),
                             int(departures[m, indices].sum())) for m in range(minutes))
        target_rows.extend((m, name, occupancy[m:m+3].mean()) for m in range(15, minutes - 2))
    write_csv(out / "minutes.csv", minute_fields, summary_rows)
    write_csv(out / "targets_180s.csv", ["forecast_minute", "channel", "target_occupancy_mean"], target_rows)
    stats = {"video": str(args.video.resolve()), "fps": fps, "device": device, "stride": args.stride,
             "duration_s": duration, "decoded_frames": decoded, "processed_frames": processed,
             "complete_minutes": minutes, "forecast_origins": max(0, minutes - 17),
             "visits_by_origin": dict(Counter(row[1] for row in visits)),
             "observed_entries": sum(row[4] for row in visits), "observed_exits": sum(row[5] for row in visits)}
    (out / "summary.json").write_text(json.dumps(stats, indent=2), encoding="utf-8")
    print(json.dumps(stats, indent=2), flush=True)


def write_csv(path, fields, rows):
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(fields)
        writer.writerows(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("video", type=Path)
    parser.add_argument("--profile", type=Path, help="Per-video JSON profile; built-in profile is for video2h.mp4.")
    parser.add_argument("--out", type=Path, help="New output directory.")
    parser.add_argument("--device", default="auto")
    parser.add_argument("--stride", type=int, default=1, help="Process every Nth frame.")
    parser.add_argument("--seconds", type=float, help="Limit a smoke run to N seconds.")
    parser.add_argument("--preview-only", action="store_true")
    args = parser.parse_args()
    if not args.video.is_file():
        parser.error("Provide an existing video.")
    if args.profile is None and args.video.name.casefold() != "video2h.mp4":
        parser.error("Supply --profile for a different video.")
    if args.stride < 1 or (args.seconds is not None and (not math.isfinite(args.seconds) or args.seconds <= 0)):
        parser.error("Stride and seconds must be positive.")
    args.out = args.out or ROOT / "results" / f"{args.video.stem}_gru_data"
    export(args)


if __name__ == "__main__":
    main()

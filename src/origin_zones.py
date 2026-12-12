"""Count observed track footpoints in the reference pixels of one camera/session."""
import math

import cv2
import numpy as np


def vertices(value, size, minimum):
    points = np.asarray(value, dtype=np.float64)
    if (points.ndim != 2 or points.shape[1] != 2 or len(points) < minimum
            or not np.isfinite(points).all() or (points < 0).any() or (points >= size).any()):
        raise ValueError("Invalid geometry in reference-frame pixels")
    return points


def polygon(value, size):
    points = vertices(value, size, 3).astype(np.float32)
    if cv2.contourArea(points) < 1:
        raise ValueError("Empty polygon")
    return points


class OriginZoneCounter:
    """Create a new counter on tracker reset, camera change or session change."""

    def __init__(self, profile, margin_px=2, max_gap_s=1.5):
        size = np.asarray(profile["frame_size"], dtype=float)
        if (profile["schema_version"] != 1 or size.shape != (2,)
                or not np.isfinite(size).all() or (size <= 0).any()):
            raise ValueError("Expected a version 1 camera profile with a valid frame size")
        if not all(math.isfinite(v) and v > 0 for v in (margin_px, max_gap_s)):
            raise ValueError("Expected positive margin and maximum gap")
        self.boundary = polygon(profile["intersection_polygon"], size)
        self.zones = {}
        for zone in profile["zones"]:
            name = zone["zone_id"]
            line = vertices(zone["entry_line"], size, 2)
            if len(line) != 2 or not name or name in self.zones:
                raise ValueError("Expected unique zone IDs and two line endpoints")
            tangent = line[1] - line[0]
            normal = np.asarray(zone["entry_direction"], dtype=float)
            if normal.shape != (2,) or not np.isfinite(normal).all() or not np.linalg.norm(normal):
                raise ValueError("Invalid entry direction")
            normal = normal / np.linalg.norm(normal)
            length = np.linalg.norm(tangent)
            if not length or abs(normal @ tangent) > 1e-6 * length:
                raise ValueError("Expected a nonzero entry line perpendicular to entry direction")
            self.zones[name] = (line[0], tangent / length, length, normal, polygon(zone["polygon"], size))
        if not self.zones:
            raise ValueError("Expected at least one zone")
        self.margin = margin_px
        self.max_gap = max_gap_s
        self.previous = {}
        self.confirmed = {}
        self.time = None

    def update(self, time_s, footpoints):
        """Map unique track IDs to (x,y) for one observed frame, including empty frames."""
        if not math.isfinite(time_s) or (self.time is not None and time_s <= self.time):
            raise ValueError("Frame times must increase")
        previous = self.previous if self.time is not None and time_s - self.time <= self.max_gap else {}
        counts = dict.fromkeys(self.zones, 0)
        confirmed = {track: entry for track, entry in self.confirmed.items()
                     if time_s - entry[1] <= self.max_gap}
        current = {}
        present = {}
        origins = {}
        total = unknown = 0
        for track, xy in footpoints.items():
            point = np.asarray(xy, dtype=float)
            if point.shape != (2,) or not np.isfinite(point).all():
                raise ValueError("Invalid track footpoint")
            last, origin, old_states = previous.get(track, (point, None, {}))
            if track in confirmed:
                origin = confirmed[track][0]
            states = {}
            entered = []
            if origin is None:
                for name, (start, tangent, length, normal, _) in self.zones.items():
                    before = (last - start) @ normal
                    after = (point - start) @ normal
                    armed, crossed = old_states.get(name, (False, False))
                    if after <= -self.margin:
                        armed, crossed = True, False
                    if after < 0:
                        crossed = False
                    if armed and before <= 0 < after:
                        hit = last + (point - last) * (-before / (after - before))
                        crossed = 0 <= (hit - start) @ tangent <= length
                    if after >= self.margin:
                        if armed and crossed:
                            entered.append(name)
                        armed, crossed = False, False
                    states[name] = armed, crossed
                if len(entered) == 1:
                    origin = entered[0]
            current[track] = point, origin, states
            origins[track] = origin
            if origin is not None:
                confirmed[track] = origin, time_s
            location = tuple(map(float, point))
            if cv2.pointPolygonTest(self.boundary, location, False) >= 0:
                total += 1
                unknown += origin is None
                if origin and cv2.pointPolygonTest(self.zones[origin][-1], location, False) >= 0:
                    counts[origin] += 1
                    present[track] = origin
        self.previous, self.confirmed, self.time = current, confirmed, time_s
        return dict(zones=counts, total=total, unknown_origin=unknown, origins=origins, present=present)

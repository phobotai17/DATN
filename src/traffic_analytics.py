"""Camera-specific measurements from tracks; no detector or UI dependencies."""
from collections import Counter, deque
from copy import deepcopy
import cv2
import numpy as np


def camera_profile(profile, width, height):
    """Convert the notebook's normalized zone objects once the video size is known."""
    p = deepcopy(profile)
    if not isinstance(p, dict):
        raise ValueError("JSON vùng phải là một đối tượng.")
    size = np.array([width, height])
    zones = p.get("zones")
    if isinstance(zones, dict) and any(isinstance(z, dict) for z in zones.values()):
        p.setdefault("frame_size", size.tolist())
        p["zone_roles"] = {}
        directions = p.setdefault("directions", {})
        if not isinstance(directions, dict):
            raise ValueError("directions must be an object")
        for name, zone in zones.items():
            if not isinstance(zone, dict) or "polygon" not in zone:
                raise ValueError(f"Thiếu polygon cho vùng {name}")
            role = zone.get("role", "side")
            p["zone_roles"][name] = role
            if role in ("entry", "exit") and "vector" in zone and name not in directions:
                # Notebook vectors are in normalized image coordinates.
                vector = np.asarray(zone["vector"], float)
                if vector.shape != (2,):
                    raise ValueError(f"Invalid lane vector: {name}")
                directions[name] = (vector * size).tolist()
            points = np.asarray(zone["polygon"], float)
            if (points.ndim != 2 or points.shape[1] != 2 or not np.isfinite(points).all()
                    or (points < 0).any() or (points > 1).any()):
                raise ValueError(f"Tọa độ vùng {name} phải nằm trong [0, 1].")
            zones[name] = np.minimum(points * size, size-1).tolist()
    p = validate_profile(p)
    if tuple(p["frame_size"]) != (width, height):
        raise ValueError(f"Cấu hình vùng không khớp video {width} × {height}.")
    if "count_line" in p:
        line = np.asarray(p["count_line"], float)
        if line.shape != (2, 2) or not np.isfinite(line).all() or (line < 0).any():
            raise ValueError("count_line cần hai điểm [x, y].")
        if (line <= 1).all():
            line = np.minimum(line * size, size-1)
        if (line >= size).any() or line[0,1] != line[1,1] or line[0,0] == line[1,0]:
            raise ValueError("Cần vạch đếm ngang có hai đầu khác nhau trong ảnh.")
        p["count_line"] = sorted(line.tolist())
    return p


def validate_profile(profile):
    if not isinstance(profile, dict):
        raise ValueError('Camera profile must be a JSON object.')
    p = deepcopy(profile)
    size = np.asarray(p.get('frame_size', []), dtype=float)
    if size.shape != (2,) or not np.isfinite(size).all() or (size <= 0).any():
        raise ValueError('frame_size must contain positive width and height.')
    zones = p.get('zones', {})
    if isinstance(zones, list):
        from src.origin_zones import OriginZoneCounter
        OriginZoneCounter(p)
        zones = {zone['zone_id']: zone['polygon'] for zone in zones}
    for field in ('zones', 'entry_gates', 'exit_gates', 'parking_zones'):
        shapes = zones if field == 'zones' else p.get(field, {})
        if not isinstance(shapes, dict):
            raise ValueError(f'{field} must map names to polygons.')
        for name, vertices in shapes.items():
            poly = np.asarray(vertices, dtype=np.float32)
            if (not name or poly.ndim != 2 or poly.shape[1] != 2 or len(poly) < 3
                    or not np.isfinite(poly).all() or (poly < 0).any()
                    or (poly >= size).any() or abs(cv2.contourArea(poly)) < 1):
                raise ValueError(f'Invalid polygon: {name}')
    if not p.get('zones'):
        raise ValueError('At least one density zone is required.')
    if p.get('homography') is not None:
        h = np.asarray(p['homography'], dtype=float)
        if h.shape != (3, 3) or not np.isfinite(h).all() or abs(np.linalg.det(h)) < 1e-12:
            raise ValueError('homography must be an invertible 3x3 pixel-to-metre matrix.')
    if not isinstance(p.get('directions', {}), dict):
        raise ValueError('directions must be an object keyed by zone name.')
    for name, vector in p.get('directions', {}).items():
        v = np.asarray(vector, float)
        if name not in zones or v.shape != (2,) or not np.isfinite(v).all() or np.linalg.norm(v) == 0:
            raise ValueError('directions must contain nonzero image-space vectors for named zones.')
    return p


def merge_alerts(history, updates):
    """Keep the strongest direction per track, preserving independent events."""
    for event in updates:
        if event["event"] == "zone_wrong_way":
            for old in list(history):
                if old["track_id"] == event["track_id"] and old["event"] == "lane_encroachment":
                    history.remove(old)
        history.append(event)


class TrafficAnalytics:
    def __init__(self, profile, *, min_peers=5, persistence=1., speed_ratio=1.8,
                 mad_multiplier=3.5, peer_radius=.15, max_gap=1.5, direction_enabled=True):
        self.profile = validate_profile(profile)
        self.size = np.array(self.profile['frame_size'], float)
        shapes = dict(self.profile)
        self.origin_counter = None
        if isinstance(shapes['zones'], list):
            from src.origin_zones import OriginZoneCounter
            self.origin_counter = OriginZoneCounter(self.profile, max_gap_s=max_gap)
            shapes['zones'] = {z['zone_id']: z['polygon'] for z in shapes['zones']}
        self.polygons = {key: {name: np.asarray(poly, np.float32) for name, poly in shapes.get(key, {}).items()}
                         for key in ('zones', 'entry_gates', 'exit_gates', 'parking_zones')}
        self.direction_enabled = direction_enabled
        self.roles = self.profile.get("zone_roles", {})
        self.axes = {name: np.asarray(v, float)/np.linalg.norm(v)
                     for name, v in self.profile.get("directions", {}).items()
                     if self.roles.get(name) not in ("core", "side")}
        self.dividers = {}
        polygons = self.polygons["zones"]
        for name in self.axes:
            edges = []
            for other in self.axes:
                if self.axes[name] @ self.axes[other] > -.7:
                    continue
                # Only shared borders of opposite lanes, never a kerb or zebra crossing.
                for a, b in zip(polygons[name], np.roll(polygons[name], -1, axis=0)):
                    if any(np.allclose(a, v) and np.allclose(b, u) for u, v in
                           zip(polygons[other], np.roll(polygons[other], -1, axis=0))):
                        edges.append((a, b))
            if edges:
                self.dividers[name] = edges
        self.h = self.profile.get('homography')
        self.unit = 'km/h' if self.h is not None else 'px/s'
        self.min_peers, self.persistence = int(min_peers), float(persistence)
        if self.min_peers < 3 or self.persistence <= 0 or speed_ratio <= 1:
            raise ValueError('Require at least 3 peers, positive persistence and speed ratio >1.')
        self.ratio, self.mad_multiplier = float(speed_ratio), float(mad_multiplier)
        self.radius, self.max_gap = peer_radius, max_gap
        self.states, self.alerts, self.movements = {}, [], []
        self.last_time = None

    def region(self, point, kind='zones'):
        # First polygon owns a shared edge: presence is never counted twice.
        return next((name for name, poly in self.polygons[kind].items()
                     if cv2.pointPolygonTest(poly, tuple(map(float, point)), False) >= 0), '')

    def position(self, point):
        if self.h is None:
            return point
        value = np.asarray(self.h) @ np.array([*point, 1.])
        if abs(value[2]) < 1e-8:
            return None
        return value[:2] / value[2]

    def turn_angle(self, history):
        if len(history) < 5 or history[-1][0] - history[0][0] < .7:
            return None
        middle = (history[0][0] + history[-1][0]) / 2
        mid = min(range(1, len(history) - 1), key=lambda i: abs(history[i][0] - middle))
        t0, p0 = history[0]
        tm, pm = history[mid]
        t1, p1 = history[-1]
        if min(tm - t0, t1 - tm) < .25:
            return None
        before, after = (pm - p0) / (tm - t0), (p1 - pm) / (t1 - tm)
        a, b = np.linalg.norm(before), np.linalg.norm(after)
        if min(a, b) < max(5., self.size[1] * .02):
            return None
        angle = float(np.degrees(np.arccos(np.clip((before @ after) / (a * b), -1, 1))))
        return angle if angle >= 55 else None

    def lane_severity(self, zone, samples, reverse_px, cosine):
        """Estimate footprint and perspective using the lane width at each box bottom."""
        if zone not in self.dividers:
            return dict(event="zone_wrong_way", level="red", reason="direction_only")
        poly = self.polygons["zones"][zone].astype(float)
        edges = list(zip(poly, np.roll(poly, -1, axis=0)))
        measurements = []
        for _, (x, y), width, _, _ in samples:
            y = min(y, self.size[1]-1.001)
            def intersections(lines):
                return sorted(a[0]+(y-a[1])*(b[0]-a[0])/(b[1]-a[1])
                              for a,b in lines if min(a[1],b[1]) <= y < max(a[1],b[1]))
            cuts = intersections(edges)
            borders = intersections(self.dividers[zone])
            if not borders or width <= 0:
                continue
            for left, right in zip(cuts[::2], cuts[1::2]):
                if left <= x <= right and right-left > 1:
                    overlap = min(right,x+width/2)-max(left,x-width/2)
                    depth = min(abs(x-b) for b in borders)
                    measurements.append((overlap/width, depth/(right-left), right-left))
                    break
        if len(measurements) < .6*len(samples):
            return dict(event="lane_encroachment", level="yellow", reason="limited_geometry")
        values = np.asarray(measurements)
        share, depth, width = np.median(values, axis=0)
        travel = reverse_px/width
        # Require clearance from both the divider and the outer curb.
        inside = np.mean((values[:,0] >= .75) & (values[:,1] >= .10) & (values[:,1] <= .90))
        # Footpoints barely over the centreline can be box jitter during queuing.
        # The opposite edge (kerb) must not be treated as the centreline.
        if depth < .04 and share < .70 and travel < .15:
            return None
        # At the outer edge a box can extend beyond the road polygon.
        # Require sustained, nearly opposite motion and majority footprint support.
        outer = np.mean((values[:,0] >= .65) & (values[:,1] > .90))
        curb_reverse = (outer >= .60 and travel >= .40 and
                        samples[-1][0] - samples[0][0] >= .80 and
                        cosine <= np.cos(np.deg2rad(160)))
        # A vehicle returning to its own lane can lose depth before confirmation.
        # Require a near-complete footprint for most of the observed window.
        returning = (inside >= .50 and depth >= .10 and depth <= .90 and
                     np.mean(values[:,0] >= .95) >= 2/3 and travel >= .15)
        strong = (inside >= .60 and travel >= .15) or curb_reverse or returning
        return dict(event="zone_wrong_way" if strong else "lane_encroachment",
                    level="red" if strong else "yellow",
                    reason="outer_reverse" if curb_reverse else "sustained_reverse" if strong else (("outer_edge" if depth > .75 else "near_divider") if inside < .60 else "short_reverse"),
                    box_share=round(float(share),3), lane_depth=round(float(depth),3),
                    reverse_widths=round(float(travel),3), deep_fraction=round(float(inside),3))

    @staticmethod
    def same_vehicle(first, second):
        """Conservative suppression only for persistently overlapping full boxes."""
        def boxes(lane):
            return {t:(x-w/2, y1, x+w/2, y) for t,(x,y),w,y1,_ in lane if y1 is not None}
        a,b=boxes(first),boxes(second)
        common=sorted(a.keys() & b.keys())
        if len(common)<5 or common[-1]-common[0]<.3:
            return False
        overlaps=[]
        for t in common:
            x,y,u,v=a[t]
            l,h,r,k=b[t]
            inter=max(0,min(u,r)-max(x,l))*max(0,min(v,k)-max(y,h))
            union=(u-x)*(v-y)+(r-l)*(k-h)-inter
            overlaps.append(inter/union if union>0 else 0.)
        return min(overlaps[-3:])>.75 and np.mean(np.asarray(overlaps)>.80)>=.8

    def reverse_motion(self, state, row):
        """Require sustained backwards progress within a single lane."""
        zone = row["zone"]
        axis = self.axes.get(zone)
        samples = state["lane"]
        if axis is None or state["direction_level"] == "red" or len(samples) < 5:
            return None
        # Short far lanes offer much less time and perspective scale.
        extent = np.ptp(self.polygons["zones"][zone] @ axis)
        hold = min(self.persistence, .4 if extent < self.size[1]*.3 else .65)
        if samples[-1][0]-samples[0][0] < hold:
            return None
        pts = np.array([p for _, p, _, _, _ in samples])
        k = max(1, len(pts)//5)
        start = np.median(pts[:k], axis=0)
        end = np.median(pts[-k:], axis=0)
        mid = pts[len(pts)//2]
        delta = end-start
        distance = float(-delta @ axis)
        minimum = max(6., min(self.size[1]*.05, extent*.2))
        if distance < minimum or min((start-mid) @ axis, (mid-end) @ axis) < .18*distance:
            return None
        # Reject a single box expansion masquerading as backward travel.
        checkpoints = np.array([np.median(chunk, axis=0) for chunk in np.array_split(pts, 5)])
        progress = -np.diff(checkpoints, axis=0) @ axis
        if np.count_nonzero(progress >= .08*distance) < 3:
            return None
        cosine = float(delta @ axis / np.linalg.norm(delta))
        if cosine > -.82:
            return None
        # Ignore motion along the shared edge where the footpoint can switch lanes.
        margin = min(self.size)*.008
        if cv2.pointPolygonTest(self.polygons["zones"][zone], tuple(mid), True) < margin:
            return None
        # Weak detections may maintain an ID, but cannot confirm an alert alone.
        confidence = np.asarray([v[4] for v in samples], float)
        if np.median(confidence) < .35 or np.median(confidence[-k:]) < .30:
            return None
        if all(v[3] is not None for v in samples):
            top = np.array([v[3] for v in samples], float)
            # An expanding box moves its footpoint even if the vehicle is stationary.
            top_delta = np.array([delta[0], np.median(top[-k:])-np.median(top[:k])])
            if -top_delta @ axis < .25*distance:
                return None
        severity = self.lane_severity(zone, samples, distance, cosine)
        if not severity:
            return None
        return dict(**severity,
                    angle_deg=round(float(np.degrees(np.arccos(np.clip(cosine,-1,1)))),1),
                    reverse_px=round(distance,1), duration_s=round(samples[-1][0]-samples[0][0],3))

    def update(self, time_s, tracks):
        t = float(time_s)
        if not np.isfinite(t) or (self.last_time is not None and t <= self.last_time):
            raise ValueError('Frame timestamps must increase strictly.')
        self.last_time = t
        self.states = {k: s for k, s in self.states.items() if t-s['last'] <= 30}
        measured, seen, new_alerts = [], set(), []
        for row in tracks:
            tid = row['track_id']
            if tid in seen:
                continue
            seen.add(tid)
            point = np.array([(row['x1']+row['x2'])/2, row['y2']], float)
            zone = self.region(point)
            s = self.states.setdefault(tid, dict(history=deque(maxlen=90), last=t, point=point,
                candidate=None, alerted=set(), stopped_since=None, entry='', exit='', movement_done=False,
                lane=deque(maxlen=90), zone=None, direction_level=None, left_entry=False, curb_turn=None, curb_stop=None))
            dt, jump = t-s['last'], np.linalg.norm((point-s['point'])/self.size)
            quality = 'ok'
            if dt > self.max_gap:
                quality = 'gap'
            elif dt > 0 and jump/dt > 1.5:
                quality = 'jump'
            if quality != 'ok':
                s['history'].clear()
                s.update(candidate=None, stopped_since=None, entry='', exit='', movement_done=False,
                         left_entry=False, curb_turn=None, curb_stop=None)
            if zone != s['zone'] or quality != 'ok' or dt > .35:
                s['lane'].clear()
                s['curb_turn'] = s['candidate'] = None
            s['zone'] = zone
            lane = s['lane']
            lane.append((t, point, float(row['x2']-row['x1']), row.get('y1'), row.get('conf', 1.)))
            while t-lane[0][0] > 1.:
                lane.popleft()
            s['last'], s['point'] = t, point
            s['history'].append((t, point))
            while len(s['history']) > 2 and t-s['history'][1][0] >= 1.:
                s['history'].popleft()
            speed, heading = None, None
            history = s['history']
            if quality == 'ok' and len(history) >= 2 and t-history[0][0] >= .3:
                times = np.array([v[0] for v in history])
                pts = np.array([v[1] for v in history])
                centered = times-times.mean()
                velocity = (centered[:, None]*pts).sum(axis=0)/(centered@centered)
                magnitude = np.linalg.norm(velocity)
                heading = velocity/max(magnitude, 1e-9)
                positions = [self.position(p) for p in pts]
                if all(p is not None for p in positions):
                    v = (centered[:, None]*np.array(positions)).sum(axis=0)/(centered@centered)
                    speed = float(np.linalg.norm(v))*(3.6 if self.h is not None else 1.)
                if magnitude < max(2., self.size[1]*.002):
                    s['stopped_since'] = s['stopped_since'] if s['stopped_since'] is not None else history[0][0]
                else:
                    s['stopped_since'] = None
            elif quality == 'ok':
                quality = 'warming'
            if quality in ('ok', 'warming'):
                entry, exit_gate = self.region(point, 'entry_gates'), self.region(point, 'exit_gates')
                if entry and not s['entry']:
                    s['entry'] = entry
                if s['entry'] and entry != s['entry']:
                    s['left_entry'] = True
                if exit_gate and s['entry'] and s['left_entry'] and not s['movement_done']:
                    s['exit'] = exit_gate
                    s['movement_done'] = True
                    self.movements.append(dict(time_s=t, track_id=tid, entry=s['entry'], exit=exit_gate))
            dwell = 0. if s['stopped_since'] is None else t-s['stopped_since']
            at_curb = bool(self.region(point, 'parking_zones'))
            if at_curb and s['stopped_since'] is not None:
                if s['curb_stop'] is None:
                    s['curb_stop'] = t
            else:
                s['curb_stop'] = None
            parked = s['curb_stop'] is not None and t-s['curb_stop'] >= 3.
            measured.append(dict(track_id=tid, loai=row['loai'], zone=zone, x=point[0], y=point[1],
                speed=speed, speed_unit=self.unit, quality=quality, dwell_s=round(dwell, 2),
                heading=heading, peer_count=0, peer_median=None, parked=parked, at_curb=at_curb))
        for r in measured:
            s = self.states[r['track_id']]
            if r['parked']:
                s['curb_turn'] = s['candidate'] = None
                continue
            if r['quality'] != 'ok' or not r['zone'] or r['speed'] is None:
                s['candidate'] = None
                continue
            if self.roles.get(r['zone']) in ('core', 'side'):
                # Normal turning and queues are expected in shared areas.
                s['candidate'] = s['curb_turn'] = None
                continue
            reverse = self.reverse_motion(s, r) if self.direction_enabled else None
            if reverse and reverse['level'] != s['direction_level']:
                if any(q['track_id'] != r['track_id'] and q['zone'] == r['zone']
                       and q['loai'] == r['loai'] and self.states[q['track_id']]['direction_level']
                       and self.same_vehicle(s['lane'], self.states[q['track_id']]['lane'])
                       for q in measured):
                    continue
                s['direction_level'] = reverse['level']
                new_alerts.append(dict(time_s=t, track_id=r['track_id'],
                                       zone=r['zone'], speed=r['speed'], speed_unit=self.unit, **reverse))
            if 'abrupt_turn' not in s['alerted'] and not s['direction_level']:
                angle = self.turn_angle([(ts, p) for ts, p, _, _, _ in s['lane']])
                if angle is not None and self.roles:
                    points = s['lane']
                    # Confirm both legs on median positions, away from single-frame jumps.
                    centers = np.array([np.median(chunk, axis=0) for chunk in
                                        np.array_split(np.array([p for _, p, _, _, _ in points]), 5)])
                    legs = np.diff(centers, axis=0)
                    first, second = centers[2]-centers[0], centers[4]-centers[2]
                    a, b = np.linalg.norm(first), np.linalg.norm(second)
                    stable = True
                    if all(v[3] is not None for v in points):
                        top = np.array([(p[0], y) for _,p,_,y,_ in points])
                        anchors = np.array([np.median(chunk, axis=0) for chunk in np.array_split(top, 5)])
                        stable = ((anchors[2]-anchors[0]) @ first >= .25*a*a and
                                  (anchors[4]-anchors[2]) @ second >= .25*b*b)
                    if (not stable or min(a, b) < max(8., self.size[1]*.035)
                            or min(legs[:2] @ first) < .15*a*a or min(legs[2:] @ second) < .15*b*b):
                        angle = None
                    else:
                        angle = float(np.degrees(np.arccos(np.clip(first @ second/(a*b), -1, 1))))
                        if angle < 75:
                            angle = None
                pending = s['curb_turn']
                if pending is None and angle is not None:
                    pending = s['curb_turn'] = (t, angle, r['zone'])
                if pending is not None:
                    detected_at, turn_angle, zone = pending
                    if not r['at_curb'] or t-detected_at >= 5.:
                        s['alerted'].add('abrupt_turn')
                        s['curb_turn'] = None
                        new_alerts.append(dict(time_s=t, track_id=r['track_id'], event='abrupt_turn',
                                               zone=zone, angle_deg=round(turn_angle, 1)))
            if r['dwell_s'] or t-s['lane'][0][0] < .3:
                s['candidate'] = None
                continue
            peers = [q['speed'] for q in measured if q['track_id'] != r['track_id']
                     and q['quality'] == 'ok' and not q['parked'] and not q['dwell_s'] and q['speed'] is not None and q['zone'] == r['zone']
                     and q['loai'] == r['loai'] and q['heading'] @ r['heading'] > .85
                     and np.linalg.norm((np.array([q['x'], q['y']])-np.array([r['x'], r['y']]))/self.size) <= self.radius]
            r['peer_count'] = len(peers)
            if len(peers) >= self.min_peers:
                median = float(np.median(peers))
                mad = float(np.median(np.abs(np.array(peers)-median)))
                floor = 5. if self.h is not None else self.size[1]*.01
                deviation = max(floor, self.mad_multiplier*1.4826*mad)
                upper = max(median*self.ratio, median+deviation)
                lower = min(median/self.ratio, median-deviation)
                r['peer_median'] = median
                # An observed heading is required so stationary vehicles are
                # not compared with moving traffic in an unknown direction.
                event = ('relative_speed' if r['speed'] > upper else
                         'relative_slow' if r['speed'] < lower else None)
                if event:
                    if s['candidate'] is None or s['candidate'][0] != event:
                        s['candidate'] = (event, t)
                    if t-s['candidate'][1] >= self.persistence and event not in s['alerted']:
                        s['alerted'].add(event)
                        new_alerts.append(dict(time_s=t, track_id=r['track_id'], event=event,
                            zone=r['zone'], speed=r['speed'], speed_unit=self.unit, peer_median=median, peer_count=len(peers)))
                else:
                    s['candidate'] = None
            else:
                s['candidate'] = None
        # Missing observations must break persistence, even before a track expires.
        for tid, s in self.states.items():
            if tid not in seen:
                s['lane'].clear()
                s['candidate'] = s['stopped_since'] = None
                s['curb_stop'] = s['curb_turn'] = None
        occupancy = None
        if self.origin_counter is not None:
            occupancy = self.origin_counter.update(t, {r['track_id']: (r['x'], r['y']) for r in measured})
            for r in measured:
                r['origin_zone_id'] = occupancy['origins'][r['track_id']]
                r['presence_zone'] = occupancy['present'].get(r['track_id'])
        zones = []
        for name in self.polygons['zones']:
            inside = [r for r in measured if r.get('presence_zone', r['zone']) == name]
            counts = Counter(r['loai'] for r in inside)
            zones.append(dict(time_s=t, zone=name, total=len(inside), stopped=sum(r['dwell_s'] >= 2 for r in inside),
                              parked=sum(r['parked'] for r in inside),
                              **{c: counts[c] for c in ('xe_may', 'xe_hoi', 'xe_tai', 'bus')}))
        merge_alerts(self.alerts, new_alerts)
        for r in measured:
            r.pop('heading')
        result = dict(zones=zones, tracks=measured, alerts=new_alerts)
        if occupancy is not None:
            result['intersection'] = dict(total=occupancy['total'], unknown_origin=occupancy['unknown_origin'])
        return result

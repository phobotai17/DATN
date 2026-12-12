"""Build 15-minute GRU inputs and 3-minute flow targets from crossing events."""

import argparse
import csv
import json
import math
from pathlib import Path

import numpy as np

from scripts.prepare_origin_forecast import minute_bins, read_session


def event_minutes(events, profile, first_minute, minute_count):
    """Count events per minute in fixed entry and exit channels plus an overall total."""
    lanes = {
        "enter": {zone.get("entry_lane_id") for zone in profile["zones"]} - {None, ""},
        "exit": set(profile.get("exit_gates", {})),
    }
    channels = sorted(f"flow:{kind}:{lane}" for kind, ids in lanes.items()
                      for lane in ids | {""})
    indexes = {channel: index for index, channel in enumerate(channels)}
    counts = np.zeros((minute_count, len(channels) + 1), dtype=np.int64)
    previous = -math.inf
    for row in csv.DictReader(events):
        timestamp = float(row["time_s"])
        kind = row["event"]
        if not math.isfinite(timestamp) or timestamp < 0 or timestamp < previous or kind not in lanes:
            raise ValueError("Invalid crossing timestamp or event type")
        previous = timestamp
        minute = int(timestamp // 60) - first_minute
        if 0 <= minute < minute_count:
            lane = row["entry_lane_id" if kind == "enter" else "exit_lane_id"]
            if lane and lane not in lanes[kind]:
                raise ValueError(f"Lane {lane!r} is missing from the session profile")
            counts[minute, indexes[f"flow:{kind}:{lane}"]] += 1
            counts[minute, -1] += 1
    return counts, channels


def write_windows(session, profile, output, max_gap=1.5):
    with (session / "telemetry.jsonl").open(encoding="utf-8-sig") as stream:
        times, observations, _ = read_session(stream)
    first, coverage, _ = minute_bins(times, observations, max_gap)
    complete = np.isclose(coverage, 60, atol=1e-8, rtol=0)
    with (session / "intersection_events.csv").open(encoding="utf-8-sig", newline="") as stream:
        counts, channels = event_minutes(stream, profile, first, len(coverage))
    windows = 0
    with output.open("x", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(("origin_s", "target_end_s", "scope", "zone",
                         *(f"lag_{lag}_min" for lag in range(15, 0, -1)),
                         "target_mean_count"))
        for minute in range(15, len(counts) - 2):
            if not complete[minute - 15:minute + 3].all():
                continue
            origin = (first + minute) * 60
            target = counts[minute:minute + 3].mean(axis=0)
            for index, channel in enumerate([*channels, ""]):
                writer.writerow((origin, origin + 180, "zone" if channel else "intersection",
                                 channel, *counts[minute - 15:minute, index], target[index]))
            windows += 1
    return windows


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("session", type=Path)
    parser.add_argument("profile", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    profile = json.loads(args.profile.read_text(encoding="utf-8-sig"))
    print(f"Complete forecast windows: {write_windows(args.session, profile, args.output)}")

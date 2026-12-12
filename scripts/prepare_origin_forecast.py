"""Build minute occupancy series and forecast baselines from one realtime session.

Run from person_b: python -m scripts.prepare_origin_forecast TELEMETRY.jsonl OUTPUT
Keep outputs from different sessions separate when splitting training and test data.
"""
import argparse
import csv
import json
import math
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np


def read_session(lines):
    times, observations = [], []
    targets = None
    for number, line in enumerate(lines, 1):
        row = json.loads(line)
        if "intersection" not in row:
            raise ValueError(f"Line {number}: missing intersection count; use origin-zone telemetry")
        t = row["time_s"]
        if not math.isfinite(t) or t < 0 or (times and t <= times[-1]):
            raise ValueError(f"Line {number}: expected increasing nonnegative source timestamps")
        names = [z["zone"] for z in row["zones"]]
        if not names or len(set(names)) != len(names):
            raise ValueError(f"Line {number}: missing or duplicate zones")
        if targets is None:
            targets = sorted(names)
        if sorted(names) != targets:
            raise ValueError(f"Line {number}: zones changed within session")
        zones = {z["zone"]: z["total"] for z in row["zones"]}
        total = row["intersection"]["total"]
        unknown = row["intersection"]["unknown_origin"]
        counts = [zones[name] for name in targets] + [total, unknown]
        if any(type(n) is not int or n < 0 for n in counts) or sum(zones.values()) + unknown > total:
            raise ValueError(f"Line {number}: inconsistent occupancy counts")
        times.append(t)
        observations.append(counts)
    if not times:
        raise ValueError("Empty telemetry")
    return np.array(times), np.array(observations), targets


def minute_bins(times, observations, max_gap):
    """Integrate the earlier count over each valid interval, splitting at minute edges."""
    if not math.isfinite(max_gap) or max_gap <= 0:
        raise ValueError("max_gap must be positive and finite")
    first = int(times[0] // 60)
    n = math.ceil(times[-1] / 60) - first
    coverage = np.zeros(n)
    area = np.zeros((n, observations.shape[1]))
    for start, end, counts in zip(times[:-1], times[1:], observations):
        if end - start > max_gap:
            continue
        while start < end:
            minute = int(start // 60)
            stop = min(end, (minute + 1) * 60)
            duration = stop - start
            coverage[minute-first] += duration
            area[minute-first] += duration * counts
            start = stop
    means = np.divide(area, coverage[:, None], out=np.full_like(area, np.nan),
                      where=coverage[:, None] > 0)
    return first, coverage, means


def write_dataset(source, output, max_gap):
    with source.open(encoding="utf-8-sig") as stream:
        times, counts, zones = read_session(stream)
    first, coverage, means = minute_bins(times, counts, max_gap)
    complete = np.isclose(coverage, 60, atol=1e-8, rtol=0)
    scopes = [("zone", name) for name in zones] + [("intersection", "")]
    errors = []
    candidates = max(0, len(coverage) - 17)
    with (output / "minutes.csv").open("w", newline="", encoding="utf8") as f:
        writer = csv.writer(f)
        writer.writerow(["start_s", "scope", "zone", "coverage_seconds", "complete", "mean_count", "mean_unknown_origin"])
        for i, seconds in enumerate(coverage):
            for j, (scope, name) in enumerate(scopes):
                writer.writerow([(first+i)*60, scope, name, seconds, bool(complete[i]),
                                 means[i,j] if seconds else "",
                                 means[i,-1] if seconds and scope == "intersection" else ""])
    with (output / "windows.csv").open("w", newline="", encoding="utf8") as f:
        writer = csv.writer(f)
        writer.writerow(["origin_s", "target_end_s", "scope", "zone", *[f"lag_{k}_min" for k in range(15,0,-1)],
                         "target_mean_count", "persistence", "recent_60s_mean"])
        for i in range(15, len(coverage)-2):
            if not complete[i-15:i+3].all():
                continue
            origin = (first+i)*60
            last = counts[np.searchsorted(times, origin, side="right")-1, :-1]
            recent = means[i-1,:-1]
            target = means[i:i+3,:-1].mean(axis=0)
            errors.append(np.stack([last-target, recent-target]))
            for j, (scope, name) in enumerate(scopes):
                writer.writerow([origin, origin+180, scope, name, *means[i-15:i,j], target[j], last[j], recent[j]])
    metrics = []
    if errors:
        residuals = np.array(errors)
        for k, baseline in enumerate(["persistence", "recent_60s_mean"]):
            for j, (scope, name) in enumerate(scopes):
                e = residuals[:,k,j]
                metrics.append(dict(baseline=baseline, scope=scope, zone=name, mae=float(abs(e).mean()),
                                    rmse=float(np.sqrt((e**2).mean()))))
    report = dict(source=str(source.resolve()), max_gap_s=max_gap, candidate_origins=candidates,
                  valid_origins=len(errors), excluded_origins=candidates-len(errors), metrics=metrics)
    (output / "report.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf8")
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("telemetry", type=Path)
    parser.add_argument("output", type=Path, help="New directory for one session")
    parser.add_argument("--max-gap-s", type=float, default=1.5)
    args = parser.parse_args()
    if args.output.exists():
        parser.error("Choose a new output directory")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=args.output.parent) as temp:
        stage = Path(temp) / "dataset"
        stage.mkdir()
        report = write_dataset(args.telemetry, stage, args.max_gap_s)
        stage.rename(args.output)
    print(f"Valid forecast origins: {report['valid_origins']} / {report['candidate_origins']}")


if __name__ == "__main__":
    main()

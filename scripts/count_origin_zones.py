"""Replay one tracker session. Run from person_b:
python -m scripts.count_origin_zones PROFILE.json FRAMES.jsonl
Each input line is {"time_s": 0, "footpoints": {"track_id": [x, y]}}.
Supply an empty mapping for observed empty frames; coordinates use profile pixels.
One output line per input frame is written to stdout.
"""
import argparse
import json
from pathlib import Path

from src.origin_zones import OriginZoneCounter


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("profile", type=Path)
    parser.add_argument("frames", type=Path)
    args = parser.parse_args()
    counter = OriginZoneCounter(json.loads(args.profile.read_text(encoding="utf-8-sig")))
    with args.frames.open(encoding="utf-8-sig") as frames:
        for row in frames:
            frame = json.loads(row)
            result = counter.update(frame["time_s"], frame["footpoints"])
            print(json.dumps({"time_s": frame["time_s"], **result}))


if __name__ == "__main__":
    main()

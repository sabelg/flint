"""Qualify relative times, clip clocks and SRT association on the generated fixture only."""

import datetime
import json
import shutil
import struct
import tempfile
from pathlib import Path

from prepare import prepare


def date_fixture(path, seconds):
    # The fixture writer emits a version zero movie header without a UTC time.
    data = path.read_bytes()
    pos = data.index(b"mvhd")
    assert data[pos + 4] == 0
    epoch = datetime.datetime(1904, 1, 1)
    base = datetime.datetime(2026, 1, 1)
    with path.open("r+b") as f:
        f.seek(pos + 8)
        f.write(struct.pack(">I", int((base - epoch).total_seconds()) + seconds))


def check(root, delay):
    src = root / "fixture"
    shutil.copytree("/source", src)
    date_fixture(src / "DJI_9.mp4", 0)
    date_fixture(src / "DJI_10.mp4", delay)
    out = root / "work"
    out.mkdir()
    prepare(src, out)
    report = json.loads((out / "selection.json").read_text())
    assert report["order"] == "creation time"
    first, second = report["segments"]
    assert second["gapSeconds"] == delay - 10
    assert any("clock gap" in message for message in report["warnings"]) == (
        delay != 10
    )
    assert [s["source"] for s in [first, second]] == ["DJI_9.mp4", "DJI_10.mp4"]
    assert report["selected"] == 18
    times = []
    for segment, offset in [(first, 0), (second, delay)]:
        assert segment["timestampFallbacks"] == 0
        captions = (
            (src / segment["source"])
            .with_suffix(".srt")
            .read_text()
            .strip()
            .split("\n\n")
        )
        for frame in segment["frames"]:
            actual = datetime.datetime.fromisoformat(frame["utc"])
            assert (
                actual - datetime.datetime(2026, 1, 1)
            ).total_seconds() == offset + frame["seconds"]
            times.append(actual)
            lon, lat, alt = frame["gps"]
            text = captions[int(frame["seconds"])]
            assert (
                f"{lon:.9f}" in text and f"{lat:.9f}" in text and f"{alt:.4f}" in text
            )
    assert times == sorted(times)
    print("Verified clip timing and SRT matches with gap", delay - 10)


if __name__ == "__main__":
    for delay in [10, 13]:
        with tempfile.TemporaryDirectory() as root:
            check(Path(root), delay)

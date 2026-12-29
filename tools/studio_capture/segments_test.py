"""Make a segmented motion/telemetry fixture from authorized ordered DJI stills."""

import sys
from pathlib import Path

import cv2
import piexif


def decimal(x):
    return sum(n / d / 60**i for i, (n, d) in enumerate(x))


def make(origin, out):
    photos = sorted(origin.glob("*.JPG"))
    assert len(photos) >= 18
    (out / "camera.json").write_text('{"DJI_9.mp4":20,"DJI_10.mp4":20}')
    for name, start in [("DJI_10", 8), ("DJI_9", 0)]:
        video = cv2.VideoWriter(
            str(out / (name + ".mp4")), cv2.VideoWriter_fourcc(*"mp4v"), 6, (1920, 1080)
        )
        assert video.isOpened()
        captions = []
        for j, p in enumerate(photos[start : start + 10]):
            gps = piexif.load(str(p))["GPS"]
            lat, lon = decimal(gps[2]), decimal(gps[4])
            if gps[3] == b"W":
                lon = -lon
            if gps[1] == b"S":
                lat = -lat
            alt = gps[6][0] / gps[6][1]
            frame = cv2.resize(
                cv2.imread(str(p)), (1920, 1080), interpolation=cv2.INTER_AREA
            )
            for _ in range(6):
                video.write(frame)
            captions.append(
                f"{j + 1}\n00:00:{j:02d},000 --> 00:00:{j:02d},999\n[latitude: {lat:.9f}] [longitude: {lon:.9f}] [altitude: {alt:.4f}]\n\n"
            )
        video.release()
        (out / (name + ".srt")).write_text("".join(captions))


if __name__ == "__main__":
    make(Path(sys.argv[1]), Path(sys.argv[2]))

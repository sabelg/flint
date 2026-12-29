"""Open-vocabulary detection (Grounding DINO) on tiles of every original photograph.

Photographs are never downsampled as a whole: each is cut into overlapping tiles at original
resolution so that saplings, the pole and hoses keep their pixels. Output is one JSON per
photograph with boxes in original pixel coordinates. Resumable: finished photographs are skipped.

Usage: detect_views.py <originals dir> <manifest.json> <out dir>
"""

import json
import sys
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from torchvision.ops import nms
from transformers import AutoModelForZeroShotObjectDetection, AutoProcessor

MODEL = "IDEA-Research/grounding-dino-base"
PROMPT = "a small young tree. a pole. a water tank. a car. a plastic container. a large tree. a tire. a hose. a person. a fence post. a building."
CLASSES = [("pole", "pole"), ("fence post", "fence_post"), ("water tank", "tank"), ("plastic container", "container"), ("car", "vehicle"),
           ("tire", "tyre"), ("hose", "hose"), ("person", "person"), ("building", "building"), ("large tree", "large_tree"), ("young tree", "small_tree")]


def label(text):
    hits = [c for key, c in CLASSES if key in text]
    return hits[0] if len(hits) == 1 else ("ambiguous:" + "+".join(hits) if hits else "other")


def tiles(w, h, size, overlap=0.25):
    step = int(size * (1 - overlap))
    xs = sorted({min(x, w - size) for x in range(0, w, step) if x < w - size * overlap} | {0})
    ys = sorted({min(y, h - size) for y in range(0, h, step) if y < h - size * overlap} | {0})
    return [(x, y, x + size, y + size) for y in ys for x in xs]


def main():
    src, manifest, out = Path(sys.argv[1]), json.loads(Path(sys.argv[2]).read_text()), Path(sys.argv[3])
    out.mkdir(parents=True, exist_ok=True)
    proc = AutoProcessor.from_pretrained(MODEL)
    model = AutoModelForZeroShotObjectDetection.from_pretrained(MODEL).to("cuda").eval()
    for row in manifest["photographs"]:
        target = out / (Path(row["file"]).stem + ".json")
        if target.exists():
            continue
        im = Image.open(src / row["file"]).convert("RGB")
        number = int(Path(row["file"]).stem[-4:])
        size = 800 if 52 <= number <= 69 else 1600  # mid-altitude nadirs: saplings are 20 to 40 px, so smaller tiles
        boxes, scores, labels = [], [], []
        for box in tiles(*im.size, size):
            tile = im.crop(box)
            inp = proc(images=tile, text=PROMPT, return_tensors="pt").to("cuda")
            with torch.no_grad():
                res = model(**inp)
            r = proc.post_process_grounded_object_detection(res, inp.input_ids, threshold=0.22, text_threshold=0.2, target_sizes=[tile.size[::-1]])[0]
            for text, s, b in zip(r.get("text_labels", r.get("labels")), r["scores"].tolist(), r["boxes"].tolist()):
                bw, bh = b[2] - b[0], b[3] - b[1]
                if bw > 0.9 * size and bh > 0.9 * size:
                    continue  # a box that is the whole tile is not an object
                edge = b[0] < 3 or b[1] < 3 or b[2] > size - 3 or b[3] > size - 3
                boxes.append([b[0] + box[0], b[1] + box[1], b[2] + box[0], b[3] + box[1]])
                scores.append(s * (0.8 if edge else 1.0))
                labels.append(label(text))
        keep = nms(torch.tensor(boxes).reshape(-1, 4), torch.tensor(scores), 0.5).tolist() if boxes else []
        dets = [{"box": [round(v, 1) for v in boxes[i]], "score": round(scores[i], 3), "label": labels[i]} for i in keep]
        target.write_text(json.dumps({"file": row["file"], "size": list(im.size), "tile": size, "model": MODEL, "prompt": PROMPT, "detections": dets}))
        counts = {}
        for d in dets:
            counts[d["label"]] = counts.get(d["label"], 0) + 1
        print(row["file"], len(dets), counts, flush=True)


if __name__ == "__main__":
    main()

"""Build the Flint atlas and workbench from the pinned Biomes source tree.

From the Flint root, run:

    python3 examples/sketches/biomes/art/import_art.py --snapshot /path/to/biomes_data_snapshot.tar.gz

The default snapshot location is build/biomes/snapshot.tgz. The upstream snapshot
is https://github.com/ill-inc/biomes-game/releases/tag/data-snapshot-2026-05-16.
The importer requires Python 3, Pillow, the snapshot and network access on the
first run. Flint uses the checked-in atlas, lookup and GLB directly.
"""
import argparse
import base64
from concurrent.futures import ThreadPoolExecutor
from io import BytesIO
import json
import hashlib
from pathlib import Path
from urllib.request import urlopen

from PIL import Image

from workbench import convert_workbench, read_workbench

REVISION = "669da235acbc5ec19720b047889c4aaa1c013ce2"
REPOSITORY = "ill-inc/biomes-game"
OUTPUT = Path(__file__).resolve().parent
TERRAIN = "src/shared/asset_defs/gen/terrain.json"
DATA = "src/galois/data"
FACE_KEYS = ("x_pos", "x_neg", "y_pos", "y_neg", "z_pos", "z_neg")
COLUMNS, ROWS, CELL, BORDER = 16, 32, 32, 4


def read_source(path, cache):
    target = cache / REVISION / path
    if target.is_file():
        return target.read_bytes()
    with urlopen(f"https://raw.githubusercontent.com/{REPOSITORY}/{REVISION}/{path}", timeout=45) as response:
        data = response.read()
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_bytes(data)
    return data


def is_ordinary(sample):
    criteria = sample["criteria"]
    return all(criteria.get(key, "any") in ("none", "any") for key in ("growth", "muck", "dye"))


def decode_sample(sample, flora):
    if flora:
        # Flora sample textures are an uncompressed stack of RGBA planes.
        color = sample["mesh"]["material"]["color"]
        layers, height, width, channels = color["shape"]
        raw = base64.b64decode(color["data"])
        assert channels == 4 and len(raw) == layers * height * width * channels
        image = Image.frombytes("RGBA", (width, height), raw[:width * height * channels])
        return [image] * 6
    color = sample["material"]["color"]
    return [Image.open(BytesIO(base64.b64decode(color[face]))).convert("RGBA") for face in FACE_KEYS]


def build_atlas(cache):
    ids = json.loads(read_source(TERRAIN, cache))
    materials = []
    for name, full_id in ids.items():
        kind = full_id >> 24
        if kind == 2 and name != "simple_glass":
            continue
        compact = full_id if kind == 0 else (128 + (full_id & 255) if kind == 1 else 191)
        directory = ("blocks", "flora", "glass")[kind]
        filename = {"not_pumpkin":"pumpkin", "sweet_corn":"sweetcorn"}.get(name, name)
        materials.append((compact, kind, name, f"{DATA}/{directory}/{filename}.json"))

    def fetch(entry):
        compact, kind, name, path = entry
        samples = json.loads(read_source(path, cache))["samples"]
        ordinary = [sample for sample in samples if is_ordinary(sample)] or samples
        ordinary.sort(key=lambda sample: sample["criteria"].get("position") != "white")
        # Grass checkerboard variants use the first white and first black sample.
        alt = next((s for s in ordinary if s["criteria"].get("position") == "black"), None) if name == "grass" else None
        return compact, decode_sample(ordinary[0], kind == 1), decode_sample(alt, False) if alt else None

    atlas = Image.new("RGBA", (COLUMNS * CELL, ROWS * CELL))
    pixels = {}
    def add(image):
        interior = CELL - 2 * BORDER
        image = image.resize((interior, interior), Image.Resampling.NEAREST)
        key = image.tobytes()
        if key in pixels:
            return pixels[key]
        index = len(pixels)
        if index >= COLUMNS * ROWS:
            raise ValueError("Atlas overflow")
        pixels[key] = index
        # Extrude each edge through the padding to prevent filtering seams.
        tile = Image.new("RGBA", (CELL, CELL))
        for y in range(CELL):
            for x in range(CELL):
                sx = min(interior - 1, max(0, x - BORDER))
                sy = min(interior - 1, max(0, y - BORDER))
                tile.putpixel((x, y), image.getpixel((sx, sy)))
        atlas.paste(tile, (index % COLUMNS * CELL, index // COLUMNS * CELL))
        return index

    mapping = {}
    with ThreadPoolExecutor(max_workers=10) as executor:
        for compact, faces, alternate in executor.map(fetch, materials):
            mapping[compact] = [add(face) for face in faces]
            if alternate:
                mapping[193] = [add(face) for face in alternate]
    # Downsample the original water normals into a static sunlit ripple tile.
    water_path = f"{DATA}/textures/water_normals.png"
    pointer = read_source(water_path, cache).decode()
    digest = next(line.split("sha256:")[1] for line in pointer.splitlines() if line.startswith("oid "))
    water_file = cache / digest
    if not water_file.is_file():
        with urlopen(f"https://media.githubusercontent.com/media/{REPOSITORY}/{REVISION}/{water_path}", timeout=45) as response:
            water_file.write_bytes(response.read())
    if hashlib.sha256(water_file.read_bytes()).hexdigest() != digest:
        raise ValueError("Unexpected water normal map")
    normals = Image.open(water_file).convert("RGB").resize((24,24), Image.Resampling.BOX)
    ripple = Image.new("RGBA", normals.size)
    for y in range(24):
        for x in range(24):
            r,g,_ = normals.getpixel((x,y))
            shine = max(-16,min(42,(r-128)*.8 + (g-128)*.4))
            ripple.putpixel((x,y), tuple(round(c+shine) for c in (65,148,164))+(255,))
    light = "".join(chr(65 + pixel[0] - 65 + 16) for pixel in ripple.getdata())
    escaped = light.replace("\\","\\\\").replace('"','\\"')
    (OUTPUT / "water_light.mojo").write_text(
        '"""Generated from the original Biomes water normal map by import_art.py."""\n'
        + 'comptime WATER_LIGHT: StaticString = "' + escaped + '"\n')
    mapping[192] = [add(ripple)] * 6
    atlas.save(OUTPUT / "atlas.png", optimize=True)
    build_lookup(mapping)
    return len(pixels)


def build_lookup(mapping):
    lines = ['"""Generated by art/import_art.py from the Biomes terrain registry."""', ""]
    for face, name in enumerate(("EAST", "WEST", "TOP", "BOTTOM", "SOUTH", "NORTH")):
        indices = [mapping.get(index, mapping[4])[face] for index in range(194)]
        lines.append(f"comptime _{name}: Array[UInt16, 194] = [")
        lines += ["    " + ", ".join(map(str, indices[start:start+16])) + "," for start in range(0, len(indices), 16)]
        lines.append("]")
    lines += ["", "", "def tile(block: Int, face: Int) -> Int:",
              "    var index = block",
              "    if block > 16777216 and block <= 16777278: index = 128 + (block & 255)",
              "    if block == 33554433: index = 191",
              "    if index < 0 or index >= 194: index = 4",
              "    if face == 2: return Int(materialize[_TOP]()[index])",
              "    if face == 3: return Int(materialize[_BOTTOM]()[index])",
              "    if face == 0: return Int(materialize[_EAST]()[index])",
              "    if face == 1: return Int(materialize[_WEST]()[index])",
              "    if face == 4: return Int(materialize[_SOUTH]()[index])",
              "    return Int(materialize[_NORTH]()[index])", ""]
    (OUTPUT / "atlas.mojo").write_text("\n".join(lines))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache", type=Path, default=Path("build/biomes/art-cache"))
    parser.add_argument("--snapshot", type=Path, default=Path("build/biomes/snapshot.tgz"))
    args = parser.parse_args()
    count = build_atlas(args.cache)
    (OUTPUT / "LICENSE-Biomes.txt").write_bytes(read_source("LICENSE", args.cache))
    convert_workbench(read_workbench(args.snapshot), OUTPUT / "workbench.glb")
    print(f"Packed {count} distinct face textures and the log workbench.")

"""Pack cropped, stem-aligned Poly Haven photo scans into the nursery draw atlas."""
from hashlib import md5
from io import BytesIO
from pathlib import Path
from urllib.request import urlopen

from PIL import Image, ImageChops, ImageDraw, ImageEnhance

ROOT = "https://dl.polyhaven.org/file/ph-assets/Models/jpg/1k/"
PHOTOS = {
    "fern_02": ("alpha", "82c18a6cfd5ae91c37c0e078f591181c", "f2f725efc89ed87132c8706ca3ad223e"),
    "periwinkle_plant": ("opacity", "32b2cba340cf12c976f0fb4c26cc5721", "7c5647821ef85f7d5703a37f8882a0a7"),
}

def photograph(asset, channel, checksum):
    with urlopen(f"{ROOT}{asset}/{asset}_{channel}_1k.jpg", timeout=30) as response:
        blob = response.read()
    if md5(blob).hexdigest() != checksum:
        raise ValueError(f"Unexpected scan for {asset} {channel}")
    return Image.open(BytesIO(blob))

def build():
    scans = {}
    for name, (mask, diffuse_hash, alpha_hash) in PHOTOS.items():
        color = photograph(name, "diff", diffuse_hash).convert("RGBA")
        alpha = photograph(name, mask, alpha_hash).convert("L")
        alpha = alpha.point(lambda v: 0 if v < 24 else min(255, int((v-24)*255/206)))
        color.putalpha(alpha)
        scans[name] = color
    fern, vine = scans.values()
    # Pixel annotations refer to a 350-square contact proof of each original.
    crops = [
        (fern, (28,33,91,338), 0), (fern, (107,4,169,271), 0),
        (fern, (175,0,237,178), 0), (vine, (208,277,314,347), 63),
        (vine, (109,277,213,345), 65), (vine, (95,83,185,174), 0),
        (vine, (94,84,139,127), 135), (vine,(192,228,263,266),-93)
    ]
    atlas = Image.new("RGBA", (1024,1024), (70,90,38,0))
    for i, (scan, rect, rotation) in enumerate(crops):
        tile = scan.crop(tuple(round(n*1024/350) for n in rect))
        if i >= 3:
            # Separate the specimen from adjacent leaves in the photographic sheet.
            alpha = tile.getchannel("A")
            components = alpha.point(lambda v: 255 if v > 40 else 0)
            if i == 6:
                boundary = Image.new("L", tile.size, 0)
                ImageDraw.Draw(boundary).polygon([(6,80),(22,32),(47,8),(86,8),(114,28),(126,73),(125,117),(97,116),(42,111)], fill=255)
                components = ImageChops.multiply(components,boundary)
            ImageDraw.floodfill(components,(tile.width//2,tile.height//2),127)
            specimen = components.point(lambda v: 255 if v == 127 else 0)
            if specimen.getbbox():
                tile.putalpha(ImageChops.multiply(alpha,specimen))
        if rotation:
            tile = tile.rotate(rotation, Image.Resampling.BICUBIC, expand=True)
        tile = tile.crop(tile.getchannel("A").getbbox()).resize((236,490), Image.Resampling.LANCZOS)
        alpha = tile.getchannel("A")
        rgb = ImageEnhance.Color(tile.convert("RGB")).enhance(.85)
        if i in (5,6):
            r,g,b = rgb.split()
            rgb = Image.merge("RGB", (r.point(lambda v:int(v*.84)),g.point(lambda v:min(255,int(v*1.05+8))),b.point(lambda v:min(255,int(v*1.13+5)))))
        rgb = ImageEnhance.Brightness(rgb).enhance(1.22)
        # Color outside the alpha contour keeps downsampled silhouettes free of dark rims.
        bg = Image.new("RGB",tile.size,(87,106,47) if i not in (5,6) else (154,120,166))
        bg.paste(rgb,mask=alpha)
        bg.putalpha(alpha)
        atlas.paste(bg,((i%4)*256+10,(i//4)*512+11))
    atlas.save(Path(__file__).with_name("herbarium.png"),optimize=True)

if __name__ == "__main__":
    build()

"""Draw the riveted identification plates carried by the garden and junction crews."""
from pathlib import Path
from PIL import Image, ImageDraw, ImageFont

root = Path(__file__).resolve().parent
plate = Image.new("RGB", (384, 192))
ink = ImageDraw.Draw(plate)
bold = ImageFont.truetype("DejaVuSans-Bold.ttf", 39)
small = ImageFont.truetype("DejaVuSans.ttf", 13)
for row, (title, detail, fill) in enumerate([
    ("WATER 04", "PARTERRE   /   IRRIGATION WORKS", "#355448"),
    ("COIL 06", "WINDING LAB   /   CONTACT TEST UNIT", "#364858"),
]):
    y = row * 96
    ink.rectangle((0,y,383,y+95), fill=fill)
    ink.rounded_rectangle((4,y+4,379,y+91), radius=7, outline="#ac9c7c", width=3)
    ink.text((192,y+24),detail,anchor="mm",font=small,fill="#e4dbc6")
    ink.text((192,y+57),title,anchor="mm",font=bold,fill="#e3ddca")
    for x in (14,369):
        for v in (14,82):
            ink.ellipse((x-3,y+v-3,x+3,y+v+3),fill="#a99f86")
            ink.line((x-2,y+v+1,x+2,y+v-1),fill="#3c3c39",width=2)
plate.save(root / "garden-service-plates.jpg", quality=91, subsampling=0)

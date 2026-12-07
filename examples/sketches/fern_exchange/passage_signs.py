"""Make the enamel destination plates used on both approaches to each passage."""
from pathlib import Path
from PIL import Image, ImageDraw, ImageFont

names = ["Fern Exchange", "Copper Bazaar", "Condensate Works", "Spillway", "Wheel Garden", "Lantern Arcade", "Violet Junction"]
colors = ["#22443c", "#553528", "#26515a", "#404851", "#454f35", "#612f35", "#443554"]
atlas = Image.new("RGB", (512, 7*96))
face = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSerif.ttf", 42)
for i, (name, color) in enumerate(zip(names, colors)):
    plate = Image.new("RGB",(512,96),color)
    pen = ImageDraw.Draw(plate)
    pen.rounded_rectangle((4,4,507,91), radius=8, outline="#b5a47d", width=3)
    pen.rounded_rectangle((10,10,501,85), radius=5, outline="#746f57", width=1)
    pen.text((256,46), name, font=face, anchor="mm",fill="#f1dfbc")
    for x in (18,493):
        pen.ellipse((x-3,44,x+3,50),fill="#b8ad87")
    atlas.paste(plate,(0,i*96))
atlas.save(Path(__file__).with_name("passage-signs.png"), optimize=True)

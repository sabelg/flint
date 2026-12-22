"""Bake the enamel service plates shared by the two hydraulic robots."""
from pathlib import Path
from random import Random
from PIL import Image, ImageDraw, ImageFont

root = Path(__file__).resolve().parent
image = Image.new('RGB', (512, 128))
ink = ImageDraw.Draw(image)
face = '/usr/share/fonts/truetype/dejavu/DejaVuSans'
large = ImageFont.truetype(face + '-Bold.ttf', 29)
small = ImageFont.truetype(face + '.ttf', 13)
serial = ImageFont.truetype(face + '-Bold.ttf', 20)
rng = Random(4402)
for row, (name, code, field, backing, pale) in enumerate([
    ('SAMPLER', 'C.02', 'WATER ANALYSIS   /   250 mL', '#28423f', '#e6ddba'),
    ('VALVE TENDER', 'P.04', 'GATE DRIVE   /   245 Nm', '#403a31', '#edcea1'),
]):
    top = row * 64
    ink.rectangle((0, top, 511, top + 63), fill=backing, outline='#b8ad90', width=3)
    ink.rectangle((6, top + 6, 505, top + 57), outline='#968c73', width=1)
    ink.line((375, top + 8, 375, top + 55), fill='#8b846e', width=2)
    ink.text((23, top + 2), name, font=large, fill=pale)
    ink.text((25, top + 38), field, font=small, fill='#c4c8b0')
    ink.text((391, top + 7), code, font=serial, fill=pale)
    for x in range(393, 473, 4):
        ink.rectangle((x, top + 37, x + rng.choice([1, 2]), top + 49), fill=pale)
    for x in (13, 498):
        for y in (top + 12, top + 51):
            ink.ellipse((x - 2, y - 2, x + 2, y + 2), fill='#aa9c7b')
            ink.line((x - 1, y + 1, x + 1, y - 1), fill=backing)
    for _ in range(125):
        x, y = rng.randrange(7, 505), rng.randrange(top + 7, top + 56)
        ink.point((x, y), fill=rng.choice(['#83826e', '#4a544a']))
image.save(root / 'hydro-robot-plates.jpg', quality=92)

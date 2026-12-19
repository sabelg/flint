"""Bake rubbed enamel and its packed roughness/metalness from the court's painted iron."""
from pathlib import Path
from random import Random
from PIL import Image, ImageDraw, ImageFilter, ImageOps

folder = Path(__file__).parent
size = 256
rng = Random(824016)
iron = Image.open(folder / "iron-wear.jpg").convert("L").resize((size, size))
substrate = ImageOps.autocontrast(iron, cutoff=1)
# Long shallow brush tracks and short breaks in the paint share the same wear mask.
scratches = Image.new("L", iron.size)
pen = ImageDraw.Draw(scratches)
for _ in range(175):
    x, y = rng.randrange(size), rng.randrange(size)
    length = rng.randrange(2, 17)
    pen.line((x, y, x + length, y + rng.randrange(-4, 4)), fill=rng.randrange(45, 170))
for _ in range(25):
    x, y = rng.randrange(size), rng.randrange(size)
    for _ in range(rng.randrange(12, 36)):
        p = (round(rng.gauss(x, 5)), round(rng.gauss(y, 2)))
        pen.point(p, fill=rng.randrange(100, 235))
edge = scratches.filter(ImageFilter.MaxFilter(3)).filter(ImageFilter.GaussianBlur(.6))
albedo = Image.new("RGB", iron.size)
orm = Image.new("RGB", iron.size)
color, surface = [], []
for photo, mark, fringe in zip(substrate.getdata(), scratches.getdata(), edge.getdata()):
    enamel = int(221 + photo * .12)
    abrasion = mark / 255
    oxide = max(0, (fringe - mark) / 255)
    color.append(tuple(int(enamel + (steel - enamel) * abrasion - oxide * dirt)
                       for steel, dirt in ((148, 31), (145, 54), (135, 70))))
    surface.append((int(248 - oxide * 28), int(129 + photo * .29 - abrasion * 41),
                    int(61 + abrasion * 188)))
albedo.putdata(color)
orm.putdata(surface)
albedo.save(folder / "worker-enamel.jpg", quality=94, subsampling=0)
orm.save(folder / "worker-enamel-orm.png", optimize=True)


# A scratch breaks through the top coat and catches a highlight on its raised lip.
# The adjoining paint has a finer grain than the cast iron beneath it.
heights = [int(114 + p * .06 - mark * .18 + lip * .10)
           for p, mark, lip in zip(substrate.getdata(), scratches.getdata(), edge.getdata())]
normals = []
for y in range(size):
    for x in range(size):
        dx = (heights[y * size + (x - 1) % size] - heights[y * size + (x + 1) % size]) / 112
        dy = (heights[((y - 1) % size) * size + x] - heights[((y + 1) % size) * size + x]) / 112
        norm = (dx * dx + dy * dy + 1) ** .5
        normals.append(tuple(round(127.5 + 127.5 * v / norm) for v in (dx, dy, 1)))
normal = Image.new("RGB", iron.size)
normal.putdata(normals)
normal.save(folder / "worker-enamel-normal.jpg", quality=90, subsampling=0)

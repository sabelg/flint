"""Export the same compact terrain as raw bytes for the gallery room service."""
from pathlib import Path
import re
import sys


def export(output):
    text = Path(__file__).with_name("data.mojo").read_text()
    def table(name):
        digits = re.search(rf'{name}: StaticString = "([A-P]+)"', text)[1]
        return bytes((ord(a)-65)*16+ord(b)-65 for a, b in zip(digits[::2], digits[1::2]))
    pages, bricks = table("_PAGES"), table("_BRICKS")
    width, height, depth = (int(re.search(rf"comptime {name} = (\d+)", text)[1])
                            for name in ("WIDTH", "HEIGHT", "DEPTH"))
    out = bytearray()
    for y in range(height):
        for z in range(depth):
            for x in range(width):
                i = 2*((y//4)*(depth//4)*(width//4)+(z//4)*(width//4)+x//4)
                b = pages[i]+256*pages[i+1]
                out.append(b if b<256 else bricks[(b-256)*64+(y%4)*16+(z%4)*4+x%4])
    Path(output).write_bytes(out)


if __name__ == "__main__":
    export(sys.argv[1])

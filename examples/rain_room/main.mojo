from apartment import furnish
from std.sys import argv
from rain_layout import Layout

def main() raises:
    var args = argv()
    var layout = Layout(String(args[1]))
    layout.verify()
    var s = furnish(layout)
    s.write(layout,String(args[2])+"/rain.bin")

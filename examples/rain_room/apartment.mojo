from objects import lounge, stereo, alcove, galley, illumination, details
from architecture import shell, shots
from stage import Set
from rain_layout import Layout

def furnish(layout: Layout) -> Set:
    var s=Set()
    shell(s,layout)
    shots(s)
    lounge(s)
    stereo(s,layout)
    galley(s)
    alcove(s)
    illumination(s)
    details(s)
    return s^

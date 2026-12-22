from arrival import check_arrival
from course import grounds, landscape
from fitted_plan import check_plan
from lodge import clubhouse
from club_rooms import audit_club_rooms
from houses import homes
from estate import Site, audit
from std.sys import argv
from flint.core.serial import BlobReader
from flint.platform.os import read_bytes

def main() raises:
    audit()
    audit_club_rooms()
    check_arrival()
    check_plan()
    var r=BlobReader(read_bytes("examples/aspen_golf/site.survey"))
    var s=Site(r)
    homes(s)
    s.grade_landings()
    clubhouse(s)
    grounds(s,r)
    landscape(s)
    s.save(String(argv()[1]))

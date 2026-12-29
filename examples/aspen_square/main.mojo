from fountain_detail import fountain_layer
from std.sys import argv
from survey import validate
from hospitality import service, detail_views
from kit import Set
from suites import schedule
from buildings import property_shell
from grounds import grounds,views

def main() raises:
    validate()
    var s=Set()
    schedule(s)
    property_shell(s)
    service(s)
    grounds(s)
    views(s)
    detail_views(s)
    s.write(String(argv()[1]))
    fountain_layer(String(argv()[1])+".gauss")

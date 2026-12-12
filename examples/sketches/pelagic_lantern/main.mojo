"""Pelagic Lantern. Orbit the colony, or use F6 to change its pulse."""
from flint.sketch import Stage3D
from colony import populate


def main():
    var stage = Stage3D("Pelagic Lantern", width=1440, height=1000, mood="void_gallery")
    populate(stage)
    stage.run()

"""The browser supplies a camera and transformed draw bounds in a Wasm data segment."""
from artwork_math import checked_visible_count


@export("visible_count")
def visible_count() abi("C") -> Int32:
    return checked_visible_count(4096)

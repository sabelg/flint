"""Resource ceilings for imported textures and offline viewport captures.

These limits never increase source texture size or change interactive render scale.
"""

def texture_limit(profile: String) -> Int:
    if profile == "performance":
        return 1024
    if profile == "high" or profile == "ultra" or profile == "cinematic":
        return 4096
    return 2048


def capture_size(profile: String, width: Int, height: Int) -> Tuple[Int, Int]:
    """Keep aspect when an offline request exceeds a profile's long edge."""
    var limit = 2048
    if profile == "performance":
        limit = 1280
    elif profile == "high":
        limit = 2560
    elif profile == "ultra":
        limit = 3200
    elif profile == "cinematic":
        limit = 3840
    var w = max(64, width)
    var h = max(64, height)
    var edge = max(w, h)
    if edge <= limit:
        return (w, h)
    var ratio = Float64(limit) / Float64(edge)
    return (max(64, Int(Float64(w) * ratio + 0.5)), max(64, Int(Float64(h) * ratio + 0.5)))

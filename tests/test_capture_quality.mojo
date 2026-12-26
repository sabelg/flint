from flint.render.capture_quality import texture_limit, capture_size
from std.testing import assert_equal

def main() raises:
    assert_equal(texture_limit("balanced"), 2048)
    assert_equal(texture_limit("high"), 4096)
    assert_equal(texture_limit("unknown"), 2048)
    assert_equal(texture_limit("performance"), 1024)
    var sizes = [1280, 2048, 2560, 3200, 3840]
    var profiles = [String("performance"), String("balanced"), String("high"), String("ultra"), String("cinematic")]
    for i in range(5):
        var size = capture_size(profiles[i], 3840, 2160)
        assert_equal(size[0], sizes[i])
        assert_equal(size[1] * 16, sizes[i] * 9)
    assert_equal(capture_size("high", 720, 1280)[0], 720)

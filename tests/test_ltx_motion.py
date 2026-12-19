"""Image-space regression cases for the prompt-only motion verifier."""
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools/ltx_video"))
try:
    import numpy as np
    from measure_motion import motion
except ModuleNotFoundError as error:
    if error.name not in {"numpy", "av", "scipy", "PIL", "safetensors"}:
        raise
    raise unittest.SkipTest("requires the LTX comparison environment") from error


def red_ball(y_positions, second_ball=False):
    yy, xx = np.ogrid[:96, :128]
    frames = np.zeros((len(y_positions), 96, 128, 3), np.uint8)
    for i, y in enumerate(y_positions):
        mask = (xx - 38) ** 2 + (yy - y) ** 2 <= 8 ** 2
        if second_ball:
            mask |= (xx - 90) ** 2 + (yy - y) ** 2 <= 7 ** 2
        frames[i, mask, 0] = 255
    return frames


class MotionChecks(unittest.TestCase):
    def test_bounce_before_lower_resting_position(self):
        result = motion(red_ball([20, 45, 76, 52, 30, 53, 79, 79]), "ball")
        self.assertTrue(result["passed"])
        self.assertEqual(result["impact_frame"], 2)
        self.assertEqual(result["lowest_frame"], 6)

    def test_fall_without_rebound(self):
        self.assertFalse(motion(red_ball([20, 40, 76, 76]), "ball")["passed"])

    def test_second_red_ball(self):
        result = motion(red_ball([20, 45, 76, 52, 30], True), "ball")
        self.assertFalse(result["passed"])
        self.assertEqual(len(result["additional_ball_candidate_frames"]), 5)

    def test_handle_must_rotate_as_body_travels(self):
        yy, xx = np.ogrid[:80, :160]
        for turn, expected in [(0, False), (1.5 * np.pi, True)]:
            frames = np.zeros((25, 80, 160, 3), np.uint8)
            for i, phase in enumerate(np.linspace(0, 1, len(frames))):
                x = 31 + 98 * phase
                cx = x + 16 * np.cos(phase * turn)
                cy = 40 + 16 * np.sin(phase * turn)
                ring = (xx - cx) ** 2 + (yy - cy) ** 2
                body = (xx - x) ** 2 + (yy - 40) ** 2 <= 12 ** 2
                frames[i, body | ((ring <= 8 ** 2) & (ring >= 5 ** 2)), 2] = 255
            self.assertEqual(motion(frames, "rolling")["passed"], expected)


if __name__ == "__main__":
    unittest.main()

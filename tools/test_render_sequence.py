"""Check that an out-of-order review frame renders the Director's absolute local pose."""
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[1]
SCENE = ROOT / "examples/test_harness_game/assets/meshes/pickup_gem.glb"


class DirectorRender(unittest.TestCase):
    def test_transform_matches_static_placement_at_sample_time(self):
        with tempfile.TemporaryDirectory() as temp:
            folder = Path(temp)
            sequence = folder / "shot.flseq"
            camera = {"kind": 0, "keyframes": [
                {"t": 0, "v": [0, 0, 5, 0, 0, 0], "fov": 49, "interp": 1}]}
            animation = {"kind": 1, "target_entity_id": 9, "keyframes": [
                {"t": 0, "v": [-1, 0, 0, 1, 1, 1], "interp": 1},
                {"t": 1, "v": [1, 0, 0, 1, 1, 1], "interp": 1}]}

            def render(name, tracks, settings):
                sequence.write_text(json.dumps(dict(format="flseq", version=2, fps=8,
                                                     duration_sec=1, tracks=tracks)))
                job = folder / "job.json"
                job.write_text(json.dumps(dict(scene=str(SCENE), sequence=str(sequence),
                                               width=192, height=128, **settings)))
                output = folder / name
                subprocess.run([sys.executable, ROOT / "tools/render_sequence.py",
                                ROOT / "build/flint-render-sequence", job, output,
                                "--sample", "6"], check=True, capture_output=True)
                return (output / "frames/6.png").read_bytes()

            moving = render("moving", [camera, animation], {"bindings": [{"target": 9, "node": "root"}]})
            pose = render("pose", [camera], {"placements": [{"node": "root", "translation": [.5, 0, 0]}]})
            at_origin = render("origin", [camera], {})
            self.assertEqual(moving, pose)
            self.assertNotEqual(moving, at_origin)


if __name__ == "__main__":
    unittest.main()

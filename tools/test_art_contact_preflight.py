"""Use a real Director job with animated GLB ancestors and local attachment points."""
import json
from pathlib import Path
import struct
import tempfile
import unittest

from art_contact_preflight import digest, evaluate, validate
from render_sequence import resolve_job

ROOT = Path(__file__).resolve().parents[1]
GEM = ROOT / "examples/test_harness_game/assets/meshes/pickup_gem.glb"
WORKER = ROOT / "build/flint-render-sequence"
SPEC = dict(a=dict(node="Probe", point=[0, .1, 0]), b=dict(node="Socket", point=[0, .1, 0]),
            intervals=[[0, 2], [1, 3]], tolerance_mm=1)


def fixture(folder):
    original = GEM.read_bytes()
    (n,) = struct.unpack_from("<I", original, 12)
    gltf = json.loads(original[20:20+n])
    gltf["nodes"] = [dict(name="Lift", children=[1, 2]), dict(name="Probe", mesh=0),
                     dict(name="Socket", mesh=0)]
    chunk = json.dumps(gltf).encode()
    chunk += b" " * (-len(chunk) % 4)
    bin_chunk = original[20+n:]
    scene = folder / "model.glb"
    scene.write_bytes(struct.pack("<4sIII4s", b"glTF", 2, 20+len(chunk)+len(bin_chunk),
                                  len(chunk), b"JSON") + chunk + bin_chunk)
    seq = folder / "shot.flseq"
    seq.write_text(json.dumps(dict(format="flseq", version=2, fps=8, duration_sec=.5,
        tracks=[dict(kind=0, keyframes=[dict(t=0, v=[0, 0, 5, 0, 0, 0])]),
                dict(kind=1, target_entity_id=9, keyframes=[
                    dict(t=0, v=[0, 0, 0, 1, 1, 1], interp=1),
                    dict(t=.5, v=[0, 1, 0, 1, 1, 1], interp=1)])])))
    job = folder / "render.json"
    job.write_text(json.dumps(dict(scene=scene.name, sequence=seq.name, width=192, height=128,
                                   bindings=[dict(target=9, node="Lift")])))
    return job


class ContactPreflight(unittest.TestCase):
    def test_native_contact_and_displaced_socket(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            job_file = fixture(root)
            job, count = resolve_job(job_file, root)
            baseline = evaluate(job, count, SPEC, WORKER)
            self.assertTrue(baseline["passed"])
            self.assertEqual(baseline["sample_count"], 4)
            self.assertEqual(baseline["worst_mm"], 0)
            self.assertAlmostEqual(baseline["samples"][2]["a_world_m"][1], .6, places=5)
            self.assertEqual(baseline["source_hashes"]["scene"], digest(root/"model.glb"))
            self.assertEqual(baseline["source_hashes"]["sequence"], digest(root/"shot.flseq"))
            self.assertEqual(baseline["worker_sha256"], digest(WORKER))
            shifted = evaluate(dict(job, placements=[dict(node="Socket", translation=[0, 0, .005])]),
                               count, SPEC, WORKER)
            self.assertFalse(shifted["passed"])
            self.assertAlmostEqual(shifted["worst_mm"], 5, places=4)
            self.assertEqual(shifted["worst_frame"], 0)
            self.assertNotEqual(baseline["job_sha256"], shifted["job_sha256"])
            print(f"Native fixture: {baseline['worst_mm']:.3f} mm pass, "
                  f"{shifted['worst_mm']:.3f} mm fail; {baseline['sample_count']} measured poses")

    def test_invalid_specs(self):
        for overrides in [dict(intervals=[]), dict(intervals=[[2, 1]]), dict(intervals=[[0, 4]]),
                          dict(tolerance_mm=float('nan')), dict(tolerance_mm=-1),
                          dict(a=dict(node='Probe', point=[0, 0, float('inf')]))]:
            with self.subTest(overrides=overrides), self.assertRaises(ValueError):
                validate(dict(SPEC, **overrides), 4)


if __name__ == "__main__":
    unittest.main()

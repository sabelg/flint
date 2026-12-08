"""Exercise artist approval, cache repair, replay and reference timing with a real miniature shot."""
from pathlib import Path
import json
import os
import shutil
import tempfile
import unittest
from unittest.mock import patch

import art_review as review


class ShotReview(unittest.TestCase):
    def test_review_to_master(self):
        renderer = review.ROOT / "build/flint-render-sequence"
        ffmpeg = review.encoder()
        with tempfile.TemporaryDirectory() as tmp, patch.dict(os.environ, FLINT_REVIEW_RENDERER=str(renderer)):
            root = Path(tmp)
            sequence = root / "camera.flseq"
            camera = dict(kind=0, keyframes=[dict(t=0, v=[0, 0, 5, 0, 0, 0], fov=49, interp=1)])
            review.save(sequence, dict(format="flseq", version=2, fps=8, duration_sec=1, tracks=[camera]))
            scene = root / "gem.glb"
            shutil.copyfile(review.ROOT / "examples/test_harness_game/assets/meshes/pickup_gem.glb", scene)
            job = root / "shot.json"
            review.save(job, dict(scene="gem.glb", sequence=sequence.name, width=192, height=128))
            reference = root / "ref.png"
            review.subprocess.run([ffmpeg, "-v","error","-f","lavfi","-i","color=gray:s=192x128",
                                   "-frames:v","1", reference], check=True)
            desk = root / "desk"
            with review.locked(desk):
                review.configure(desk, root, job, reference, "native")
                first = review.run(desk, "proof")["proof"]
                self.assertEqual(first["frames"], [0, 3, 7])
                with self.assertRaisesRegex(ValueError, "Approve"):
                    review.run(desk, "render", first["id"])
                with self.assertRaisesRegex(ValueError, "source changed"):
                    review.run(desk, "approve", "stale")
                frame = desk / first["finished"] / "3.png"
                original = frame.read_bytes()
                frame.write_bytes(b"truncated")
                with self.assertRaisesRegex(ValueError, "changed on disk"):
                    review.run(desk, "approve", first["id"])
                review.run(desk, "proof")
                self.assertEqual(frame.read_bytes(), original)
                mtime = frame.stat().st_mtime_ns
                review.run(desk, "approve", first["id"])
                master = review.run(desk, "render", first["id"])["master"]
                self.assertEqual(master["frames"], list(range(8)))
                self.assertNotEqual(master["finished"], first["finished"])
                self.assertEqual(mtime, frame.stat().st_mtime_ns)
                self.assertTrue((desk / master["movie"]).is_file())
                self.assertEqual(review.read(desk / "session.json")["approved"], first["id"])
                review.subprocess.run([ffmpeg,"-v","error","-xerror","-i",desk/master["movie"],"-f","null","-"],check=True)
                movie_ref = root / "reference.mp4"
                shutil.copyfile(desk / master["movie"], movie_ref)
                ref_out = root / "matched"
                ref_out.mkdir()
                review.reference_frames(movie_ref, 8, [0, 7, 9], ref_out, ffmpeg)
                self.assertEqual(review.sha(ref_out / "7.png"), review.sha(ref_out / "9.png"))
                with self.assertRaisesRegex(ValueError, "reference changed"):
                    review.configure(desk, root, job, movie_ref, "native")
                src = json.loads(sequence.read_text())
                src["tracks"][0]["keyframes"][0]["fov"]=52
                review.save(sequence, src)
                with self.assertRaisesRegex(ValueError, "Pinned"):
                    review.run(desk, "render", first["id"])


if __name__ == "__main__":
    unittest.main()

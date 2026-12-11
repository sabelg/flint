"""End-to-end regression for evidence, native articulation, feedback and reusable facades."""

import base64
import gzip
import json
from pathlib import Path
import shlex
import struct
import subprocess
import sys
import tempfile
import unittest
import xml.etree.ElementTree as ET
import zipfile

from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
CLI = [sys.executable, str(ROOT / "tools/flint_cli.py"), "city"]
SAMPLE = ROOT / "examples/city_reconstruction"


class CityReconstructionTest(unittest.TestCase):
    def test_packed_archive_round_trip(self):
        sys.path.insert(0, str(ROOT / "tools"))
        self.addCleanup(sys.path.remove, str(ROOT / "tools"))
        from city_reconstruction.portable import (
            EMBED,
            LEGACY_READER,
            layout,
            pack_file,
            serialize,
        )

        # Spans can coincide across resources, including empty attachments.
        metadata = b'{"asset":{"version":"2.0"},"buffers":[{"byteLength":4}]}'
        metadata += b" " * (-len(metadata) % 4)
        glb = (
            struct.pack(
                "<4s4I",
                b"glTF",
                2,
                len(metadata) + 32,
                len(metadata),
                0x4E4F534A,
            )
            + metadata
            + struct.pack("<II4s", 4, 0x004E4942, b"data")
        )
        files = {
            "district.json": b"{}",
            "first.glb": glb,
            "empty.bin": b"",
            "same.bin": b"",
            "a</script>.json": b"{}",
        }
        for order in ("by_path", "by_type", "glb_sections"):
            spec = layout(files, order)
            raw = gzip.decompress(base64.b64decode(spec["payload"]))
            self.assertEqual(
                {
                    k: b"".join(raw[i : i + n] for i, n in spans)
                    for k, spans in spec["files"]
                },
                files,
            )
            if order == "glb_sections":
                self.assertEqual(len(dict(spec["files"])["first.glb"]), 2)
        with tempfile.TemporaryDirectory() as temp:
            src = Path(temp) / "legacy.html"
            dest = Path(temp) / "out.html"
            original = serialize(
                {k: base64.b64encode(v).decode() for k, v in files.items()}
            )
            src.write_text(
                '<script type="application/json" id="embedded">'
                + original
                + "</script><script>"
                + LEGACY_READER
                + "</script>"
            )
            pack_file(src, dest)
            saved = dest.read_bytes()
            self.assertIn(
                "a</script>.json",
                dict(json.loads(EMBED.search(dest.read_text())[2])["files"]),
            )
            with self.assertRaises(ValueError):
                pack_file(src, src)
            src.write_text("incomplete")
            with self.assertRaises(ValueError):
                pack_file(src, dest)
            self.assertEqual(dest.read_bytes(), saved)

    def test_district_round_trip(self):
        with tempfile.TemporaryDirectory() as temp:
            base = Path(temp)
            out = base / "city"
            features = json.loads((SAMPLE / "district.geojson").read_text())
            # This artificial reference checks view registration and the repair protocol.
            Image.new("RGB", (160, 120), "#bda480").save(
                base / "registered.png"
            )
            evidence = {
                "exchange": [
                    {
                        "kind": "street",
                        "file": "registered.png",
                        "source": "synthetic test image",
                        "camera": {
                            "eye": [20, 10, 20],
                            "target": [6, 3, 5],
                            "fov": 40,
                        },
                    }
                ]
            }
            (base / "evidence.json").write_text(json.dumps(evidence))
            agent = base / "agent.py"
            agent.write_text(
                """import json,sys
job=json.load(sys.stdin)
if "defects" in job["task"]:
    print(json.dumps({"defects":[] if job["recipe"].get("facade",{}).get("frame")=="#223344" else ["Set frame to #223344"]}))
elif job["feedback"]:
    print(json.dumps({**job["candidate"],"facade":{**job["candidate"]["facade"],"frame":"#223344"}}))
else:
    print(json.dumps(job["candidate"]))
"""
            )
            cmd = shlex.join([sys.executable, str(agent)])
            args = [
                "reconstruct",
                str(SAMPLE / "district.geojson"),
                "--coordinates",
                "local",
                "--recipes",
                str(SAMPLE / "recipes.json"),
                "--agent",
                cmd,
                "--critic",
                cmd,
                "--evidence",
                str(base / "evidence.json"),
                "--out",
                str(out),
                "--jobs",
                "2",
                "--portable",
            ]

            def run(*args):
                return json.loads(subprocess.check_output(CLI + list(args)))

            result = run(*args)
            self.assertEqual(result["buildings"], 3)
            manifest = json.loads((out / "district.json").read_text())
            first = out / manifest["buildings"][0]["folder"]
            report = json.loads((first / "review.json").read_text())
            self.assertEqual(len(report["rounds"]), 2)
            self.assertTrue(report["views"][0]["visible_pixels"])
            with Image.open(first / "review-1.png") as image:
                self.assertEqual(image.size, (320, 120))
            model = ET.parse(first / "building.urdf").getroot()
            names = {l.get("name") for l in model.findall("link")}
            self.assertTrue(
                all(
                    j.find("child").get("link") in names
                    for j in model.findall("joint")
                )
            )
            self.assertTrue(
                {"fixed", "prismatic", "revolute"}
                == {j.get("type") for j in model.findall("joint")}
            )
            with zipfile.ZipFile(first / "building.urdf.zip") as package:
                for m in model.iter("mesh"):
                    self.assertIn(m.get("filename"), package.namelist())
            self.assertEqual(
                run(
                    "evaluate",
                    str(out / "district.json"),
                    str(out / "district.json"),
                )["volume_iou"],
                1,
            )
            library = base / "library.json"
            run("evolve", str(out / "district.json"), "--out", str(library))
            new = features["features"][1]
            new["id"] = "unseen"
            new["properties"]["name"] = "New shop"
            held = base / "held.geojson"
            held.write_text(json.dumps({**features, "features": [new]}))
            other = base / "held"
            run(
                "reconstruct",
                str(held),
                "--coordinates",
                "local",
                "--library",
                str(library),
                "--out",
                str(other),
                "--packed-portable",
            )
            self.assertIn(
                "flint-city-gzip-v1", (other / "portable.html").read_text()
            )
            member = json.loads((other / "district.json").read_text())[
                "buildings"
            ][0]
            inherited = json.loads(
                (other / member["folder"] / "recipe.json").read_text()
            )
            self.assertEqual(inherited["facade"]["frame"], "#223344")
            self.assertIn("profile", inherited["facade"]["ornaments"][0])
            self.assertTrue((out / "portable.html").is_file())
            before = (out / "district.json").read_bytes()
            bad = base / "bad.json"
            bad.write_text(
                json.dumps(
                    {
                        "exchange": {
                            "zones": [{"scale": 1, "height": 5, "levels": 9}]
                        }
                    }
                )
            )
            res = subprocess.run(
                CLI
                + [
                    "reconstruct",
                    str(SAMPLE / "district.geojson"),
                    "--coordinates",
                    "local",
                    "--out",
                    str(out),
                    "--recipes",
                    str(bad),
                ],
                capture_output=True,
            )
            self.assertNotEqual(res.returncode, 0)
            self.assertEqual((out / "district.json").read_bytes(), before)


if __name__ == "__main__":
    unittest.main()

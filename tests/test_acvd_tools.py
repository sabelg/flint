"""Black-box tests for asset preservation and geometry kernels behind flint acvd."""
import json
import math
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))
from acvd import TOOLS
from acvd.scene import Scene, write_off


class AssetTools(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.folder = Path(directory.name)

    def cli(self, *args, succeeds=True):
        p = subprocess.run(
            [sys.executable, str(ROOT / "tools/flint_cli.py"), "acvd", *map(str, args)],
            cwd=self.folder,
            capture_output=True,
            text=True,
        )
        if not succeeds:
            self.assertNotEqual(p.returncode, 0)
            return
        self.assertEqual(p.returncode, 0, p.stderr)
        return json.loads(p.stdout)

    def test_manifest(self):
        manifest = self.cli("list")
        self.assertEqual(len(set(TOOLS)), 41)
        self.assertEqual(set(TOOLS), {item for group in manifest["tools"].values() for item in group})

    def test_protected_scene_and_independent_animation(self):
        s = Scene.empty()
        n = 9
        points = [(float(x), float(y), 0.1 * math.sin(x)) for y in range(n) for x in range(n)]
        triangles = []
        for y in range(n - 1):
            for x in range(n - 1):
                a = x + n * y
                triangles.extend([a, a + 1, a + n, a + 1, a + n + 1, a + n])
        s.add_mesh("stone", points, triangles, [(x, 100, 90, 255) for x in range(n * n)])
        s.add_mesh("hinge", [(0, 0, 0), (1, 0, 0), (0, 1, 0)], [0, 1, 2])
        s.doc["nodes"].append(dict(mesh=0, name="another instance"))
        s.doc["scenes"][0]["nodes"].append(2)
        times = s.append([(0.0,), (1.0,)], 5126, "SCALAR", {"min": [0], "max": [1]})
        rotations = s.append([(0, 0, 0, 1), (0, 1, 0, 0)], 5126, "VEC4")
        s.doc["animations"] = [
            dict(
                samplers=[dict(input=times, output=rotations)],
                channels=[dict(sampler=0, target=dict(node=1, path="rotation"))],
            )
        ]
        src = self.folder / "original.glb"
        src.write_bytes(s.encode())
        output = self.folder / "edited.glb"
        result = self.cli(
            "remesh",
            src,
            "--mesh",
            "stone",
            "--vertices",
            56,
            "--pin",
            40,
            "--lock-boundary",
            "--out",
            output,
        )
        edited = Scene.read(output)
        self.assertEqual(s.doc["nodes"], edited.doc["nodes"])
        self.assertEqual(edited.doc["animations"][0]["channels"], s.doc["animations"][0]["channels"])
        sampler = edited.doc["animations"][0]["samplers"][0]
        self.assertEqual(edited.rows(sampler["output"]), s.rows(rotations))
        self.assertEqual(edited.rows(sampler["input"]), s.rows(times))
        old = s.select("stone", 0)
        new = edited.select("stone", 0)
        oldpoints = s.rows(old["attributes"]["POSITION"])
        newpoints = edited.rows(new["attributes"]["POSITION"])
        self.assertIn(oldpoints[40], newpoints)
        for i in range(n):
            for index in (i, n * (n - 1) + i, i * n, i * n + n - 1):
                self.assertIn(oldpoints[index], newpoints)
        for point, color in zip(newpoints, edited.rows(new["attributes"]["COLOR_0"])):
            self.assertEqual(color[0], oldpoints.index(point))
        self.assertLessEqual(result["vertices"], 56)
        self.assertEqual(edited.rows(edited.select("hinge", 0)["indices"]), [(0,), (1,), (2,)])
        saved = output.read_bytes()
        self.cli(
            "remesh",
            src,
            "--mesh",
            "stone",
            "--vertices",
            5,
            "--lock-boundary",
            "--out",
            output,
            succeeds=False,
        )
        self.assertEqual(output.read_bytes(), saved)

    def test_panel_cage_uvs_creases_and_residual_triangles(self):
        scene = Scene.empty()
        xyz = [(0, 0, 0), (1, 0, 0), (1, 1, 0), (0, 1, 0), (0, 0, 1)]
        scene.add_mesh("panel", xyz, [0, 1, 2, 0, 2, 3, 1, 0, 4])
        item = scene.select(None, 0)
        item["attributes"]["TEXCOORD_0"] = scene.append([(x, y) for x, y, _ in xyz], 5126, "VEC2")
        source = self.folder / "panel.glb"
        output = self.folder / "cage.obj"
        source.write_bytes(scene.encode())
        result = self.cli("panel-cage", source, "--out", output)
        self.assertEqual((result["quads"], result["triangles"]), (1, 1))
        lines = output.read_text().splitlines()
        self.assertEqual(sum(l.startswith("vt ") for l in lines), len(xyz))
        self.assertTrue(any(l in ("t crease 2/1/0 0 1 10", "t crease 2/1/0 1 0 10") for l in lines))
        for line in (l for l in lines if l.startswith("f ")):
            for corner in line.split()[1:]:
                v, uv = corner.split("/")
                self.assertEqual(v, uv)
        # A convex panel may still fold over in UV space.
        item["attributes"]["TEXCOORD_0"] = scene.append([(0,0), (1,1), (1,0), (0,1), (0,0)], 5126, "VEC2")
        source.write_bytes(scene.encode())
        result = self.cli("panel-cage", source, "--out", output)
        self.assertEqual((result["quads"], result["triangles"]), (0, 3))
        # Coincident vertices on a UV seam belong to different wedges.
        scene = Scene.empty()
        scene.add_mesh("split", xyz[:4] + [xyz[0], xyz[2]], [0, 1, 2, 4, 5, 3])
        source.write_bytes(scene.encode())
        result = self.cli("panel-cage", source, "--out", output)
        self.assertEqual((result["quads"], result["triangles"]), (0, 2))
        saved = output.read_bytes()
        bad = self.folder / "bad.off"
        write_off(bad, xyz, [0, 1, 2, 0, 1, 3])
        self.cli("panel-cage", bad, "--out", output, succeeds=False)
        self.assertEqual(output.read_bytes(), saved)

    def test_auto_lod_and_local_retry(self):
        scene = Scene.empty()
        points = [(x, y, 0) for y in range(5) for x in range(5)]
        idx = []
        for y in range(4):
            for x in range(4):
                i = y * 5 + x
                idx.extend([i, i + 1, i + 5, i + 1, i + 6, i + 5])
        scene.add_mesh("panel", points, idx)
        scene.doc["nodes"].append(dict(mesh=0, name="instance"))
        scene.doc["scenes"][0]["nodes"].append(1)
        source = self.folder / "scene.glb"
        source.write_bytes(scene.encode())
        first = self.folder / "first"
        self.cli(
            "auto-lod",
            source,
            "--ratios",
            ".65",
            ".85",
            "--lock-boundary",
            "--tolerance",
            ".1",
            "--max-flip",
            "1",
            "--out",
            first,
        )
        report = json.loads((first / "report.json").read_text())
        row = report["parts"]["0:0"]
        self.assertLess(row["triangles"], len(idx) // 3)
        self.assertEqual(
            row["triangles"], min(c["triangles"] for c in row["candidates"] if c["passed"])
        )
        self.assertEqual(len(row["selected"]["view_means"]), 6)
        self.assertTrue((first / row["selected"]["heatmap"]).is_file())
        initial = Scene.read(first / "scene.glb")
        self.assertEqual(initial.doc["nodes"][0]["mesh"], initial.doc["nodes"][1]["mesh"])
        self.assertEqual(len(initial.doc["meshes"]), 1)
        second = self.folder / "second"
        pins = [arg for i in range(len(points)) for arg in ("--pin", i)]
        self.cli("auto-lod", source, "--retry", first, "--part", "0:0", *pins, "--out", second)
        retried = Scene.read(second / "scene.glb")
        report2 = json.loads((second / "report.json").read_text())
        self.assertEqual(report2["parts"]["0:0"]["selected"], "source")
        self.assertEqual(report2["parts"]["1:0"]["triangles"], row["triangles"])
        self.assertTrue((second / report2["parts"]["1:0"]["selected"]["heatmap"]).is_file())
        for node, expected in enumerate([32, row["triangles"]]):
            item = retried.select(str(retried.doc["nodes"][node]["mesh"]), 0)
            self.assertEqual(len(retried.rows(item["indices"])) // 3, expected)
        # Retry checks the source content, including edits to a file with the same name.
        scene.doc["nodes"][0]["name"] = "different"
        source.write_bytes(scene.encode())
        self.cli(
            "auto-lod",
            source,
            "--retry",
            first,
            "--part",
            "0:0",
            "--out",
            self.folder / "bad",
            succeeds=False,
        )

    def test_visual_threshold_rejects_a_geometrically_valid_part(self):
        from PIL import Image

        scene = Scene.empty()
        points = [(x, y, 0) for y in range(5) for x in range(5)]
        colors = [(255, 0, 0, 255) if (x + y) % 2 else (0, 255, 0, 255) for x, y, _ in points]
        triangles = []
        for y in range(4):
            for x in range(4):
                i = 5 * y + x
                triangles.extend([i, i + 1, i + 5, i + 1, i + 6, i + 5])
        scene.add_mesh("colored panel", points, triangles, colors)
        tex = self.folder / "panel.png"
        Image.new("RGB", (4, 4), "white").save(tex)
        scene.doc.update(
            images=[dict(uri=tex.name)],
            textures=[dict(source=0)],
            materials=[
                dict(pbrMetallicRoughness=dict(baseColorTexture=dict(index=0), metallicFactor=0))
            ],
        )
        prim = scene.select(None, 0)
        prim["material"] = 0
        prim["attributes"]["TEXCOORD_0"] = scene.append(
            [(x / 4, y / 4) for x, y, _ in points], 5126, "VEC2"
        )
        source = self.folder / "source.glb"
        source.write_bytes(scene.encode())
        bundle = self.folder / "strict"
        self.cli(
            "auto-lod",
            source,
            "--ratios",
            ".65",
            "--tolerance",
            ".2",
            "--lock-boundary",
            "--max-flip",
            "0",
            "--out",
            bundle,
        )
        row = json.loads((bundle / "report.json").read_text())["parts"]["0:0"]
        trial = row["candidates"][0]
        self.assertEqual(row["selected"], "source")
        self.assertLess(trial["triangles"], row["input_triangles"])
        self.assertTrue(all(v == "inside" for v in trial["envelope"].values()))
        self.assertGreater(trial["worst_mean"], 0)
        saved = Scene.read(bundle / "scene.glb")
        self.assertIn("bufferView", saved.doc["images"][0])
        Image.new("RGB", (4, 4), "red").save(tex)
        self.cli(
            "auto-lod",
            source,
            "--retry",
            bundle,
            "--part",
            "0:0",
            "--out",
            self.folder / "retry",
            succeeds=False,
        )

    def test_rigid_fit_and_residual(self):
        points = [(0, 0, 0), (2, 0, 0), (0, 1, 0), (0, 0, 3)]
        indices = [0, 2, 1, 0, 1, 3, 0, 3, 2, 1, 2, 3]
        angle = 0.12
        scan = [
            (
                math.cos(angle) * x - math.sin(angle) * y + 0.5,
                math.sin(angle) * x + math.cos(angle) * y - 0.4,
                z + 0.2,
            )
            for x, y, z in points
        ]
        a = self.folder / "scan.off"
        b = self.folder / "reference.off"
        write_off(a, scan, indices)
        write_off(b, points, indices)
        result = self.cli(
            "align", a, b, "--center", "--iterations", 160, "--out", self.folder / "heat.glb"
        )
        self.assertLess(result["rms"], 0.001)
        self.assertGreater(abs(result["rotation"][2]), 0.04)
        self.assertIn("COLOR_0", Scene.read(self.folder / "heat.glb").select(None, 0)["attributes"])
        aligned = self.cli("distance", self.folder / "heat.glb", b)
        self.assertLess(aligned["sampled_hausdorff"], 0.005)
        exact = self.cli("distance", b, b, "--divisions", 3)
        self.assertLess(exact["sampled_hausdorff"], 1e-5)
        apart = self.cli("distance", a, b, "--divisions", 3)
        self.assertGreater(apart["sampled_hausdorff"], 0.1)
        self.assertGreater(apart["source_mean"], 0)

    def test_invalid_glb_references(self):
        s = Scene.empty()
        s.add_mesh("triangle", [(0, 0, 0), (1, 0, 0), (0, 1, 0)], [0, 1, 2])
        src = self.folder / "bad.glb"
        item = s.select(None, 0)
        for index in (-1, item["attributes"]["POSITION"]):
            item["indices"] = index
            src.write_bytes(s.encode())
            self.cli("distance", src, src, succeeds=False)

    def test_label_faces_and_coordinates(self):
        raw = self.folder / "volume.raw"
        raw.write_bytes(bytes([1, 1, 2]))
        names = self.folder / "names.json"
        names.write_text('{"1":"Wall","2":"Frame"}')
        out = self.folder / "parts.glb"
        self.cli(
            "labels",
            raw,
            "--size",
            3,
            1,
            1,
            "--origin",
            4,
            5,
            6,
            "--spacing",
            2,
            3,
            4,
            "--names",
            names,
            "--out",
            out,
        )
        scene = Scene.read(out)
        for name, tris, xrange in [("Wall", 20, (4, 8)), ("Frame", 12, (8, 10))]:
            p = scene.select(name, 0)
            self.assertEqual(len(scene.rows(p["indices"])), tris * 3)
            xyz = scene.rows(p["attributes"]["POSITION"])
            self.assertEqual((min(q[0] for q in xyz), max(q[0] for q in xyz)), xrange)
        self.assertEqual([n["extras"]["label"] for n in scene.doc["nodes"]], [1, 2])
        old = out.read_bytes()
        self.cli("labels", raw, "--size", 3, 1, 2, "--out", out, succeeds=False)
        self.assertEqual(out.read_bytes(), old)

    def test_qem_edit_one_instance_and_tolerance(self):
        s = Scene.empty()
        points = [(x, y, 0.0) for y in range(5) for x in range(5)]
        idx = []
        for y in range(4):
            for x in range(4):
                a = 5 * y + x
                idx.extend((a, a + 1, a + 5, a + 1, a + 6, a + 5))
        s.add_mesh("tiles", points, idx)
        p = s.select(None, 0)
        p["attributes"]["TEXCOORD_0"] = s.append([(x / 4, y / 4) for x, y, _ in points], 5126, "VEC2")
        p["targets"] = [{"POSITION": s.append([(0.0, 0.0, i / 10) for i in range(25)], 5126, "VEC3")}]
        s.doc["nodes"].append({"name": "hinged copy", "mesh": 0})
        s.doc["scenes"][0]["nodes"].append(1)
        source = self.folder / "source.glb"
        source.write_bytes(s.encode())
        dest = self.folder / "scene.glb"
        report = self.cli(
            "qem",
            source,
            "--mesh",
            0,
            "--scene",
            "--node",
            1,
            "--pin",
            12,
            "--lock-boundary",
            "--faces",
            26,
            "--out",
            dest,
        )
        self.assertLess(report["triangles"], 32)
        result = Scene.read(dest)
        self.assertEqual(result.doc["nodes"][0]["mesh"], 0)
        self.assertEqual(result.doc["nodes"][1]["mesh"], 1)
        ref = result.select("0", 0)
        new = result.select("1", 0)
        self.assertEqual(result.rows(ref["indices"]), s.rows(p["indices"]))
        kept = result.rows(new["attributes"]["POSITION"])
        self.assertIn(points[12], kept)
        for key, attr, old in [
            ("TEXCOORD_0", new["attributes"], p["attributes"]),
            ("POSITION", new["targets"][0], p["targets"][0]),
        ]:
            self.assertEqual(result.rows(attr[key]), [s.rows(old[key])[points.index(v)] for v in kept])
        saved = dest.read_bytes()
        self.cli(
            "qem",
            source,
            "--mesh",
            0,
            "--scene",
            "--faces",
            10,
            "--tolerance",
            1e-8,
            "--out",
            dest,
            succeeds=False,
        )
        self.assertEqual(dest.read_bytes(), saved)

    def test_missing_strip_and_shared_smoothed_faces(self):
        a = self.folder / "strip.off"
        b = self.folder / "half.off"
        points = [(0, 0, 0), (1, 0, 0), (0, 1, 0), (1, 1, 0)]
        write_off(a, points, [0, 1, 2, 1, 3, 2])
        write_off(b, points[:3], [0, 1, 2])
        self.assertTrue(self.cli("envelope", a, a, "--tolerance", 0.001)["ok"])
        self.cli("envelope", b, a, "--tolerance", 0.01, succeeds=False)
        raw = self.folder / "labels.raw"
        raw.write_bytes(bytes([1, 2, 1, 2]))
        dest = self.folder / "labels.glb"
        self.cli("labels", raw, "--size", 2, 2, 1, "--smooth", "--out", dest)
        s = Scene.read(dest)

        def triangles(name):
            p = s.select(name, 0)
            v = s.rows(p["attributes"]["POSITION"])
            i = [r[0] for r in s.rows(p["indices"])]
            self.assertEqual(len(v), len(set(v)))
            self.assertTrue(any(z != round(z) for _, _, z in v))
            return {tuple(sorted(v[j] for j in t)) for t in zip(i[::3], i[1::3], i[2::3])}

        self.assertEqual(len(triangles("label-1") & triangles("label-2")), 4)

    def test_coarse_partial_scan_with_a_bad_match(self):
        target_pts = [(0, 0, 0), (2, 0, 0), (0, 1, 0), (0, 0, 3), (4, 0, 0), (4, 2, 0), (5, 0, 2)]
        target_faces = [0, 2, 1, 0, 1, 3, 0, 3, 2, 1, 2, 3, 4, 5, 6]
        source_pts = [(-z + 4, y + 2, x - 3) for x, y, z in target_pts[:4]] + [
            (10, 8, 8),
            (12, 8, 8),
            (10, 9, 8),
        ]
        target = self.folder / "reference.off"
        scan = self.folder / "scan.off"
        write_off(target, target_pts, target_faces)
        write_off(scan, source_pts, target_faces)
        pairs = self.folder / "pairs.json"
        pairs.write_text(json.dumps([[0, 0], [1, 1], [2, 2], [3, 3], [5, 0]]))
        report = self.cli(
            "align",
            scan,
            target,
            "--coarse",
            "--landmarks",
            pairs,
            "--inlier-distance",
            0.01,
            "--out",
            self.folder / "match.glb",
        )
        self.assertAlmostEqual(report["source_overlap"], 4 / 7)
        self.assertAlmostEqual(report["target_overlap"], 4 / 7)
        self.assertLess(report["inlier_rms"], 1e-4)
        self.assertGreater(report["rms"], 1)

    def test_coarse_pose_and_visual_damage(self):
        from PIL import Image, ImageDraw

        a = self.folder / "source.off"
        b = self.folder / "target.off"
        pts = [(0, 0, 0), (1, 0, 0), (0, 2, 0), (0, 0, 3)]
        idx = [0, 2, 1, 0, 1, 3, 0, 3, 2, 1, 2, 3]
        write_off(a, [(8 - z, y, 3 + x) for x, y, z in pts], idx)
        write_off(b, pts, idx)
        result = self.cli(
            "align", a, b, "--coarse", "--inlier-distance", 0.01, "--out", self.folder / "aligned.glb"
        )
        self.assertLess(result["rms"], 0.0001)
        self.assertEqual((result["source_overlap"], result["target_overlap"]), (1, 1))
        src = self.folder / "a"
        dst = self.folder / "b"
        src.mkdir()
        dst.mkdir()
        im = Image.new("RGB", (64, 64))
        im.save(src / "frame.png")
        ImageDraw.Draw(im).rectangle((8, 8, 22, 22), fill="white")
        im.save(dst / "frame.png")
        vis = self.cli("visual", src, dst, "--region", "handle=4,4,26,26", "--out", self.folder / "qa")
        self.assertEqual(vis["worst"]["region"], "handle")
        self.assertGreater(vis["worst"]["mean"], 0)
        self.assertTrue((self.folder / "qa" / vis["worst"]["heatmap"]).is_file())


if __name__ == "__main__":
    unittest.main()

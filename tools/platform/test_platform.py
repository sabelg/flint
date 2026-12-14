"""Integration through HTTP, SQLite and the same isolated runner as deployment."""

import io
import os
import tempfile
import unittest

from fastapi.testclient import TestClient
from PIL import Image


class PlatformIntegration(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.temp = tempfile.TemporaryDirectory()
        os.environ["FLINT_DATA"] = cls.temp.name
        from . import api, store, worker

        cls.store = store
        cls.worker = worker
        cls.client = TestClient(api.app)
        cls.keys = {}
        with store.db(True) as conn:
            for name in ("a", "b"):
                key = store.token()
                conn.execute("INSERT INTO apps VALUES(?,?)", (name, store.hashed(key)))
                cls.keys[name] = {"Authorization": "Bearer " + key}

    @classmethod
    def tearDownClass(cls):
        cls.client.close()
        cls.temp.cleanup()

    def test_external_app_flow(self):
        c = self.client
        h = self.keys["a"]
        b = self.keys["b"]
        self.assertEqual(c.get("/v1/projects").status_code, 401)
        p = c.post("/v1/projects", headers=h, json={"name": "Control"}).json()["id"]
        base = f"/v1/projects/{p}"
        data = io.BytesIO()
        Image.new("RGB", (64, 64), "white").save(data, format="PNG")

        def upload():
            return c.post(
                base + "/assets?name=one.png", headers=h, content=data.getvalue()
            ).json()["id"]

        asset = upload()
        self.assertEqual(upload(), asset)
        self.assertEqual(
            c.post(
                base + "/assets?name=bad.jpg", headers=h, content=b"wrong"
            ).status_code,
            422,
        )
        self.assertEqual(c.get(base + "/assets/" + asset, headers=b).status_code, 404)
        body = {
            "kind": "object",
            "source": "authored",
            "license": "test control",
            "assets": [asset, asset],
        }
        cap = c.post(base + "/captures", json=body, headers=h).json()["id"]
        self.assertEqual(
            c.post(base + "/captures", json=body, headers=h).json()["id"], cap
        )
        self.assertEqual(c.get(base + "/captures/" + cap, headers=b).status_code, 404)
        route = base + "/analysis"
        args = {"capture": cap}
        key = c.post(route, json=args, headers=h).json()["id"]
        self.assertEqual(key, c.post(route, json=args, headers=h).json()["id"])
        path = base + "/jobs/" + key
        self.assertEqual(
            c.post(path + "/cancel", headers=h, json={}).json()["state"], "cancelled"
        )
        self.assertEqual(
            c.post(path + "/retry", headers=h, json={}).json()["state"], "queued"
        )
        self.assertEqual(
            c.put(path + "/priority", json={"priority": 3}, headers=b).status_code, 404
        )
        self.assertEqual(
            c.put(path + "/priority", json={"priority": 3}, headers=h).json()[
                "priority"
            ],
            3,
        )
        self.worker.execute(self.worker.claim())
        result = c.get(path, headers=h).json()
        self.assertEqual(result["state"], "done", result["error"])
        self.assertEqual(result["result"]["metrics"]["unique"], 1)
        self.assertEqual(
            c.post(path + "/viewer-ticket", headers=h, json={}).status_code, 409
        )
        custom = {
            "diameter_mm": 70,
            "height_mm": 140,
            "design_width_mm": 45,
            "design_height_mm": 15,
            "text": "Flint",
        }
        key = c.post(base + "/customizations", json=custom, headers=h).json()["id"]
        self.worker.execute(self.worker.claim())
        path = base + "/jobs/" + key
        row = c.get(path, headers=h).json()
        self.assertEqual(row["state"], "done", row["error"])
        files = row["result"]["files"]
        release = base + "/presentation"
        self.assertEqual(
            c.get(release, headers=h).json(), {"candidate": None, "approved": None}
        )
        self.assertEqual(
            c.post(
                release, headers=b, json={"job": key, "status": "candidate"}
            ).status_code,
            404,
        )
        self.assertEqual(
            c.post(release, headers=h, json={"job": key, "status": "candidate"}).json(),
            {"candidate": key, "approved": None},
        )
        self.assertEqual(
            c.post(
                release, headers=h, json={"job": key, "status": "approved"}
            ).status_code,
            403,
        )
        self.assertIn("outlines.dxf", files)
        src = c.post(path + "/viewer-ticket", headers=h, json={}).json()["viewer"]
        ticket = {"X-Flint-Viewer": src.split("#")[-1]}
        visible = c.get(f"/v1/view/{p}/{key}", headers=ticket).json()["metrics"]
        self.assertIn("representation", visible)
        self.assertNotIn("seconds", visible)
        self.assertEqual(
            c.get(base + "/assets/" + files["cylinder.glb"], headers=ticket).content[
                :4
            ],
            b"glTF",
        )
        self.assertEqual(
            c.get(base + "/assets/" + asset, headers=ticket).status_code, 404
        )
        self.assertEqual(
            c.get(
                base + "/assets/" + files["outlines.dxf"], headers=ticket
            ).status_code,
            404,
        )
        with self.store.db() as conn:
            conn.execute("UPDATE tickets SET expires=0")
            self.assertGreater(
                conn.execute("SELECT count(*) FROM audit").fetchone()[0], 0
            )
        self.assertEqual(
            c.get(
                base + "/assets/" + files["cylinder.glb"], headers=ticket
            ).status_code,
            404,
        )

    def test_phase2_review_and_capture_isolation(self):
        c, h, b = self.client, self.keys["a"], self.keys["b"]
        project = c.post("/v1/projects", headers=h, json={"name": "Phase II"}).json()[
            "id"
        ]
        base = f"/v1/projects/{project}"
        json_asset = c.post(
            base + "/assets?name=pose.json", headers=h, content=b'{"frame":1}'
        ).json()["id"]
        self.assertEqual(
            c.post(
                base + "/assets?name=broken.json", headers=h, content=b"invalid"
            ).status_code,
            422,
        )
        caps = [
            c.post(
                base + "/captures",
                headers=h,
                json={
                    "kind": "object",
                    "source": source,
                    "license": "test fixture",
                    "assets": [json_asset],
                },
            ).json()["id"]
            for source in ("first", "second")
        ]
        merged = c.post(
            base + "/capture-merges", headers=h, json={"captures": caps}
        ).json()["id"]
        self.assertEqual(
            c.get(base + "/captures/" + merged, headers=h).json()["metadata"][
                "parent_captures"
            ],
            caps,
        )
        self.assertEqual(
            c.post(
                base + "/capture-merges", headers=b, json={"captures": caps}
            ).status_code,
            404,
        )
        key = c.post(base + "/articulation-control", headers=h, json={}).json()["id"]
        self.worker.execute(self.worker.claim())
        path = base + "/jobs/" + key

        def picture(fmt):
            data = io.BytesIO()
            Image.new("RGB", (12, 12), "green").save(data, format=fmt)
            return c.post(
                base + "/assets?name=fixture." + fmt.lower(),
                headers=h,
                content=data.getvalue(),
            ).json()["id"]

        evidence = {
            "assessment": "conceptual",
            "observation": "Controlled test",
            "renderer": "Fixture",
            "comparison": picture("PNG"),
            "orbit": picture("WEBP"),
            "load_seconds": 1,
        }
        self.assertEqual(
            c.post(path + "/visual-reviews", headers=b, json=evidence).status_code, 404
        )
        self.assertEqual(
            c.post(path + "/visual-reviews", headers=h, json=evidence).status_code, 201
        )
        self.assertEqual(
            c.get(path, headers=h).json()["assessment"]["validation"],
            "visually_reviewed",
        )
        ticket = (
            c.post(path + "/viewer-ticket", headers=h, json={})
            .json()["viewer"]
            .split("#")[-1]
        )
        self.assertEqual(
            c.get(
                base + "/assets/" + evidence["orbit"],
                headers={"X-Flint-Viewer": ticket},
            ).status_code,
            404,
        )

    def test_plateau_ticket_scope(self):
        from .api import visual_files

        resources = {
            "manifest.json": "manifest",
            "c_12.bin": "geometry",
            "tex_27_0.webp": "atlas",
            "hero_props.bin": "props",
            "sky_sunset.jpg": "sky",
            "hero_brick.webp": "brick",
            "private-camera.json": "private",
            "../c_5.bin": "outside",
        }
        self.assertEqual(visual_files({"files": resources}), {})
        self.assertEqual(
            set(
                visual_files(
                    {"scene_profile": "plateau-twilight-v1", "files": resources}
                ).values()
            ),
            {"manifest", "geometry", "atlas", "props", "sky", "brick"},
        )

    def test_brush_checkpoint_completeness(self):
        from pathlib import Path

        from .brush_checkpoint import vertex_count

        fields = ["x", "y", "z", "f_dc_0", "rot_0", "scale_0", "opacity"]
        header = (
            "ply\nformat binary_little_endian 1.0\nelement vertex 2\n"
            + "".join(f"property float {name}\n" for name in fields)
            + "end_header\n"
        )
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / "model_1000.ply"
            data = header.encode() + bytes(len(fields) * 2 * 4)
            path.write_bytes(data)
            self.assertEqual(vertex_count(path), 2)
            path.write_bytes(data[:-1])
            self.assertEqual(vertex_count(path), 0)

    def test_registered_depth_metric_cloud(self):
        import numpy as np
        import trimesh

        c, headers = self.client, self.keys["a"]
        project = c.post(
            "/v1/projects", headers=headers, json={"name": "Depth fixture"}
        ).json()["id"]
        base = f"/v1/projects/{project}"

        def upload(array, name):
            stream = io.BytesIO()
            Image.fromarray(array).save(stream, format="PNG")
            return c.post(
                base + "/assets?name=" + name,
                headers=headers,
                content=stream.getvalue(),
            ).json()["id"]

        depth = upload(np.array([[1000, 0], [2000, 1000]], dtype="uint16"), "depth.png")
        color = upload(np.full((2, 2, 3), 128, dtype="uint8"), "registered.png")
        cap = c.post(
            base + "/captures",
            headers=headers,
            json={
                "kind": "object",
                "source": "synthetic calibration",
                "license": "test control",
                "assets": [depth, color],
            },
        ).json()["id"]
        pose = np.eye(4)
        pose[0, 3] = 10
        frame = {
            "depth": depth,
            "color": color,
            "fx": 2,
            "fy": 2,
            "cx": 0,
            "cy": 0,
            "camera_to_world": pose.tolist(),
        }
        request = {
            "capture": cap,
            "frames": [frame],
            "coordinate_system": "metric fixture",
            "pixel_stride": 1,
            "metres_per_unit": 0.001,
        }
        job = c.post(base + "/depth-clouds", headers=headers, json=request).json()["id"]
        self.worker.execute(self.worker.claim())
        row = c.get(base + "/jobs/" + job, headers=headers).json()
        self.assertEqual(row["state"], "done", row["error"])
        files = row["result"]["files"]
        cloud = trimesh.load(
            io.BytesIO(
                c.get(base + "/assets/" + files["depth.ply"], headers=headers).content
            ),
            file_type="ply",
        )
        np.testing.assert_allclose(
            cloud.vertices, [[10, 0, 1], [10, 1, 2], [10.5, 0.5, 1]]
        )
        self.assertEqual(row["result"]["metrics"]["frame_counts"], [3])

    def test_ground_control_with_independent_check(self):
        from .aerial import ground_alignment

        def point(name, xyz):
            x, y, z = xyz
            return {
                "name": name,
                "local_xyz": xyz,
                "east_north_height_m": [400000 - 2 * y, 4500000 + 2 * x, 300 + 2 * z],
            }

        fit = [
            point(str(i), xyz)
            for i, xyz in enumerate([(0, 0, 0), (9, 0, 1), (0, 12, 0), (2, 3, 5)])
        ]
        check = point("independent", (5, 8, 1))
        check["east_north_height_m"][0] += 3
        check["east_north_height_m"][2] -= 0.4
        controls = {
            "epsg": 26917,
            "vertical_reference": "Synthetic metric heights",
            "source": "Generated control",
            "fit": fit,
            "check": [check],
        }
        scale, _, _, crs, metrics = ground_alignment(controls)
        self.assertAlmostEqual(scale, 2)
        self.assertEqual(crs, "EPSG:26917")
        self.assertAlmostEqual(metrics["ground_horizontal_rmse_m"], 3)
        self.assertAlmostEqual(metrics["ground_vertical_rmse_m"], 0.4)
        with self.assertRaises(ValueError):
            ground_alignment(controls | {"check": [fit[0]]})
        with self.assertRaises(ValueError):
            ground_alignment(controls | {"epsg": 4326})

    def test_login_code_and_origin(self):
        with self.store.db() as conn:
            code = self.store.issue_session(conn, "b", "code", 300)
        self.assertEqual(
            self.client.post("/v1/session", json={"code": code}).status_code, 200
        )
        self.assertEqual(
            self.client.post("/v1/session", json={"code": code}).status_code, 401
        )
        self.assertEqual(
            self.client.post(
                "/v1/projects",
                headers={"Origin": "https://example.org"},
                json={"name": "x"},
            ).status_code,
            403,
        )
        self.client.cookies.clear()


if __name__ == "__main__":
    unittest.main()

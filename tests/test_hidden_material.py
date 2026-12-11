"""Check the authoring entry point against occluded and overlapping observations."""

import importlib.util
import json
import sys
import tempfile
import unittest
from pathlib import Path

if any(importlib.util.find_spec(name) is None for name in ("numpy", "scipy")):
    raise unittest.SkipTest("install the optional hidden-material authoring dependencies")

import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
from acvd.scene import Scene
from asset_authoring.atlas_geometry import Atlas
from asset_authoring.hidden_back import layout, truth
from asset_authoring.material import embed
from picture_world_build import main


class HiddenMaterialTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.work = Path(temp.name)
        scene = Scene.empty()
        verts = [
            (x, y, z)
            for z in (0.2, -0.2)
            for x, y in [(-0.5, 0.5), (-0.5, -0.5), (0.5, -0.5), (0.5, 0.5)]
        ]
        scene.add_mesh("two layers", verts, [0, 1, 2, 0, 2, 3, 4, 5, 6, 4, 6, 7])
        prim = scene.select(None, 0)
        uv = [
            (u + shift, v)
            for shift in (0, 0.5)
            for u, v in ((0.05, 0.05), (0.05, 0.95), (0.45, 0.95), (0.45, 0.05))
        ]
        prim["attributes"]["TEXCOORD_0"] = scene.append(uv, 5126, "VEC2")
        scene.doc["materials"] = [{"pbrMetallicRoughness": {}}]
        prim["material"] = 0
        self.source = self.work / "mesh.glb"
        self.scene = scene
        self.set_texture(12)
        self.atlas = Atlas(scene, 128)

    def set_texture(self, hidden):
        rgba = np.full((128, 128, 4), 255, dtype="uint8")
        rgba[:, :64, :3] = (120, 50, 30)
        rgba[:, 64:, :3] = hidden
        embed(self.scene, layout(self.scene), "baseColorTexture", Image.fromarray(rgba))
        self.source.write_bytes(self.scene.encode())

    def stage(self, action, name, *args):
        out = self.work / name
        self.assertEqual(
            main(
                list(
                    map(
                        str,
                        [
                            action,
                            "--source",
                            self.source,
                            "--size",
                            128,
                            "--out",
                            out,
                            *args,
                        ],
                    )
                )
            ),
            0,
        )
        return out

    def test_palette_uses_registered_observations_and_preserves_protected_texels(self):
        from asset_authoring.material_palette import match_palette

        atlas = self.atlas
        maps = truth(self.scene, 128)
        ids = np.flatnonzero(atlas.surface)
        provenance = np.zeros_like(atlas.surface, dtype="uint8")
        provenance[ids] = 1
        provenance[ids[:2]] = [5, 4]
        coverage = np.zeros_like(provenance)
        coverage[ids[:2]] = [255, 200]
        regions = np.ones_like(provenance)
        positions = atlas.xyz[ids]
        features = np.zeros((len(ids), 5), dtype="uint8")
        args = (atlas, maps, coverage, regions, provenance)
        color, finish, status = match_palette(*args, positions, features)
        for output, original in zip((color, finish, status), (*maps, coverage)):
            np.testing.assert_array_equal(output[ids[:2]], original[ids[:2]])
        self.assertTrue((color[ids[2:], :3] == maps[0][ids[0], :3]).all())
        self.assertTrue((finish[ids[2:], 1:3] == maps[1][ids[0], 1:3]).all())
        self.assertTrue((status[ids[2:]] == 128).all())
        with self.assertRaisesRegex(ValueError, "ordered UV samples"):
            match_palette(*args, positions[::-1], features)

    def test_material_challenge_selects_without_a_reference_asset(self):
        run = self.stage("hidden-back", "run", "--native-fill", "multiview")
        prepared = self.work / "prepared"
        self.assertEqual(main(["material-challenge", "prepare", str(run), str(prepared)]), 0)
        with np.load(prepared / "geometry.npz") as geo:
            rows = len(geo["positions"])
        for tag in ("full", "fold0", "fold1"):
            with np.load(prepared / tag / "observations.npz") as obs:
                # A stand-in provider can only learn this fold's measured palette.
                field = np.tile(np.median(obs["pbr"], axis=0).astype("uint8"), (rows, 1))
            for name in ("raw", "conditioned"):
                np.save(prepared / tag / (name + ".npy"), field)
        (run / "reference" / "asset.glb").unlink()
        output = self.work / "selected"
        self.assertEqual(main(["material-challenge", "select", str(run), str(prepared), str(output)]), 0)
        report = json.loads((output / "selection.json").read_text())
        self.assertEqual(len(report["fold_mae"]["0"]), 2)
        expected = truth(Scene.read(run / "multiview" / "asset.glb"), 128)
        actual = truth(Scene.read(output / "selected" / "asset.glb"), 128)
        observed = np.array(Image.open(run / "provenance.png")).ravel() == 5
        for a, b in zip(expected, actual):
            np.testing.assert_array_equal(a[observed], b[observed])

    def test_registered_view_atlas_preserves_observed_texels_and_triangle_order(self):
        from asset_authoring.registered_views import transfer

        known = self.atlas.camera_mask(0)
        anchor = truth(self.scene, 128)
        donor = Scene.read(self.source)
        rgb = np.full((64, 192, 3), 17, dtype="uint8")
        rgb[:, 96:] = [181, 111, 20]
        embed(donor, layout(donor), "baseColorTexture", Image.fromarray(rgb))
        embed(donor, layout(donor), "metallicRoughnessTexture", Image.new("RGB", (192, 64), (255, 90, 6)))
        first, mr, status = transfer(self.atlas, donor, anchor, known)
        hidden = self.atlas.surface & ~known
        np.testing.assert_array_equal(first[known], anchor[0][known])
        np.testing.assert_array_equal(mr[known], anchor[1][known])
        self.assertTrue((first[hidden, :3] == [181, 111, 20]).all())
        self.assertTrue((mr[hidden, 1:3] == [90, 6]).all())
        self.assertTrue((status[hidden] == 128).all())
        prim = donor.select(None, 0)
        indices = donor.rows(prim["indices"])
        prim["indices"] = donor.append(indices[3:] + indices[:3], 5123, "SCALAR")
        with self.assertRaisesRegex(ValueError, "ordered triangle positions"):
            transfer(self.atlas, donor, anchor, known)

    def test_channel_selection_hides_validation_pixels_from_the_donor(self):
        from asset_authoring.channel_selection import (
            blocked_folds,
            generate_donor,
            select_expert,
        )
        from unittest.mock import patch

        known = self.atlas.camera_mask(0)
        withheld, other = blocked_folds(self.atlas, known)
        np.testing.assert_array_equal(withheld | other, known)
        self.assertFalse((withheld & other).any())
        rgba = np.full((len(known), 4), 255, dtype="uint8")
        inputs = []

        def inspect_run(args, check):
            folder = Path(args[1])
            inputs.append(
                [
                    np.array(Image.open(folder / name))
                    for name in ("condition_rgba.png", "albedo.png", "mra.png")
                ]
            )

        with patch(
            "asset_authoring.channel_selection.subprocess.run", side_effect=inspect_run
        ), patch("asset_authoring.hidden_back.rebake_supra", return_value=(None, {})):
            for index in (1, 2):
                folder = self.work / str(index)
                folder.mkdir()
                changed = rgba.copy()
                changed[withheld] = 15 * index
                generate_donor(
                    "test-runner",
                    folder,
                    self.atlas,
                    (other, changed, changed),
                    changed,
                )
        for a, b in zip(*inputs):
            np.testing.assert_array_equal(a, b)
        off = inputs[0][0][:, :, 3] == 0
        self.assertTrue(all(not im[off].any() for im in inputs[0]))
        self.assertEqual(
            select_expert([{"native": 9, "donor": 2}], ["native", "donor"]), "donor"
        )
        self.assertEqual(
            select_expert([{"native": 1, "donor": 9}], ["native", "donor"]), "native"
        )

    def test_whole_material_holdout_cannot_override_a_seeded_finish(self):
        from types import SimpleNamespace
        from unittest.mock import patch
        from asset_authoring.channel_selection import channel_select

        ids = np.arange(256)
        known = ids < 128
        labels = np.where(ids % 128 < 64, 1, 2)
        atlas = SimpleNamespace(
            size=16, surface=np.ones(256, bool), points=np.eye(3), faces=[[0, 1, 2]]
        )
        rgb = np.zeros((256, 4), dtype=np.uint8)
        finish = np.zeros_like(rgb)
        native_mr = finish.copy()
        native_mr[~known, 1:3] = 190
        status = np.where(known, 255, 128).astype("uint8")
        native = rgb, native_mr, status
        evidence = dict(
            provenance=np.where(known, 5, 2), expected=np.full(256, 8.0), view_veto={}
        )

        def maps(*args, **kwargs):
            # A region estimate matches the full withheld material perfectly.
            color = {"native": (rgb[:, :3], status)}
            material = {
                "native": (np.full((256, 2), 190), status),
                "region": (finish[:, 1:3], status),
            }
            return native, {"provenance": np.full(256, 2)}, (color, material)

        folds = [known & (labels == k) for k in (1, 2)]
        with patch(
            "asset_authoring.channel_selection.blocked_folds", return_value=folds
        ), patch(
            "asset_authoring.channel_selection.expert_maps", side_effect=maps
        ), patch(
            "asset_authoring.hidden_back.save_asset"
        ):
            selected, receipt, _ = channel_select(
                SimpleNamespace(match_components=False, source=self.source),
                self.work,
                atlas,
                labels,
                (known, rgb, finish),
                native,
                evidence,
            )
        for material in receipt["materials"].values():
            self.assertEqual(material["finish"]["observed_samples"], 64)
            self.assertEqual(material["finish"]["fold_errors"], [])
            self.assertEqual(material["finish"]["expert"], "native")
        np.testing.assert_array_equal(selected[1], native_mr)

    def test_channel_calibration_accepts_observations_and_checks_object_splits(self):
        from asset_authoring.material_calibration import (
            apply_profile,
            calibrate,
            fit_profile,
        )

        out = self.stage(
            "hidden-back", "channels", "--native-fill", "multiview", "--channel-select"
        )
        report = json.loads((out / "report.json").read_text())
        self.assertEqual(report["methods"]["channel-select"]["observed_rgb_mae"], 0)
        sparse = fit_profile([report["channel_risk"]], (255, 255))
        self.assertEqual(sparse["color"]["limit"], -1)
        self.assertEqual(sparse["finish"]["limit"], -1)
        for material in report["channel_selection"]["materials"].values():
            if material["finish"]["observed_samples"] == 0:
                self.assertTrue(
                    material["finish"]["expert"] == "native"
                    or len(material["finish"]["unseeded_proxy_labels"]) >= 2
                )
        risk = {
            "color": np.array([0, 2, np.inf, 0]),
            "finish": np.array([0, 22, np.inf, 0]),
        }
        profile = {
            "version": 1,
            "channels": {"color": {"limit": 4}, "finish": {"limit": -1}},
        }
        masks = apply_profile(
            profile, risk, np.array([1, 0, 0, 0], bool), np.array([1, 1, 1, 0], bool)
        )
        np.testing.assert_array_equal(masks["color"], [1, 1, 0, 0])
        np.testing.assert_array_equal(masks["finish"], [1, 0, 0, 0])
        records = [
            dict(
                object="a",
                family="toy",
                split="calibration",
                report="channels/report.json",
            ),
            dict(
                object="b",
                family="toy",
                split="evaluation",
                report="channels/report.json",
            ),
        ]
        manifest = self.work / "manifest.json"
        manifest.write_text(json.dumps(records))
        with self.assertRaisesRegex(ValueError, "families"):
            calibrate(manifest, self.work / "profile.json", (20, 20))
        records[1]["family"] = "different"
        manifest.write_text(json.dumps(records))
        with self.assertRaisesRegex(ValueError, "Duplicate object"):
            calibrate(manifest, self.work / "profile.json", (20, 20))

    def test_photo_overlap_requires_consistent_offsets_and_keeps_unseen_pixels(self):
        from asset_authoring.orb_review import match_overlap

        sample = np.full((130, 3), 120, dtype="uint8")
        reference = sample.copy()
        reference[:32, 0] += 18
        reference[32:64, 0] -= 18
        reference[:64, 1] += 25
        ids = np.arange(130)
        covered = ids < 100
        adjusted, report = match_overlap(
            sample, reference, ids < 64, covered, ids[:, None], (0, 1)
        )
        self.assertEqual(report["offsets"], [0, 25])
        np.testing.assert_array_equal(adjusted[~covered], sample[~covered])
        np.testing.assert_array_equal(adjusted[:, 0], sample[:, 0])
        self.assertTrue(np.all(adjusted[covered, 1] == 145))
        unchanged, empty = match_overlap(
            sample, reference, ids < 20, covered, ids[:, None], (0, 1)
        )
        np.testing.assert_array_equal(unchanged, sample)
        self.assertEqual(empty["offsets"], [0, 0])

    def test_reserved_environment_uses_camera_directions_and_linear_color(self):
        from asset_authoring.orb_review import illuminate

        n = np.array([[0.0, 0.0, 1.0]])
        base = np.array([[0.1, 0.2, 0.3]])
        finish = np.array([[0.6, 0.0]])
        uniform = np.ones((16, 32, 3))
        with_light = illuminate(uniform, n, n, base, finish)
        np.testing.assert_allclose(
            illuminate(2 * uniform, n, n, base, finish), 2 * with_light
        )
        self.assertTrue((with_light[0, 1:] > with_light[0, :-1]).all())
        # The provider's environment convention puts camera-facing +Z on the left edge.
        front = np.zeros_like(uniform)
        front[:, :4] = 1
        rear = np.roll(front, 16, axis=1)
        self.assertGreater(
            illuminate(front, n, n, base, finish).mean(),
            illuminate(rear, n, n, base, finish).mean(),
        )

    def test_withheld_ground_truth_never_enters_completion(self):
        a = self.stage(
            "hidden-back", "first", "--native-fill", "multiview", "--suggest-view"
        )
        self.set_texture(210)
        b = self.stage(
            "hidden-back", "second", "--native-fill", "multiview", "--suggest-view"
        )
        mask = np.array(Image.open(a / "observed.png"))
        self.assertFalse(mask[:, 64:].any())
        reports = [json.loads((path / "report.json").read_text()) for path in (a, b)]
        self.assertEqual(
            reports[0]["next_view"]["candidates"], reports[1]["next_view"]["candidates"]
        )
        self.assertEqual(reports[0]["view_validation"], reports[1]["view_validation"])
        for file in ("provenance.png", "expected-error.png"):
            np.testing.assert_array_equal(Image.open(a / file), Image.open(b / file))
        np.testing.assert_array_equal(
            Image.open(a / "confidence.png"), Image.open(b / "confidence.png")
        )
        for method in (
            "baseline",
            "region",
            "surface",
            "adaptive",
            "selective",
            "multiview",
        ):
            one = truth(Scene.read(a / method / "asset.glb"), 128)
            two = truth(Scene.read(b / method / "asset.glb"), 128)
            np.testing.assert_array_equal(one, two)
            scores = [
                json.loads((p / "report.json").read_text())["methods"][method]
                for p in (a, b)
            ]
            self.assertNotEqual(
                scores[0]["hidden_rgb_mae"], scores[1]["hidden_rgb_mae"]
            )

    def test_surface_fill_carries_observed_stripes_onto_parallel_surface(self):
        from asset_authoring.native import run

        # Two parallel faces with the same in-plane coordinates. Only the near
        # side supplies a signal. The weak bands are narrower than a local tile.
        y, x = np.indices((64, 64))
        known = y < 32
        z = np.where(known, 180, 60)
        xyz = np.stack([64 + 2 * x, 96 + 2 * (y % 32), z], axis=-1)
        normals = np.stack([np.full_like(z, 128), np.full_like(z, 128),
                            np.where(known, 255, 0)], axis=-1)
        signal = 120 + 18 * ((x // 2) % 2)
        observed = np.where(known, signal, 0).astype("uint8")
        rgba = np.stack([observed, observed, observed, np.full_like(observed, 255)], axis=-1)
        for name, values in [("xyz.u8", xyz), ("normals.u8", normals),
                             ("regions.u8", np.ones_like(z)), ("observed.u8", known),
                             ("input.rgba", rgba)]:
            values.astype("uint8").tofile(self.work / name)
        run("completion", "surface", self.work, 64)
        result = np.fromfile(self.work / "output.rgba", "uint8").reshape(64, 64, 4)
        np.testing.assert_array_equal(result[known], rgba[known])
        self.assertGreater(np.corrcoef(result[~known, 0], signal[~known])[0, 1], .8)
        self.assertGreater(np.std(result[~known, 0]), 2)

    def test_automatic_components_keep_unseen_layer_unresolved(self):
        out = self.stage("hidden-back", "components", "--native-fill", "adaptive",
                         "--component-regions")
        labels = np.asarray(Image.open(out / "regions.png"))
        self.assertEqual(set(np.unique(labels)), {0, 1, 2})
        self.assertNotEqual(labels[64, 32], labels[64, 96])
        status = np.asarray(Image.open(out / "adaptive/coverage.png"))
        self.assertEqual(status[64, 32], 255)
        self.assertEqual(status[64, 96], 0)
        report = json.loads((out / "report.json").read_text())
        self.assertEqual(len(report["adaptive_choices"]), 2)

    def test_adaptive_recovers_single_coordinate_stripe_phase(self):
        from asset_authoring.native import run

        # Adjacent physical stripes cancel in every two-coordinate projection bin.
        # Repeat the observed material on a parallel back to test phase and scale.
        y, x = np.indices((128, 128))
        known = y < 64
        xyz = np.stack((x + 64, y % 64 + 96, np.where(known, 180, 60)), axis=-1)
        normals = np.zeros_like(xyz) + 128
        normals[:, :, 2] = np.where(known, 255, 0)
        reference = 120 + 20 * (x % 2)
        rgba = np.full((*x.shape, 4), 255, dtype="uint8")
        rgba[:, :, :3] = np.where(known, reference, 128)[:, :, None]
        for filename, values in (("input.rgba", rgba), ("normals.u8", normals),
                                 ("observed.u8", known), ("regions.u8", np.ones_like(x)),
                                 ("xyz.u8", xyz)):
            values.astype("uint8").tofile(self.work / filename)
        run("completion", "adaptive", self.work, 128)
        selection = np.fromfile(self.work / "choices.u8", "uint8")
        self.assertEqual(selection[1] // 2, 2)
        predicted = np.fromfile(self.work / "output.rgba", "uint8").reshape(128, 128, 4)
        np.testing.assert_array_equal(predicted[known], rgba[known])
        self.assertGreater(np.corrcoef(predicted[~known, 0], reference[~known])[0, 1], .95)
        self.assertGreater(np.std(predicted[~known, 0]), 4)

    def test_matched_parts_can_be_overridden_and_capture_is_scored(self):
        args = ("--native-fill", "selective", "--match-components", "--suggest-view")
        out = self.stage("hidden-back", "matched", *args)
        report = json.loads((out / "report.json").read_text())
        (match,) = [m for m in report["component_matches"] if "donor" in m]
        self.assertEqual(match["status"], "shape only")
        self.assertEqual(report["methods"]["selective"]["unresolved_texels"], 0)
        self.assertGreater(report["next_view"]["new_observed"], 0)
        self.assertLess(
            report["next_view"]["trial"]["original_hidden"]["after"],
            report["next_view"]["trial"]["original_hidden"]["before"],
        )
        overrides = self.work / "overrides.json"
        overrides.write_text(json.dumps({str(match["component"]): match["component"]}))
        edited = self.stage(
            "hidden-back", "edited", *args, "--component-overrides", overrides
        )
        self.assertEqual(
            np.asarray(Image.open(edited / "selective/coverage.png"))[64, 96], 0
        )

    def test_material_diffusion_matches_independent_single_finish_runs(self):
        from asset_authoring.native import compiled_tool
        kernel = compiled_tool("completion")
        labels = self.atlas.component_regions()
        y,x = np.indices((128,128))
        known = (labels!=0) & (((x+y)%7==0).ravel())
        rgba = np.full((len(labels),4),255,dtype="uint8")
        rgba[:,0] = np.where(labels==1,24,202)
        rgba[:,1] = y.ravel()
        rgba.tofile(self.work/"input.rgba")
        labels.tofile(self.work/"regions.u8")
        np.zeros((len(labels),3),dtype="uint8").tofile(self.work/"xyz.u8")
        expected = rgba.copy()
        coverage = np.zeros(len(labels),dtype="uint8")
        for label in (1,2):
            mask = labels==label
            (known & mask).astype("uint8").tofile(self.work/"observed.u8")
            kernel("baseline",self.work,128,self.source)
            filled = np.fromfile(self.work/"status.u8","uint8")
            copy = mask & (filled>0)
            coverage[copy] = filled[copy]
            expected[copy,:3]=np.fromfile(self.work/"output.rgba","uint8").reshape(-1,4)[copy,:3]
        known.astype("uint8").tofile(self.work/"observed.u8")
        kernel("material-diffusion",self.work,128,self.source)
        np.testing.assert_array_equal(np.fromfile(self.work/"status.u8","uint8"),coverage)
        np.testing.assert_array_equal(np.fromfile(self.work/"output.rgba","uint8").reshape(-1,4),expected)

    def test_camera_comparison_measures_all_angles_on_same_initial_hidden_set(self):
        out = self.stage("hidden-back", "angles", "--compare-views")
        suggestion = json.loads((out / "report.json").read_text())["next_view"]
        trials = suggestion["trials"]
        self.assertEqual([r["azimuth"] for r in trials], list(range(0, 360, 30)))
        scores = [row["trial"]["original_hidden"]["after"] for row in trials]
        self.assertEqual(trials[0]["new_observed"], 0)
        for row in trials:
            self.assertEqual(row["trial"]["newly_revealed"]["after"], 0 if row["new_observed"] else None)
        self.assertEqual(trials[0]["trial"]["original_hidden"]["before"], scores[0])
        self.assertEqual(
            suggestion["best_measured_angle"], 30 * scores.index(min(scores))
        )
        self.assertAlmostEqual(
            suggestion["excess_mae_over_best"],
            scores[suggestion["azimuth"] // 30] - min(scores),
        )

    def test_supported_diffusion_win_and_weak_evidence_fallback(self):
        from asset_authoring.material_validation import MODELS, choose

        rows = [{1: np.array([15.0, 14.0, 13.0, 7.0, 13.0])} for _ in range(3)]
        self.assertEqual(MODELS[choose(rows)[1]], "diffusion")
        self.assertEqual(MODELS[choose(rows[:1])[1]], "adaptive")
        rows[0][1][:] = [15.0, 14.0, 13.0, 60.0, 13.0]
        self.assertEqual(MODELS[choose(rows)[1]], "surface")

    def test_targeted_donor_protects_observations_and_transfers(self):
        from asset_authoring.material_validation import targeted_completion

        base = np.full((8, 4), 32, "uint8")
        mr = np.full_like(base, 96)
        status = np.array([0, 255, 128, 128, 128, 128, 0, 0], "uint8")
        donor = np.full_like(base, 224)
        donor_status = np.array([0, 255, 128, 128, 128, 128, 128, 0], "uint8")
        evidence = dict(
            provenance=np.array([0, 5, 4, 3, 2, 2, 1, 1]),
            expected=np.array([0, 255, 255, 255, 0, 30, 0, 255]),
        )
        (color, material, coverage), weights = targeted_completion(
            (base, mr, status), (donor, donor, donor_status), evidence
        )
        np.testing.assert_array_equal(color[:5], base[:5])
        np.testing.assert_array_equal(color[5, :3], 128)
        np.testing.assert_array_equal(color[:, 3], base[:, 3])
        np.testing.assert_array_equal(material[:6], mr[:6])
        np.testing.assert_array_equal(material[6], donor[6])
        self.assertEqual(coverage.tolist(), [0, 255, 128, 128, 128, 128, 128, 0])
        self.assertEqual(weights.tolist(), [0, 0, 0, 0, 0, 128, 255, 0])

    def test_conflicting_seeded_finishes_leave_repeated_part_ambiguous(self):
        from types import SimpleNamespace
        from asset_authoring.material_guidance import match_components

        labels = np.repeat(np.array([1, 2, 3], dtype="uint8"), 80)
        verts = np.array([[0.0, 0, 0], [0.10, 0, 0], [0.02, 0.05, 0]])
        atlas = SimpleNamespace(
            vertices=np.concatenate([verts + i * 0.3 for i in range(3)]),
            faces=np.arange(9).reshape(3, 3),
            surface=labels > 0,
            component_faces=lambda: np.arange(1, 4),
        )
        rgb = np.full((len(labels), 4), 255, dtype="uint8")
        rgb[labels == 2, :3] = 0
        grouped, decisions = match_components(
            atlas, labels, (labels != 3, rgb, np.full_like(rgb, 255))
        )
        np.testing.assert_array_equal(grouped, labels)
        self.assertEqual(decisions[0]["status"], "ambiguous finish")

    def test_heldout_light_isolates_each_material_channel(self):
        from types import SimpleNamespace
        from asset_authoring.completion_review import material_response

        atlas = SimpleNamespace(
            surface_normals=lambda: np.array([[128, 128, 0]], dtype="uint8")
        )
        color = np.array([[180, 105, 75, 255]], dtype="uint8")
        mr = np.array([[255, 64, 200, 255]], dtype="uint8")
        changed = mr.copy()
        changed[:, 2] = 0
        scores = material_response(
            atlas, (color, mr), (color, changed), np.array([True])
        )
        self.assertEqual(len(scores), 2)
        for light in scores.values():
            self.assertEqual(light["roughness_only"], 0)
            self.assertGreater(light["metallic_only"], 0)
            self.assertEqual(light["both"], light["metallic_only"])

    def test_selective_measures_ribs_and_weave_on_withheld_sides(self):
        from asset_authoring.native import run

        y, x = np.indices((128, 128))
        known = y < 64
        xyz = np.stack((x + 64, y % 64 + 64, np.where(known, 185, 60)), axis=-1)
        normals = np.zeros_like(xyz) + 128
        normals[:, :, 2] = np.where(known, 255, 0)
        for file, values in (
            ("xyz.u8", xyz),
            ("normals.u8", normals),
            ("regions.u8", np.ones_like(x)),
            ("observed.u8", known),
        ):
            values.astype("uint8").tofile(self.work / file)
        for weave in (False, True):
            signal = 128 + 22 * np.cos(2 * np.pi * (x + 1) / 11)
            if weave:
                signal += 16 * np.sin(2 * np.pi * (y % 64) / 7)
            truth = np.rint(signal).astype("uint8")
            rgba = np.full((128, 128, 4), 255, dtype="uint8")
            rgba[:, :, :3] = np.where(known, truth, 127)[:, :, None]
            rgba.tofile(self.work / "input.rgba")
            run("completion", "selective", self.work, 128)
            result = np.fromfile(self.work / "output.rgba", "uint8").reshape(
                128, 128, 4
            )
            np.testing.assert_array_equal(result[known], rgba[known])
            self.assertEqual(np.fromfile(self.work / "choices-rgb.u8", "uint8")[1], 3)
            periods = np.fromfile(self.work / "periods.u8", "uint8").reshape(256, 2, 2)[
                1
            ]
            self.assertIn((1, 11), map(tuple, periods))
            if weave:
                self.assertIn((2, 7), map(tuple, periods))
            self.assertGreater(
                np.corrcoef(result[~known, 0], truth[~known])[0, 1], 0.97
            )

    def test_provider_frame_and_rebake_restore_observed_pixels_on_both_lods(self):
        donor = Scene.read(self.source)
        prim = donor.select(None, 0)
        # SUPRA normalizes and exports a half-turn around Y, with its own material.
        points = self.atlas.vertices * [-1, 1, -1]
        prim["attributes"]["POSITION"] = donor.append(points.tolist(), 5126, "VEC3")
        embed(
            donor,
            layout(donor),
            "baseColorTexture",
            Image.new("RGB", (128, 128), (16, 80, 220)),
        )
        candidate = self.work / "supra.glb"
        candidate.write_bytes(donor.encode())
        # Include some visible texels as well as full, partial and zero paint
        # weights on the back layer. Alpha and MR must always follow the donor.
        weights = np.full((128, 128), 255, dtype="uint8")
        weights[45:85, 64:] = 128
        weights[85:, 64:] = 0
        paint = self.work / "paint.png"
        Image.fromarray(weights).save(paint)
        out = self.stage(
            "hidden-back", "comparison", "--lod", self.source, "--supra-glb", candidate,
            "--color-mask", paint,
        )
        report = json.loads((out / "report.json").read_text())
        self.assertEqual(report["provider_transfer"]["accepted_fraction"], 1)
        for path in [out / "supra/asset.glb", out / "lod1/supra/asset.glb"]:
            imported = Scene.read(path)
            base, _ = truth(imported, 128)
            np.testing.assert_array_equal(base[64 * 128 + 32, :3], [120, 50, 30])
            np.testing.assert_array_equal(base[64 * 128 + 96, :3], [16, 80, 220])
            self.assertEqual(
                imported.triangles(imported.select(None, 0)),
                self.scene.triangles(self.scene.select(None, 0)),
            )
        for level in (out, out / "lod1"):
            provider, provider_mr = truth(Scene.read(level / "supra/asset.glb"), 128)
            native, _ = truth(Scene.read(level / "region/asset.glb"), 128)
            mixed, mr = truth(Scene.read(level / "combined/asset.glb"), 128)
            np.testing.assert_array_equal(mr, provider_mr)
            np.testing.assert_array_equal(mixed[:, 3], provider[:, 3])
            for y in (20, 64, 100):
                i = y * 128 + 96
                weight = int(weights[y, 96])
                expected = (weight * native[i, :3].astype(int)
                            + (255 - weight) * provider[i, :3].astype(int) + 127) // 255
                np.testing.assert_array_equal(mixed[i, :3], expected)
                np.testing.assert_array_equal(mixed[y * 128 + 32], provider[y * 128 + 32])
        self.assertGreater(report["color_correction"]["changed_texels"], 0)
        # Production completion reads registered observations independently of
        # the benchmark reference. An unseeded region must retain provider RGB.
        labels = np.ones_like(weights)
        labels[12:35, 64:] = 2
        Image.fromarray(labels).save(self.work / "labels.png")
        spec = self.work / "view.json"
        for name, data in (("albedo", native), ("metal_rough", provider_mr)):
            Image.fromarray(data.reshape(128, 128, 4)).save(self.work / f"{name}.png")
        spec.write_text(json.dumps({"mask": str(out / "observed.png"), "albedo": "albedo.png",
                                    "metal_rough": "metal_rough.png"}))
        production = self.stage("complete-material", "production", "--observation", spec,
                                "--regions", self.work / "labels.png", "--supra-glb", candidate,
                                "--color-mask", paint)
        prod = truth(Scene.read(production / "combined/asset.glb"), 128)[0]
        np.testing.assert_array_equal(prod[20 * 128 + 96], provider[20 * 128 + 96])
        np.testing.assert_array_equal(prod[64 * 128 + 96], mixed[64 * 128 + 96])

        auto = self.stage(
            "complete-material",
            "targeted-production",
            "--native-fill",
            "multiview",
            "--observation",
            spec,
            "--regions",
            self.work / "labels.png",
            "--supra-glb",
            candidate,
            "--targeted-donor",
        )
        auto_report = json.loads((auto / "report.json").read_text())
        self.assertEqual(auto_report["asset"], "targeted/asset.glb")
        auto_base = truth(Scene.read(auto / auto_report["asset"]), 128)[0]
        np.testing.assert_array_equal(auto_base[20 * 128 + 96], provider[20 * 128 + 96])
        np.testing.assert_array_equal(auto_base[20 * 128 + 32], provider[20 * 128 + 32])

    def test_first_view_wins_overlap_and_missing_region_stays_unknown(self):
        regions = np.ones((128, 128), dtype="uint8")
        regions[:, 64:] = 2
        regions[100:, 64:] = 3
        Image.fromarray(regions).save(self.work / "labels.png")
        options = ["--regions", self.work / "labels.png"]
        for i, (box, color) in enumerate(
            [((10, 10, 25, 25), (230, 20, 10)), ((15, 15, 110, 30), (10, 20, 240))]
        ):
            im = Image.new("L", (128, 128))
            im.paste(255, box)
            im.save(self.work / f"mask{i}.png")
            Image.new("RGB", (128, 128), color).save(self.work / f"color{i}.png")
            spec = self.work / f"view{i}.json"
            spec.write_text(
                json.dumps(
                    {
                        "mask": f"mask{i}.png",
                        "albedo": f"color{i}.png",
                        "metal_rough": f"color{i}.png",
                    }
                )
            )
            options.extend(["--observation", spec])
        out = self.stage("complete-material", "result", *options)
        base, mr = truth(Scene.read(out / "region/asset.glb"), 128)
        np.testing.assert_array_equal(base[20 * 128 + 20, :3], [230, 20, 10])
        np.testing.assert_array_equal(mr[20 * 128 + 20, 1:3], [20, 10])
        np.testing.assert_array_equal(base[60 * 128 + 80, :3], [10, 20, 240])
        status = np.asarray(Image.open(out / "region/coverage.png"))
        self.assertEqual(
            [int(status[y, x]) for y, x in [(20, 20), (60, 80), (108, 80)]],
            [255, 128, 0],
        )

        for method in ("surface", "adaptive", "selective"):
            fitted = self.stage(
                "complete-material",
                "result-" + method,
                "--native-fill",
                method,
                *options,
            )
            fitted_base, fitted_mr = truth(
                Scene.read(fitted / method / "asset.glb"), 128
            )
            if method == "selective":
                observed = status.ravel() == 255
                unknown = self.atlas.surface & (status.ravel() == 0)
                np.testing.assert_array_equal(
                    fitted_mr[observed | unknown], mr[observed | unknown]
                )
            else:
                np.testing.assert_array_equal(fitted_mr, mr)
            np.testing.assert_array_equal(
                fitted_base[20 * 128 + 20], base[20 * 128 + 20]
            )
            np.testing.assert_array_equal(
                fitted_base[108 * 128 + 80], base[108 * 128 + 80]
            )
            np.testing.assert_array_equal(
                np.asarray(Image.open(fitted / method / "coverage.png")), status
            )


if __name__ == "__main__":
    unittest.main()

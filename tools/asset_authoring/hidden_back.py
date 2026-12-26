"""Complete a masked material atlas and benchmark it with withheld surface texels."""

import json
import tempfile
from pathlib import Path
from types import SimpleNamespace

import numpy as np
from acvd.scene import Scene
from PIL import Image
from scipy.ndimage import distance_transform_edt

from .atlas_geometry import Atlas
from .material_guidance import match_components, reflected_color, suggest_camera
from .material import embed, image_from_texture
from .native import run


def pixels(image, size):
    return np.asarray(
        image.convert("RGBA").resize((size, size), Image.Resampling.NEAREST)
    ).reshape(-1, 4)


def image(values, size):
    return Image.fromarray(values.reshape((size, size) + values.shape[1:]))


def layout(scene):
    primitive = scene.select(None, 0)
    material = scene.doc["materials"][primitive["material"]]
    pbr = material["pbrMetallicRoughness"]
    if material.get("alphaMode", "OPAQUE") != "OPAQUE":
        raise ValueError("completion currently supports opaque surfaces")
    for slot in ("baseColorTexture", "metallicRoughnessTexture"):
        binding = pbr.get(slot, {})
        if binding.get("texCoord", 0) or binding.get("extensions"):
            raise ValueError("completion requires untransformed TEXCOORD_0")
    return pbr


def truth(scene, size):
    pbr = layout(scene)
    base = pixels(image_from_texture(scene, pbr["baseColorTexture"]), size)
    factor = np.array(pbr.get("baseColorFactor", [1] * 4)[:3])
    if (factor != 1).any():
        base = base.copy()
        srgb = base[:, :3].astype(float) / 255
        linear = (
            np.where(srgb <= 0.04045, srgb / 12.92, ((srgb + 0.055) / 1.055) ** 2.4)
            * factor
        )
        base[:, :3] = np.rint(
            255
            * np.clip(
                np.where(
                    linear <= 0.0031308,
                    12.92 * linear,
                    1.055 * linear ** (1 / 2.4) - 0.055,
                ),
                0,
                1,
            )
        )
    mr = (
        pixels(image_from_texture(scene, pbr["metallicRoughnessTexture"]), size)
        if "metallicRoughnessTexture" in pbr
        else np.full_like(base, 255)
    )
    mr = mr.copy()
    mr[:, 1] = np.rint(mr[:, 1] * float(pbr.get("roughnessFactor", 1)))
    mr[:, 2] = np.rint(mr[:, 2] * float(pbr.get("metallicFactor", 1)))
    return base, mr


def labels_for(atlas, labels, splits, components=False):
    if components:
        return atlas.component_regions()
    result = np.ones(len(atlas.surface), dtype=np.uint8)
    if labels:
        with Image.open(labels) as im:
            if im.size != (atlas.size, atlas.size) or im.mode not in ("L", "P"):
                raise ValueError("region labels must be an aligned 8-bit indexed atlas")
            result = np.array(im).flatten()
        if not result[atlas.surface].all():
            raise ValueError("every covered texel must have a nonzero region ID")
    elif splits:
        if (
            len(splits) > 254
            or sorted(set(splits)) != splits
            or not all(0 < s < 1 for s in splits)
        ):
            raise ValueError(
                "height splits must increase strictly between zero and one"
            )
        y = atlas.xyz[:, 1]
        height = np.ptp(atlas.vertices[:, 1])
        if not height > 0:
            raise ValueError("height splits require nonzero Y extent")
        result = (
            1 + np.searchsorted(splits, (y - atlas.vertices[:, 1].min()) / height)
        ).astype("uint8")
    result[~atlas.surface] = 0
    return result


def provider_input(folder, atlas, lookup, camera, base, mr, condition=None):
    folder.mkdir()
    np.savez_compressed(
        folder / "geometry.npz",
        verts=atlas.vertices.astype("float32"),
        faces=atlas.faces.astype("int32"),
    )
    (folder / "camera.json").write_text(json.dumps(camera))
    hit = lookup >= 0
    size = int(len(lookup) ** 0.5)
    rgba = np.zeros((len(lookup), 4), dtype="uint8")
    rgba[hit] = base[lookup[hit]]
    rgba[hit, 3] = 255
    image(rgba[:, :3], size).save(folder / "albedo.png")
    if condition is not None:
        rgba[hit, :3] = condition[lookup[hit], :3]
    image(rgba, size).save(folder / "condition_rgba.png")
    mra = np.zeros((len(lookup), 3), dtype="uint8")
    mra[hit, 0] = mr[lookup[hit], 2]
    mra[hit, 1] = mr[lookup[hit], 1]
    mra[hit, 2] = 255
    image(mra, size).save(folder / "mra.png")


def observations(atlas, records):
    """Each subsequent registered atlas contributes only previously unseen texels."""
    known = np.zeros(len(atlas.surface), dtype=bool)
    base = np.tile(np.uint8([128, 128, 128, 255]), (len(known), 1))
    mr = np.tile(np.uint8([255, 192, 0, 255]), (len(known), 1))
    for mask, sample_base, sample_mr in records:
        take = mask & atlas.surface & ~known
        base[take], mr[take] = sample_base[take], sample_mr[take]
        known |= take
    if not known.any():
        raise ValueError("no observed texels on the surface")
    return known, base, mr


def complete(
    method,
    source,
    atlas,
    labels,
    observed,
    scratch,
    report=None,
    evidence=None,
    relabel=None,
):
    if method == "multiview":
        from .material_validation import multiview

        return multiview(
            source, atlas, labels, observed, scratch, report, evidence, relabel
        )
    known, *channels = observed
    (scratch / "observed.u8").write_bytes(known.astype("uint8").tobytes())
    (scratch / "regions.u8").write_bytes(labels.tobytes())
    (scratch / "xyz.u8").write_bytes(
        np.clip(np.rint((atlas.xyz + 0.5) * 255), 0, 255).astype("uint8").tobytes()
    )
    outputs = []
    if method in ("surface", "adaptive", "selective"):
        normals = atlas.surface_normals()
        normals.tofile(scratch / "normals.u8")
    for index, channel in enumerate(channels):
        (scratch / "input.rgba").write_bytes(channel.tobytes())
        kernel = (
            "region" if method in ("surface", "adaptive") and index == 1 else method
        )
        if method == "selective" and index == 1:
            kernel = "selective-mr"
        run("completion", kernel, scratch, atlas.size, source)
        output = np.fromfile(scratch / "output.rgba", dtype="uint8").reshape(-1, 4)
        if not np.array_equal(channel[known], output[known]):
            raise ValueError("completion changed an observed texel")
        outputs.append(output)
    status = np.fromfile(scratch / "status.u8", dtype="uint8")
    if method == "selective":
        symmetry = reflected_color(
            atlas.xyz, normals, labels, known, observed[1], outputs[0]
        )
        if report is not None:
            names = ("region", "surface", "smooth", "periodic", "adaptive")
            for kind in ("rgb", "mr"):
                choices = np.fromfile(scratch / f"choices-{kind}.u8", "uint8")
                report[f"{kind}_estimator"] = {
                    str(k): names[choices[k]] for k in np.unique(labels) if k
                }
            periods = np.fromfile(scratch / "periods.u8", "uint8").reshape(256, 2, 2)
            directions = ("x", "y", "z", "x+y", "x-y", "x+z", "x-z", "y+z", "y-z")
            report["repeats"] = {
                label: [
                    {"coordinate": directions[d - 1], "period": int(period)}
                    for d, period in periods[int(label)]
                    if d
                ]
                for label, method_name in report["rgb_estimator"].items()
                if method_name == "periodic"
            }
            report["reflection"] = symmetry
    return *outputs, status


def adaptive_choices(scratch, labels):
    choices = np.fromfile(scratch / "choices.u8", dtype="uint8")
    return {
        str(label): {
            "projection_width": (128, 0, 256)[choices[label] // 2],
            "limit_color": bool(choices[label] % 2),
        }
        for label in np.unique(labels)
        if label
    }


def gutter(values, surface, size):
    # Both candidates get the same four-pixel gutter; surface metrics exclude gutters.
    dist, indices = distance_transform_edt(
        ~surface.reshape(size, size), return_indices=True
    )
    out = values.reshape(size, size, 4).copy()
    pad = (dist > 0) & (dist <= 4)
    out[pad] = out[indices[0][pad], indices[1][pad]]
    return out.reshape(-1, 4)


def save_asset(source, folder, atlas, base, mr, status):
    folder.mkdir()
    scene = Scene.read(source)
    pbr = layout(scene)
    pbr.update(roughnessFactor=1, metallicFactor=1, baseColorFactor=[1, 1, 1, 1])
    for slot, values in (("baseColorTexture", base), ("metallicRoughnessTexture", mr)):
        im = image(gutter(values, atlas.surface, atlas.size), atlas.size)
        embed(scene, pbr, slot, im if slot == "baseColorTexture" else im.convert("RGB"))
    (folder / "asset.glb").write_bytes(scene.encode())
    image(status, atlas.size).save(folder / "coverage.png")


def score(outputs, target, surface, known, pairs):
    base, mr, status = outputs

    def mae(values, mask):
        return float(np.abs(values[mask]).mean()) if mask.any() else None

    diff = base[:, :3].astype(float) - target[0][:, :3]
    delta_mr = mr[:, 1:3].astype(float) - target[1][:, 1:3]
    hidden = surface & ~known
    pairs = pairs[hidden[pairs].any(axis=1)]
    return {
        "observed_texels": int(known.sum()),
        "withheld_texels": int(hidden.sum()),
        "unresolved_texels": int(((status == 0) & surface).sum()),
        "observed_rgb_mae": mae(diff, known),
        "hidden_rgb_mae": mae(diff, hidden),
        "hidden_roughness_mae": mae(delta_mr[:, 0], hidden),
        "hidden_metallic_mae": mae(delta_mr[:, 1], hidden),
        "seam_pairs": len(pairs),
        "seam_rgb_delta_mae": float(
            np.abs(diff[pairs[:, 0]] - diff[pairs[:, 1]]).mean()
        )
        if len(pairs)
        else None,
    }


def provider_candidates(a, work, atlas, observed, native, evidence=None):
    provider, transfer = rebake_supra(a.supra_glb, atlas, observed)
    save_asset(a.source, work / "supra", atlas, *provider)
    methods = {"supra": provider}
    details = {"provider_transfer": transfer}
    if a.targeted_donor:
        from .material_validation import targeted_completion

        combined, weights = targeted_completion(native, provider, evidence)
        methods["targeted"] = combined
        save_asset(a.source, work / "targeted", atlas, *combined)
        image(weights, atlas.size).save(work / "donor-weight.png")
        details["targeted_donor"] = {
            "changed_rgb": int(
                np.any(combined[0][:, :3] != native[0][:, :3], axis=1).sum()
            ),
            "resolved": int(((native[2] == 0) & (combined[2] == 128)).sum()),
        }
    if a.color_mask:
        with Image.open(a.color_mask) as mask:
            if mask.mode != "L" or mask.size != (atlas.size, atlas.size):
                raise ValueError("--color-mask requires an aligned 8-bit grayscale UV atlas matching --size")
            weights = np.array(mask).ravel()
        selected = atlas.surface & ~observed[0] & (weights > 0)
        # Both estimates must have inferred material at a texel. A color mix
        # cannot supply missing roughness or metallic coverage.
        eligible = selected & (native[2] == 128) & (provider[2] == 128)
        weights[~eligible] = 0
        with tempfile.TemporaryDirectory(dir=work) as tmp:
            folder = Path(tmp)
            (folder / "weights.u8").write_bytes(weights.tobytes())
            (folder / "provider.rgba").write_bytes(provider[0].tobytes())
            (folder / "native.rgba").write_bytes(native[0].tobytes())
            run("completion", "correct-color", folder, atlas.size)
            base = np.fromfile(folder / "corrected.rgba", dtype="uint8").reshape(-1, 4)
        methods["combined"] = base, provider[1], provider[2]
        save_asset(a.source, work / "combined", atlas, *methods["combined"])
        details["color_correction"] = {
            "selected_hidden_texels": int(selected.sum()),
            "eligible_texels": int(eligible.sum()),
            "changed_texels": int(np.count_nonzero((base != provider[0]).any(axis=1))),
        }
    return methods, details


def guided_labels(a, atlas, obs, work=None):
    original = labels_for(
        atlas, a.regions, a.height_split, a.component_regions or a.match_components
    )
    if not a.match_components:
        return original, {}
    if work is not None:
        image(original, atlas.size).save(work / "components.png")
    labels, matches = match_components(atlas, original, obs)
    overrides = {}
    if a.component_overrides:
        overrides = json.loads(a.component_overrides.read_text())
        ids = set(map(int, np.unique(original[atlas.surface])))
        if not isinstance(overrides, dict) or any(
            key not in {str(i) for i in ids}
            or type(value) is not int
            or value not in ids
            for key, value in overrides.items()
        ):
            raise ValueError(
                "Component overrides must map existing positive component IDs to existing IDs"
            )
        for key, value in overrides.items():
            labels[original == int(key)] = value
    return labels, {"component_matches": matches, "component_overrides": overrides}


def evidence_files(evidence, atlas, work):
    confidence = np.rint(255 * np.exp(-evidence["expected"] / 32)).astype("uint8")
    confidence[evidence["provenance"] <= 1] = 0
    confidence[evidence["provenance"] == 5] = 255
    image(confidence, atlas.size).save(work / "confidence.png")
    image(np.rint(evidence["expected"]).astype("uint8"), atlas.size).save(
        work / "expected-error.png"
    )
    image(evidence["provenance"], atlas.size).save(work / "provenance.png")


def view_guidance(atlas, labels, known, work, evidence):
    if evidence:
        from .material_guidance import rank_cameras

        return rank_cameras(atlas, known, evidence["expected"])
    confidence, suggestion = suggest_camera(atlas, labels, known)
    image(confidence, atlas.size).save(work / "confidence.png")
    return suggestion


def fold_labels(a, atlas, obs):
    if a.match_components:
        return lambda subset: guided_labels(a, atlas, (subset, *obs[1:]))[0]
    return None


def camera_trials(
    a, atlas, known, records, target, native, labels, suggestion, scratch
):
    base, mr = target
    angles = range(0, 360, 30) if a.compare_views else [suggestion["azimuth"]]
    before = np.abs(native[0][:, :3].astype(float) - base[:, :3]).mean(1)
    trials = []
    for angle in angles:
        extra = atlas.camera_mask(angle)
        new = extra & ~known
        after_error = before
        newly_known = known | extra
        if new.any():
            two = observations(atlas, [*records, (extra, base, mr)])
            trial_labels = (
                guided_labels(a, atlas, two)[0] if a.match_components else labels
            )
            after = complete(
                a.native_fill,
                a.source,
                atlas,
                trial_labels,
                two,
                scratch,
                relabel=fold_labels(a, atlas, two),
            )
            after_error = np.abs(after[0][:, :3].astype(float) - base[:, :3]).mean(1)
        trial = {}
        for name, mask in (
            ("original_hidden", atlas.surface & ~known),
            ("newly_revealed", new),
            ("still_hidden", atlas.surface & ~newly_known),
        ):
            trial[name] = {
                key: float(error[mask].mean()) if mask.any() else None
                for key, error in (("before", before), ("after", after_error))
            }
        row = dict(azimuth=angle, new_observed=int(new.sum()), trial=trial)
        trials.append(row)
        if angle == suggestion["azimuth"]:
            suggestion.update(new_observed=row["new_observed"], trial=trial)
    if a.compare_views:
        suggestion["trials"] = trials
        if suggestion["azimuth"] is not None:
            scores = [r["trial"]["original_hidden"]["after"] for r in trials]
            selected = suggestion["trial"]["original_hidden"]["after"]
            best = min(scores)
            suggestion.update(
                best_measured_angle=trials[scores.index(best)]["azimuth"],
                selected_rank=1 + sum(e < selected - 1e-9 for e in scores),
                excess_mae_over_best=selected - best,
            )


def hidden_back(a, work):
    source = Scene.read(a.source)
    atlas = Atlas(source, a.size)
    base, mr = truth(source, a.size)
    rays, camera = atlas.camera(0)
    known = np.zeros(len(atlas.surface), dtype=bool)
    known[rays[rays >= 0]] = True
    if a.provider_input:
        provider_input(work / "provider-input", atlas, rays, camera, base, mr)
    records = [(known, base, mr)]
    if a.extra_view is not None:
        rays2, _ = atlas.camera(a.extra_view)
        extra = np.zeros_like(known)
        extra[rays2[rays2 >= 0]] = True
        records.append((extra, base, mr))
    observed = observations(atlas, records)
    known = observed[0]

    labels, guidance = guided_labels(a, atlas, observed, work)
    pairs = atlas.seam_pairs()
    report = {
        **guidance,
        "atlas_size": a.size,
        "geometry": str(a.source),
        "height_split": a.height_split,
        "reference": "existing textured mesh",
        "extra_view": a.extra_view,
        "methods": {},
    }
    image(known.astype("uint8") * 255, a.size).save(work / "observed.png")
    image(labels, a.size).save(work / "regions.png")
    evidence = {"retain_candidates": True} if getattr(a, "channel_select", False) else {}
    with tempfile.TemporaryDirectory(dir=work) as tmp:
        methods = ["baseline", "region"]
        if a.native_fill in ("surface", "adaptive", "selective", "multiview"):
            methods.append("surface")
        if a.native_fill in ("adaptive", "selective", "multiview"):
            methods.append("adaptive")
        if a.native_fill in ("selective", "multiview"):
            methods.append("selective")
        if a.native_fill == "multiview":
            methods.append("multiview")
        for method in methods:
            outputs = complete(
                method,
                a.source,
                atlas,
                labels,
                observed,
                Path(tmp),
                report,
                evidence,
                fold_labels(a, atlas, observed),
            )
            if method == "adaptive":
                report["adaptive_choices"] = adaptive_choices(Path(tmp), labels)
            if method == a.native_fill:
                native_candidate = outputs
            save_asset(a.source, work / method, atlas, *outputs)
            report["methods"][method] = score(
                outputs, (base, mr), atlas.surface, known, pairs
            )
            if a.material_lights or a.targeted_donor:
                from .completion_review import material_response

                report["methods"][method]["heldout_lights"] = material_response(
                    atlas, (base, mr), outputs, atlas.surface & ~known
                )
        if evidence:
            from .material_validation import confidence_report, marking_scores

            evidence_files(evidence, atlas, work)
            report["confidence_evaluation"] = confidence_report(
                atlas, known, native_candidate, base, evidence
            )
            report["methods"][a.native_fill]["markings"] = marking_scores(
                atlas, known, native_candidate[0], base
            )
        if a.suggest_view or a.compare_views:
            suggestion = view_guidance(atlas, labels, known, work, evidence)
            report["next_view"] = suggestion
            if suggestion["azimuth"] is not None or a.compare_views:
                camera_trials(
                    a,
                    atlas,
                    known,
                    records,
                    (base, mr),
                    native_candidate,
                    labels,
                    suggestion,
                    Path(tmp),
                )
        save_asset(
            a.source, work / "reference", atlas, base, mr, np.uint8(atlas.surface) * 255
        )
    if getattr(a, "channel_select", False):
        from .channel_selection import channel_select
        from .completion_review import material_response
        from .material_validation import marking_scores

        candidate, report["channel_selection"], risk = channel_select(
            a, work, atlas, labels, observed, native_candidate, evidence
        )
        from .material_calibration import risk_rows, SUPPORT

        report["channel_risk"] = {}
        for name, fitted, truth_map in (
            ("color", candidate[0][:, :3], base[:, :3]),
            ("finish", candidate[1][:, 1:3], mr[:, 1:3]),
        ):
            err = np.abs(fitted.astype(float) - truth_map).mean(1)
            report["channel_risk"][name] = risk_rows(
                risk[name], err, atlas.surface & ~known
            )
            for code, support in SUPPORT.items():
                hidden = (evidence["provenance"] == code) & atlas.surface & ~known
                if hidden.any():
                    entry = (
                        report["channel_risk"]
                        .setdefault("by_support", {})
                        .setdefault(support, {})
                    )
                    entry[name] = risk_rows(risk[name], err, hidden)
        metrics = score(candidate, (base, mr), atlas.surface, known, pairs)
        metrics["heldout_lights"] = material_response(
            atlas, (base, mr), candidate, atlas.surface & ~known
        )
        metrics["markings"] = marking_scores(atlas, known, candidate[0], base)
        report["methods"]["channel-select"] = metrics
        for name in ("validated-donor", "donor-review"):
            folder = work / name
            if not folder.exists():
                continue
            donor_maps = truth(Scene.read(folder / "asset.glb"), atlas.size)
            with Image.open(folder / "coverage.png") as cover:
                donor = (*donor_maps, np.asarray(cover).ravel())
            metrics = score(donor, (base, mr), atlas.surface, known, pairs)
            metrics["heldout_lights"] = material_response(
                atlas, (base, mr), donor, atlas.surface & ~known
            )
            metrics["markings"] = marking_scores(atlas, known, donor[0], base)
            report["methods"][name] = metrics
    if a.supra_glb:
        methods, details = provider_candidates(
            a, work, atlas, observed, native_candidate, evidence
        )
        report.update(details)
        if a.targeted_donor:
            comparison = {
                "multiview": native_candidate,
                "supra": methods["supra"],
                "targeted": methods["targeted"],
            }
            report["donor_evaluation"] = {}
            for code, kind in (
                (1, "unresolved"),
                (2, "inferred"),
                (3, "reflected"),
                (4, "local"),
            ):
                mask = (evidence["provenance"] == code) & atlas.surface & ~known
                if mask.any():
                    report["donor_evaluation"][kind] = {
                        "texels": int(mask.sum()),
                        "rgb_mae": {
                            key: float(
                                np.abs(
                                    value[0][mask, :3].astype(float) - base[mask, :3]
                                ).mean()
                            )
                            for key, value in comparison.items()
                        },
                    }
        for name, candidate in methods.items():
            report["methods"][name] = score(
                candidate, (base, mr), atlas.surface, known, pairs
            )
            if a.targeted_donor:
                from .material_validation import marking_scores

                report["methods"][name]["markings"] = marking_scores(
                    atlas, known, candidate[0], base
                )
            if a.material_lights or a.targeted_donor:
                from .completion_review import material_response

                report["methods"][name]["heldout_lights"] = material_response(
                    atlas, (base, mr), candidate, atlas.surface & ~known
                )
    if a.lod:
        report["lod"] = review_lod(a, work, atlas, list(report["methods"]), known)
    if a.review:
        radius = float(np.linalg.norm(atlas.points - atlas.center, axis=1).max())
        for method in ("reference", *report["methods"]):
            run(
                "relight",
                work / method / "asset.glb",
                work / method,
                *atlas.center,
                radius,
            )
        from .completion_review import render_scores

        report["frame_rgb_mae"] = render_scores(work, list(report["methods"]))
        if a.lod:
            report["lod"]["frame_rgb_mae"] = render_scores(
                work / "lod1", list(report["methods"])
            )
    return report


def complete_material(a, work):
    scene = Scene.read(a.source)
    layout(scene)
    records = []
    registrations = []
    for path in a.observation:
        spec = json.loads(path.read_text())
        if "width_m" in spec:
            from .material import project

            with tempfile.TemporaryDirectory(dir=work) as tmp:
                camera_scene = Scene.read(a.source)
                pbr = layout(camera_scene)
                base = Image.new("RGBA", (a.size, a.size), (128, 128, 128, 255))
                mr = Image.new("RGBA", base.size, (255, 192, 0, 255))
                args = SimpleNamespace(
                    source=a.source,
                    reference=path,
                    transfer="albedo",
                    min_iou=a.min_iou,
                )
                if "metal_rough" not in spec:
                    raise ValueError(
                        "a calibrated material observation requires a metal_rough map"
                    )
                accepted, metrics = project(
                    args, Path(tmp), camera_scene, pbr, base, mr
                )
                if not accepted:
                    raise ValueError(f"reference camera failed registration: {metrics}")
                with Image.open(Path(tmp) / "observed-texels.png") as mask:
                    accepted_pixels = np.asarray(mask).ravel() != 0
                channels = [
                    pixels(image_from_texture(camera_scene, pbr[s]), a.size)
                    for s in ("baseColorTexture", "metallicRoughnessTexture")
                ]
                records.append((accepted_pixels, *channels))
                registrations.append(metrics)
            continue
        ims = []
        for key, mode in (("mask", "L"), ("albedo", "RGBA"), ("metal_rough", "RGBA")):
            with Image.open(path.parent / spec[key]) as im:
                if im.size != (a.size, a.size):
                    raise ValueError("registered atlas dimensions must match --size")
                ims.append(np.array(im.convert(mode)))
        records.append(
            (ims[0].ravel() != 0, ims[1].reshape(-1, 4), ims[2].reshape(-1, 4))
        )
    atlas = Atlas(scene, a.size)
    obs = observations(atlas, records)
    labels, guidance = guided_labels(a, atlas, obs, work)
    evidence = {"retain_candidates": True} if getattr(a, "channel_select", False) else {}
    with tempfile.TemporaryDirectory(dir=work) as tmp:
        result = complete(
            a.native_fill,
            a.source,
            atlas,
            labels,
            obs,
            Path(tmp),
            guidance,
            evidence,
            fold_labels(a, atlas, obs),
        )
        selection = (
            {"adaptive_choices": adaptive_choices(Path(tmp), labels)}
            if a.native_fill == "adaptive"
            else {}
        )
    if evidence:
        evidence_files(evidence, atlas, work)
    if a.suggest_view:
        guidance["next_view"] = view_guidance(atlas, labels, obs[0], work, evidence)
    save_asset(a.source, work / a.native_fill, atlas, *result)
    image(labels, a.size).save(work / "regions.png")
    asset = a.native_fill
    details = {}
    if getattr(a, "channel_select", False):
        from .channel_selection import channel_select
        result, details["channel_selection"], _ = channel_select(
            a, work, atlas, labels, obs, result, evidence
        )
        asset = "channel-select"
    if a.supra_glb:
        methods, details = provider_candidates(a, work, atlas, obs, result, evidence)
        asset = (
            "targeted"
            if a.targeted_donor
            else ("combined" if a.color_mask else "supra")
        )
        result = methods[asset]
    status = result[-1]
    return {
        "asset": f"{asset}/asset.glb",
        **details,
        **selection,
        **guidance,
        "registrations": registrations,
        "observed": int((status == 255).sum()),
        "inferred": int((status == 128).sum()),
        "unresolved": int(((status == 0) & atlas.surface).sum()),
    }


def sample_supra(path, points):
    """Sample the exported material at points in the provider input frame."""
    from scipy.spatial import cKDTree

    scene = Scene.read(path)
    pbr = layout(scene)
    tex = image_from_texture(scene, pbr["baseColorTexture"])
    if tex.width != tex.height or not 128 <= tex.width <= 4096:
        raise ValueError("unsupported SUPRA atlas dimensions")
    donor = Atlas(scene, tex.width)
    local = donor.xyz[donor.surface] * donor.extent / 0.96 + donor.center
    local *= [-1, 1, -1]
    distances, indices = cKDTree(local).query(points, workers=4)
    texels = np.flatnonzero(donor.surface)[indices]
    color, material = truth(scene, donor.size)
    return distances, color[texels], material[texels]


def rebake_supra(path, atlas, observed):
    known, base, mr = observed
    dest = np.flatnonzero(atlas.surface & ~known)
    distances, colour, material = sample_supra(path, atlas.xyz[dest])
    if not len(dest):
        return (base.copy(), mr.copy(), known.astype("uint8") * 255), {
            "sample_radius_normalized": 0.015,
            "accepted_fraction": None,
            "distance_p95_normalized": None,
        }
    valid = distances < 0.015
    if valid.mean() < 0.9:
        raise ValueError(
            f"SUPRA geometry alignment failed ({valid.mean():.1%} within tolerance)"
        )
    base, mr = base.copy(), mr.copy()
    accepted = dest[valid]
    base[accepted], mr[accepted] = colour[valid], material[valid]
    status = known.astype("uint8") * 255
    status[accepted] = 128
    return (base, mr, status), {
        "sample_radius_normalized": 0.015,
        "accepted_fraction": float(valid.mean()),
        "distance_p95_normalized": float(np.percentile(distances, 95)),
    }


def review_lod(a, work, atlas, methods, known):
    """Measure the same hero atlas on a second mesh with corresponding UV charts."""
    low_scene = Scene.read(a.lod)
    low = Atlas(low_scene, a.size)
    common = atlas.surface & low.surface
    world = low.xyz * low.extent / 0.96 + low.center
    world_high = atlas.xyz * atlas.extent / 0.96 + atlas.center
    distances = (
        np.linalg.norm(world[common] - world_high[common], axis=1) / atlas.extent
    )
    fraction = common.sum() / max(1, low.surface.sum())
    if not len(distances) or fraction < 0.7 or np.percentile(distances, 95) > 0.04:
        raise ValueError(
            "LOD geometry does not share the hero's UV layout and local frame"
        )
    root = work / "lod1"
    root.mkdir()
    reference = truth(Scene.read(work / "reference" / "asset.glb"), a.size)
    pairs = low.seam_pairs()
    info = {
        "geometry": str(a.lod),
        "triangles": len(low.faces),
        "hero_triangles": len(atlas.faces),
        "shared_coverage": float(fraction),
        "position_p95_extent": float(np.percentile(distances, 95)),
        "methods": {},
    }
    radius = float(np.linalg.norm(atlas.points - atlas.center, axis=1).max())
    for method in ("reference", *methods):
        candidate = Scene.read(work / method / "asset.glb")
        base, mr = truth(candidate, a.size)
        with Image.open(work / method / "coverage.png") as im:
            status = np.array(im).ravel()
        status[~low.surface] = 0
        # Use the exact high-detail texture (including its gutter) on the native LOD.
        folder = root / method
        folder.mkdir()
        output = Scene.read(a.lod)
        pbr = layout(output)
        for slot in ("baseColorTexture", "metallicRoughnessTexture"):
            embed(
                output,
                pbr,
                slot,
                image_from_texture(candidate, layout(candidate)[slot]),
            )
        pbr.update(roughnessFactor=1, metallicFactor=1, baseColorFactor=[1, 1, 1, 1])
        (folder / "asset.glb").write_bytes(output.encode())
        if method != "reference":
            info["methods"][method] = score(
                (base, mr, status),
                reference,
                common,
                known & common,
                pairs[common[pairs].all(axis=1)],
            )
        if a.review:
            run("relight", folder / "asset.glb", folder, *atlas.center, radius)
    return info

"""Select color and finish independently on spatial holdouts of the input observation."""

from pathlib import Path
import hashlib
import json
import subprocess
import tempfile

import numpy as np


def blocked_folds(atlas, known):
    """Keep welded components whole where possible, and bisect a lone component."""
    ids = np.flatnonzero(known)
    if len(ids) < 128:
        return []
    # Component IDs are geometry-only, including when final material IDs use observed color.
    parts = atlas.component_faces(compact=False)[atlas.face_owner[ids]]
    groups = [ids[parts == part] for part in np.unique(parts)]
    blocks = [[], []]
    counts = [0, 0]
    for group in sorted(groups, key=len, reverse=True):
        if len(group) > 0.65 * len(ids):
            xyz = atlas.xyz[group]
            axis = int(np.argmax(np.ptp(xyz, axis=0)))
            midpoint = np.median(xyz[:, axis])
            pieces = [group[xyz[:, axis] <= midpoint], group[xyz[:, axis] > midpoint]]
        else:
            pieces = [group]
        for piece in pieces:
            side = int(counts[1] < counts[0])
            blocks[side].extend(piece)
            counts[side] += len(piece)
    if min(counts) < 32:
        return []
    folds = []
    for block in blocks:
        mask = np.zeros_like(known)
        mask[block] = True
        folds.append(mask)
    return folds


def generate_donor(runner, folder, atlas, observed, condition=None):
    from .hidden_back import provider_input, rebake_supra

    known, rgb, mr = observed
    rays, camera = atlas.camera(0)
    supported = rays >= 0
    supported[supported] = known[rays[supported]]
    if not supported.any():
        raise ValueError(
            "No observations overlap the provider's canonical front camera"
        )
    rays[~supported] = -1
    provider_input(folder / "input", atlas, rays, camera, rgb, mr, condition)
    output = folder / "donor.glb"
    subprocess.run(
        [str(runner), str((folder / "input").resolve()), str(output.resolve())],
        check=True,
    )
    return rebake_supra(output, atlas, observed)[0]


def expert_maps(
    source,
    atlas,
    labels,
    observed,
    scratch,
    runner,
    native=None,
    save_provider=None,
    condition=None,
):
    from .hidden_back import complete

    evidence = {"retain_candidates": True}
    if native is None:
        native = complete(
            "multiview", source, atlas, labels, observed, scratch, evidence=evidence
        )
    else:
        native, evidence = native
    pred = evidence["candidate_colors"]
    status = native[2]
    # The surface kernel transfers observed color patches using position and normals.
    colors = {
        "native": (native[0][:, :3], native[2]),
        **{k: (pred[k], status) for k in ("surface", "diffusion")},
    }
    region = complete("region", source, atlas, labels, observed, scratch)
    finishes = {
        "native": (native[1][:, 1:3], native[2]),
        "region": (region[1][:, 1:3], region[2]),
    }
    if runner:
        provider = generate_donor(runner, scratch, atlas, observed, condition)
        if save_provider is not None:
            from .hidden_back import save_asset

            save_asset(source, save_provider, atlas, *provider)
        colors["donor"] = (provider[0][:, :3], provider[2])
        finishes["donor"] = (provider[1][:, 1:3], provider[2])
    return native, evidence, (colors, finishes)


def select_expert(folds, names):
    # Compare on the same texels. Missing predictions use the incumbent's error.
    if not folds:
        return "native"
    scores = np.array([[row[k] for k in names] for row in folds])
    mean = scores.mean(axis=0)
    best = int(np.argmin(mean))
    if (
        names[best] in ("surface", "diffusion")
        and np.count_nonzero(scores[:, best] < scores[:, 0]) <= len(folds) / 2
    ):
        return "native"
    if mean[0] - mean[best] <= max(1.0, 0.05 * mean[0]) or np.any(
        scores[:, best] > scores[:, 0] + 1
    ):
        return "native"
    return names[best]


def channel_select(a, work, atlas, labels, obs, native, evidence):
    from .hidden_back import guided_labels, observations, save_asset

    known, rgb, mr = obs
    # Only train on canonical front data when using a single-view provider.
    runner = getattr(a, "donor_runner", None)
    condition = None
    if getattr(a, "condition_atlas", None):
        from PIL import Image

        with Image.open(a.condition_atlas) as photo:
            if photo.size != (atlas.size, atlas.size):
                raise ValueError(
                    "Condition atlas must match the registered atlas dimensions"
                )
            condition = np.asarray(photo.convert("RGB")).reshape(-1, 3)
    if runner and np.any(known & ~atlas.camera_mask(0)):
        raise ValueError(
            "The single-view donor runner requires canonical front observations"
        )
    groups = np.unique(labels[atlas.surface])
    losses = {int(i): [[], []] for i in groups}
    unseeded = {int(i): [[], []] for i in groups}
    counts = []
    for withheld in blocked_folds(atlas, known):
        fold = observations(atlas, [(known & ~withheld, rgb, mr)])
        fold_labels = guided_labels(a, atlas, fold)[0] if a.match_components else labels
        with tempfile.TemporaryDirectory(dir=work) as folder:
            _, trace, channels = expert_maps(
                a.source,
                atlas,
                fold_labels,
                fold,
                Path(folder),
                runner,
                condition=condition,
            )
        counts.append(int(withheld.sum()))
        for idx, (target, candidates) in enumerate(
            zip((rgb[:, :3], mr[:, 1:3]), channels)
        ):
            for label in groups:
                score = withheld & (labels == label) & (trace["provenance"] <= 2)
                if score.sum() < 32:
                    continue
                reference = target[score].astype(float)
                default = candidates["native"][0][score]
                row = {}
                for name, (values, coverage) in candidates.items():
                    predicted = np.where(
                        coverage[score, None] != 0, values[score], default
                    )
                    row[name] = float(np.abs(predicted - reference).mean())
                retained = np.count_nonzero(fold[0] & (labels == label))
                if retained >= 32:
                    losses[int(label)][idx].append(row)
                elif retained == 0:
                    unseeded[int(label)][idx].append(row)
    with tempfile.TemporaryDirectory(dir=work) as folder:
        _, _, channels = expert_maps(
            a.source,
            atlas,
            labels,
            obs,
            Path(folder),
            runner,
            (native, evidence),
            work / "validated-donor",
            condition,
        )
    base, material, status = (v.copy() for v in native)
    decisions = {}
    supplied = []
    expected = {}
    allowed = np.isin(evidence["provenance"], (1, 2))
    for idx, (channel, target, candidates) in enumerate(
        zip(("color", "finish"), (base[:, :3], material[:, 1:3]), channels)
    ):
        coverage = native[2] != 0
        risk = evidence["expected"].copy() if idx == 0 else np.full(len(known), 255.0)
        for label in groups:
            seeded = np.count_nonzero(known & (labels == label))
            folds = losses[int(label)][idx] if seeded >= 32 else []
            proxy_labels = []
            if seeded == 0:
                # Each other material votes once on how to handle a completely unseen part.
                proxy_labels = [
                    key for key, rows in unseeded.items() if key != label and rows[idx]
                ]
                if len(proxy_labels) >= 2:
                    folds = [
                        {
                            name: float(np.mean([r[name] for r in unseeded[key][idx]]))
                            for name in candidates
                        }
                        for key in proxy_labels
                    ]
            veto = (
                evidence["view_veto"].get(int(label), set())
                if channel == "color"
                else set()
            )
            choice = select_expert(
                folds, [name for name in candidates if name not in veto]
            )
            values, available = candidates[choice]
            take = (labels == label) & allowed & (available != 0)
            target[take] = values[take]
            coverage[take] = True
            if folds:
                # Empirical typical part error, with a distance/disagreement adjustment for RGB.
                empirical = float(np.mean([row[choice] for row in folds]))
                if idx == 0:
                    risk[take] = 0.5 * risk[take] + 0.5 * empirical
                else:
                    risk[take] = empirical
            decisions.setdefault(str(label), {})[channel] = {
                "expert": choice,
                "observed_samples": int(seeded),
                "unseeded_proxy_labels": proxy_labels,
                "view_veto": sorted(veto),
                "fold_errors": folds,
            }
        risk[~coverage] = np.inf
        risk[known] = 0
        expected[channel] = risk
        supplied.append(coverage)
    status[allowed & supplied[0] & supplied[1]] = 128
    result = base, material, status
    save_asset(a.source, work / "channel-select", atlas, *result)
    from .hidden_back import image

    for channel, coverage in zip(("color", "finish"), supplied):
        image(np.uint8(atlas.surface & coverage) * 255, atlas.size).save(
            work / (channel + "-coverage.png")
        )
    proposal = None
    if runner:
        # Give the artist a proposal for missing channels even when validation abstains.
        preview = tuple(values.copy() for values in result)
        pending = []
        for index, target in enumerate((preview[0][:, :3], preview[1][:, 1:3])):
            values, available = channels[index]["donor"]
            take = allowed & ~supplied[index] & (available != 0)
            target[take] = values[take]
            pending.append(take)
        if any(mask.any() for mask in pending):
            preview[2][
                (supplied[0] | pending[0]) & (supplied[1] | pending[1]) & allowed
            ] = 128
            folder = work / "donor-review"
            save_asset(a.source, folder, atlas, *preview)
            for name, mask in zip(("color", "finish"), pending):
                image(mask.astype("uint8") * 255, atlas.size).save(
                    folder / (name + "-proposed.png")
                )
            proposal = dict(
                asset="donor-review/asset.glb",
                color_texels=int(pending[0].sum()),
                finish_texels=int(pending[1].sum()),
            )
    signature = hashlib.sha256()
    for values, dtype in ((atlas.points, "<f8"), (atlas.faces, "<i8")):
        signature.update(np.ascontiguousarray(values, dtype=dtype).tobytes())
    digest = signature.hexdigest()
    if getattr(a, "calibration", None):
        from .material_calibration import apply_profile

        profile = json.loads(a.calibration.read_text())
        if profile.get("uses_donor", False) != bool(runner):
            raise ValueError(
                "Use a calibration profile fitted with the same donor mode"
            )
        for name, accepted in apply_profile(
            profile, expected, known, atlas.surface, evidence["provenance"]
        ).items():
            index = 0 if name == "color" else 1
            image(np.uint8(accepted & supplied[index]) * 255, atlas.size).save(
                work / (name + "-accepted.png")
            )
    return (
        result,
        {
            "geometry_sha256": digest,
            "fold_sizes": counts,
            "materials": decisions,
            "regenerated_donor": bool(runner),
            "review_proposal": proposal,
        },
        expected,
    )

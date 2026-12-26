"""Prepare blind front-view validation folds and select material completion candidates."""

import argparse
import json
import tempfile
from pathlib import Path

import numpy as np
from PIL import Image
from scipy.spatial import cKDTree

from acvd.scene import Scene
from .atlas_geometry import Atlas
from .channel_selection import blocked_folds
from .hidden_back import complete, match_components, observations, save_asset, truth


def mask(path):
    with Image.open(path) as image:
        if image.width != image.height:
            raise ValueError("Expected a square UV mask")
        return np.array(image.convert("L"))


def region_folds(atlas, known, regions):
    """Hold out a contiguous half of each region while preserving same-region evidence."""
    halves = [np.zeros_like(known), np.zeros_like(known)]
    for i, label in enumerate(np.unique(regions[known])):
        ids = np.flatnonzero(known & (regions == label))
        axis = np.argmax(np.ptp(atlas.xyz[ids], axis=0))
        ordered = ids[np.argsort(atlas.xyz[ids, axis], kind="stable")]
        left, right = np.array_split(ordered, 2)
        halves[i % 2][left] = True
        halves[1 - i % 2][right] = True
    return halves


def fixed_regions(run, atlas):
    if (run / "components.png").is_file():
        return atlas.component_regions()
    return mask(run / "regions.png").ravel()


def extra_folds(atlas, known, regions, folds):
    # Add an alternate pair only when the existing folds actually withhold
    # a complete region. Single-region scans typically have both halves seeded.
    if all(np.isin(regions[f], regions[known & ~f]).all() for f in folds):
        return []
    return list(zip(("region0", "region1"), region_folds(atlas, known, regions)))


def prepare(run, output, photo=None):
    source = run / "multiview" / "asset.glb"
    prov = mask(run / "provenance.png")
    size = prov.shape[0]
    scene = Scene.read(source)
    atlas = Atlas(scene, size)
    known = prov.ravel() == 5
    folds = blocked_folds(atlas, known)
    if len(folds) != 2:
        raise ValueError("Two spatially disjoint front validation blocks are required")
    color, finish = truth(scene, size)
    image_values = color[:, :3]
    if photo is not None:
        with Image.open(photo) as image:
            if image.size != (size, size):
                raise ValueError("Expected a registered RGB photo atlas")
            image_values = np.array(image.convert("RGB")).reshape(-1, 3)
    output.mkdir()
    np.savez_compressed(
        output / "geometry.npz",
        vertices=atlas.points,
        faces=atlas.faces,
        positions=atlas.xyz[atlas.surface],
    )
    rays, _ = atlas.camera(0)
    hit = rays >= 0
    stages = [("full", np.zeros_like(known)), *zip(("fold0", "fold1"), folds)]
    stages.extend(extra_folds(atlas, known, fixed_regions(run, atlas), folds))
    for name, withheld in stages:
        d = output / name
        d.mkdir()
        train = known & ~withheld
        visible = hit.copy()
        visible[hit] = train[rays[hit]]
        rgba = np.zeros((len(rays), 4), np.uint8)
        rgba[hit] = [127, 127, 127, 255]
        rgba[visible, :3] = image_values[rays[visible]]
        Image.fromarray(rgba.reshape(1024, 1024, 4)).save(d / "front.png")
        direct = train[atlas.surface]
        pbr = np.column_stack((color[train, :3], finish[train, 2], finish[train, 1]))
        np.savez_compressed(
            d / "observations.npz", rows=np.flatnonzero(direct), pbr=pbr
        )


def cloth_color(atlas, labels, observed, native, field):
    """Transfer cloth samples by material appearance and height. Restrict sharp marks to supported locations."""
    known, rgb, mr = observed
    out = native[0].copy()
    features = np.zeros((len(known), 5), np.float32)
    features[atlas.surface] = field
    for label in np.unique(labels[atlas.surface]):
        seeds = np.flatnonzero(known & (labels == label))
        dest = np.flatnonzero(atlas.surface & ~known & (labels == label))
        if len(seeds) < 32 or not len(dest):
            continue
        if np.median(mr[seeds, 2]) > 32 or np.median(mr[seeds, 1]) < 140:
            continue
        xyz = atlas.xyz
        # Estimate the cloth background around each measured sample independently of UV seams.
        local = cKDTree(xyz[seeds])
        _, nearest = local.query(xyz[seeds], k=32)
        background = np.median(rgb[seeds[nearest], :3], axis=1)
        contrast = np.abs(rgb[seeds, :3].astype(float) - background).mean(1)
        fabric = seeds[contrast < 24]
        if len(fabric) < 16:
            continue
        # Height and absolute lateral position preserve bands and bilateral limb colors.
        desc = np.column_stack(
            (features[:, :3] / 255, xyz[:, 1] * 3, abs(xyz[:, 0]), xyz[:, 2] * 0.35)
        )
        _, nearby = cKDTree(desc[fabric]).query(desc[dest], k=8)
        swatches = rgb[fabric[nearby], :3].astype(float)
        tone = np.median(swatches, axis=1)
        residual = swatches[:, 0] - tone
        out[dest, :3] = np.rint(np.clip(tone + np.clip(residual, -8, 8), 0, 255))
        # Retain a measured sharp marking only with nearby direct or left/right support.
        mirrored = xyz[dest].copy()
        mirrored[:, 0] *= -1
        dist, idx = local.query(xyz[dest])
        mirror_dist, mirror_idx = local.query(mirrored)
        idx = np.where(mirror_dist < dist, mirror_idx, idx)
        use_mark = (np.minimum(dist, mirror_dist) < 0.025) & (contrast[idx] >= 24)
        out[dest[use_mark], :3] = rgb[seeds[idx[use_mark]], :3]
    return out


def candidates(source, atlas, original, rgb, mr, folder, work, rematch):
    from .material_palette import match_palette

    with np.load(folder / "observations.npz") as data:
        known = np.zeros_like(atlas.surface)
        rows = data["rows"]
        if (
            rows.ndim != 1
            or rows.dtype.kind not in "iu"
            or not len(rows)
            or rows[0] < 0
            or rows[-1] >= atlas.surface.sum()
            or np.any(rows[1:] <= rows[:-1])
        ):
            raise ValueError("Observed rows must be ordered unique surface indices")
        known[np.flatnonzero(atlas.surface)[rows]] = True
        expected = np.column_stack((rgb[known, :3], mr[known, 2], mr[known, 1]))
        if not np.array_equal(expected, data["pbr"]):
            raise ValueError("Prepared observations differ from the source maps")
    obs = observations(atlas, [(known, rgb, mr)])
    labels = match_components(atlas, original, obs)[0] if rematch else original
    evidence = {}
    with tempfile.TemporaryDirectory(dir=work) as scratch:
        native = complete(
            "multiview", source, atlas, labels, obs, Path(scratch), evidence=evidence
        )
    result = {"native": native}
    for name in ("raw", "conditioned"):
        field = np.load(folder / (name + ".npy"), allow_pickle=False)
        color, finish, coverage = [values.copy() for values in native]
        hidden = atlas.surface & ~known
        color[hidden, :3] = field[~known[atlas.surface], :3]
        finish[hidden, 1:3] = field[~known[atlas.surface]][:, [4, 3]]
        coverage[hidden] = 128
        result[name] = color, finish, coverage
        result[name + "-palette"] = match_palette(
            atlas,
            native[:2],
            native[2],
            labels,
            evidence["provenance"],
            atlas.xyz[atlas.surface],
            field,
        )
        if name == "conditioned":
            cloth = cloth_color(atlas, labels, obs, native, field)
            result["cloth"] = cloth, native[1], native[2]
    return known, result


def choose_channels(losses, names, risk_floor=None):
    # Use peak fold loss to guard against catastrophic regressions without
    # letting a small reversal in one fold veto a much larger gain in the other.
    losses = np.asarray(losses, dtype=float)
    if losses.shape != (2, len(names), 2) or not np.isfinite(losses).all():
        raise ValueError(
            "Expected two finite fold losses for every color and finish candidate"
        )
    mean = losses.mean(axis=0)
    risk = mean if risk_floor is None else np.maximum(mean, risk_floor)
    peak = losses.max(axis=0)
    choices = []
    for channel in range(2):
        margin = max(1.0, 0.05 * risk[0, channel])
        eligible = (risk[:, channel] < risk[0, channel] - margin) & (
            peak[:, channel] <= peak[0, channel] + 1
        )
        eligible[0] = True
        best = np.argmin(np.where(eligible, risk[:, channel], np.inf))
        choices.append(names[best])
    return choices


def retain_supported_choice(selected, names, blocked, floor):
    """Protect a winner on missing components when the deployed field corroborates it."""
    result = list(selected)
    mean = blocked.mean(axis=0)
    for channel, proposed in enumerate(selected):
        winner = int(np.argmin(mean[:, channel]))
        if winner == 0 or names[winner] == proposed:
            continue
        scores = blocked[:, winner, channel]
        # The incumbent must beat native on BOTH hard blocks. Its error before
        # anchoring and its prediction shift must fit within the observed range.
        if (
            np.any(scores >= blocked[:, 0, channel])
            or mean[0, channel] - mean[winner, channel]
            <= max(1, 0.05 * mean[0, channel])
            or floor[winner, channel] > scores.max() + 1
        ):
            continue
        tolerance = max(1, 0.05 * mean[winner, channel])
        if mean[names.index(proposed), channel] > mean[winner, channel] + tolerance:
            result[channel] = names[winner]
    return result


def channel_error(candidate, target, ids):
    rgb, finish = target[:2]
    return [
        np.abs(candidate[0][ids, :3].astype(float) - rgb[ids, :3]).mean(),
        np.abs(candidate[1][ids, 1:3].astype(float) - finish[ids, 1:3]).mean(),
    ]


def routing_evidence(atlas, original, known, rgb, mr, full, prepared, folds):
    """Match the validation task to the evidence available on each target component."""
    names = list(full)
    groups = [0, *map(int, np.unique(original[atlas.surface]))]
    hidden = atlas.surface & ~known
    source = np.column_stack((rgb[known, :3], mr[known, 2], mr[known, 1]))
    # The exported GLBs hard-anchor the front. Inspect direct generator predictions
    # before anchoring to detect a poor fit of the field actually being deployed.
    direct = {}
    for name in ("raw", "conditioned"):
        field = np.load(prepared / "full" / (name + ".npy"), allow_pickle=False)
        residual = abs(field[known[atlas.surface]].astype(float) - source)
        direct[name] = np.column_stack(
            (residual[:, :3].mean(1), residual[:, 3:].mean(1))
        )
    evaluations = {}
    drift = {}
    legacy = {}
    for tag, observed, predictions in folds:
        withheld = known & ~observed
        supported = np.isin(original, np.unique(original[observed]))
        # Pool seen and unseen components separately when a local group cannot
        # provide two independent blocks. Key -1 is the unsupported pool.
        masks = {0: withheld, -1: withheld & ~supported, -2: withheld & supported}
        for group in np.unique(original[withheld]):
            masks[int(group)] = withheld & (original == group)
        evaluations[tag] = {
            g: np.array(
                [channel_error(p, (rgb, mr), ids) for p in predictions.values()]
            )
            for g, ids in masks.items()
            if ids.sum() >= 32
        }
        if tag.startswith("fold"):
            for g, row in evaluations[tag].items():
                if g >= 0:
                    legacy.setdefault(g, []).append(row.tolist())
        # Dispersion on the hidden surface uses only alternate predictions.
        drift[tag] = {}
        for group in groups:
            ids = hidden if group == 0 else hidden & (original == group)
            if ids.any():
                drift[tag][group] = np.array(
                    [
                        channel_error(predictions[name], full[name], ids)
                        for name in names
                    ]
                )
    choices, evidence = {}, {}
    global_floor = None
    for group in groups:
        seen = original[known] == group if group else np.ones(known.sum(), dtype=bool)
        seeded = seen.any()
        base = ("fold0", "fold1")
        regional = ("region0", "region1")
        pair = regional if seeded and regional[0] in evaluations else base
        # Never borrow a local fold in which the entire target region disappeared
        # if both partially observed validation blocks are available.
        pools = [group, -2, 0] if seeded else [-1, 0]
        pool = next(g for g in pools if all(g in evaluations[t] for t in pair))
        rows = np.array([evaluations[t][pool] for t in pair])
        floor = np.zeros_like(rows[0])
        if group in drift[pair[0]]:
            floor = 0.5 * np.mean([drift[t][group] for t in pair], axis=0)
        measured = seen if seen.sum() >= 32 else np.ones(len(seen), dtype=bool)
        for name, residual in direct.items():
            i = names.index(name)
            floor[i] = np.maximum(floor[i], residual[measured].mean(0))
        choices[group] = choose_channels(rows, names, floor)
        regional_choice = choices[group].copy()
        if group == 0:
            global_floor = floor.copy()
        if pair == regional or pool != group:
            blocked_pool = group if all(group in evaluations[t] for t in base) else 0
            blocked = np.array([evaluations[t][blocked_pool] for t in base])
            # Pooled validation has no two-block local sample. Corroborate
            # its incumbent at the same (object-wide) scale as those losses.
            support_group = group if blocked_pool == group and pool == group else 0
            blocked_floor = (floor if support_group else global_floor).copy()
            if support_group in drift[base[0]]:
                blocked_floor = np.maximum(
                    blocked_floor,
                    0.5 * np.mean([drift[t][support_group] for t in base], axis=0),
                )
            choices[group] = retain_supported_choice(
                regional_choice, names, blocked, blocked_floor
            )
        evidence[group] = dict(
            matched_choice=regional_choice,
            folds=list(pair),
            pool=pool,
            holdout_mae=rows.tolist(),
            risk_floor=floor.tolist(),
            risk=np.maximum(rows.mean(0), floor).tolist(),
        )
    return choices, evidence, legacy


def select(run, prepared, output):
    source = run / "multiview" / "asset.glb"
    provenance = mask(run / "provenance.png")
    size = provenance.shape[0]
    original_known = provenance.ravel() == 5
    atlas = Atlas(Scene.read(source), size)
    with np.load(prepared / "geometry.npz") as data:
        if not (
            np.array_equal(data["positions"], atlas.xyz[atlas.surface])
            and np.array_equal(data["vertices"], atlas.points)
            and np.array_equal(data["faces"], atlas.faces)
        ):
            raise ValueError("Prepared field and source geometry differ")
    rgb, mr = truth(Scene.read(source), size)
    # Preserve the incumbent's geometry partitions. Observation-based component
    # associations must be estimated again from the training side of each fold.
    rematch = (run / "components.png").is_file()
    original = fixed_regions(run, atlas)
    if original.shape != atlas.surface.shape or np.any(original[atlas.surface] == 0):
        raise ValueError("Native material regions must cover the registered surface")
    output.mkdir()
    known, preds = candidates(
        source, atlas, original, rgb, mr, prepared / "full", output, rematch
    )
    if not np.array_equal(known, original_known):
        raise ValueError("Full field has a different observation mask")
    expected_folds = blocked_folds(atlas, known)
    if len(expected_folds) != 2:
        raise ValueError("Two spatially disjoint front validation blocks are required")
    plan = list(zip(("fold0", "fold1"), expected_folds))
    regional = extra_folds(atlas, known, original, expected_folds)
    if regional and any((prepared / tag).exists() for tag, _ in regional):
        if not all(
            (prepared / tag / "conditioned.npy").is_file() for tag, _ in regional
        ):
            raise ValueError("Finish generating both regional folds before selection")
        plan.extend(regional)

    def fitted_folds():
        for tag, holdout in plan:
            observed, prediction = candidates(
                source, atlas, original, rgb, mr, prepared / tag, output, rematch
            )
            if not np.array_equal(observed, known & ~holdout):
                raise ValueError("Held-out region leaked into validation inputs")
            yield tag, observed, prediction

    names = list(preds)
    choices, evidence, losses = routing_evidence(
        atlas, original, known, rgb, mr, preds, prepared, fitted_folds()
    )
    mixed = tuple(x.copy() for x in preds["native"])
    decisions = {}
    for group in np.unique(original[atlas.surface]):
        ids = (original == group) & ~known
        color, finish = choices.get(int(group), choices[0])
        decisions[int(group)] = [color, finish]
        mixed[0][ids, :3] = preds[color][0][ids, :3]
        mixed[1][ids, 1:3] = preds[finish][1][ids, 1:3]
        mixed[2][ids] = np.minimum(preds[color][2][ids], preds[finish][2][ids])
    preds["selected"] = mixed
    for name, values in preds.items():
        if not (
            np.array_equal(values[0][known], rgb[known])
            and np.array_equal(values[1][known], mr[known])
        ):
            raise ValueError("Output changed measured material")
        save_asset(source, output / name, atlas, *values)
    (output / "selection.json").write_text(
        json.dumps(
            dict(
                candidates=names,
                fold_mae=losses,
                choices=decisions,
                global_choice=choices[0],
                selection_evidence=evidence,
            ),
            indent=2,
        )
    )


def main(argv=None):
    parser = argparse.ArgumentParser(
        prog="flint picture-world material-challenge", description=__doc__
    )
    commands = parser.add_subparsers(dest="command", required=True)
    pre = commands.add_parser("prepare")
    pre.add_argument("run", type=Path)
    pre.add_argument("output", type=Path)
    pre.add_argument(
        "--photo",
        type=Path,
        help="Registered source RGB atlas for photographed objects",
    )
    sel = commands.add_parser("select")
    sel.add_argument("run", type=Path)
    sel.add_argument("prepared", type=Path)
    sel.add_argument("output", type=Path)
    args = parser.parse_args(argv)
    if args.output.exists():
        parser.error("choose a new output directory")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=args.output.parent) as tmp:
        stage = Path(tmp) / "stage"
        if args.command == "prepare":
            prepare(args.run, stage, args.photo)
        else:
            select(args.run, args.prepared, stage)
        stage.rename(args.output)
    return 0


if __name__ == "__main__":
    main()

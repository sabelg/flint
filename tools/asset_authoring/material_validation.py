"""View-blocked validation and empirical RGB error estimates for offline authoring."""

import numpy as np
from scipy.spatial import cKDTree

from .material_guidance import reflected_color
from .native import compiled_tool

MODELS = ("adaptive", "region", "surface", "diffusion", "selective")
ANGLES = (60, 150, 240, 300)


def native_channel(kernel, method, scratch, atlas, source, data):
    data.tofile(scratch / "input.rgba")
    kernel(method, scratch, atlas.size, source)
    return (
        np.fromfile(scratch / "output.rgba", "uint8").reshape(-1, 4),
        np.fromfile(scratch / "status.u8", "uint8"),
    )


def fit_candidates(kernel, source, atlas, normals, labels, known, samples, scratch):
    # Never send any withheld bytes to a native kernel, including diffusion.
    data = np.full(samples.shape, (128, 128, 128, 255), dtype="uint8")
    data[known] = samples[known]
    known.astype("uint8").tofile(scratch / "observed.u8")
    labels.tofile(scratch / "regions.u8")
    predictions = {}
    for method in ("adaptive", "region", "surface", "selective"):
        result, status = native_channel(kernel, method, scratch, atlas, source, data)
        predictions[method] = result[:, :3].copy()
    # Diffuse each seeded finish independently. Region propagation fills any
    # texels the vertex kernel cannot reach at this resolution.
    diffusion = predictions["region"].copy()
    result, coverage = native_channel(
        kernel, "material-diffusion", scratch, atlas, source, data
    )
    updated = coverage != 0
    diffusion[updated] = result[updated, :3]
    predictions["diffusion"] = diffusion
    provenance = np.where(labels, np.where(status, 2, 1), 0).astype("uint8")
    provenance[known] = 5
    overlay = data.copy()
    reflected_color(atlas.xyz, normals, labels, known, data, overlay, provenance)
    locked = provenance >= 3
    for result in predictions.values():
        result[locked] = overlay[locked, :3]
    return predictions, provenance, status


def features(atlas, labels, known, predictions, provenance):
    distance = np.full(len(known), 1.0, dtype="float32")
    for label in np.unique(labels[known]):
        seeds = (labels == label) & known
        other = (labels == label) & ~known
        distance[other] = cKDTree(atlas.xyz[seeds]).query(atlas.xyz[other])[0]
    lo = predictions["region"].copy()
    hi = lo.copy()
    for prediction in predictions.values():
        np.minimum(lo, prediction, out=lo)
        np.maximum(hi, prediction, out=hi)
    spread = (hi - lo).mean(1)
    # A small prior supplies an estimate for feature ranges absent in validation.
    prior = 3 + 32 * np.minimum(distance / 0.36, 1) + 0.5 * spread
    prior[provenance == 3] = 12
    prior[provenance == 4] = 4
    prior[provenance == 1] = 80
    dbin = np.searchsorted([0.015, 0.07, 0.2], distance)
    sbin = np.searchsorted([5, 18, 45], spread)
    return 16 * provenance.astype(int) + 4 * dbin + sbin, prior


def choose(losses, excluded=None):
    selected = {}
    for label in {k for rows in losses for k in rows}:
        values = np.array(
            [
                rows[label]
                for i, rows in enumerate(losses)
                if i != excluded and label in rows
            ]
        )
        model = 0  # adaptive remains the fallback for sparse or conflicting evidence
        if len(values) >= 2:
            gains = values[:, 0, None] - values
            best = int(np.argmin(values.mean(0)))
            if (gains[:, best] > 0).sum() > len(values) / 2 and gains[
                :, best
            ].mean() > max(0.75, 0.05 * values[:, 0].mean()):
                model = best
            # Propagation is sufficient for a nearly uniform visible finish.
            if (
                np.max(values[:, 1]) <= 1
                and values[:, 1].mean() <= values[:, model].mean() + 0.25
            ):
                model = 1
        selected[label] = model
    return selected


def multiview(source, atlas, labels, observed, scratch, report, evidence, relabel=None):
    kernel = compiled_tool("completion")
    known, rgb, mr = observed
    normals = atlas.surface_normals()
    normals.tofile(scratch / "normals.u8")
    np.clip(np.rint((atlas.xyz + 0.5) * 255), 0, 255).astype("uint8").tofile(
        scratch / "xyz.u8"
    )
    losses, validation = [], []
    for angle in ANGLES:
        visible = atlas.camera_mask(angle, min(512, atlas.size * 2))
        if not visible.any():
            continue
        # Expand ray samples into contiguous surface patches. A UV seam may
        # duplicate a location, so split in object space rather than atlas space.
        ids = np.flatnonzero(known)
        seen = cKDTree(atlas.xyz[visible]).query(atlas.xyz[ids])[0] < 0.014
        train = np.zeros_like(known)
        train[ids[seen]] = True
        test = ids[~seen]
        if train.sum() < 32 or len(test) < 32:
            continue
        fold_labels = relabel(train) if relabel else labels
        pred, provenance, _ = fit_candidates(
            kernel, source, atlas, normals, fold_labels, train, rgb, scratch
        )
        buckets, prior = features(atlas, fold_labels, train, pred, provenance)
        # Deterministic subsampling bounds retained validation data on large atlases.
        test = test[:: max(1, (len(test) + 32767) // 32768)]
        errors = np.column_stack(
            [
                np.abs(pred[m][test].astype(float) - rgb[test, :3]).mean(1)
                for m in MODELS
            ]
        )
        ids = labels[test]
        row = {}
        for label in np.unique(ids):
            group = ids == label
            if group.sum() >= 32 and np.count_nonzero(train & (labels == label)) >= 32:
                row[int(label)] = errors[group].mean(0)
        losses.append(row)
        validation.append((angle, ids, buckets[test], prior[test], errors))
    choices = choose(losses)
    counts = np.zeros(96)
    sums = np.zeros(96)
    for fold, (_, ids, buckets, prior, errors) in enumerate(validation):
        # Score the choice made without this fold. Calibration uses observed
        # colors only and is checked separately against genuinely hidden surfaces.
        cv = choose(losses, fold)
        selected = np.zeros(256, int)
        for label, index in cv.items():
            selected[label] = index
        residual = errors[np.arange(len(ids)), selected[ids]] - prior
        counts += np.bincount(buckets, minlength=96)
        sums += np.bincount(buckets, weights=residual, minlength=96)
    pred, provenance, status = fit_candidates(
        kernel, source, atlas, normals, labels, known, rgb, scratch
    )
    buckets, prior = features(atlas, labels, known, pred, provenance)
    expected = np.clip(prior + sums[buckets] / (48 + counts[buckets]), 0, 255)
    expected[known | ~atlas.surface] = 0
    result = rgb.copy()
    for label in np.unique(labels[atlas.surface]):
        group = labels == label
        result[group, :3] = pred[MODELS[choices.get(label, 0)]][group]
    material, _ = native_channel(kernel, "selective-mr", scratch, atlas, source, mr)
    if not np.array_equal(material[known], mr[known]) or not np.array_equal(
        result[known], rgb[known]
    ):
        raise ValueError("Multiview completion changed observations")
    if report is not None:
        report["view_validation"] = dict(
            angles=[v[0] for v in validation],
            candidates=MODELS,
            choices={
                str(k): MODELS[choices.get(k, 0)]
                for k in np.unique(labels[atlas.surface])
            },
            fold_mae=[{str(k): v.tolist() for k, v in rows.items()} for rows in losses],
            calibration_samples=int(counts.sum()),
        )
    if evidence is not None:
        evidence.update(expected=expected, provenance=provenance)
        if evidence.pop("retain_candidates", False):
            evidence["candidate_colors"] = {name: pred[name] for name in ("surface", "diffusion")}
            evidence["view_veto"] = {}
            for label in np.unique(labels[atlas.surface]):
                rows = [r[label] for r in losses if label in r]
                if rows:
                    means = np.mean(rows, axis=0)
                    incumbent = means[choices.get(label, 0)]
                    evidence["view_veto"][int(label)] = {
                        name for name in ("surface", "diffusion")
                        if means[MODELS.index(name)] > incumbent + max(1.0, 0.05 * incumbent)
                    }
    return result, material, status


def confidence_report(atlas, known, result, target, evidence):
    hidden = atlas.surface & ~known
    predicted = evidence["expected"]
    errors = np.abs(result[0][:, :3].astype(float) - target[:, :3]).mean(1)

    def summarize(mask):
        return dict(
            texels=int(mask.sum()),
            predicted_mae=float(predicted[mask].mean()),
            actual_mae=float(errors[mask].mean()),
        )

    bins = []
    for low, high in zip((0, 5, 10, 20, 40, 80), (5, 10, 20, 40, 80, 256)):
        mask = hidden & (predicted >= low) & (predicted < high)
        if mask.any():
            bins.append(dict(low=low, high=high, **summarize(mask)))
    sources = {}
    for index, name in enumerate(
        ("off_surface", "unresolved", "inferred", "reflected", "local", "observed")
    ):
        mask = hidden & (evidence["provenance"] == index)
        if mask.any():
            sources[name] = summarize(mask)
    tails = {}
    if hidden.any():
        low, high = np.quantile(predicted[hidden], [0.25, 0.75])
        if low < high:
            tails = dict(
                high_confidence=summarize(hidden & (predicted <= low)),
                low_confidence=summarize(hidden & (predicted >= high)),
            )
    return dict(bands=bins, by_source=sources, confidence_quartiles=tails)


def targeted_completion(native, provider, evidence):
    # Only unsupported or inferred locations can use the learned donor. Continuous
    # RGB weights soften transitions at the boundary of an uncertain patch.
    base, mr, status = (channel.copy() for channel in native)
    provenance = evidence["provenance"]
    allowed = ((provenance == 1) | (provenance == 2)) & (provider[2] == 128)
    weight = np.where(allowed, np.clip((evidence["expected"] - 18) / 24, 0, 1), 0)
    unresolved = allowed & (status == 0)
    weight[unresolved] = 1
    take = weight > 0
    w = weight[take, None]
    base[take, :3] = np.rint(
        (1 - w) * base[take, :3] + w * provider[0][take, :3]
    ).astype("uint8")
    mr[unresolved] = provider[1][unresolved]
    status[unresolved] = 128
    return (base, mr, status), np.rint(255 * weight).astype("uint8")


def marking_scores(atlas, known, base, target):
    """Signed sRGB differences and strong-edge location on adjacent hidden texels."""
    ids = np.arange(len(known)).reshape(atlas.size, atlas.size)
    hidden = atlas.surface & ~known
    hits = predicted = reference = count = error = 0
    for a, b in ((ids[1:], ids[:-1]), (ids[:, 1:], ids[:, :-1])):
        keep = hidden[a] & hidden[b]
        a, b = a[keep], b[keep]
        close = np.linalg.norm(atlas.xyz[a] - atlas.xyz[b], axis=1) < 0.025
        a, b = a[close], b[close]
        actual = target[a, :3].astype(float) - target[b, :3]
        delta = base[a, :3].astype(float) - base[b, :3]
        edges = np.abs(actual).mean(1) >= 24
        found = np.abs(delta).mean(1) >= 24
        hits += int((edges & found).sum())
        reference += int(edges.sum())
        predicted += int(found.sum())
        error += np.abs(delta - actual).mean(1).sum()
        count += len(a)
    return dict(
        pairs=count,
        signed_difference_mae=float(error / count) if count else None,
        reference_edges=reference,
        predicted_edges=predicted,
        recall=hits / reference if reference else None,
        precision=hits / predicted if predicted else None,
    )

"""Object-level calibration of published color/finish acceptance masks."""

import argparse
import json
from pathlib import Path

import numpy as np

CUTS = (4, 8, 16, 32, 64, 128, 255)
CHANNELS = ("color", "finish")
SUPPORT = {1: "unresolved", 2: "inferred", 3: "reflected", 4: "local"}


def risk_rows(expected, errors, hidden):
    rows = []
    for limit in CUTS:
        take = hidden & (expected <= limit)
        rows.append(
            dict(
                limit=limit,
                accepted=int(take.sum()),
                total=int(hidden.sum()),
                mae=float(errors[take].mean()) if take.any() else None,
            )
        )
    return rows


def fit_profile(entries, budgets):
    if not entries:
        raise ValueError("At least one calibration object is required")
    result = {}
    for name, budget in zip(CHANNELS, budgets):
        if not np.isfinite(budget) or budget < 0:
            raise ValueError("Error budgets must be finite and nonnegative")
        levels = []
        for i, cut in enumerate(CUTS):
            risks = [e[name][i]["mae"] for e in entries if e[name][i]["accepted"]]
            # Each object contributes one conditional risk regardless of atlas density.
            upper = float(np.quantile(risks, 0.9, method="higher")) if risks else None
            levels.append(dict(limit=cut, objects=len(risks), empirical_p90=upper))
        supported = [
            r["limit"]
            for r in levels
            if r["objects"] >= 3 and r["empirical_p90"] <= budget
        ]
        result[name] = dict(
            budget=budget, limit=max(supported, default=-1), levels=levels
        )
    return result


def apply_profile(profile, expected, known, surface, provenance=None):
    if profile.get("version") != 1:
        raise ValueError("Unsupported material calibration profile")
    result = {}
    for name in CHANNELS:
        limit = profile["channels"][name]["limit"]
        if limit not in (-1, *CUTS):
            raise ValueError("Invalid calibrated threshold")
        limits = np.full(len(known), limit, dtype=int)
        for code, support in SUPPORT.items():
            if support in profile.get("by_support", {}):
                if provenance is None:
                    raise ValueError(
                        "Per-support calibration requires material provenance"
                    )
                cap = profile["by_support"][support][name]["limit"]
                if cap not in (-1, *CUTS):
                    raise ValueError("Invalid support threshold")
                limits[provenance == code] = cap
        result[name] = surface & (known | (expected[name] <= limits))
    return result


def calibrate(manifest, out, budgets):
    records = json.loads(manifest.read_text())
    splits = {"calibration": [], "evaluation": []}
    seen = {}
    families = {}
    modes = set()
    for rec in records:
        group = rec["split"]
        family = rec["family"]
        if (
            not family
            or group not in splits
            or families.setdefault(family, group) != group
        ):
            raise ValueError(
                "Asset families must be disjoint between calibration and evaluation"
            )
        doc = json.loads((manifest.parent / rec["report"]).read_text())
        selection = doc["channel_selection"]
        modes.add(selection["regenerated_donor"])
        if len(modes) > 1:
            raise ValueError("Calibrate native and donor-enabled modes separately")
        digest = selection["geometry_sha256"]
        if digest in seen or rec["object"] in seen.values():
            raise ValueError(
                "Duplicate object or geometry in material calibration manifest"
            )
        seen[digest] = rec["object"]
        splits[group].append((rec["object"], doc["channel_risk"]))
    channels = fit_profile([e for _, e in splits["calibration"]], budgets)
    supported = {}
    calibration = [entry for _, entry in splits["calibration"]]
    for support in SUPPORT.values():
        subset = [
            e["by_support"][support]
            for e in calibration
            if support in e.get("by_support", {})
        ]
        if len(subset) >= 3:
            supported[support] = fit_profile(subset, budgets)
    evaluations = {}
    for obj, item in splits["evaluation"]:
        evaluations[obj] = {}
        for name in CHANNELS:
            limit = channels[name]["limit"]
            row = next((r for r in item[name] if r["limit"] == limit), None)
            evaluations[obj][name] = dict(
                coverage=row["accepted"] / max(1, row["total"]) if row else 0,
                mae=row["mae"] if row else None,
                curve=[
                    dict(
                        limit=r["limit"],
                        coverage=r["accepted"] / max(1, r["total"]),
                        mae=r["mae"],
                    )
                    for r in item[name]
                ],
            )
            if supported and "by_support" in item:
                count = 0
                error_sum = 0
                for support, data in item["by_support"].items():
                    threshold = supported.get(support, channels)[name]["limit"]
                    accepted = next(
                        (r for r in data[name] if r["limit"] == threshold), None
                    )
                    if accepted and accepted["accepted"]:
                        count += accepted["accepted"]
                        error_sum += accepted["mae"] * accepted["accepted"]
                evaluations[obj][name].update(
                    coverage=count / max(1, item[name][0]["total"]),
                    mae=error_sum / count if count else None,
                )
    # Resample objects as a unit. Adjacent surface texels are correlated.
    summaries = {}
    for name in CHANNELS:
        summaries[name] = {}
        for metric in ("coverage", "mae"):
            values = np.asarray(
                [
                    item[name][metric]
                    for item in evaluations.values()
                    if item[name][metric] is not None
                ],
                dtype=float,
            )
            interval = None
            if len(values) >= 2:
                rng = np.random.default_rng(1729)
                draws = rng.choice(values, (4096, len(values))).mean(axis=1)
                interval = np.quantile(draws, [0.025, 0.975]).tolist()
            summaries[name][metric] = dict(
                objects=len(values),
                mean=float(values.mean()) if len(values) else None,
                bootstrap_95=interval,
            )
    profile = dict(
        version=1,
        uses_donor=next(iter(modes)),
        channels=channels,
        by_support=supported,
        calibration_objects=[o for o, _ in splits["calibration"]],
        calibration_geometry=[
            k for k, v in seen.items() if v in dict(splits["calibration"])
        ],
        evaluation=evaluations,
        equal_object_summary=summaries,
    )
    out.write_text(json.dumps(profile, indent=2) + "\n")
    return profile


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("manifest", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--color-budget", type=float, required=True)
    parser.add_argument("--finish-budget", type=float, required=True)
    args = parser.parse_args()
    calibrate(args.manifest, args.output, (args.color_budget, args.finish_budget))

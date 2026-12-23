"""VIN intake and region-specific jobs for the existing Flint Capture service."""

import argparse
import json
import os
import re
import sys
from pathlib import Path
from urllib.parse import urlencode
from urllib.request import Request, urlopen

REGIONS = (
    "exterior",
    "exterior-closed",
    "exterior-open",
    "interior",
    "engine",
    "cargo",
    "wheels-suspension",
    "underbody",
    "details",
)
IMAGES = {".jpg", ".jpeg", ".png"}
VIDEOS = {".mp4", ".mov"}


def identity(vin, supplement=None, fetch=urlopen):
    vin = vin.strip().upper()
    if not re.fullmatch(r"[A-HJ-NPR-Z0-9]{17}", vin):
        raise ValueError("A VIN requires 17 characters excluding I, O and Q")
    url = f"https://vpic.nhtsa.dot.gov/api/vehicles/DecodeVinValues/{vin}?format=json"
    with fetch(url, timeout=20) as response:
        row = json.load(response)["Results"][0]
    if row.get("VIN") != vin or str(row.get("ErrorCode")) != "0":
        raise ValueError(row.get("ErrorText") or "Decoder did not verify this VIN")
    fields = {
        "make": "Make",
        "model": "Model",
        "year": "ModelYear",
        "manufacturer": "Manufacturer",
        "engine": "EngineModel",
        "body": "BodyClass",
        "trim": "Trim",
        "cab": "Trim2",
        "transmission": "TransmissionStyle",
        "speeds": "TransmissionSpeeds",
        "drivetrain": "DriveType",
        "wheelbaseInches": "WheelBaseShort",
        "liters": "DisplacementL",
        "cylinders": "EngineCylinders",
        "fuel": "FuelTypePrimary",
    }
    decoded = {k: row.get(v) or None for k, v in fields.items()}
    manifest = dict(
        schema="flint.vehicle/1",
        vin=vin,
        **decoded,
        generation=None,
        exterior=None,
        interior=None,
        dimensionsInches=None,
        equipmentReported=[],
        asset={"capture": None},
        sources={"decoder": url},
        confidence={"decoded": "NHTSA vPIC · configuration only"},
    )
    if supplement:
        if supplement.get("vin") != vin or any(
            str(supplement[k]).casefold() != str(decoded[k]).casefold()
            for k in ("make", "model", "year")
        ):
            raise ValueError("Reference identity mismatch")
        if not supplement.get("sources", {}).get("specification"):
            raise ValueError("Supplement must cite the manufacturer specification")
        manifest.update(supplement)
    manifest["sources"]["decoder"] = url
    manifest["decoded"] = decoded
    manifest["decoderNote"] = row.get("AdditionalErrorText")
    return manifest


def batches(folder):
    """Keep physically disconnected views apart. No inference from file order."""
    for name in REGIONS:
        path = folder / name
        if not path.is_dir() or path.is_symlink():
            continue
        files = sorted(p for p in path.iterdir() if p.is_file() and not p.is_symlink())
        photos = [p for p in files if p.suffix.lower() in IMAGES]
        if photos:
            if len(photos) > 240:
                raise ValueError("Divide long sequences into overlapping captures")
            yield name, "photos", photos
        for video in files:
            if video.suffix.lower() in VIDEOS:
                yield name, "video", [video]


def enqueue(client, project, vin, batch, source, license_name, reconstruct=False):
    region, kind, paths = batch
    if not re.fullmatch("[a-f0-9]{32}", project):
        raise ValueError("Expected a Flint Capture project ID")
    if not source.strip() or not license_name.strip():
        raise ValueError("Source and usage permission are required")
    base = f"/v1/projects/{project}"
    assets = []
    for p in paths:
        # Stream a file at a time to the platform's immutable asset store.
        with p.open("rb") as src:
            req = Request(
                client.url + base + "/assets?" + urlencode({"name": p.name}),
                data=src,
                headers={
                    "Authorization": "Bearer " + client.key,
                    "Content-Type": "application/octet-stream",
                    "Content-Length": str(os.fstat(src.fileno()).st_size),
                },
            )
            with urlopen(req, timeout=900) as response:
                assets.append(json.load(response)["id"])
    capture = client.request(
        base + "/captures",
        {
            "kind": "automotive",
            "assets": assets,
            "source": source,
            "license": license_name,
            "metadata": {"vin": vin, "region": region, "provenance": "Observed"},
        },
    )["id"]
    op = "video-frames" if kind == "video" else "analysis"
    jobs = [client.request(base + "/" + op, {"capture": capture})["id"]]
    if reconstruct and kind == "photos" and len(paths) >= 3:
        jobs.append(
            client.request(
                base + "/reconstructions", {"capture": capture, "profile": "standard"}
            )["id"]
        )
    return {"region": region, "kind": kind, "capture": capture, "jobs": jobs}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("vin")
    parser.add_argument("--supplement", type=Path)
    parser.add_argument("--capture", type=Path)
    parser.add_argument("--review-cache", type=Path)
    parser.add_argument("--submit-to", metavar="PROJECT_ID")
    parser.add_argument("--source", default="")
    parser.add_argument("--license", default="")
    parser.add_argument("--reconstruct", action="store_true")
    args = parser.parse_args()
    manifest = identity(
        args.vin, json.loads(args.supplement.read_text()) if args.supplement else None
    )
    if args.capture:
        queue = list(batches(args.capture))
        if not queue:
            parser.error("No supported media in named capture regions")
        manifest["intake"] = [
            {"region": n, "kind": k, "count": len(paths)} for n, k, paths in queue
        ]
        regions = {n for n, _, _ in queue}
        if "exterior" in regions:
            regions.add("exterior-closed")
        manifest["missingGroups"] = sorted(set(REGIONS[1:]) - regions)
        if args.review_cache:
            if args.review_cache.resolve().is_relative_to(args.capture.resolve()):
                parser.error("Use a cache outside the original capture")
            from intake import review

            manifest["quality"] = review(queue, args.review_cache)
        if args.submit_to:
            sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "platform"))
            from client import Flint

            client = Flint(
                os.environ["FLINT_URL"],
                Path(os.environ["FLINT_KEY_FILE"]).read_text().strip(),
            )
            manifest["submitted"] = [
                enqueue(
                    client,
                    args.submit_to,
                    manifest["vin"],
                    b,
                    args.source,
                    args.license,
                    args.reconstruct,
                )
                for b in queue
            ]
    elif args.submit_to:
        parser.error("--submit-to requires --capture")
    print(json.dumps(manifest, indent=2))


if __name__ == "__main__":
    main()

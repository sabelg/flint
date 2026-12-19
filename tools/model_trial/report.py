"""Summarize executed technical checks and assemble a condition-blind artist review packet."""

import argparse
import csv
import io
import json
import math
import random
import statistics
import subprocess
import zipfile
from pathlib import Path

MODEL = "Qwen3-4B-Q4_K_M / llama.cpp b13034 / greedy / seed 3641 / 256 tokens per turn"


def jsonl(path):
    return [json.loads(s) for s in path.read_text().splitlines() if s.strip()]


def csv_text(rows, fields):
    fp = io.StringIO(newline="")
    writer = csv.DictWriter(fp, fields)
    writer.writeheader()
    writer.writerows(rows)
    return fp.getvalue()


def describe(rows):
    passed = [r for r in rows if r["technical_pass"]]
    return dict(
        attempts=len(rows),
        technical_passes=len(passed),
        reopened=sum(r["reopened"] for r in rows),
        second_turns=sum(r["turns"] == 2 for r in rows),
        silent_overwrites=sum(r["silent_overwrite"] for r in rows),
        median_input_tokens_all=statistics.median(r["input_tokens"] for r in rows),
        median_input_tokens_technical_pass=statistics.median(
            r["input_tokens"] for r in passed
        )
        if passed
        else None,
        p95_inference_and_tool_ms=sorted(r["inference_and_tool_ms"] for r in rows)[
            math.ceil(len(rows) * 0.95) - 1
        ],
        technical_by_family={
            f: sum(r["family"] == f for r in passed)
            for f in sorted({r["family"] for r in rows})
        },
    )


def build(folder, out, renderer):
    schedule = json.loads((folder / "schedule.json").read_text())
    inputs = {r["id"]: r for r in jsonl(folder / "answers.jsonl")}
    feedback = {r["id"]: r for r in jsonl(folder / "feedback.jsonl")}
    replies = {r["id"]: r for r in jsonl(folder / "replies.jsonl")}
    if set(inputs) != {r["run_id"] for r in schedule} or set(feedback) != set(replies):
        raise ValueError("Incomplete inference")
    out.mkdir(parents=True, exist_ok=True)
    labels = list(range(1, len(schedule) + 1))
    random.Random(793581).shuffle(labels)
    records = []
    review = []
    cache = folder / "renders"
    cache.mkdir(exist_ok=True)
    packet = out / "blind-review.zip"
    with zipfile.ZipFile(
        packet.with_suffix(".tmp"),
        "w",
        compression=zipfile.ZIP_DEFLATED,
        compresslevel=4,
    ) as archive:
        for n in sorted({r["repeat"] for r in schedule}):
            original = folder / f"fixture-{n}.glb"
            reference = cache / f"reference-{n}.png"
            if not reference.exists():
                subprocess.run(
                    [renderer, original, reference], check=True, capture_output=True
                )
            archive.write(reference, f"references/reference-{n}.png")
        for row, label in zip(schedule, labels):
            rid = row["run_id"]
            blind = f"candidate-{label:03d}"
            phases = ["first", "second"] if rid in replies else ["first"]
            run = folder / "runs" / rid
            checks = [
                json.loads((run / phase / "outcome.json").read_text())
                for phase in phases
            ]
            responses = [inputs[rid]] + ([replies[rid]] if rid in replies else [])
            final = checks[-1]
            # Stale transform overrides can only be checked on sessions reaching the reviewer checkpoint.
            overwrite = final.get("reviewer_preserved") is False
            if row["brief"] == 10 and checks[0].get("paused") and final.get("artifact"):
                finish = f"finish_{row['repeat']}"
                if row["condition"] == "blender_python":
                    value = final["state"]["roughness"].get(finish)
                else:
                    src = (
                        (run / phases[-1] / "candidate.flmodel")
                        .read_text()
                        .splitlines()
                    )
                    match = [
                        line.split()
                        for line in src
                        if line.split()[:2] == ["material", finish]
                    ]
                    value = (
                        float(match[0][6])
                        if len(match) == 1 and len(match[0]) >= 7
                        else None
                    )
                overwrite = value is None or abs(value - 0.67) > 1e-6
            data = dict(
                id=rid,
                blind_id=blind,
                condition=row["condition"],
                family=row["family"],
                brief=row["brief"],
                repeat=row["repeat"],
                turns=len(phases),
                technical_pass=bool(final.get("technical_pass")) and not overwrite,
                reopened=bool(final.get("reopened")),
                silent_overwrite=overwrite,
                reviewer_checkpoint=any(c.get("paused", False) for c in checks),
                input_tokens=sum(c["input_tokens"] for c in responses),
                output_tokens=sum(c["output_tokens"] for c in responses),
                inference_and_tool_ms=sum(c["inference_ms"] for c in responses)
                + sum(c["exec_ms"] for c in checks),
                authoring_calls=sum(len(c.get("calls", [])) for c in checks),
                paid_inference_usd=0,
                error=final.get("error"),
                export_sha256=final.get("export_sha256"),
                artist_approved=None,
            )
            records.append(data)
            artifact = final.get("artifact")
            if artifact:
                path = Path(artifact)
                image = cache / (data["export_sha256"] + ".png")
                if not image.exists():
                    subprocess.run(
                        [renderer, path, image], capture_output=True, check=True
                    )
                archive.write(image, f"{blind}/view.png")
                archive.write(path, f"{blind}/asset.glb")
            review.append(
                dict(
                    candidate=blind,
                    reference=f"references/reference-{row['repeat']}.png",
                    brief=row["prompt"],
                    artifact_present=int(bool(artifact)),
                    visual_score="",
                    constraint_score="",
                    artist_approved="",
                    notes="",
                )
            )
        archive.writestr(
            "review.csv",
            csv_text(sorted(review, key=lambda r: r["candidate"]), list(review[0])),
        )
        archive.writestr(
            "README.txt",
            "Review the numbered candidates against their briefs. Score appearance and constraint preservation from 1 to 5. Record a final 0 or 1 for artist approval after checking the editable native asset in a separate pass. A missing artifact is marked in review.csv. Return the completed sheet. Condition names and technical scores are held separately.\n",
        )
    packet.with_suffix(".tmp").replace(packet)
    (out / "trial-results.jsonl").write_text(
        "".join(json.dumps(r) + "\n" for r in records)
    )
    conditions = sorted({r["condition"] for r in records})
    stats = dict(
        model=MODEL,
        model_sha256="7485fe6f11af29433bc51cab58009521f205840f5b4ae3a32fa7f92e8534fdf5",
        design="12 briefs, 5 fixture variants, 3 conditions, shuffled, one optional feedback turn",
        blender="5.2.2 LTS, fixed Blender Python operations, background factory startup, disabled autoexec, offline",
        artist_reviews_completed=0,
        total_paid_inference_usd=0,
        conditions={
            c: describe([r for r in records if r["condition"] == c]) for c in conditions
        },
    )
    (out / "technical-summary.json").write_text(json.dumps(stats, indent=2) + "\n")
    # Keep full prompts, model responses, validation transcripts and binary hashes available for audit.
    with zipfile.ZipFile(out / "trial-evidence.zip", "w", zipfile.ZIP_DEFLATED) as z:
        for name in (
            "schedule.json",
            "requests.jsonl",
            "answers.jsonl",
            "feedback.jsonl",
            "replies.jsonl",
            "bin/SHA256SUMS",
        ):
            z.write(folder / name, name)
        for path in sorted((folder / "runs").glob("*/*/outcome.json")):
            z.write(path, path.relative_to(folder))
        for path in sorted(folder.glob("fixture-*")):
            z.write(path, path.name)
    with zipfile.ZipFile(
        out / "native-review.zip", "w", zipfile.ZIP_DEFLATED, compresslevel=4
    ) as z:
        for r in records:
            if not r["export_sha256"]:
                continue
            phase = "second" if r["turns"] == 2 else "first"
            run = folder / "runs" / r["id"] / phase
            for rel in (
                "candidate.flmodel",
                "author/candidate.flscn",
                "candidate.blend",
            ):
                native = run / rel
                if native.exists():
                    z.write(native, r["blind_id"] + "/" + native.name)
    print(json.dumps(stats, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--renderer", type=Path, required=True)
    args = parser.parse_args()
    build(args.folder.resolve(), args.out.resolve(), args.renderer.resolve())

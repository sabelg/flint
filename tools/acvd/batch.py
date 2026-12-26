"""Run the upstream surface cleanup and format writers over an asset directory."""
from argparse import Namespace
from pathlib import Path
import json
import shutil
import tempfile


def execute(args, run):
    src, dest = args.source.resolve(strict=True), args.out.resolve()
    if not src.is_dir() or dest.exists():
        raise ValueError("batch needs a source directory and a new output directory")
    if src in dest.parents:
        raise ValueError("choose an output directory outside the input tree")
    inputs = sorted(
        p
        for p in src.rglob("*")
        if p.is_file() and p.suffix.lower() in {".obj", ".off", ".ply", ".stl", ".vtk", ".wrl"}
    )
    if not inputs:
        raise ValueError("no supported surface files found")
    outputs = [p.relative_to(src).with_suffix("." + args.format) for p in inputs]
    if len(set(outputs)) != len(outputs):
        raise ValueError("two inputs map to the same output filename")
    dest.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=dest.parent) as tmp:
        bundle = Path(tmp) / "bundle"
        bundle.mkdir()
        for path, output in zip(inputs, outputs):
            with tempfile.TemporaryDirectory(dir=tmp) as work:
                work = Path(work)
                source = work / ("source" + path.suffix.lower())
                shutil.copyfile(path, source)

                def invoke(tool, *arguments):
                    code = run(
                        Namespace(workdir=work, display=False, tool=tool, arguments=list(arguments))
                    )
                    if code:
                        raise ValueError(f"{tool} failed on {path} (exit {code})")

                if args.clean:
                    invoke("CleanMesh", source.name, "clean.ply", "-d", "0")
                    source = work / "clean.ply"
                invoke("mesh2" + args.format, source.name)
                converted = work / ("mesh." + args.format)
                if not converted.is_file() or not converted.stat().st_size:
                    raise ValueError(f"empty conversion for {path}")
                (bundle / output).parent.mkdir(parents=True, exist_ok=True)
                converted.rename(bundle / output)
        bundle.rename(dest)
    print(json.dumps(dict(ok=True, files=len(inputs), output=str(dest))))
    return 0

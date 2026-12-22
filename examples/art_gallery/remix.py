"""Package the editable source of one gallery sketch alongside its export."""
import argparse
from pathlib import Path
import shlex
import sys
from zipfile import ZipFile, ZIP_DEFLATED


ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "tools"))
from sketch_sources import local_sources
from remix_runtime import DECODER, GALLERY, runtime_files


def package(output, entry, extra):
    source = (ROOT / entry).resolve()
    entry = source.relative_to(ROOT)
    if source.name == "main.mojo":
        files = sorted(source.parent.rglob("*"))
    else:
        files = set(local_sources(source))
        behavior = source.with_suffix(".behavior.mojo")
        if behavior.is_file():
            files.update(local_sources(behavior))
        ui = source.with_suffix(".web.html")
        if ui.is_file():
            files.add(ui)
        files = sorted(files)
    if entry.parent.name == "hilux_2005":
        files.append(ROOT / "examples/sketches/learn/work_light/workshop.hdr")
    if entry.parent.name == "maroon_glade":
        assets = ROOT / "examples/art_gallery/deepsong-assets"
        files.extend(sorted((assets/"footsteps").glob("*")))
        files.extend(assets/name for name in ("Aspen_Gold.glb", "Fir_Subalpine.glb", "Grass_Tuft.glb",
                                              "Boulder_Granite.glb", "CREDITS.txt", "Base.glb", "motion.glb"))
    command = shlex.join(["bash", "tools/flint.sh", "sketch", str(entry), "--web", "--release",
                          "--out", f"build/web/{output.stem}.html", *extra])
    if entry.parent.name == "sunset_farm":
        files.append(ROOT / "tools/import_farm_property.py")
        command = "bash examples/sketches/sunset_farm/build.sh"
    modules = runtime_files(entry.parent.name)
    launch = ""
    if modules:
        files.extend(GALLERY / name for name in [*modules, 'remix_runtime.py'])
        files.extend(ROOT / name for name in DECODER)
        command += "\n    python3 examples/art_gallery/remix_runtime.py " + entry.parent.name + " build/web"
        launch = ("\nServe the rebuilt gallery from the repository root:"
                  "\n\n    python3 -m http.server 8000 --directory build/web\n"
                  f"\nOpen http://localhost:8000/{output.stem}.html in your browser.\n")
    with ZipFile(output, "w", ZIP_DEFLATED) as archive:
        for file in dict.fromkeys(files):
            if file.is_file() and "__pycache__" not in file.parts and file.suffix != ".pyc":
                archive.write(file, file.relative_to(ROOT))
        archive.writestr("REMIX.txt", f"""Remix {entry.parent.name if source.name == 'main.mojo' else source.stem}

Use a Flint v5 checkout from https://github.com/sabelg/flint and install its toolchain with pixi install.
Extract the source files from this archive into the checkout, preserving their paths.
From the repository root run

    {command.strip()}
{launch}
Edit {entry} and run the command again. The CLI prints the path to the playable HTML.
""")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("entry", type=Path)
    args, extra = parser.parse_known_args()
    package(args.output, args.entry, extra)

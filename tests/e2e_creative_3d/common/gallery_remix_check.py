"""Extract gallery remix kits and exercise their published build instructions."""
import argparse
import contextlib
from functools import partial
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from threading import Thread
from pathlib import Path
import shlex
import subprocess
import sys
import tempfile
from zipfile import ZipFile

ROOT = Path(__file__).resolve().parents[3]
PACKAGER = ROOT / "examples/art_gallery/remix.py"


def extract(directory, name, entry):
    archive = directory / (name + ".zip")
    subprocess.run([sys.executable, PACKAGER, archive, entry], cwd=ROOT, check=True)
    with ZipFile(archive) as files:
        files.extractall(directory)
    instructions = (directory / "REMIX.txt").read_text()
    return shlex.split(next(line for line in instructions.splitlines() if line.startswith("    bash ")))


def studio_check(directory, build, browser):
    workspace=directory/'studio'
    workspace.mkdir()
    command=extract(workspace,'asset-studio','examples/sketches/learn/asset_studio/main.mojo')
    stage=next(line for line in (workspace/'REMIX.txt').read_text().splitlines()
               if line.startswith('    python3 examples/art_gallery/remix_runtime.py'))
    subprocess.run(shlex.split(stage),cwd=workspace,check=True)
    web=workspace/'build/web'
    for name in ('asset-studio','asset-shelf','shelf-preview-worker','glb-reader'):
        assert (web/'scan'/f'{name}.mjs').is_file(),name
    if not build:return
    command[1]=str(ROOT/command[1]);subprocess.run(command,cwd=workspace,check=True)
    if not browser:return
    from gallery_creator_check import cube, click, open_page, wait, chrome
    fixture=workspace/'Measured cube.glb';cube(fixture)
    with ThreadingHTTPServer(('127.0.0.1',0),partial(SimpleHTTPRequestHandler,directory=web)) as server:
        Thread(target=server.serve_forever,daemon=True).start()
        with contextlib.chdir(workspace),chrome(browser) as api:
            open_page(api,f'http://127.0.0.1:{server.server_port}/asset-studio.html')
            wait(api,"!document.querySelector('#asset-studio .add').disabled");click(api,'#asset-studio .add')
            wait(api,"document.querySelector('.flint-library input')")
            root=api.call('DOM.getDocument')['root']['nodeId']
            node=api.call('DOM.querySelector',nodeId=root,selector='.flint-library input')['nodeId']
            api.call('DOM.setFileInputFiles',nodeId=node,files=[str(fixture)])
            wait(api,"document.querySelector('.flint-library .asset')");click(api,'.flint-library .asset')
            wait(api,"document.querySelector('#asset-studio output').textContent==='40 × 40 × 40 cm'")
        server.shutdown()


def check(build,browser):
    with tempfile.TemporaryDirectory() as tmp:
        directory = Path(tmp)
        # Use only the engine from this checkout. All sketch files are extracted.
        for name, entry in [
            ("miniature-car", "examples/sketches/learn/miniature_car.mojo"),
            ("bellkeepers-coast", "examples/sketches/bellkeepers_coast/main.mojo"),
        ]:
            workspace = directory / name
            workspace.mkdir()
            command = extract(workspace, name, entry)
            if name == "miniature-car":
                assert (workspace / Path(entry).with_name("paint.mojo")).is_file(), "Missing imported palette"
                assert not (workspace / Path(entry).with_name("school.mojo")).exists()
            output = workspace / "build" / "web" / (name + ".html")
            assert "--out" in command and workspace / command[command.index("--out")+1] == output, command
            if build:
                command[1] = str(ROOT / command[1])
                subprocess.run(command, cwd=workspace, check=True)
                assert output.is_file()
                if name == "bellkeepers-coast":
                    subprocess.run(["node", "examples/sketches/bellkeepers_coast/test_motion.mjs"], cwd=workspace, check=True)
        studio_check(directory,build,browser)
        farm = directory / "farm"
        farm.mkdir()
        extract(farm, "sunset-farm", "examples/sketches/sunset_farm/main.mojo")
        importer = farm / "tools/import_farm_property.py"
        assert importer.is_file(), "The documented Hartwell property remix needs the importer"
        if build:
            subprocess.run([sys.executable, importer, "examples/sketches/sunset_farm/properties/hartwell/property.json",
                            "build/properties/hartwell"], cwd=farm, check=True)
            assert (farm / "build/properties/hartwell/survey.json").is_file()
        print("Gallery remixes include local imports, the farm property importer, and the documented game output paths.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--build", action="store_true", help="Compile both extracted projects and run the Coast movement test.")
    parser.add_argument("--browser",help="Also place an asset in the rebuilt studio with this Chrome executable.")
    args=parser.parse_args();check(args.build,args.browser)

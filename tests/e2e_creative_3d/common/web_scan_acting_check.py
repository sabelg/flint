"""Verify an exported viewer plays the gallery scanner's textured, auto-rigged GLB."""
import argparse
import base64
import json
import os
from pathlib import Path
import subprocess
import tempfile
import time

from web_runtime_check import chrome


def check(page, browser):
    with chrome(browser) as api:
        api.call("Page.enable")
        api.call("Emulation.setEmulatedMedia", features=[
            {"name": "prefers-reduced-motion", "value": "no-preference"}
        ])
        api.call("Page.navigate", url=page.resolve().as_uri())
        deadline = time.monotonic() + 30
        while not api.evaluate("Boolean(window.flintViewer)"):
            error = api.evaluate('document.querySelector("#error")?.textContent')
            assert not error, error
            assert time.monotonic() < deadline, "Exported viewer did not start"
            time.sleep(.1)

        atlas = api.evaluate("""(() => {
          const canvas = document.createElement('canvas');
          canvas.width = canvas.height = 4;
          const ctx = canvas.getContext('2d');
          ctx.fillStyle = '#3c6e5a';
          ctx.fillRect(0, 0, 4, 4);
          return canvas.toDataURL('image/jpeg').split(',')[1];
        })()""")
        fixture = Path(__file__).with_name("scanner_figure_fixture.mjs")
        glb = subprocess.run(
            ["node", str(fixture)], input=base64.b64decode(atlas),
            stdout=subprocess.PIPE, check=True,
        ).stdout
        encoded = base64.b64encode(glb).decode("ascii")
        # Sample the swept area of the left forearm and a control in the torso.
        rays = [[.19 + .036*x, .75 + .035*y, 3, 0, 0, -1] for y in range(16) for x in range(11)]
        rays.append([0, 1.04, 3, 0, 0, -1])
        clips, before = api.evaluate(f"""(async () => {{
          const bytes = Uint8Array.from(atob('{encoded}'), c => c.charCodeAt(0));
          const file = new File([bytes], 'scanner-acting.glb', {{type:'model/gltf-binary'}});
          const actor = await flintViewer.loadModel(file, {{name:'Scanner figure'}});
          window.sampleActor = async () => Array.from(
            (await flintViewer.raycastMeshBatch(actor.handles[0], {json.dumps(rays)})).distances
          );
          window.playActing = () => actor.play('Acting', {{loop:false}});
          await new Promise(done => requestAnimationFrame(() => requestAnimationFrame(done)));
          return [actor.clips, await sampleActor()];
        }})()""")
        assert clips == ["Acting"] and before[-1] > 0, (clips, before[-1])
        api.evaluate("playActing()")
        deadline = time.monotonic() + 20
        while time.monotonic() < deadline:
            after = api.evaluate("sampleActor()")
            lost = sum(a >= 0 and b < 0 for a, b in zip(before[:-1], after[:-1]))
            gained = sum(a < 0 and b >= 0 for a, b in zip(before[:-1], after[:-1]))
            if lost >= 3 and gained >= 3 and abs(after[-1] - before[-1]) < .01:
                print(f"PASS scanner Acting clip moved the arm ({lost} rays left, {gained} entered) with a stable torso")
                return
            time.sleep(.08)
        raise AssertionError(f"Arm or torso did not reach the expected pose: {lost=}, {gained=}, torso={before[-1], after[-1]}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("page", type=Path)
    parser.add_argument("--browser", default="/usr/bin/google-chrome")
    args = parser.parse_args()
    page = args.page.resolve()
    with tempfile.TemporaryDirectory() as profile:
        os.chdir(profile)
        check(page, args.browser)

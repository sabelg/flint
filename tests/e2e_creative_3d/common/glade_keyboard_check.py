"""Check jump edges and focus using the Glade's exported browser game."""
import argparse
import os
from pathlib import Path
import tempfile

from web_runtime_check import chrome


def check(browser, page):
    with chrome(browser) as api:
        api.call("Page.enable")
        api.call("Page.navigate", url=page)
        # Keep the 20-second CDP deadline per interaction. Page startup and
        # two complete jump animations can together exceed one round trip.
        helpers = """
            const frame = () => new Promise(requestAnimationFrame);
            const until = async condition => {
              const end = performance.now() + 8000;
              while (!condition()) {
                if (performance.now() > end) throw Error('Timed out: '+condition);
                await frame();
              }
            };
            await until(() => document.querySelector('#glade')?.dataset.ready === 'yes');
            const ui = document.querySelector('#glade'), canvas = document.querySelector('canvas');
            function key(type, repeat=false) {
              document.activeElement.dispatchEvent(new KeyboardEvent(type, {
                code:'Space', key:' ', bubbles:true, cancelable:true, repeat
              }));
            }
            async function seesJump() {
              for (let i=0; i<8; i++) {
                await frame();
                if (ui.dataset.pose === 'jump') return true;
              }
              return false;
            }
        """

        def exercise(actions):
            api.evaluate("(async () => {" + helpers + actions + "})()")

        exercise("""
            canvas.focus();
            key('keydown'); key('keyup');
            if (!await seesJump()) throw Error('Jump tap was lost between two render frames');
            await until(() => ui.dataset.pose === 'idle');
        """)
        exercise("""
            // OS key repeat while the key remains down must not retrigger a landed jump.
            key('keydown');
            if (!await seesJump()) throw Error('Held Space did not start a jump');
            await until(() => ui.dataset.pose === 'idle');
            key('keydown', true);
            if (await seesJump()) throw Error('Held Space retriggered a jump');
            key('keyup');
        """)
        exercise("""
            ui.querySelector('.add').focus();
            key('keydown'); key('keyup');
            if (await seesJump()) throw Error('A focused form control triggered a jump');
        """)
    print("Passed quick Space tap, held Space and focused form control in Maroon's Glade.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("page")
    parser.add_argument("--browser", default="/usr/bin/google-chrome")
    args = parser.parse_args()
    page = args.page if "://" in args.page else Path(args.page).resolve().as_uri()
    with tempfile.TemporaryDirectory() as profile:
        os.chdir(profile)
        check(args.browser, page)

"""Exercise mining, replacing a voxel, Workbench crafting and solo save recovery.

Pass a served gallery URL and a Chrome executable. The test gets an isolated
profile. It uses the game's pose restoration bridge to revisit specific shards.
"""
import os
from pathlib import Path
import sys
import tempfile
import time

from web_runtime_check import chrome


def ready(api):
    for _ in range(150):
        if api.evaluate('document.querySelector("#crossing")?.dataset.ready === "yes"'):
            return
        time.sleep(.1)
    raise AssertionError(api.evaluate('document.querySelector("#error")?.textContent'))


def look(api, point, feet=None):
    if feet:
        api.evaluate(f'{feet}.forEach((v,i)=>game.control(30+i,v))')
    api.evaluate(f'''(()=>{{
        const [x,y,z]=[0,1,2].map(game.read);
        const [a,b,c]={point};
        game.control(3,Math.atan2(a-x,c-z));
        game.control(4,Math.atan2(b-y-1.52,Math.hypot(a-x,c-z)));
    }})()''')
    api.evaluate('new Promise(resolve=>requestAnimationFrame(()=>requestAnimationFrame(resolve)))')


def run(url,browser):
    with tempfile.TemporaryDirectory() as profile:
        before = Path.cwd()
        os.chdir(profile)
        try:
            with chrome(browser) as api:
                api.call("Page.enable")
                api.call("Page.addScriptToEvaluateOnNewDocument", source="""
                    let saved;
                    Object.defineProperty(window,'flintPresentation',{
                        get(){return saved},set(p){const mount=p.mount;p.mount=api=>{
                            window.game=api;return mount(api)
                        };saved=p}
                    });""")
                api.call("Page.navigate",url=url)
                ready(api)
                def use(action):
                    api.evaluate(f'document.querySelector("[data-act=\'{action}\']").click()')
                for x in range(23,27):
                    look(api,[x+.5,14.68,30.5],[x+.5,14.01,28.5])
                    use(1)
                assert api.evaluate("game.read(1003)") == 4
                look(api,[26.5,13.99,29.5],[23.5,14.001,29.5])
                use(2)
                assert api.evaluate("game.read(1003)") == 3
                look(api,[26.5,14.5,29.5])
                use(1)
                look(api,[21.5,11.97,19.5],[21.5,12.01,17.5])
                use(3)
                assert api.evaluate("game.read(19)") == 50389
                look(api,[21.5,12.65,19.5])
                use(4)
                assert api.evaluate("game.read(1031)") == 4
                api.call("Page.reload")
                ready(api)
                assert api.evaluate("[game.read(1031),game.read(19)]") == [4,50389]
                assert not api.evaluate('document.querySelector("#error").textContent')
        finally:
            os.chdir(before)


if __name__ == "__main__":
    run(sys.argv[1],sys.argv[2])

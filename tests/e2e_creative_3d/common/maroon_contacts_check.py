"""Play the exported glade through its input bridge and verify visible scene contacts."""
import argparse
import os
from pathlib import Path
import tempfile

from web_runtime_check import chrome


def play(api, url):
    api.call("Page.enable")
    # Observe the actual guest and UI on their normal frame clock. Driving the
    # same axes as the touch stick makes the route independent of host frame rate.
    api.call("Page.addScriptToEvaluateOnNewDocument", source="""
      Object.defineProperty(window, 'flintPresentation', {
        get() { return this.gladePresentation },
        set(p) {
          this.gladePresentation=p;
          const mount=p.mount;
          p.mount=args=>{
            window.input=args.control; window.read=args.read; window.scene=args.scene;
            const ui=mount(args), update=ui.update;
            ui.update=t=>{ window.drive?.(); return update(t) };
            return ui;
          };
        }
      });
      window.until=async condition=>{
        const start=performance.now();
        while(!condition()){
          if(performance.now()-start>14000)throw Error('Timed out '+condition);
          await new Promise(requestAnimationFrame);
        }
      };
      window.walkTo=async (x,z)=>{
        window.drive=()=>{const dx=x-read(0),dz=z-read(2),d=Math.max(.25,Math.hypot(dx,dz));
                          input(0,dx/d);input(1,dz/d)};
        await until(()=>Math.hypot(x-read(0),z-read(2))<.06);
        window.drive=null;input(0,0);input(1,0);
      };
    """)
    api.call("Page.navigate", url=url)
    run = api.evaluate
    run("until(()=>window.read && read(7)===1)")
    # Smash the spawn boulder, let the chunks sleep, then walk into one.
    run("input(4,1);until(()=>read(27)===1 && read(103)===0 && read(105)===0 && read(106)===0 && read(107)===0)")
    run("window.startX=read(102);window.startZ=read(104);"
        "walkTo(startX+startX/Math.hypot(startX,startZ),startZ+startZ/Math.hypot(startX,startZ))")
    assert run("Math.hypot(read(102)-startX,read(104)-startZ)>.3"), "rendered rubble stayed in place"
    # Aim at the aspen at (9.9,7) and hit it above the ground.
    run("input(5,1);until(()=>read(27)===0)")
    run("walkTo(0,0)")
    run("input(3,1);until(()=>read(25)===0)")
    run("walkTo(9.9,0)")
    run("walkTo(9.9,2.5)")
    run("input(3,1);until(()=>read(28)===1)")
    run("until(()=>read(27)===1)")
    assert run("read(55)>.3 && Math.abs(read(56)-7)<1.3"), "throw missed the trunk"
    # Stop against the trunk, skirt it, then pass behind it.
    run("window.drive=()=>{input(0,(9.9-read(0))*2);input(1,7-read(2))};"
        "until(()=>read(2)>6.0 && read(5)===0);window.drive=null;input(0,0)")
    assert run("read(2)<6.6"), "walker passed through trunk"
    run("input(1,0);walkTo(8.5,6.1)")
    run("walkTo(8.5,9.3)")
    run("walkTo(9.9,9.3);until(()=>scene.group('Glade tree 21').opacity<.15)")
    run("walkTo(6.8,9.3);until(()=>scene.group('Glade tree 21').opacity>.98)")
    assert run("!document.querySelector('#error').textContent")
    print("Passed rubble kick, airborne trunk impact, blocked walk and camera clearance")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("page", help="Exported HTML path or gallery URL")
    parser.add_argument("--browser", default="/usr/bin/google-chrome")
    args = parser.parse_args()
    url = args.page if "://" in args.page else Path(args.page).resolve().as_uri()
    with tempfile.TemporaryDirectory() as profile:
        os.chdir(profile)
        with chrome(args.browser) as api:
            play(api, url)

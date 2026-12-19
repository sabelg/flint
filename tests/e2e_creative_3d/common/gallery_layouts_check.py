"""Verify portable Glade layouts in clean browser profiles and the farm comparison tool."""
import argparse
import os
from pathlib import Path
import tempfile
from urllib.parse import urljoin
from web_runtime_check import chrome
from gallery_phone_check import wait

ROOT=Path(__file__).resolve().parents[3]

def open_page(api,url):
    api.call("Page.enable")
    api.call("Emulation.setDeviceMetricsOverride",width=412,height=740,deviceScaleFactor=1,mobile=True)
    api.call("Page.navigate",url=url)
    wait(api,"Boolean(window.flintViewer)")

def click(api,selector):
    api.evaluate("document.querySelector("+repr(selector)+").click()")

def sharing(api,url):
    open_page(api,url)
    model=ROOT/"examples/sketches/learn/first_prop/prop.glb"
    selector=api.call("DOM.querySelector",nodeId=api.call("DOM.getDocument")["root"]["nodeId"],selector=".file")["nodeId"]
    for kind in (1,0,2):
        api.call("DOM.setFileInputFiles",nodeId=selector,files=[str(model)])
        wait(api,"document.querySelector('.model-status').textContent==='prop.glb'")
        api.evaluate(f"const f=document.querySelector('.preset');f.value='{kind}';f.onchange()".replace("const f=","var f="))
        if kind!=2:click(api,'.retain')
    assert api.evaluate("document.querySelector('.scene-items').options.length===3")
    click(api,'.remix')
    api.evaluate("var b=document.querySelector('#quest-bell');b.value='right'")
    click(api,'.share')
    wait(api,"!document.querySelector('.share-url').hidden")
    url=api.evaluate("document.querySelector('.share-url').value")
    assert "shared=" in url and "#key=" in url
    return url

def receiver(api,url):
    open_page(api,url)
    wait(api,"document.querySelector('.scene-items').options.length===3")
    assert api.evaluate("document.querySelector('.preset').value==='2'")
    click(api,'.remix')
    click(api,'.save-game')
    wait(api,"document.querySelector('#quest-editor output').textContent.includes('Saved this playthrough')")
    click(api,'.close');click(api,'.delete-slot')
    assert api.evaluate("document.querySelector('.scene-items').options.length===2")
    click(api,'.remix');click(api,'.load-game')
    wait(api,"!document.querySelector('#quest-editor').open && document.querySelector('.scene-items').options.length===3")
    click(api,'.edit-slot')
    wait(api,"document.querySelector('.preset').value==='0'")
    assert not api.evaluate("document.querySelector('#error').textContent")

def farm(api,url):
    open_page(api,url)
    click(api,'#edit')
    api.evaluate("document.querySelector('#plan-panel').open=true")
    wait(api,"document.querySelector('#farm-ui').classList.contains('planning')")
    api.evaluate("""window.locatePlan=(tool,u,v)=>{document.querySelector('#plan-tool').value=tool;
    const c=document.querySelector('#locator'),r=c.getBoundingClientRect();
    c.dispatchEvent(new MouseEvent('click',{clientX:r.left+r.width*u,clientY:r.top+r.height*v,bubbles:true}))};
    locatePlan('gate',.3,.3);locatePlan('tank',.3,.6);locatePlan('fence',.3,.3);locatePlan('fence',.3,.6);locatePlan('route',.3,.3);locatePlan('route',.32,.6)""")
    a=api.evaluate("document.querySelector('#plan-summary').textContent")
    assert "A · fence 0.0" not in a and "B · fence 0.0" in a,a
    api.evaluate("var slot=document.querySelector('#plan-slot');slot.value='B';slot.onchange();locatePlan('fence',.2,.2);locatePlan('fence',.8,.8)")
    b=api.evaluate("document.querySelector('#plan-summary').textContent")
    assert "B · fence 0.0" not in b,b
    api.call("Page.reload");wait(api,"Boolean(document.querySelector('#plan-slot')?.onchange)")
    click(api,'#edit');api.evaluate("document.querySelector('#plan-panel').open=true");wait(api,"document.querySelector('#plan-summary').textContent==="+repr(b))

def main(base,browser):
    prev=Path.cwd()
    try:
        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp:
            os.chdir(tmp)
            with chrome(browser) as api: link=sharing(api,urljoin(base,'maroon-glade.html'))
        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp:
            os.chdir(tmp)
            with chrome(browser) as api:
                receiver(api,link)
                farm(api,urljoin(base,'sunset-farm.html'))
    finally:os.chdir(prev)
    print("Shared two placed models and a breakable counterweight into a clean profile, restored adventure, switched active props, and persisted measured farm layouts A/B.")

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("base");p.add_argument("--browser",default="/usr/bin/google-chrome");a=p.parse_args()
    main(a.base.rstrip('/')+'/',a.browser)

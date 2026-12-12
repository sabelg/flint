"""Transfer both farm plans through the actual file controls into an empty profile."""
import argparse
import contextlib
import json
from pathlib import Path
import tempfile

from gallery_layouts_check import chrome, click, farm, open_page, wait


def export_document(api):
    return json.loads(api.evaluate("""(async()=>{
        let data;const original=HTMLAnchorElement.prototype.click;
        HTMLAnchorElement.prototype.click=function(){data=fetch(this.href).then(r=>r.text())};
        try{document.querySelector('#download-edits').click();return await data}
        finally{HTMLAnchorElement.prototype.click=original}
    })()"""))


def import_document(api, path, document):
    path.write_text(json.dumps(document))
    node=api.call('DOM.querySelector',nodeId=api.call('DOM.getDocument')['root']['nodeId'],selector='#edit-file')['nodeId']
    api.evaluate("document.querySelector('#notice').textContent=''")
    api.call('DOM.setFileInputFiles',nodeId=node,files=[str(path)])
    wait(api,"!!document.querySelector('#notice').textContent")
    return api.evaluate("document.querySelector('#notice').textContent")


def run(url, browser):
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as first, contextlib.chdir(first):
        with chrome(browser) as api:
            farm(api,url)
            api.evaluate("const f=document.querySelector('#plan-slot');f.value='B';f.onchange()")
            saved=export_document(api)
            measurements=api.evaluate("document.querySelector('#plan-summary').textContent")
            assert saved['fieldPlans']['active']=='B'
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as second, contextlib.chdir(second):
        with chrome(browser) as api:
            open_page(api,url)
            path=Path(second)/'plans.json'
            assert 'Imported' in import_document(api,path,saved)
            assert export_document(api)==saved
            assert api.evaluate("document.querySelector('#plan-summary').textContent")==measurements
            assert 'different scene' in import_document(api,path,{**saved,'scene':'different property'})
            malformed=json.loads(json.dumps(saved));malformed['fieldPlans']['B']['route']=[[1e12,0]]
            assert 'Invalid field' in import_document(api,path,malformed)
            assert export_document(api)==saved
            legacy=dict(saved);legacy.pop('fieldPlans')
            assert 'Imported' in import_document(api,path,legacy)
            assert export_document(api)==saved
    print('Both plans, active slot and measured lengths survived transfer. Wrong property and invalid coordinates preserved existing edits.')


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('url');p.add_argument('--browser',default='/usr/bin/google-chrome')
    args=p.parse_args();run(args.url,args.browser)

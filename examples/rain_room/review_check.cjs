const assert=require('node:assert/strict'),fs=require('node:fs'),path=require('node:path');
const {pathToFileURL}=require('node:url'),{chromium}=require('playwright');
const out=path.resolve(process.argv[2]),study=path.join(out,'study');
(async()=>{
  const browser=await chromium.launch({executablePath:process.env.CHROME||'/usr/bin/google-chrome',headless:!process.env.DISPLAY,
    args:['--window-position=-2600,-1600','--disable-backgrounding-occluded-windows','--disable-renderer-backgrounding']});
  try{
    const p=await browser.newPage({viewport:{width:1320,height:870}}),errors=[];
    p.on('pageerror',e=>errors.push(e.message));p.on('request',r=>{if(/^https?:/.test(r.url()))errors.push(r.url())});
    p.setDefaultTimeout(6000);await p.context().setOffline(true);
    await p.goto(pathToFileURL(path.join(study,'Review.html')).href);
    await p.waitForFunction(()=>document.querySelectorAll('#points button').length===12);
    await p.waitForFunction(()=>pictures.get('west')?.naturalWidth===960);
    await p.screenshot({path:path.join(out,'review.png')});
    await p.getByText('3D survey',{exact:true}).click();
    await p.mouse.move(390,310);await p.mouse.down();await p.mouse.move(488,380);await p.mouse.up();
    await p.screenshot({path:path.join(out,'orbit.png')});
    await p.getByText('test',{exact:true}).click();
    await p.getByRole('button',{name:/ivory_rim/}).click();
    assert((await p.locator('#info').innerText()).includes('CHECK'));
    await p.selectOption('#mode','check');await p.click('#edit');
    await p.locator('canvas').click({position:{x:166,y:181}});
    const [dl]=await Promise.all([p.waitForEvent('download'),p.click('#save')]);
    await dl.saveAs(path.join(out,'modified.views'));
    const edits=fs.readFileSync(path.join(out,'modified.views'),'utf8').trim().split('\n');
    assert.equal(edits.filter(r=>r.startsWith('check ivory_rim test ')).length,1);
    assert(!edits.includes('check ivory_rim test 244 593'));
    p.on('dialog',d=>d.accept());
    await p.click('#new');await p.setInputFiles('#images',['west','east'].map(k=>path.join(out,'plates',k+'.jpg')));
    await p.waitForFunction(()=>document.getElementById('source').value.includes('camera east 960 640'));
    await p.fill('#label','new_feature');await p.selectOption('#mode','mark');await p.click('#edit');
    await p.locator('canvas').click({position:{x:250,y:218}});
    assert((await p.locator('#source').inputValue()).includes('mark new_feature west'));
    assert.deepEqual(errors,[]);console.log('PASS orbit, embedded plates, editing, survey download, fresh project, new images and matches');
  }finally{await browser.close()}
})().catch(e=>{console.error(e);process.exitCode=1});

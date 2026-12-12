// Opt-in timings are local to the current browser tab.
export function creatorTimer(editor){
  const opt=editor.querySelector('.time-trial'),sent=editor.querySelector('.sent'),report=editor.querySelector('.trial-result');
  const key='flint-creator-trial-v1',fresh=!new URL(location.href).searchParams.has('quest');
  let trial=null;
  try{if(!fresh)trial=JSON.parse(sessionStorage.getItem(key))}catch{}
  // Earlier reports recorded the launch timestamp under "played".
  if(trial?.played && !trial.launched)trial.launched=trial.played;
  opt.checked=!!trial;
  function persist(){try{sessionStorage.setItem(key,JSON.stringify(trial))}catch{}}
  function summary(){
    const now=trial.sent||Date.now(),scan=trial.scanMs+(trial.scanStart?now-trial.scanStart:0);
    return JSON.stringify({route:trial.route,elapsedSeconds:Math.round((now-trial.start)/1000),creatorSeconds:Math.round((now-trial.start-scan)/1000),scanSeconds:Math.round(scan/1000),launched:!!trial.launched,solved:!!trial.solved,createdLink:!!trial.link,sent:!!trial.sent});
  }
  function refresh(){
    sent.hidden=!trial?.link||!!trial.sent;
    report.textContent=trial?.sent?summary():'';
  }
  opt.onchange=()=>{trial=opt.checked?{start:performance.timeOrigin,scanMs:0,route:'sample'}:null;persist();refresh()};
  sent.onclick=()=>{if(trial?.link && !trial.sent){trial.sent=Date.now();persist();refresh()}};
  refresh();
  return {
    mode(mode){if(trial&&!trial.sent){trial.route=mode;persist()}},
    scan(on){if(!trial||trial.sent)return;if(on){trial.scanStart??=Date.now()}else if(trial.scanStart){trial.scanMs+=Date.now()-trial.scanStart;delete trial.scanStart}persist()},
    mark(name){
      if(!trial||trial[name]|| (name==='solved' && !trial.launched))return;
      trial[name]=Date.now();persist();refresh();
    },
  };
}

// Summarize the raw traces. The input is a set of independent browser launches.
import {readFileSync} from 'node:fs';
import {strict as assert} from 'node:assert';
const load=file=>JSON.parse(readFileSync(file,'utf8'));
const median=values=>{
  const sorted=values.slice().sort((a,b)=>a-b);
  return (sorted[Math.floor((sorted.length-1)/2)]+sorted[Math.floor(sorted.length/2)])/2;
};
const worst=s=>Math.max(...s.times.slice(1).map((time,i)=>time-s.times[i]));
const span=s=>s.times.at(-1)-s.times[0];
for(const file of process.argv.slice(2)){
 const data=load(file);
 if(data.slow){
   for(const [start,ms] of data.long){
     const waits=data.slow.filter(([method,t])=>method==='getProgramInfoLog' && t>=start && t<start+ms);
     if(waits.length)console.log(file,'task ms',ms,'program queries over 10 ms',waits.length,
       'total ms',waits.reduce((sum,row)=>sum+row[2],0).toFixed(1));
   }
   continue;
 }
 for(const r of data.runs){
   assert.deepEqual(r.errors,[]);
   assert.deepEqual(r.samples.map(s=>s.mode),['Tour','Fly','Walk']);
 }
 console.log(file,data.chrome,data.runs[0].renderer,'first draw ms',median(data.runs.map(r=>r.first)).toFixed(1));
 const rows=['Tour','Fly','Walk'].map((mode,i)=>{
   const samples=data.runs.map(r=>r.samples[i]);
   const mid=k=>median(samples.map(s=>s[k]));
   const minSpan=Math.min(...samples.map(span));
   return {mode,canvas:samples[0].canvas.join('x'),fps:minSpan<5900?'incomplete':mid('fps').toFixed(1),
     p95:mid('p95').toFixed(1),worst:Math.max(...samples.map(worst)).toFixed(1),
     draws:mid('draws'),triangles:mid('triangles'),heapMiB:(mid('heap')/1048576).toFixed(1),
     shortestSpanMs:minSpan.toFixed(1)};
 });
 console.table(rows);
}

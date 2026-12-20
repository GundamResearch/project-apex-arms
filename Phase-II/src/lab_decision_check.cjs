'use strict';
const vm=require('vm'),fs=require('fs'),assert=require('assert');
global.window=global;global.document={};global.location={search:''};
const read=f=>vm.runInThisContext(fs.readFileSync('lab/'+f,'utf8'),{filename:f});
for(const f of ['app/core.js','app/records.js','app/decision.js','data/archive.js','data/pair.js'])read(f);
const A=APEX,keys=A.records.allCases();
const input=fs.readFileSync(0);
const base=Float64Array.from({length:input.length/8},(_,i)=>input.readDoubleLE(i*8));
const summary={cases:0,lives:0,decisions:0,comparisons:0,maxAbsolute:0,manual:0,active:0};
let i0=0;
for(const r of keys){
 read('data/lives/'+r.id+'.js');
 read('data/cases/'+r.id+'.js');
 const q=APX_LIVES[r.id],v=A.records.unpack(r,APX_RUNS[r.id]);
 assert.equal(q.id,r.id);
 summary.cases++;
 for(let k=0;k<3;k++){
   const dyad=A.decision.parse(q,k),x=v.inspect(q.census[k],19);
   assert.equal(x.slot,dyad.slot);assert.equal(x.node,q.node[k]);
   for(const p of APX_TAPE.controls){
     const trial=A.decision.replay(dyad,p);
     for(let actor=0;actor<2;actor++)for(let t=0;t<24;t++){
       const row=trial.result[t][actor],live=dyad.actors[actor].present===1;
       if(live)summary.decisions++;
       for(const y of A.decision.vector(row)){
         const z=base[i0++];
         if(!live)continue;
         const diff=Math.abs(y-z);
         assert(diff<1.e-12,r.id+' '+k+' '+t+' '+p+' '+i0+' '+y+' vs '+z);
         summary.maxAbsolute=Math.max(summary.maxAbsolute,diff);summary.comparisons++;
       }
     }
   }
   summary.lives+=1+dyad.actors[1].present;
   const controls=A.decision.replay(dyad);
   for(let t=0;t<24;t++){
     const m=controls.result[t][0].prior;
     for(let j=0;j<4;j++){
       const set=dyad.steps[t][0],opt=set[j];
       if(!opt)continue;
       for(const chase of [false,true]){
          const a=A.decision.compute(set,m,{index:j,chase});
          assert(a.forced&&a.choice===j&&a.stage===(chase?opt.stage:1));
          assert(a.food===(chase?opt.food:0)&&a.work===(chase?opt.work:opt.walk));
          summary.manual++;
       }
     }
   }
   for(const [key,j] of [['seen',0],['attacks',3],['kills',5],['gross',6],['work',7],['injury',8],['teeth',9],['correct',10],['held',15]]){
       assert(Math.abs(controls.stats[key]-x.a[j])<1.e-6*Math.max(1,Math.abs(x.a[j])),[key,r.id,k,x.a[j],controls.stats[key]]);
       summary.active++;
   }
 }
 delete APX_RUNS[r.id];delete APX_LIVES[r.id];
}
assert.strictEqual(base.length,i0);
console.log(JSON.stringify(summary));

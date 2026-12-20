'use strict';
const fs=require('fs'),vm=require('vm'),assert=require('assert'),path=require('path');
const lib=process.env.APEX_LIB;
global.window=global;global.document={};global.location={search:''};global.THREE={};
const read=file=>vm.runInThisContext(fs.readFileSync(file,'utf8'),{filename:file});
for(const f of ['app/core.js','app/records.js','app/moments.js','data/archive.js','data/climate.js'])read('lab/'+f);
for(const f of ['rig.js','planet.js'])read(path.join(lib,'Web',f));
const A=APEX,a=APX_ARCHIVE,P=APX_PLANET,c=APX_CLIMATE,R=A.records;
const output={cases:0,nodes:0,inheritance_edges:0,recruits:0,intercontinental:0,initials:0,censuses:0,reference:A.moments.standard().check,maxima:Array(8).fill(0),by_case:{}};
assert.deepEqual(Object.keys(R.scenario).sort(),Object.keys(a.runs).sort());
for(const r of R.allCases()){
  read('lab/data/cases/'+r.id+'.js');
  const u=R.unpack(r,APX_RUNS[r.id]),w=u.w,F=r.subject;
  assert.equal(u.genome.length,28*F.nodes);
  const used=new Set();
  for(const t of u.steps){
    output.censuses++;
    const total=u.total[t][0];
    assert.strictEqual(total>0,t<=F.last);
    assert(total<=512);
    if(total>0){
      for(let k=0;k<28;k++){
        const x=u.inspect(t,k);
        used.add(x.node);
        if(t===0){assert.strictEqual(x.slot,F.sources[k]);output.initials++;}
        else{
          const src=u.inspect(t-1,k);
          assert.strictEqual(src.slot,x.parents[1-((x.parents[2]>>>k)&1)]);
          assert.strictEqual(x.parents[0]>>6,x.parents[1]>>6);
          assert(u.migrants(t-1,src.patch,x.patch)>0);
          output.inheritance_edges++;
        }
      }
    }
    if(t===264)break;
    const age=w.forcing==='reverse'?263-t:t;
    const v=P.epochs[c.maps[age]];
    for(let j=0;j<8;j++){
      let n=0;
      for(let i=0;i<8;i++){
        const cnt=u.migrants(t,i,j);n+=cnt;
        if(cnt>0&&i!==j){
          assert(u.count(t,i)>0);
          assert(w.mode!=='isolated');
          if(w.forcing==='constant')assert(c.routes.constant[i][j]>0);
          else if(w.mode==='native'){
            assert(c.routes.native[age][i][j]>0);
            assert(v.paths.find(z=>z[0]===Math.min(i,j)&&z[1]===Math.max(i,j)));
          }else assert(c.routes.free[age][i][j]>0);
          if((i<6)!==(j<6))output.intercontinental+=cnt;
        }
      }
      assert.strictEqual(n,u.count(t+1,j));output.recruits+=n;
    }
  }
  assert.equal(used.size,F.nodes);
  let maximum=0;
  for(let n=0;n<F.nodes;n++){
    const model=A.moments.compose(APX_RIG,R.row(u.genome,n,28),R.row(u.mult,n,8),R.row(u.body,n,32));
    maximum=Math.max(model.err,maximum);
    model.check.forEach((v,j)=>output.maxima[j]=Math.max(output.maxima[j],v));
    output.nodes++;
  }
  output.by_case[r.id]={maximum,nodes:F.nodes};
  output.cases++;
  delete APX_RUNS[r.id];
}
output.error_order=['kg','x_m','y_m','z_m','yaw_kg_m2','pitch_kg_m2','roll_kg_m2','arms_kg'];
output.scaling='absolute delta divided by max(1, absolute archived value). JS Float64 calculations with rounded Float32 payload';
fs.writeFileSync(path.join(lib,'Validation','family_client.json'),JSON.stringify(output,null,2)+'\n');
delete output.by_case;
console.log(output);

'use strict';
const fs=require('node:fs'),path=require('node:path'),crypto=require('node:crypto');
const LAB=path.resolve(__dirname,'../lab'),LIB=process.env.APEX_LIB,OUT=path.join(process.env.APEX_WORK,'tmp/lab');
global.window=global;
global.APEX={raw:(text,Type)=>new Type(Uint8Array.from(Buffer.from(text,'base64')).buffer)};
require(path.join(LAB,'vendor/three-r182.js'));
require(path.join(LAB,'app/solver.js'));require(path.join(LIB,'Web/survey.js'));
const survey=new APEX.Survey(APX_SURVEY),report=[],trace=new Set();
const probes=JSON.parse(fs.readFileSync(path.join(OUT,'probe.json'),'utf8')).rows;
for(const config of probes){
  const raw=fs.readFileSync(path.join(OUT,config.file));
  if(crypto.createHash('sha256').update(raw).digest('hex')!==config.sha)throw Error('Bad CPU reference');
  const a=new Float64Array(raw.buffer,raw.byteOffset,raw.length/8);
  let good=0,hit=0,worst=0,peak=0,offset=0,equilibrium=0;
  for(let i=0;i<config.n;i++){
    const arm=Math.floor(i/60),shape=Math.floor(i/20)%3,kg=i%20;
    const x=survey.evaluate(arm,shape,kg,config);
    const row=x.hit?[x.hit,x.ok,x.effort,x.inward,x.normal,...x.t,x.own,x.friction,x.end]:new Array(11).fill(0);
    if(row[0]!==a[11*i]||row[1]!==a[11*i+1])throw Error('Mask at '+i);
    for(let k=0;k<11;k++){
      const ref=a[11*i+k],residual=Math.abs(row[k]-ref)/Math.max(1,Math.abs(ref));
      if(!(residual<1e-10))throw Error([i,k,row[k],ref,residual].join(' '));
      worst=Math.max(worst,residual);
    }
    good+=x.ok;hit+=x.hit;
    if(x.ok){
      const z=survey.trace(x,i%167!==5);
      peak=Math.max(peak,z.torque_error);offset=Math.max(offset,z.position_error);
      if(z.path.length>1){
        trace.add(i);
        for(let j=0;j<z.path.length;j++){
          const q=z.path[j];
          if(j<120&&q[6]<=0)throw Error('premature tip contact');
          if(q[10]>1.00000001)throw Error('torque excess');
          equilibrium=Math.max(equilibrium,Math.abs(q[11]+2*q[14]-z.weight));
        }
      }
    }
  }
  if(good!==config.hold||hit!==config.present)throw Error('count');
  const row={config,hit,good,worst,peak,offset,equilibrium};report.push(row);console.log(JSON.stringify(row));
}
const fixed=survey.page({axis:0,ratio:.70,kg:60,mu:1,power:1,rom:60,strict:false});
console.log(trace.size,'whole traces',fixed.filter(r=>r.ok).length,'reference holds',fixed[37].reason);
const rec={tests:report,wholeTraces:trace.size,node:process.version};
fs.writeFileSync(path.join(LIB,'Validation/client.json'),JSON.stringify(rec,null,2));

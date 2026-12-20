'use strict';
const fs=require('fs'),vm=require('vm'),assert=require('assert'),path=require('path');
const lib=process.env.APEX_LIB;
global.window=global;global.document={};global.location={search:''};global.THREE={};
for(const file of ['lab/app/core.js','lab/app/globe.js',path.join(lib,'Web','planet.js'),path.join(lib,'Web','coasts.js')])
 vm.runInThisContext(fs.readFileSync(file,'utf8'));
const {flood,grid}=APEX.geo;
const output=[];
for(const sector of APX_COASTS.slices){
  const z=grid(APX_PLANET.epochs[sector.age/5]);
  const p=sector.path;
  assert(Math.min(...p.map(k=>z[k]))===sector.threshold);
  for(const level of [-160,-120,-119.99,-80,-40,-39.99,-20,-.01,0,.01,20,39.99,40,40.01,80]){
    const {path:route,count}=flood(z,p[0],p.at(-1),level);
    assert((route.length>0)===(sector.threshold>level));
    if(route.length){
      assert(route[0]===p[0]&&route.at(-1)===p.at(-1));
      route.forEach((k,i)=>{
        const lat=Math.floor(k/360)-90;
        assert(z[k]>level && lat>=45 && lat<=83 && Math.abs(k%360-180)>=100);
        if(i){
          const d=Math.abs(route[i-1]%360-k%360);
          assert(Math.min(d,360-d)+Math.abs(lat-(Math.floor(route[i-1]/360)-90))===1);
        }
      });
    }
    output.push({age:sector.age,level,cells:count,path:route.length});
  }
}
fs.writeFileSync(path.join(lib,'Validation','coast_client.json'),JSON.stringify(output,null,2)+'\n');
console.log('Browser path decisions checked',output.length,output.filter(x=>x.path).length);

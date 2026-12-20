/* Optional offline webR driver. The R script can also run under native R. */
const fs=require('node:fs'), path=require('node:path');
const {WebR}=require(process.env.APEX_WEBR||'webr');
const root=path.dirname(__dirname), target=process.env.APEX_OUTPUT||path.join(root,'results');
(async()=>{
 const w=new WebR({interactive:false});
 try {
   await w.init();
   const load=(base,f)=>new Uint8Array(fs.readFileSync(path.join(base,f)));
   await w.FS.writeFile('/tmp/earlier.R',load(root,'data/life/SAD_survivorship_curves_extant_species_dinosaurs.R'));
   await w.FS.writeFile('/tmp/input.csv',load(target,'life/extracted.csv'));
   await w.FS.writeFile('/tmp/run.R',load(root,'src/sad_replay.R'));
   await w.evalRVoid("script<-readLines('/tmp/earlier.R',encoding='latin1',warn=FALSE);inputs<-read.csv('/tmp/input.csv',stringsAsFactors=FALSE);target<-'/tmp/legacy_R.csv';source('/tmp/run.R')");
   fs.writeFileSync(path.join(target,'life/legacy_R.csv'),await w.FS.readFile('/tmp/legacy_R.csv'));
   const version=await w.evalRString('R.version.string');
   const n=await w.evalRNumber('nrow(out)');
   console.log({version,n});
   fs.writeFileSync(path.join(target,'life/legacy_R.json'),JSON.stringify({engine:'webR',version,node:process.version,n}));
 }finally{w.close()}
})().catch(e=>{console.error(e.message);process.exitCode=1});

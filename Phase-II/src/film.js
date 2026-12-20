'use strict';
window.composeFilm=(data)=>{
 const A=APEX.current,{rig,stage,record:rec}=A,B=window.THREE,ctx=document.createElement('canvas'),W=1920,H=1080;
 if(rec.path.length!==241||rec.id!=='axis1'||!stage.device)throw Error('Missing 241-frame axis1 trial or WebGL2');
 A.clock.pause();stage.observer.disconnect();stage.paint=null;
 const renderer=stage.device;renderer.setPixelRatio(1);
 ctx.width=W;ctx.height=H;
 const g=ctx.getContext('2d',{alpha:false}),ink='#102b38',navy='#081923',teal='#006b64',mint='#73e6cc',aqua='#9cc9ce',muted='#435e67',white='#ffffff',paper='#f8faf6',red='#ad4428',apricot='#ffa773';
 const clamp=u=>Math.min(1,Math.max(0,u)),s=u=>(u=clamp(u),u*u*(3-2*u)),blend=(a,b,u)=>a+(b-a)*u;
 let dark,fore,light,green,rust,bg,tick,cur,maxerr=0,overflow=[];
 const read=(x,y,str,sz=32,co=fore,weight=400,align='left',family='Arial')=>{
   g.fillStyle=co;g.textAlign=align;g.textBaseline='alphabetic';g.font=weight+' '+sz+'px '+family;
   const b=g.measureText(str),z=align==='left'?x:align==='right'?x-b.width:x-b.width/2;
   if(z<26||z+b.width>W-26||y-b.actualBoundingBoxAscent<12||y+b.actualBoundingBoxDescent>H-24)overflow.push([cur,str,z,y,b.width]);
   g.fillText(str,x,y);
 };
 const rect=(x,y,w,h,c)=>{g.fillStyle=c;g.fillRect(x,y,w,h)};
 const line=(x,y,r,u,c,l=2)=>{g.beginPath();g.moveTo(x,y);g.lineTo(r,u);g.strokeStyle=c;g.lineWidth=l;g.stroke()};
 const dot=(x,y,r,c,b=null,w=1.5)=>{g.beginPath();g.arc(x,y,r,0,Math.PI*2);g.fillStyle=c;g.fill();if(b){g.strokeStyle=b;g.lineWidth=w;g.stroke();}};
 const serif=(x,y,str,sz,co=fore,f=400,align='left')=>read(x,y,str,sz,co,f,align,'Constantia, Georgia');
 function begin(d,k,section){
    dark=d;fore=d?white:ink;light=d?aqua:muted;green=d?mint:teal;rust=d?apricot:red;bg=d?navy:paper;
    rect(0,0,W,H,bg);
    read(90,79,'PROJECT',27,fore,600);read(233,79,'APEX',27,green,700);
    read(350,79,'II',25,green,400);read(1824,79,section,26,light,500,'right');
    if(k!==null){
      line(90,975,1830,975,d?'#253b42':'#d0dfda',3);
      line(90,975,90+1740*(k+1)/1248,975,green,4);
    }
 }
 function footer(a,b=''){
    read(90,1029,a,25,light);read(1825,1029,b,25,light,500,'right');
 }
 const frame=(i,canvasWidth,canvasHeight,focus,yaw,pitch,span,whole=true,stock=true)=>{
   const args=rec.path[i];rig.put(rec,{q:args,r:null,i},whole?'whole':'hands');
   rig.stock.visible=stock;
   for(const obj of [...rig.endpoints,...rig.tracks])obj.visible=false;
   stage.target.fromArray(focus);stage.yaw=yaw;stage.pitch=pitch;stage.span=span;stage.cx=.5;stage.cy=.5;stage.zoom=1;
   stage.width=canvasWidth;stage.height=canvasHeight;
   if(stage.canvas.width!==canvasWidth||stage.canvas.height!==canvasHeight)renderer.setSize(canvasWidth,canvasHeight,false);
   stage.draw();
   const err=rig.verify();if(err>1e-5)throw Error(err);maxerr=Math.max(err,maxerr);
   return stage.canvas;
 };
 function intro(u,still=false){
   begin(true,still?null:tick,'A COUNTERFACTUAL EVOLUTION STUDY');
   const h=s(u),w=frame(0,1760,748,[-1.0,0,-.87],blend(-20,14,h),blend(-4,7,h),6.65,true,false);
   g.drawImage(w,80,208);
   serif(85,200,'Would T. rex grow longer arms?',86);
   read(94,270,'If its lineage survived, could prey and rivals change the answer?',36,mint);
   footer('BHI 3033  /  Adapted from Sellers et al. (2017), CC BY 4.0','Simulated histories   •   Research draft');
 }
 function force(u){
   const j=Math.min(240,tick-120),r=rec.path[j],a=s(u);
   begin(true,tick,'01    /    THE PHYSICAL TEST');
   g.drawImage(frame(j,1110,806,[2.80,0,-.692],66+47*a,-18+13*a,1.82,false,true),735,112);
   read(92,182,'ILLUSTRATIVE STATIC TEST',28,mint,600);
   serif(87,300,'What could',84);serif(87,392,'a short arm do?',84);
   read(92,478,'Both hands close on an idealised',38);read(92,533,'60 kg load in the reconstruction.',38);
   const approach=j<120;
   read(92,686,approach?'SHOULDER SWEEP':'UPWARD FORCE PER HAND',27,aqua,600);
   serif(86,803,approach?r[0].toFixed(1)+'°':r[14].toFixed(1)+' N',89,mint);
   rect(93,849,558,8,'#27404b');rect(93,849,558*(approach?r[0]/60:r[1]),8,mint);
   read(1288,914,approach?'Approach':j===120?'Contact':'Load transfer',29,aqua,500,'center');
   footer('Recorded poses   /   Display timing. The load starts supported.','Posture and capacities are hypothetical.');
 }
 function dots(u,still=false){
   begin(false,still?null:tick,'02    /    THE EVOLUTION TEST');
   serif(87,204,'Longer arms, or a larger animal?',83);
   read(91,284,'36 of 72 means rose in absolute length. All 72 fell after adjusting for size.',37);
   const sx=x=>380+(x-.6)*2145,sy=[472,646,820];
   read(925,371,'Size-adjusted',30,green,700,'right');dot(701,360,11,green);
   read(1259,371,'Absolute',30,rust,700,'right');dot(1104,360,11,rust);
   for(let k=6;k<=11;k++){
     const x=sx(k/10);line(x,404,x,900,k===10?muted:'#d0ddd9',k===10?3:2);
     read(x,941,k===10?'1.0 ×':(k/10).toFixed(1),27,k===10?ink:muted,k===10?600:400,'center');
   }
   read(1795,370,'Above ancestor',29,muted,500,'right');
   const food=['Usual food','Scarce food','Delayed¹'];
   for(let j=0;j<3;j++){
     const y=sy[j],batch=data.settings.filter(a=>a.food===['usual','thin','delayed'][j]);
     if(j)line(91,y-68,1820,y-68,'#d0ddd9',1.5);
     read(90,y+28,food[j],37,ink,600);
     for(let k=0;k<2;k++){
       const values=batch.map(r=>r[k?'absolute':'L']).sort((a,b)=>a-b),h=y+(k?48:-13),c=k?rust:green;
       const f=still?1:s((u-(k?.04:.33))/.33);
       if(f===0)continue;
       g.save();g.globalAlpha=Math.min(1,3*f);
       line(sx(values[0]),h,sx(values.at(-1)),h,c,2);
       let n=Math.floor(24*f+.001);
       for(let i=0;i<n;i++)dot(sx(values[i]),h+(i%3-1)*12,8.3,c,white,1);
       if(n===24)read(1795,h+11,values.filter(x=>x>1).length+' / 24',34,c,700,'right');
       g.restore();
     }
   }
   footer('¹ Maturation and food rules both change.   /   Length ratios use the ancestor as 1.','APEX II   •   BK   •   9,216 assignments');
 }
 function contrast(u,still=false){
   begin(true,still?null:tick,'03    /    ENABLE OR BLOCK CONTACT');
   serif(88,208,'With contact, arms were relatively shorter.',74);
   read(90,287,'The difference went the same way in all 12 coevolving settings.',37,aqua);
   const sx=v=>190+6400*(v+.14);
   for(let x of [-.14,-.1,-.06,-.02,0,.02]){
     line(sx(x),370,sx(x),864,x===0?white:'#35505a',x===0?2.5:1.5);
     read(sx(x),914,x===0?'0':x.toFixed(2).replace('-','−'),27,aqua,400,'center');
   }
   read(90,348,'BK',24,mint,600);
   read(190,348,'Difference in relative arm length   /   on minus off',25,aqua,500);
   data.switches.forEach((d,i)=>{
     let y=391+41*i;
     if(i>0&&i%4===0)line(91,y-20,1210,y-20,'#54737b',1.7);
     read(90,y+9,String(d.cell),25,white);
     g.save();g.globalAlpha=still?1:s((u*1.6-i/17)*3);
     const x=sx(d.original),e=1.96*d.se*6400;
     line(x-e,y,x+e,y,'#75b2c0',3.4);dot(x,y,8.8,mint,navy,1.6);g.restore();
   });
   read(1326,379,'SAME PERSISTENCE',27,mint,700);
   serif(1321,488,'1,493',93);
   read(1323,547,'of 1,536 per treatment',33);
   read(1323,617,'Different fates in 36 pairs.',31,aqua);
   line(1325,683,1818,683,'#415961');
   read(1325,747,'MEAN DIFFERENCE',26,mint,600);
   serif(1320,861,'−0.060',92);
   footer('1,475 pairs with adults   /   Bars show ±1.96 Monte Carlo SE, unadjusted.','Post hoc   •   Both predators change');
 }
const sph=new B.SphereGeometry(1,48,24),models=window.APEX_ATLAS.members.slice(1);
 function specimen(v){
   const scene=new B.Scene(),cam=new B.OrthographicCamera(-9,9,3.82,-3.82,.05,150);
   cam.up.set(0,0,1);
   scene.add(new B.HemisphereLight(0xf4fbff,0x8ca7a3,1.58));
   for(let [x,y,z,q] of [[3,-8,8,2.1],[-5,-4,1,.7],[0,6,5,2.4]]){
     const l=new B.DirectionalLight(0xffffff,q);l.position.set(x,y,z);scene.add(l);
   }
   const mat=[0x42787f,0x538c90,0x83b9b0,0x138c82,0xe95819,0x497f8d,0x76aabd,0x224959].map(color=>new B.MeshStandardMaterial({color,roughness:.55}));
   for(let part of v.parts){
      const p=new B.Mesh(sph,mat[part.kind]),r=part.axes;
      p.position.fromArray(part.centre);p.scale.fromArray(part.radii);
      p.setRotationFromMatrix(new B.Matrix4().set(...r[0],0,...r[1],0,...r[2],0,0,0,0,1));
      scene.add(p);
   }
   return {cam,scene};
 }
 const stages=models.map(specimen);
 function cases(u,still=false){
   begin(false,still?null:tick,'04    /    THREE RESOURCE SCENARIOS');
   serif(86,208,'One setting can hide a surprising animal.',78);
   read(91,280,'The better route reverses halfway through life. Food and maturation rules change.',35);
   if(stage.canvas.width!==1060||stage.canvas.height!==450)renderer.setSize(1060,450,false);
   const yaw=blend(-.53,.62,s(u)),centre=new B.Vector3(-1.1,0,-1.05);
   for(let j=0;j<3;j++){
      let x=86+j*592;
      const z=stages[j],h=data.gallery[j],v=models[j];
      z.cam.position.copy(centre).add(new B.Vector3(Math.sin(yaw)*26,-Math.cos(yaw)*26,3));z.cam.lookAt(centre);
      renderer.render(z.scene,z.cam);
      const cx=x+275;
      rect(x,349,550,353,'#e7f0eb');
      read(cx,407,['Usual food','Scarce food','Delayed maturation'][j],36,ink,600,'center');
      g.drawImage(stage.canvas,x+10,423,530,225);
      read(cx,672,'Adult '+v.sample+'   /   '+(v.metrics.kg/1000).toFixed(2)+' t',29,muted,500,'center');
      read(cx,757,'SIZE-ADJUSTED ARM',23,teal,700,'center');
      serif(cx,852,v.metrics.arm_ratio.toFixed(2)+' ×',75,red,400,'center');
      read(cx,921,'Setting mean    '+h.L.toFixed(3)+' ×',32,ink,600,'center');
   }
   footer('Solids show segment mass and inertia.   /   Orange marks the arms.','APEX II    •    Cases selected post hoc');
 }
 function learning(u,still=false){
   begin(false,still?null:tick,'05    /    LEARNING AND COST');
   serif(85,215,'When is a memory worth its cost?',83);
   read(90,294,'In one food contest, updating helped. With random routes, the net gain turned negative.',37,ink);
   const x=z=>1372+4000*z;
   read(90,411,'INFORMATION CONDITIONS',26,teal,700);read(1809,411,'CHANGE IN PERSISTENCE   /   PERCENTAGE POINTS',26,teal,700,'right');
   for(let y of [-20,-15,-10,-5,0,5,10]){
     line(x(y*.01),473,x(y*.01),793,y===0?muted:'#cadbd7',y===0?3:2);
     read(x(.01*y),850,(y>0?'+':'')+String(y).replace('-','−'),29,muted,400,'center');
   }
   data.learning.forEach((z,i)=>{
     const y=544+185*i,col=i?rust:green;
     read(90,y-6,i?'Random routes':'Main contest',39,ink,600);
     read(90,y+50,z.n.toLocaleString('en-US')+' paired histories',30,muted);
     g.save();g.globalAlpha=still?1:s((u-i*.29)*5);
     let a=x(z.low),b=x(z.high),m=x(z.estimate);
     line(a,y,b,y,col,6);line(a,y-15,a,y+15,col,5);line(b,y-15,b,y+15,col,5);
     dot(m,y,17,col,white,2.3);
     read(m,y-38,(z.estimate>0?'+':'')+(z.estimate*100).toFixed(2).replace('-','−'),43,col,700,'center');
     g.restore();
   });
   read(91,926,'Active learning minus silent expression. The intervals include simulation error within each design.',30,muted);
   footer('A test of decisions.   /   Simultaneous 95% intervals within each panel.','APEX II   •   CC2');
 }
 function end(u){
   begin(true,tick,'06    /    AFTER THE BOUNDARY');
   g.drawImage(frame(0,1210,810,[3.96,0,-.1],blend(45,15,s(u)),blend(1,-7,s(u)),2.88,true,false),688,116);
   g.save();
   const gx=g.createLinearGradient(685,0,1020,0);
   gx.addColorStop(0,navy);gx.addColorStop(.17,navy);gx.addColorStop(1,'rgba(8,25,35,0)');
   rect(682,113,344,832,gx);
   const gy=g.createLinearGradient(0,794,0,920);
   gy.addColorStop(0,'rgba(8,25,35,0)');gy.addColorStop(1,navy);rect(681,792,1240,158,gy);
   g.restore();
   serif(84,241,'Short arms.',82);serif(84,336,'Different lives.',82);
   read(90,461,'A simulation can test',39,white);
   read(90,519,'a mechanism. It cannot',39,white);
   read(90,577,'predict a missing history.',39,white);
   read(90,755,'PROJECT APEX   /   PHASE II',30,mint,700);
   read(90,819,'Open the data and replay the tests.',32,aqua);
   footer('Sellers et al. (2017)   •   doi.org/10.7717/peerj.3420   •   CC BY 4.0   •   Arms and poses modified.','AI-assisted   •   Unreviewed');
 }
 function teeth(){
    begin(false,null,'BIOMECHANICS   /   ONE CLOSING MOMENT');
    serif(86,199,'One bite. Two teeth. One budget.',81);
    read(90,275,'BHI 3033   /   Upper right positions 4 and 5, 25 mm from each tip',36,muted);
    g.drawImage(window.sectionsImage,120,309,505,590);
    read(378,924,'Cross-sectional areas',28,muted,400,'center');
    const x=n=>884+n*9.05;
    for(let [i,label] of ['R4 alone','R5 alone','Shared¹'].entries()){
      const val=data.teeth[i],y=477+118*i,c=[teal,red,ink][i];
      read(689,y+14,label,33,ink,600);rect(884,y-19,val*9.05,37,c);
      read(1793,y+14,val.toFixed(2),38,c,700,'right');
    }
    read(686,358,'MAXIMUM PRESSURE AT THE TEST PLANE   /   MPa',26,teal,700);
    for(let y=401;y<773;y+=17)rect(x(65),y,2,10,muted);
    read(x(65),813,'65 MPa',30,muted,600,'center');
    read(687,904,'¹ Highest pressure both positions can sustain at once.',32,ink);
    footer('Data adapted from Gignac & Erickson (2017), CC BY 4.0.   /   Idealised static allocation.','APEX II    •    Paper 03');
 }
 window.movieFrame=(index)=>{
    tick=typeof index==='number'?index:0;cur=index;
    const cuts=[0,120,372,540,708,900,1092,1248],fn=[intro,force,dots,contrast,cases,learning,end];
    if(typeof index==='number'){
       const j=cuts.findLastIndex(k=>k<=index);
       if(j<0||j>=fn.length)throw Error(index);
       fn[j]((index-cuts[j])/(cuts[j+1]-cuts[j]-1));
    }else{
       ({cover:intro,Arms:dots,Contact:contrast,Outcomes:cases,Learning:learning,Torque:teeth})[index](1,true);
    }
    return ctx.toDataURL("image/png").split(',')[1];
 };
 window.movieReport=()=>({maxerr,overflow:overflow.slice(0,5),trial:rec.id,kg:rec.kg,frames:rec.path.length,force:rec.path.at(-1)[14]});
 return window.movieReport();

};

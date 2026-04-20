// ============================================================
// Original author: Stanislas Dewavrin
// Discrete Dynamic Drainage (DDD) — https://github.com/stanislasdewavrin/ddd
// ============================================================

import React, { useState, useCallback, useRef, useEffect } from "react";

const N=100,R0=1,RM=.005,KP=.1,AL=.3,FM=.06,n2=N*N;
function id(x,y){return y*N+x;}
const DR=[[1,0,1],[-1,0,1],[0,1,1],[0,-1,1],[1,1,.707],[-1,1,.707],[1,-1,.707],[-1,-1,.707]];
function ch(r){return Math.max(0,Math.min(1,(r-RM)/(R0-RM)));}
function gR(R,x,y){return(x<0||x>=N||y<0||y>=N)?R0:R[id(x,y)];}
function gD(R,x,y){return(x<0||x>=N||y<0||y>=N)?0:R0-R[id(x,y)];}
function wp(a){while(a>Math.PI)a-=6.2832;while(a<-Math.PI)a+=6.2832;return a;}

function tick(R,srcs){
  const dl=new Float64Array(n2),c=new Float64Array(n2),Rn=new Float64Array(R);
  const Jx=new Float64Array(n2),Jy=new Float64Array(n2),Jm=new Float64Array(n2);
  for(let i=0;i<n2;i++){c[i]=ch(R[i]);dl[i]=R0-R[i];}
  for(const s of srcs){const sx=Math.round(s.x),sy=Math.round(s.y);if(sx>=0&&sx<N&&sy>=0&&sy<N){const i=id(sx,sy);Rn[i]=Math.max(RM,Rn[i]-KP*s.e*c[i]*c[i]);}}
  for(let y=0;y<N;y++)for(let x=0;x<N;x++){
    const i=id(x,y),di=dl[i];let bd=0,bj=-1,bg=0,bx=0,by=0;
    for(let d=0;d<8;d++){const nx=x+DR[d][0],ny=y+DR[d][1],w=DR[d][2],df=(di-gD(R,nx,ny))*w;if(df>bd){bd=df;bg=nx<0||nx>=N||ny<0||ny>=N?1:0;bj=bg?-1:id(nx,ny);bx=DR[d][0];by=DR[d][1];}}
    if(bd>1e-12){const f=Math.min(FM,AL*bd);Rn[i]+=f;if(!bg&&bj>=0)Rn[bj]-=f;const ds=Math.sqrt(bx*bx+by*by);Jx[i]=f*bx/ds;Jy[i]=f*by/ds;Jm[i]=f;}
  }
  for(let i=0;i<n2;i++)Rn[i]=Math.min(R0,Math.max(RM,Rn[i]));
  const Ja=new Float64Array(n2),vJ=new Float64Array(n2);
  for(let i=0;i<n2;i++)Ja[i]=Jm[i]>1e-14?Math.atan2(Jy[i],Jx[i]):NaN;
  for(let y=0;y<N-1;y++)for(let x=0;x<N-1;x++){
    const a=[Ja[id(x,y)],Ja[id(x+1,y)],Ja[id(x+1,y+1)],Ja[id(x,y+1)]];let ct=0;for(let k=0;k<4;k++)if(!isNaN(a[k]))ct++;
    if(ct>=3){let s=0;for(let k=0;k<4;k++){const k2=(k+1)%4;if(!isNaN(a[k])&&!isNaN(a[k2]))s+=wp(a[k2]-a[k]);}vJ[id(x,y)]=s/6.2832;}
  }
  return{R:Rn,vJ};
}

// Downsample grid to SxS for storage
const SS=50;
function downsample(arr){
  const out=new Float32Array(SS*SS);
  const sc=N/SS;
  for(let y=0;y<SS;y++)for(let x=0;x<SS;x++){
    let sum=0,cnt=0;
    const x0=Math.floor(x*sc),x1=Math.floor((x+1)*sc);
    const y0=Math.floor(y*sc),y1=Math.floor((y+1)*sc);
    for(let yy=y0;yy<y1;yy++)for(let xx=x0;xx<x1;xx++){sum+=arr[id(xx,yy)];cnt++;}
    out[y*SS+x]=cnt>0?sum/cnt:0;
  }
  return out;
}

function measure(vJ){
  let total=0,mx=0,vp=0,vm=0;
  for(let i=0;i<n2;i++){const v=vJ[i],a=Math.abs(v);total+=a;if(a>mx)mx=a;if(v>.15)vp++;if(v<-.15)vm++;}
  return{total,mx,vp,vm};
}

// Run a test and record frames
function runTest(config){
  let R=new Float64Array(n2).fill(R0);
  const frames=[];
  const metrics=[];
  const mobiles=config.mobiles?config.mobiles.map(m=>({...m})):[];
  const statics=config.statics||[];

  const recordInterval=config.recordEvery||5;
  const totalTicks=config.ticks||300;

  // Profile accumulation for test1
  const maxD=40;
  const profTot=new Float64Array(maxD),profCnt=new Float64Array(maxD);
  const profStart=config.profStart||0;

  for(let t=0;t<totalTicks;t++){
    const srcs=[...statics.map(s=>({x:s.x,y:s.y,e:s.e}))];
    for(const m of mobiles)srcs.push({x:m.x,y:m.y,e:m.e});

    const res=tick(R,srcs);
    R=res.R;
    const ms=measure(res.vJ);

    // Profile measurement
    if(t>=profStart&&config.measureProfile){
      for(const m of mobiles){
        const cx=Math.round(m.x),cy=Math.round(m.y);
        if(cx>30&&cx<N-30){
          for(let dy=-maxD;dy<=maxD;dy++)for(let dx=-maxD;dx<=maxD;dx++){
            const dist=Math.round(Math.sqrt(dx*dx+dy*dy));
            if(dist<1||dist>=maxD)continue;
            const px=cx+dx,py=cy+dy;
            if(px<1||px>=N-1||py<1||py>=N-1)continue;
            profTot[dist]+=Math.abs(res.vJ[id(px,py)]);profCnt[dist]++;
          }
        }
      }
    }

    // Gradient at probe points
    let gradAtProbes=0;
    if(config.probes){
      for(const p of config.probes){
        const ri=gR(R,p.x,p.y);let ax=0,ay=0;
        for(let d=0;d<8;d++){const w=DR[d][2];ax+=(gR(R,p.x+DR[d][0],p.y+DR[d][1])-ri)*w*DR[d][0];ay+=(gR(R,p.x+DR[d][0],p.y+DR[d][1])-ri)*w*DR[d][1];}
        gradAtProbes+=Math.sqrt(ax*ax+ay*ay);
      }
      gradAtProbes/=config.probes.length;
    }

    // Transverse forces
    let fy1=0,fy2=0;
    if(mobiles.length>=2){
      const a=mobiles[0],b=mobiles[1];
      const ax=Math.round(a.x),ay=Math.round(a.y),bx=Math.round(b.x),by=Math.round(b.y);
      if(ay>2&&ay<N-2&&ax>5&&ax<N-5)fy1=(gR(R,ax,ay+1)-gR(R,ax,ay-1))/2;
      if(by>2&&by<N-2&&bx>5&&bx<N-5)fy2=(gR(R,bx,by+1)-gR(R,bx,by-1))/2;
    }

    metrics.push({t,vort:ms.total,maxV:ms.mx,vp:ms.vp,vm:ms.vm,grad:gradAtProbes,fy1,fy2});

    // Record frame
    if(t%recordInterval===0){
      frames.push({
        t,
        deficit:downsample(new Float64Array(n2).map((_,i)=>R0-R[i])),
        vort:downsample(res.vJ),
        sources:srcs.map(s=>({x:s.x/N,y:s.y/N})),
        mobPos:mobiles.map(m=>({x:m.x/N,y:m.y/N})),
        ms:{...ms,grad:gradAtProbes},
      });
    }

    // Move mobiles
    for(const m of mobiles){
      m.x+=m.vx;m.y+=(m.vy||0);
      if(config.wrap){if(m.x>m.xMax)m.x=m.xMin;}
      else{if(m.x<10||m.x>N-10)m.vx=-m.vx;m.x=Math.max(10,Math.min(N-10,m.x));}
      if(m.y<10||m.y>N-10){m.vy=-(m.vy||0);m.y=Math.max(10,Math.min(N-10,m.y));}
    }
  }

  // Profile
  const profile=[];
  for(let r=1;r<maxD;r++)if(profCnt[r]>10)profile.push({r,density:profTot[r]/profCnt[r]});
  const lp=profile.filter(p=>p.density>1e-9&&p.r>=2&&p.r<=35);
  let sx=0,sy=0,sxy=0,sxx=0,np=lp.length;
  for(const p of lp){const lx=Math.log(p.r),ly=Math.log(p.density);sx+=lx;sy+=ly;sxy+=lx*ly;sxx+=lx*lx;}
  const exp=np>2?(np*sxy-sx*sy)/(np*sxx-sx*sx):0;

  // Force averages (last half)
  const half=metrics.slice(Math.floor(metrics.length/2));
  const avgFy1=half.reduce((s,m)=>s+m.fy1,0)/half.length;
  const avgFy2=half.reduce((s,m)=>s+m.fy2,0)/half.length;

  // Correlation for induction
  const dv=[],dg=[];
  for(let i=1;i<metrics.length;i++){dv.push(metrics[i].vort-metrics[i-1].vort);dg.push(metrics[i].grad-metrics[i-1].grad);}
  let csx=0,csy=0,csxy=0,csxx=0,csyy=0;const cnp=dv.length;
  for(let i=0;i<cnp;i++){csx+=dv[i];csy+=dg[i];csxy+=dv[i]*dg[i];csxx+=dv[i]*dv[i];csyy+=dg[i]*dg[i];}
  const cor=(cnp*csxy-csx*csy)/Math.sqrt(Math.max(1e-30,(cnp*csxx-csx*csx)*(cnp*csyy-csy*csy)));
  let vpT=0,vpV=0,gpT=0,gpV=0;
  for(const m of metrics){if(m.vort>vpV){vpV=m.vort;vpT=m.t;}if(m.grad>gpV){gpV=m.grad;gpT=m.t;}}

  return{frames,metrics,profile,exp,avgFy1,avgFy2,cor,vpT,gpT,del:gpT-vpT};
}

// TESTS CONFIG
const TESTS=[
  {
    id:"radial",name:"Test 1 — Profile radial rot(J)",color:"#66bbff",
    desc:"Source mobile (E=3.5, v=0.4) en line right. |rot(J)| vs distance r.",
    config:{ticks:350,recordEvery:5,measureProfile:true,profStart:200,
      mobiles:[{x:15,y:50,vx:0.4,vy:0,e:3.5,xMin:15,xMax:85}],wrap:true},
  },
  {
    id:"same",name:"Test 2a — Courants same sense →→",color:"#44ff88",
    desc:"Two sources parallel same direction. Force transverse measured.",
    config:{ticks:300,recordEvery:5,
      mobiles:[{x:15,y:35,vx:0.4,vy:0,e:2.5,xMin:15,xMax:85},{x:15,y:65,vx:0.4,vy:0,e:2.5,xMin:15,xMax:85}]},
  },
  {
    id:"opp",name:"Test 2b — Courants opposite →←",color:"#ff6666",
    desc:"Two sources parallel sense opposite. Force transverse measured.",
    config:{ticks:300,recordEvery:5,
      mobiles:[{x:15,y:35,vx:0.4,vy:0,e:2.5,xMin:15,xMax:85},{x:85,y:65,vx:-0.4,vy:0,e:2.5,xMin:15,xMax:85}]},
  },
  {
    id:"faraday",name:"Test 3 — Induction of Faraday",color:"#ffcc00",
    desc:"Source ON/OFF. Correlation rot(J) ↔ ∇R aux sondes distantes.",
    config:{ticks:250,recordEvery:3,
      probes:[{x:50,y:15},{x:50,y:85},{x:15,y:50},{x:85,y:50}],
      mobiles:[],statics:[],
      custom:true},
  },
];

// Custom test3 runner (phases)
function runTest3(){
  const cfg={ticks:250,recordEvery:3,probes:[{x:50,y:15},{x:50,y:85},{x:15,y:50},{x:85,y:50}]};
  let R=new Float64Array(n2).fill(R0);
  const frames=[],metrics=[];
  const mob={x:20,y:50,vx:.6};

  function rec(t,vJ){
    const ms=measure(vJ);
    let gr=0;for(const p of cfg.probes){const ri=gR(R,p.x,p.y);let ax=0,ay=0;for(let d=0;d<8;d++){const w=DR[d][2];ax+=(gR(R,p.x+DR[d][0],p.y+DR[d][1])-ri)*w*DR[d][0];ay+=(gR(R,p.x+DR[d][0],p.y+DR[d][1])-ri)*w*DR[d][1];}gr+=Math.sqrt(ax*ax+ay*ay);}gr/=cfg.probes.length;
    metrics.push({t,vort:ms.total,grad:gr,ph:t<30?"base":t<130?"one":"off"});
    if(t%cfg.recordEvery===0)frames.push({t,deficit:downsample(new Float64Array(n2).map((_,i)=>R0-R[i])),vort:downsample(vJ),sources:t>=30&&t<130?[{x:mob.x/N,y:mob.y/N}]:[],mobPos:t>=30&&t<130?[{x:mob.x/N,y:mob.y/N}]:[],ms:{...ms,grad:gr}});
  }
  for(let t=0;t<30;t++){const r=tick(R,[]);R=r.R;rec(t,r.vJ);}
  for(let t=30;t<130;t++){const r=tick(R,[{x:mob.x,y:mob.y,e:4}]);R=r.R;rec(t,r.vJ);mob.x+=mob.vx;if(mob.x>80)mob.x=20;}
  for(let t=130;t<250;t++){const r=tick(R,[]);R=r.R;rec(t,r.vJ);}

  const dv=[],dg=[];for(let i=1;i<metrics.length;i++){dv.push(metrics[i].vort-metrics[i-1].vort);dg.push(metrics[i].grad-metrics[i-1].grad);}
  let sx=0,sy=0,sxy=0,sxx=0,syy=0;const np=dv.length;
  for(let i=0;i<np;i++){sx+=dv[i];sy+=dg[i];sxy+=dv[i]*dg[i];sxx+=dv[i]*dv[i];syy+=dg[i]*dg[i];}
  const cor=(np*sxy-sx*sy)/Math.sqrt(Math.max(1e-30,(np*sxx-sx*sx)*(np*syy-sy*sy)));
  let vpT=0,vpV=0,gpT=0,gpV=0;for(const m of metrics){if(m.vort>vpV){vpV=m.vort;vpT=m.t;}if(m.grad>gpV){gpV=m.grad;gpT=m.t;}}
  return{frames,metrics,profile:[],exp:0,avgFy1:0,avgFy2:0,cor,vpT,gpT,del:gpT-vpT};
}

// Drawing
function hC(t){if(t<.01)return"rgb(8,10,15)";let r,g,b;if(t<.25){const s=t/.25;r=10;g=40+s*200|0;b=80+s*175|0;}else if(t<.5){const s=(t-.25)/.25;r=10+s*40|0;g=210+s*45|0;b=255-s*155|0;}else if(t<.75){const s=(t-.5)/.25;r=50+s*205|0;g=255-s*30|0;b=100-s*80|0;}else{const s=(t-.75)/.25;r=255;g=225-s*200|0;b=20-s*20|0;}return`rgb(${r},${g},${b})`;}
function vC(v){const a=Math.min(1,Math.abs(v)*4);if(a<.03)return"rgb(8,10,15)";return v>0?`rgb(${40+a*215|0},${15+a*40|0},${50+a*180|0})`:`rgb(${15+a*40|0},${50+a*190|0},${70+a*185|0})`;}

function drawFrame(canvas,frame,viewMode,sz){
  if(!canvas||!frame)return;
  const ctx=canvas.getContext("2d");
  const data=viewMode==="deficit"?frame.deficit:frame.vort;
  const C=sz/SS;
  let mx=0;for(let i=0;i<SS*SS;i++){const v=Math.abs(data[i]);if(v>mx)mx=v;}
  if(mx<1e-10)mx=1;

  for(let y=0;y<SS;y++)for(let x=0;x<SS;x++){
    const v=data[y*SS+x];
    ctx.fillStyle=viewMode==="deficit"?hC(Math.min(1,(R0-1+Math.abs(v))*5)):vC(v);
    ctx.fillRect(x*C,y*C,C+.5,C+.5);
  }
  // Sources
  ctx.fillStyle="#ff3333";
  for(const s of(frame.mobPos||[])){ctx.beginPath();ctx.arc(s.x*sz,s.y*sz,4,0,6.28);ctx.fill();}
  ctx.strokeStyle="#ffffff88";ctx.lineWidth=1;
  for(const s of(frame.sources||[])){ctx.beginPath();ctx.arc(s.x*sz,s.y*sz,3,0,6.28);ctx.stroke();}
}

// Replay component
function Replay({result,test}){
  const[fi,setFi]=useState(0);
  const[view,setView]=useState("vort");
  const[playing,setPlaying]=useState(false);
  const cRef=useRef(null);
  const aRef=useRef(null);

  const frames=result.frames;
  const frame=frames[fi]||frames[0];
  const SZ=Math.min(280,typeof window!=="undefined"?window.innerWidth/2-40:280);

  useEffect(()=>{drawFrame(cRef.current,frame,view,SZ);},[fi,view,frame,SZ]);
  useEffect(()=>{
    if(!playing){if(aRef.current)clearInterval(aRef.current);return;}
    aRef.current=setInterval(()=>setFi(f=>(f+1)%frames.length),80);
    return()=>clearInterval(aRef.current);
  },[playing,frames.length]);

  const e=React.createElement;
  const B={background:"#161820",border:"1px solid #252830",color:"#b0b8c8",padding:"3px 8px",borderRadius:2,fontSize:9,cursor:"pointer",fontFamily:"inherit"};

  return e("div",{style:{display:"inline-block",verticalAlign:"top",marginRight:10,marginBottom:10}},
    e("div",{style:{fontSize:9,color:test.color,fontWeight:700,marginBottom:3}},test.name),
    e("canvas",{ref:cRef,width:SZ,height:SZ,style:{display:"block",borderRadius:3,border:"1px solid #1a1d26"}}),
    e("div",{style:{display:"flex",gap:3,marginTop:4,alignItems:"center"}},
      e("button",{onClick:()=>setPlaying(!playing),style:B},playing?"⏸":"▶"),
      e("input",{type:"range",min:0,max:frames.length-1,value:fi,onChange:ev=>setFi(+ev.target.value),style:{flex:1,accentColor:test.color}}),
      e("span",{style:{fontSize:8,color:"#5a6478",minWidth:35}},`t=${frame?.t||0}`)),
    e("div",{style:{display:"flex",gap:3,marginTop:3}},
      e("button",{onClick:()=>setView("vort"),style:{...B,...(view==="vort"?{background:"#1a2744",borderColor:"#3a6acc"}:{})}},"\u27F3 rot(J)"),
      e("button",{onClick:()=>setView("deficit"),style:{...B,...(view==="deficit"?{background:"#1a2744",borderColor:"#3a6acc"}:{})}},"\uD83C\uDF21 \u03B4")),
    e("div",{style:{fontSize:7.5,color:"#4a5468",marginTop:2}},
      `\u03A3|\u03C9|=${frame?.ms?.total?.toFixed(1)||0} V+${frame?.ms?.vp||0} V-${frame?.ms?.vm||0}`)
  );
}

function Box(p){const e=React.createElement;return e("div",{style:{background:"#0d1018",borderRadius:3,padding:8}},e("div",{style:{fontSize:8,color:"#5a6478"}},p.l),e("div",{style:{fontSize:p.big?20:15,fontWeight:700,color:p.c||"#dde1ea"}},p.v),p.s?e("div",{style:{fontSize:7.5,color:"#5a6478"}},p.s):null);}

export default function App(){
  const[busy,setBusy]=useState(false);
  const[prog,setProg]=useState("");
  const[results,setResults]=useState(null);

  const go=useCallback(()=>{
    setBusy(true);setResults(null);
    setProg("Test 1/4 : Profile radial (350 ticks)...");
    setTimeout(()=>{
      const r1=runTest(TESTS[0].config);
      setProg("Test 2/4 : Courants same sense...");
      setTimeout(()=>{
        const r2=runTest(TESTS[1].config);
        setProg("Test 3/4 : Courants opposite...");
        setTimeout(()=>{
          const r3=runTest(TESTS[2].config);
          setProg("Test 4/4 : Induction Faraday...");
          setTimeout(()=>{
            const r4=runTest3();
            const diff=(r2.avgFy1-r2.avgFy2)-(r3.avgFy1-r3.avgFy2);
            setResults({r1,r2,r3,r4,diff});
            setBusy(false);setProg("");
          },50);
        },50);
      },50);
    },50);
  },[]);

  const e=React.createElement;
  const W=Math.min(580,typeof window!=="undefined"?window.innerWidth-60:580),H=140;
  const BS={background:"#111318",border:"1px solid #252830",color:"#b0b8c8",padding:"6px 14px",borderRadius:3,fontSize:11.5,cursor:"pointer",fontFamily:"inherit"};

  return e("div",{style:{fontFamily:"'IBM Plex Mono',monospace",background:"#06070b",color:"#a0a8b8",minHeight:"100vh",padding:14}},
    e("div",{style:{maxWidth:720,margin:"0 auto"}},
      e("h1",{style:{fontSize:15,fontWeight:700,color:"#d8dde8",margin:"0 0 4px"}},"Tests of Maxwell — Drainage Lattice"),
      e("p",{style:{fontSize:9,color:"#50586a",margin:"0 0 4px"}},N+"\u00D7"+N+" \u00B7 mono-transfer 8-connexe \u00B7 boundaries R=R\u2080 \u00B7 replay visuel"),
      e("p",{style:{fontSize:8,color:"#3a4050",margin:"0 0 12px"}},"\u03BA="+KP+" \u03B1="+AL+" F_max="+FM+" \u00B7 snapshots all the 3-5 ticks"),

      e("button",{onClick:go,disabled:busy,style:{...BS,fontSize:13,padding:"10px 24px",background:busy?"#1a1d26":"#1a3060",borderColor:"#3a6acc",color:"#dde1ea",marginBottom:14}},
        busy?"\u23F3 Computation...":"\u25B6 Launch the 4 tests + enregistrer"),
      prog?e("div",{style:{fontSize:10,color:"#ffcc00",marginBottom:10}},prog):null,

      results?e(React.Fragment,null,
        // REPLAYS
        e("div",{style:{background:"#0a0c10",border:"1px solid #181c24",borderRadius:4,padding:12,marginBottom:14}},
          e("h2",{style:{fontSize:12,fontWeight:700,color:"#dde1ea",margin:"0 0 8px"}},"Replay visuel"),
          e("div",{style:{display:"flex",flexWrap:"wrap",gap:6}},
            e(Replay,{result:results.r1,test:TESTS[0]}),
            e(Replay,{result:results.r2,test:TESTS[1]}),
            e(Replay,{result:results.r3,test:TESTS[2]}),
            e(Replay,{result:results.r4,test:TESTS[3]}))),

        // TEST 1 RESULTS
        e("div",{style:{background:"#0a0c10",border:"1px solid #181c24",borderRadius:4,padding:14,marginBottom:14}},
          e("h2",{style:{fontSize:13,fontWeight:700,color:"#66bbff",margin:"0 0 6px"}},"Test 1 — Profile radial |rot(J)|"),
          e("svg",{width:W,height:H,style:{background:"#080a0f",borderRadius:3,marginBottom:8}},
            (()=>{
              const pts=results.r1.profile.filter(p=>p.density>0);
              const vals=pts.filter(p=>p.density>1e-12);
              if(vals.length<3)return e("text",{x:W/2,y:H/2,fill:"#666",fontSize:11,textAnchor:"middle"},"Signal weak");
              const lrs=vals.map(p=>Math.log(p.r)),lvs=vals.map(p=>Math.log(p.density));
              const mnR=Math.min(...lrs),mxR=Math.max(...lrs),mnV=Math.min(...lvs),mxV=Math.max(...lvs);
              const rR=mxR-mnR||1,rV=mxV-mnV||1;
              const cs=vals.map((p,i)=>e("circle",{key:i,cx:30+((Math.log(p.r)-mnR)/rR)*(W-60),cy:H-20-((Math.log(p.density)-mnV)/rV)*(H-40),r:3,fill:"#66bbff",opacity:.8}));
              const ref=[];for(let i=0;i<50;i++){const lr=mnR+(i/49)*rR,lv=mxV-(lr-mnR);const py=H-20-((lv-mnV)/rV)*(H-40);if(py>5&&py<H-5)ref.push(`${30+(i/49)*(W-60)},${py}`);}
              const fit=[];const sl=results.r1.exp,ic=(lvs.reduce((a,b)=>a+b,0)-sl*lrs.reduce((a,b)=>a+b,0))/vals.length;
              for(let i=0;i<50;i++){const lr=mnR+(i/49)*rR,lv=sl*lr+ic;const py=H-20-((lv-mnV)/rV)*(H-40);if(py>5&&py<H-5)fit.push(`${30+(i/49)*(W-60)},${py}`);}
              return[...cs,ref.length>1?e("polyline",{key:"r",points:ref.join(" "),fill:"none",stroke:"#ff884466",strokeWidth:1.5,strokeDasharray:"5,3"}):null,
                fit.length>1?e("polyline",{key:"f",points:fit.join(" "),fill:"none",stroke:"#44ff8866",strokeWidth:1.5}):null,
                e("text",{key:"a",x:W-130,y:12,fill:"#ff8844",fontSize:8,fontFamily:"monospace"},"--- 1/r"),
                e("text",{key:"b",x:W-130,y:23,fill:"#44ff88",fontSize:8,fontFamily:"monospace"},"\u2014 fit: "+results.r1.exp.toFixed(2)),
                e("text",{key:"c",x:W-130,y:34,fill:"#66bbff",fontSize:8,fontFamily:"monospace"},"\u25CF measure")];
            })()),
          e("div",{style:{display:"grid",gridTemplateColumns:"1fr 1fr 1fr",gap:8}},
            e(Box,{l:"Exposant",v:results.r1.exp.toFixed(2),c:Math.abs(results.r1.exp+1)<.5?"#44ff88":"#ff8844",big:true}),
            e(Box,{l:"Expected",v:"\u22121.00",c:"#6a7484",big:true}),
            e(Box,{l:"\u00C9cart",v:Math.abs(results.r1.exp+1).toFixed(2),c:Math.abs(results.r1.exp+1)<.3?"#44ff88":"#ff8844",big:true}))),

        // TEST 2 RESULTS
        e("div",{style:{background:"#0a0c10",border:"1px solid #181c24",borderRadius:4,padding:14,marginBottom:14}},
          e("h2",{style:{fontSize:13,fontWeight:700,color:"#ff70aa",margin:"0 0 6px"}},"Test 2 — Force between courants"),
          e("div",{style:{display:"grid",gridTemplateColumns:"1fr 1fr 1fr",gap:8,marginBottom:8}},
            e(Box,{l:"F_net m\u00EAme sense",v:(results.r2.avgFy1-results.r2.avgFy2).toExponential(2),c:(results.r2.avgFy1-results.r2.avgFy2)>0?"#44ff88":"#ff6666"}),
            e(Box,{l:"F_net oppos\u00E9s",v:(results.r3.avgFy1-results.r3.avgFy2).toExponential(2),c:(results.r3.avgFy1-results.r3.avgFy2)>0?"#44ff88":"#ff6666"}),
            e(Box,{l:"Diff\u00E9rentiel (\u2192\u2192)\u2212(\u2192\u2190)",v:results.diff.toExponential(2),c:results.diff>1e-5?"#44ff88":results.diff<-1e-5?"#ff6666":"#888",big:true,
              s:results.diff>1e-5?"Attraction magn\u00E9tique":results.diff<-1e-5?"R\u00E9pulsion":"Neutre"}))),

        // TEST 3 RESULTS
        e("div",{style:{background:"#0a0c10",border:"1px solid #181c24",borderRadius:4,padding:14,marginBottom:14}},
          e("h2",{style:{fontSize:13,fontWeight:700,color:"#ffcc00",margin:"0 0 6px"}},"Test 3 — Induction of Faraday"),
          e("svg",{width:W,height:H,style:{background:"#080a0f",borderRadius:3,marginBottom:8}},
            (()=>{
              const h=results.r4.metrics;if(h.length<2)return null;
              const mxV=Math.max(...h.map(d=>d.vort))||1,mxG=Math.max(...h.map(d=>d.grad))||1;
              const vP=h.map((d,i)=>`${(i/(h.length-1))*W},${H-8-(d.vort/mxV)*(H-16)}`).join(" ");
              const gP=h.map((d,i)=>`${(i/(h.length-1))*W},${H-8-(d.grad/mxG)*(H-16)}`).join(" ");
              const b1=30/(h.length-1)*W,b2=130/(h.length-1)*W;
              return[e("rect",{key:"bg",x:b1,y:0,width:b2-b1,height:H,fill:"rgba(255,200,50,0.04)"}),
                e("line",{key:"l1",x1:b1,y1:0,x2:b1,y2:H,stroke:"#ffcc0044"}),
                e("line",{key:"l2",x1:b2,y1:0,x2:b2,y2:H,stroke:"#ffcc0044"}),
                e("text",{key:"t1",x:b1+3,y:11,fill:"#ffcc0077",fontSize:7,fontFamily:"monospace"},"ON"),
                e("text",{key:"t2",x:b2+3,y:11,fill:"#ffcc0077",fontSize:7,fontFamily:"monospace"},"OFF"),
                e("polyline",{key:"v",points:vP,fill:"none",stroke:"#ff70aa",strokeWidth:1.5}),
                e("polyline",{key:"g",points:gP,fill:"none",stroke:"#66bbff",strokeWidth:1.5}),
                e("text",{key:"lv",x:W-110,y:H-12,fill:"#ff70aa",fontSize:8,fontFamily:"monospace"},"\u2014 \u03A3|rot(J)|"),
                e("text",{key:"lg",x:W-110,y:H-2,fill:"#66bbff",fontSize:8,fontFamily:"monospace"},"\u2014 |\u2207R| sondes")];
            })()),
          e("div",{style:{display:"grid",gridTemplateColumns:"1fr 1fr 1fr",gap:8}},
            e(Box,{l:"Corr\u00E9lation",v:results.r4.cor.toFixed(3),c:Math.abs(results.r4.cor)>.3?"#44ff88":"#888",big:true}),
            e(Box,{l:"Pic rot(J)",v:"t="+results.r4.vpT,c:"#ff70aa"}),
            e(Box,{l:"Pic \u2207R",v:"t="+results.r4.gpT,c:"#66bbff",s:"D\u00E9lai: "+(results.r4.del>0?"+":"")+results.r4.del}))),

        // SYNTHESIS
        e("div",{style:{background:"#0d1018",border:"1px solid #1e2234",borderRadius:4,padding:16}},
          e("h2",{style:{fontSize:14,fontWeight:700,color:"#dde1ea",margin:"0 0 10px"}},"Synth\u00E8se"),
          e("table",{style:{width:"100%",borderCollapse:"collapse",fontSize:10.5}},
            e("tbody",null,
              e("tr",{style:{borderBottom:"1px solid #1e2234"}},
                e("td",{style:{padding:8,color:"#66bbff",fontWeight:700}},"1. rot(J) \u221D 1/r"),
                e("td",{style:{padding:8,color:"#8890a4"}},"exp="+results.r1.exp.toFixed(2)),
                e("td",{style:{padding:8,textAlign:"right"}},e("span",{style:{fontSize:16,fontWeight:700,color:Math.abs(results.r1.exp+1)<.5?"#44ff88":"#ff8844"}},Math.abs(results.r1.exp+1)<.3?"\u2713":Math.abs(results.r1.exp+1)<.5?"\u26A0":"\u2717"))),
              e("tr",{style:{borderBottom:"1px solid #1e2234"}},
                e("td",{style:{padding:8,color:"#ff70aa",fontWeight:700}},"2. Force courants"),
                e("td",{style:{padding:8,color:"#8890a4"}},"diff="+results.diff.toExponential(2)),
                e("td",{style:{padding:8,textAlign:"right"}},e("span",{style:{fontSize:16,fontWeight:700,color:results.diff>1e-5?"#44ff88":"#ffcc00"}},results.diff>1e-5?"\u2713":"\u26A0"))),
              e("tr",null,
                e("td",{style:{padding:8,color:"#ffcc00",fontWeight:700}},"3. Induction"),
                e("td",{style:{padding:8,color:"#8890a4"}},"cor="+results.r4.cor.toFixed(2)+", \u0394t="+results.r4.del),
                e("td",{style:{padding:8,textAlign:"right"}},e("span",{style:{fontSize:16,fontWeight:700,color:Math.abs(results.r4.cor)>.3&&results.r4.del>0?"#44ff88":"#ffcc00"}},Math.abs(results.r4.cor)>.3&&results.r4.del>0?"\u2713":"\u26A0"))))))
      ):null
    )
  );
}

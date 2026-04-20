// ============================================================
// Original author: Stanislas Dewavrin
// Discrete Dynamic Drainage (DDD) — https://github.com/stanislasdewavrin/ddd
// ============================================================

import { useState, useEffect, useRef, useCallback } from "react";

const N = 70;
const R0 = 1.0;
const R_MIN = 0.005;
const KAPPA = 0.08;
const ALPHA_FLUX = 0.25;
const F_MAX = 0.05;
const TICKS = 300;

function idx(x,y){return y*N+x;}
const DIRS=[[1,0,1],[-1,0,1],[0,1,1],[0,-1,1],[1,1,.7071],[-1,1,.7071],[1,-1,.7071],[-1,-1,.7071]];
function chi(r){return Math.max(0,Math.min(1,(r-R_MIN)/(R0-R_MIN)));}
function gR(R,x,y){return(x<0||x>=N||y<0||y>=N)?R0:R[idx(x,y)];}
function gD(R,x,y){return(x<0||x>=N||y<0||y>=N)?0:R0-R[idx(x,y)];}
function wrap(a){while(a>Math.PI)a-=2*Math.PI;while(a<-Math.PI)a+=2*Math.PI;return a;}

function makeState(){
  const n=N*N;
  return{R:new Float64Array(n).fill(R0),Jx:new Float64Array(n),Jy:new Float64Array(n),Jmag:new Float64Array(n),vortJ:new Float64Array(n),phase:new Float64Array(n)};
}

// transferMode: "mono" = single best neighbor, "multi" = distribute to all
function step(state,sources,mobile,transferMode){
  const{R}=state,n=N*N;
  const delta=new Float64Array(n),ch=new Float64Array(n),Rn=new Float64Array(R);
  const Jx=new Float64Array(n),Jy=new Float64Array(n),Jmag=new Float64Array(n);
  for(let i=0;i<n;i++){ch[i]=chi(R[i]);delta[i]=R0-R[i];}

  const allSrc=[...sources];
  if(mobile&&mobile.one)allSrc.push({x:mobile.x,y:mobile.y,energy:mobile.e});

  for(const s of allSrc){
    const sx=Math.round(s.x),sy=Math.round(s.y);
    if(sx<0||sx>=N||sy<0||sy>=N)continue;
    const si=idx(sx,sy);
    Rn[si]=Math.max(R_MIN,Rn[si]-KAPPA*s.energy*ch[si]*ch[si]);
  }

  if(transferMode==="mono"){
    // MONO: each node transfers to ONE neighbor with greatest weighted delta diff
    for(let y=0;y<N;y++)for(let x=0;x<N;x++){
      const i=idx(x,y),di=delta[i];
      let bd=0,bj=-1,bg=false,bx=0,by=0;
      for(let d=0;d<8;d++){
        const nx=x+DIRS[d][0],ny=y+DIRS[d][1],w=DIRS[d][2];
        const diff=(di-gD(R,nx,ny))*w;
        if(diff>bd){bd=diff;bg=(nx<0||nx>=N||ny<0||ny>=N);bj=bg?-1:idx(nx,ny);bx=DIRS[d][0];by=DIRS[d][1];}
      }
      if(bd>1e-12){
        const f=Math.min(F_MAX,ALPHA_FLUX*bd);
        Rn[i]+=f;if(!bg&&bj>=0)Rn[bj]-=f;
        const ds=Math.sqrt(bx*bx+by*by);
        Jx[i]=f*bx/ds;Jy[i]=f*by/ds;Jmag[i]=f;
      }
    }
  } else {
    // MULTI: each node distributes flux to ALL neighbors with positive delta diff
    for(let y=0;y<N;y++)for(let x=0;x<N;x++){
      const i=idx(x,y),di=delta[i];
      let totalJx=0,totalJy=0,totalF=0;
      for(let d=0;d<8;d++){
        const nx=x+DIRS[d][0],ny=y+DIRS[d][1],w=DIRS[d][2];
        const dj=gD(R,nx,ny);
        const diff=(di-dj)*w;
        if(diff>1e-12){
          const f=Math.min(F_MAX,ALPHA_FLUX*diff);
          const ghost=(nx<0||nx>=N||ny<0||ny>=N);
          Rn[i]+=f;if(!ghost)Rn[idx(nx,ny)]-=f;
          const ds=Math.sqrt(DIRS[d][0]**2+DIRS[d][1]**2);
          totalJx+=f*DIRS[d][0]/ds;totalJy+=f*DIRS[d][1]/ds;totalF+=f;
        }
      }
      Jx[i]=totalJx;Jy[i]=totalJy;Jmag[i]=Math.sqrt(totalJx*totalJx+totalJy*totalJy);
    }
  }

  for(let i=0;i<n;i++)Rn[i]=Math.min(R0,Math.max(R_MIN,Rn[i]));

  // Phase from grad R
  const phase=new Float64Array(n);
  for(let y=0;y<N;y++)for(let x=0;x<N;x++){
    const i=idx(x,y),ri=Rn[i];let ax=0,ay=0;
    for(let d=0;d<8;d++){const w=DIRS[d][2];ax+=(gR(Rn,x+DIRS[d][0],y+DIRS[d][1])-ri)*w*DIRS[d][0];ay+=(gR(Rn,x+DIRS[d][0],y+DIRS[d][1])-ri)*w*DIRS[d][1];}
    if(ax*ax+ay*ay>1e-28)phase[i]=Math.atan2(ay,ax);
  }

  // Vorticity of J
  const Ja=new Float64Array(n);
  for(let i=0;i<n;i++)Ja[i]=Jmag[i]>1e-14?Math.atan2(Jy[i],Jx[i]):NaN;
  const vortJ=new Float64Array(n);
  for(let y=0;y<N-1;y++)for(let x=0;x<N-1;x++){
    const a=[Ja[idx(x,y)],Ja[idx(x+1,y)],Ja[idx(x+1,y+1)],Ja[idx(x,y+1)]];
    let v=0,cnt=0;for(let k=0;k<4;k++)if(!isNaN(a[k]))cnt++;
    if(cnt>=3){for(let k=0;k<4;k++){const k2=(k+1)%4;if(!isNaN(a[k])&&!isNaN(a[k2]))v+=wrap(a[k2]-a[k]);}vortJ[idx(x,y)]=v/(2*Math.PI);}
  }
  return{R:Rn,Jx,Jy,Jmag,vortJ,phase};
}

function meas(st){
  let total=0,mx=0,vp=0,vm=0,maxDef=0;
  for(let i=0;i<N*N;i++){const v=st.vortJ[i],a=Math.abs(v);total+=a;if(a>mx)mx=a;if(v>.15)vp++;if(v<-.15)vm++;const d=R0-st.R[i];if(d>maxDef)maxDef=d;}
  return{total,mx,vp,vm,maxDef};
}

const SCENARIOS=[
  {id:"static",name:"Mass fixed",src:[{x:35,y:35,energy:2}],mob:null,color:"#66bbff"},
  {id:"mobile_slow",name:"Mobile v=0.5",src:[],mob:{one:true,x:10,y:35,vx:.5,vy:0,e:2},color:"#ffcc00"},
  {id:"mobile_fast",name:"Mobile v=1.0",src:[],mob:{one:true,x:10,y:35,vx:1,vy:0,e:2},color:"#ff8844"},
  {id:"dipole",name:"Dipole",src:[{x:28,y:35,energy:2.5},{x:42,y:35,energy:.5}],mob:null,color:"#ff70aa"},
  {id:"quad",name:"Quadrupole",src:[{x:25,y:25,energy:2},{x:45,y:25,energy:.5},{x:25,y:45,energy:.5},{x:45,y:45,energy:2}],mob:null,color:"#aa88ff"},
];

function runAll(transferMode){
  const out=[];
  for(const sc of SCENARIOS){
    let st=makeState();
    const mob=sc.mob?{...sc.mob}:null;
    const hist=[];
    for(let t=0;t<TICKS;t++){
      st=step(st,sc.src,mob,transferMode);
      if(mob&&mob.one){
        mob.x+=mob.vx;mob.y+=mob.vy;
        if(mob.x<2||mob.x>N-3)mob.vx=-mob.vx;
        if(mob.y<2||mob.y>N-3)mob.vy=-mob.vy;
        mob.x=Math.max(2,Math.min(N-3,mob.x));mob.y=Math.max(2,Math.min(N-3,mob.y));
      }
      if(t%3===0)hist.push({t,...meas(st)});
    }
    const f=meas(st);
    const last=hist.slice(-7);
    const avg=last.reduce((s,h)=>s+h.total,0)/last.length;
    const avgMx=last.reduce((s,h)=>s+h.mx,0)/last.length;
    out.push({sc,hist,final:f,avg,avgMx,state:st});
  }
  return out;
}

// Drawing
function heatC(t){let r,g,b;if(t<.25){const s=t/.25;r=10;g=40+s*200|0;b=80+s*175|0;}else if(t<.5){const s=(t-.25)/.25;r=10+s*40|0;g=210+s*45|0;b=255-s*155|0;}else if(t<.75){const s=(t-.5)/.25;r=50+s*205|0;g=255-s*30|0;b=100-s*80|0;}else{const s=(t-.75)/.25;r=255;g=225-s*200|0;b=20-s*20|0;}return[r,g,b];}
function vortC(v){const a=Math.min(1,Math.abs(v)*3);if(a<.03)return[10,12,20];return v>0?[40+a*215|0,15+a*40|0,50+a*180|0]:[15+a*40|0,50+a*190|0,70+a*185|0];}
function phaseC(ph,c){const h=((ph*180/Math.PI)+360)%360,h6=h/60,s=.82,l=.10+c*.58,C=(1-Math.abs(2*l-1))*s,X=C*(1-Math.abs(h6%2-1)),m=l-C/2;let r=0,g=0,b=0;if(h6<1){r=C;g=X;}else if(h6<2){r=X;g=C;}else if(h6<3){g=C;b=X;}else if(h6<4){g=X;b=C;}else if(h6<5){r=X;b=C;}else{r=C;b=X;}return[(r+m)*255|0,(g+m)*255|0,(b+m)*255|0];}
function fluxC(j,mx){if(mx<1e-12)return[10,12,20];const t=Math.min(1,j/mx);if(t<.02)return[10,12,20];return[20+t*235|0,40+t*215|0,15+t*100|0];}

function drawSt(canvas,st,mode,W){
  if(!canvas||!st)return;
  const ctx=canvas.getContext("2d"),C=W/N;
  const img=ctx.createImageData(W,W),p=img.data;
  let mD=0,mJ=0;
  for(let i=0;i<N*N;i++){const d=R0-st.R[i];if(d>mD)mD=d;if(st.Jmag[i]>mJ)mJ=st.Jmag[i];}
  if(mD<1e-10)mD=1;
  for(let y=0;y<N;y++)for(let x=0;x<N;x++){
    const i=idx(x,y);let cr,cg,cb;const c=chi(st.R[i]);
    if(mode==="heat"){const t=Math.min(1,(R0-st.R[i])/mD);if(t<.01){cr=10;cg=12;cb=20;}else[cr,cg,cb]=heatC(t);}
    else if(mode==="phase")[cr,cg,cb]=phaseC(st.phase[i],c);
    else if(mode==="flux")[cr,cg,cb]=fluxC(st.Jmag[i],mJ);
    else[cr,cg,cb]=vortC(st.vortJ[i]);
    const px0=Math.floor(x*C),py0=Math.floor(y*C),px1=Math.floor((x+1)*C),py1=Math.floor((y+1)*C);
    for(let py=py0;py<py1;py++)for(let px=px0;px<px1;px++){const off=(py*W+px)*4;p[off]=cr;p[off+1]=cg;p[off+2]=cb;p[off+3]=255;}
  }
  ctx.putImageData(img,0,0);
  if(mode==="vort"){
    ctx.textAlign="center";ctx.textBaseline="middle";ctx.font=`bold ${Math.max(4,C|0)}px monospace`;
    for(let y=0;y<N-1;y++)for(let x=0;x<N-1;x++){const v=st.vortJ[idx(x,y)];if(Math.abs(v)>.15){ctx.fillStyle=v>0?"#ff70aa":"#60ddff";ctx.fillText(v>0?"+":"−",(x+1)*C,(y+1)*C);}}
  }
}

export default function App(){
  const[tab,setTab]=useState("bench");
  const[monoRes,setMonoRes]=useState(null);
  const[multiRes,setMultiRes]=useState(null);
  const[benchRunning,setBenchRunning]=useState(false);
  const[progress,setProgress]=useState("");
  const[thumbMode,setThumbMode]=useState("vort");

  // Interactive
  const[st,setSt]=useState(null);
  const[src,setSrc]=useState([]);
  const[tick,setTick]=useState(0);
  const[run,setRun]=useState(false);
  const[spd,setSpd]=useState(3);
  const[mode,setMode]=useState("vort");
  const[xferMode,setXferMode]=useState("mono");
  const[mobOn,setMobOn]=useState(false);
  const[mP,setMP]=useState({x:10,y:35});
  const[mVx,setMVx]=useState(.5);
  const[mVy,setMVy]=useState(0);
  const[mE,setME]=useState(2);
  const cRef=useRef(null),aRef=useRef(null),sRef=useRef(null),srcR=useRef([]),mRef=useRef({one:false,x:10,y:35,vx:.5,vy:0,e:2});

  const CL=Math.max(5,Math.floor(Math.min(400,typeof window!=="undefined"?window.innerWidth-60:400)/N));
  const SZ=CL*N;

  useEffect(()=>{const g=makeState();setSt(g);sRef.current=g;srcR.current=[];},[]);
  useEffect(()=>{mRef.current={one:mobOn,x:mP.x,y:mP.y,vx:mVx,vy:mVy,e:mE};},[mobOn,mP,mVx,mVy,mE]);

  const doTick=useCallback(()=>{
    const s=sRef.current;if(!s)return;
    const m=mRef.current;
    const next=step(s,srcR.current,m.one?m:null,xferMode);
    sRef.current=next;
    if(m.one){let nx=m.x+m.vx,ny=m.y+m.vy,nvx=m.vx,nvy=m.vy;if(nx<2||nx>N-3)nvx=-nvx;if(ny<2||ny>N-3)nvy=-nvy;nx=Math.max(2,Math.min(N-3,nx));ny=Math.max(2,Math.min(N-3,ny));mRef.current={...m,x:nx,y:ny,vx:nvx,vy:nvy};setMP({x:nx,y:ny});setMVx(nvx);setMVy(nvy);}
    setSt(next);setTick(t=>t+1);
  },[xferMode]);
  const doN=useCallback(n=>{for(let i=0;i<n;i++)doTick();},[doTick]);

  useEffect(()=>{if(!run){if(aRef.current)clearInterval(aRef.current);return;}aRef.current=setInterval(()=>{for(let i=0;i<spd;i++)doTick();},30);return()=>clearInterval(aRef.current);},[run,spd,doTick]);
  useEffect(()=>{if(tab!=="interactive")return;const c=cRef.current,s=sRef.current;if(!c||!s)return;drawSt(c,s,mode,SZ);const ctx=c.getContext("2d"),C=SZ/N;const m=mRef.current;if(m.one){ctx.fillStyle="#ffcc00";ctx.beginPath();ctx.arc(m.x*C+C/2,m.y*C+C/2,C*.5,0,Math.PI*2);ctx.fill();}ctx.strokeStyle="#fff";ctx.lineWidth=1;for(const s2 of srcR.current){ctx.beginPath();ctx.arc(s2.x*C+C/2,s2.y*C+C/2,C*.4,0,Math.PI*2);ctx.stroke();}},[st,mode,tab]);

  const iReset=useCallback(()=>{setRun(false);const g=makeState();setSt(g);sRef.current=g;setTick(0);setSrc([]);srcR.current=[];setMP({x:10,y:35});setMVx(.5);setMVy(0);mRef.current={one:mobOn,x:10,y:35,vx:.5,vy:0,e:2};},[mobOn]);
  const iPreset=k=>{iReset();if(k==="static"){setMobOn(false);mRef.current.one=false;const d=[{x:35,y:35,energy:2}];setSrc(d);srcR.current=d;}else if(k==="mobile"){setMobOn(true);mRef.current={one:true,x:10,y:35,vx:.5,vy:0,e:2};}else if(k==="quad"){setMobOn(false);mRef.current.one=false;const d=[{x:25,y:25,energy:2},{x:45,y:25,energy:.5},{x:25,y:45,energy:.5},{x:45,y:45,energy:2}];setSrc(d);srcR.current=d;}};

  const runBench=useCallback(()=>{
    setBenchRunning(true);setMonoRes(null);setMultiRes(null);
    setTimeout(()=>{
      setProgress("Mono-transfert...");
      const mono=runAll("mono");
      setMonoRes(mono);
      setProgress("Multi-transfert...");
      setTimeout(()=>{
        const multi=runAll("multi");
        setMultiRes(multi);
        setBenchRunning(false);setProgress("");
      },50);
    },50);
  },[]);

  const ms=st?meas(st):{total:0,mx:0,vp:0,vm:0};
  const B={background:"#111318",border:"1px solid #252830",color:"#b0b8c8",padding:"4px 8px",borderRadius:3,fontSize:9.5,cursor:"pointer",fontFamily:"inherit"};
  const BA={...B,background:"#162244",borderColor:"#3a6acc"};

  const renderTable=(res,label,accent)=>{
    if(!res)return null;
    return(<div style={{marginBottom:14}}>
      <div style={{fontSize:11,fontWeight:700,color:accent,marginBottom:6}}>{label}</div>
      <table style={{width:"100%",borderCollapse:"collapse",fontSize:9}}>
        <thead><tr style={{borderBottom:"1px solid #252830"}}>
          <th style={{textAlign:"left",padding:"4px 5px",color:"#6a7484"}}>Scenario</th>
          <th style={{textAlign:"right",padding:"4px 5px",color:"#6a7484"}}>Σ|rot(J)| moy</th>
          <th style={{textAlign:"right",padding:"4px 5px",color:"#6a7484"}}>max|ω|</th>
          <th style={{textAlign:"right",padding:"4px 5px",color:"#6a7484"}}>V+</th>
          <th style={{textAlign:"right",padding:"4px 5px",color:"#6a7484"}}>V−</th>
        </tr></thead>
        <tbody>{res.map((r,i)=><tr key={i} style={{borderBottom:"1px solid #14161c"}}>
          <td style={{padding:"4px 5px",color:r.sc.color,fontWeight:600,fontSize:9}}>{r.sc.name}</td>
          <td style={{textAlign:"right",padding:"4px 5px",color:"#dde1ea",fontWeight:700}}>{r.avg.toFixed(3)}</td>
          <td style={{textAlign:"right",padding:"4px 5px",color:"#b0b8c8"}}>{r.avgMx.toFixed(4)}</td>
          <td style={{textAlign:"right",padding:"4px 5px",color:"#ff70aa"}}>{r.final.vp}</td>
          <td style={{textAlign:"right",padding:"4px 5px",color:"#60ddff"}}>{r.final.vm}</td>
        </tr>)}</tbody>
      </table>
    </div>);
  };

  const renderChart=(res,label,h)=>{
    if(!res)return null;
    let mx=0;for(const r of res)for(const hh of r.hist)if(hh.total>mx)mx=hh.total;
    if(mx<.001)mx=1;
    const w=Math.min(680,SZ+200);
    return(<div style={{marginBottom:10}}>
      <div style={{fontSize:9,color:"#6a7484",marginBottom:3}}>{label}</div>
      <svg width={w} height={h} style={{background:"#080a0f",borderRadius:3}}>
        {res.map((r,ri)=>{
          const pts=r.hist.map((hh,i)=>`${(i/(r.hist.length-1))*w},${h-5-(hh.total/mx)*(h-10)}`).join(" ");
          return <polyline key={ri} points={pts} fill="none" stroke={r.sc.color} strokeWidth="1.5" opacity=".8"/>;
        })}
      </svg>
    </div>);
  };

  const renderThumbs=(res,label)=>{
    if(!res)return null;
    return(<div style={{marginBottom:10}}>
      <div style={{fontSize:9,color:"#6a7484",marginBottom:4}}>{label}</div>
      <div style={{display:"flex",flexWrap:"wrap",gap:6}}>
        {res.map((r,i)=><div key={i}>
          <canvas ref={el=>{if(el)drawSt(el,r.state,thumbMode,120);}} width={120} height={120} style={{display:"block",borderRadius:2,border:`1px solid ${r.sc.color}33`}}/>
          <div style={{fontSize:7,color:r.sc.color,textAlign:"center",marginTop:1}}>{r.sc.name}</div>
        </div>)}
      </div>
    </div>);
  };

  return(
    <div style={{fontFamily:"'IBM Plex Mono',monospace",background:"#06070b",color:"#a0a8b8",minHeight:"100vh",padding:12}}>
      <div style={{maxWidth:740,margin:"0 auto"}}>
        <h1 style={{fontSize:14,fontWeight:700,color:"#d8dde8",margin:"0 0 1px"}}>Drainage Lattice — Mono vs Multi transfert</h1>
        <p style={{fontSize:8.5,color:"#50586a",margin:"0 0 10px"}}>The mono-transfer (1 neighbor) product-it of the magnetism emergent there where the multi-transfert (all neighbors) n'en product not ?</p>

        <div style={{display:"flex",gap:0,marginBottom:12}}>
          <button onClick={()=>setTab("bench")} style={{...B,borderRadius:"3px 0 0 3px",...(tab==="bench"?{background:"#162244",borderColor:"#3a6acc",color:"#dde1ea"}:{})}}>Test bench</button>
          <button onClick={()=>setTab("interactive")} style={{...B,borderRadius:"0 3px 3px 0",borderLeft:"none",...(tab==="interactive"?{background:"#162244",borderColor:"#3a6acc",color:"#dde1ea"}:{})}}>Interactif</button>
        </div>

        {tab==="bench"&&<>
          <div style={{background:"#0b0d14",border:"1px solid #1e2030",borderRadius:4,padding:14,marginBottom:14}}>
            <div style={{fontSize:11,color:"#dde1ea",fontWeight:700,marginBottom:4}}>Protocole comparatif</div>
            <p style={{fontSize:9,color:"#6a7484",lineHeight:1.7,margin:"0 0 8px"}}>
              Each scenario runs twice : once in <b style={{color:"#44ff88"}}>mono-transfer</b> (1 single neighbor by tick)
              and once in <b style={{color:"#ff8844"}}>multi-transfert</b> (flux distributed to all the neighbors).
              If rot(J) ≠ 0 uniquement in mono-transfer, it is the discrete constraint "only one choice" that produces magnetism.
            </p>
            <button onClick={runBench} disabled={benchRunning} style={{...B,fontSize:12,padding:"8px 22px",background:benchRunning?"#1a1d26":"#1a3060",borderColor:"#3a6acc",color:"#dde1ea"}}>
              {benchRunning?"⏳ En cours...":"▶ Launch the tests comparatifs"}
            </button>
            {progress&&<span style={{fontSize:9,color:"#ffcc00",marginLeft:10}}>{progress}</span>}
          </div>

          {monoRes&&multiRes&&<>
            {/* Side by side tables */}
            <div style={{display:"grid",gridTemplateColumns:"1fr 1fr",gap:12,marginBottom:14}}>
              <div style={{background:"#0a0c10",border:"1px solid #181c24",borderRadius:4,padding:10}}>
                {renderTable(monoRes,"MONO-TRANSFER (1 neighbor)","#44ff88")}
              </div>
              <div style={{background:"#0a0c10",border:"1px solid #181c24",borderRadius:4,padding:10}}>
                {renderTable(multiRes,"MULTI-TRANSFER (all neighbors)","#ff8844")}
              </div>
            </div>

            {/* Charts */}
            <div style={{background:"#0a0c10",border:"1px solid #181c24",borderRadius:4,padding:10,marginBottom:14}}>
              {renderChart(monoRes,"Σ|rot(J)| — Mono-transfert",90)}
              {renderChart(multiRes,"Σ|rot(J)| — Multi-transfert",90)}
              <div style={{display:"flex",flexWrap:"wrap",gap:8,marginTop:4}}>
                {SCENARIOS.map((sc,i)=><span key={i} style={{fontSize:7.5,color:sc.color}}>■ {sc.name}</span>)}
              </div>
            </div>

            {/* Thumbnails */}
            <div style={{background:"#0a0c10",border:"1px solid #181c24",borderRadius:4,padding:10,marginBottom:14}}>
              <div style={{display:"flex",gap:3,marginBottom:8}}>
                {[["vort","rot(J)"],["heat","Deficit"],["phase","Phase"],["flux","Flux"]].map(([k,l])=>
                  <button key={k} onClick={()=>setThumbMode(k)} style={thumbMode===k?BA:B}>{l}</button>)}
              </div>
              {renderThumbs(monoRes,"State final — Mono-transfert")}
              {renderThumbs(multiRes,"State final — Multi-transfert")}
            </div>

            {/* Analysis */}
            <div style={{background:"#0a0c10",border:"1px solid #181c24",borderRadius:4,padding:14,marginBottom:14}}>
              <div style={{fontSize:12,fontWeight:700,color:"#dde1ea",marginBottom:8}}>Analyse comparative</div>
              {(()=>{
                const monoSt=monoRes.find(r=>r.sc.id==="static");
                const monoMob=monoRes.find(r=>r.sc.id==="mobile_slow");
                const monoFast=monoRes.find(r=>r.sc.id==="mobile_fast");
                const multiSt=multiRes.find(r=>r.sc.id==="static");
                const multiMob=multiRes.find(r=>r.sc.id==="mobile_slow");
                const multiFast=multiRes.find(r=>r.sc.id==="mobile_fast");
                const monoRatio=monoSt.avg>.001?monoMob.avg/monoSt.avg:0;
                const multiRatio=multiSt.avg>.001?multiMob.avg/multiSt.avg:0;
                const monoSpeedR=monoMob.avg>.001?monoFast.avg/monoMob.avg:0;
                const multiSpeedR=multiMob.avg>.001?multiFast.avg/multiMob.avg:0;
                const monoMag=monoRatio>2;
                const multiMag=multiRatio>2;

                return(<div style={{fontSize:9,lineHeight:2.2,color:"#8890a4"}}>
                  <div style={{display:"grid",gridTemplateColumns:"1fr 1fr",gap:16}}>
                    <div>
                      <div style={{fontWeight:700,color:"#44ff88",marginBottom:4}}>MONO-TRANSFER</div>
                      <div>Fixed: Σ|ω| = <b>{monoSt.avg.toFixed(3)}</b></div>
                      <div>Mobile v=0.5: Σ|ω| = <b>{monoMob.avg.toFixed(3)}</b></div>
                      <div>Mobile v=1.0: Σ|ω| = <b>{monoFast.avg.toFixed(3)}</b></div>
                      <div>Ratio mobile/fixed: <b style={{color:monoMag?"#44ff88":"#ff6666",fontSize:13}}>{monoRatio.toFixed(1)}×</b></div>
                      <div>Ratio v1.0/v0.5: <b style={{fontSize:12}}>{monoSpeedR.toFixed(1)}×</b></div>
                    </div>
                    <div>
                      <div style={{fontWeight:700,color:"#ff8844",marginBottom:4}}>MULTI-TRANSFER</div>
                      <div>Fixed: Σ|ω| = <b>{multiSt.avg.toFixed(3)}</b></div>
                      <div>Mobile v=0.5: Σ|ω| = <b>{multiMob.avg.toFixed(3)}</b></div>
                      <div>Mobile v=1.0: Σ|ω| = <b>{multiFast.avg.toFixed(3)}</b></div>
                      <div>Ratio mobile/fixed: <b style={{color:multiMag?"#44ff88":"#ff6666",fontSize:13}}>{multiRatio.toFixed(1)}×</b></div>
                      <div>Ratio v1.0/v0.5: <b style={{fontSize:12}}>{multiSpeedR.toFixed(1)}×</b></div>
                    </div>
                  </div>

                  <div style={{marginTop:12,padding:10,background:"#0d1018",borderRadius:4,border:"1px solid #1e2234"}}>
                    <div style={{fontWeight:700,fontSize:12,color:monoMag&&!multiMag?"#44ff88":monoMag&&multiMag?"#ffcc00":"#ff6666",marginBottom:6}}>
                      {monoMag&&!multiMag?"✓ MAGNÉTISME SPÉCIFIQUE AU MONO-TRANSFER":monoMag&&multiMag?"⚠ Magnetism present in the two modes":"✗ Not of signal clair"}
                    </div>
                    {monoMag&&!multiMag&&<div style={{color:"#8890a4",lineHeight:1.8}}>
                      The mono-transfer product a vorticity rot(J) <b>{monoRatio.toFixed(1)}×</b> more high
                      for a mass mobile that static, while the multi-transfert does not shows than a ratio of <b>{multiRatio.toFixed(1)}×</b>.
                      <br/><br/>
                      <b>Conclusion :</b> It is the discrete constraint « only one choice of neighbor » that breaks the symmetry
                      irrotationnelle of the gradient continu and produces the magnetism emergent. The multi-transfert,
                      en distribuant the flux symmetrically, restaure a behavior quasi-gradient without rotation significative.
                    </div>}
                    {monoMag&&multiMag&&<div style={{color:"#8890a4",lineHeight:1.8}}>
                      The two modes montrent of the magnetism. The mono-transfer amplifie l'effet
                      (ratio {monoRatio.toFixed(1)}× vs {multiRatio.toFixed(1)}×), but the multi-transfert contribue also.
                      The motion itself creates of the vorticity, the mono-transfer l'amplifie.
                    </div>}
                  </div>
                </div>);
              })()}
            </div>

            {/* Protocol */}
            <div style={{background:"#0a0c10",border:"1px solid #181c24",borderRadius:4,padding:10,fontSize:8,lineHeight:1.8,color:"#4a5468"}}>
              <div style={{fontWeight:700,color:"#6a7484",marginBottom:2}}>Protocole</div>
              <div>Grid {N}×{N} · 8-connexe Moore · Boundaries ghosts R=R₀ · {TICKS} ticks/scenario</div>
              <div>Mono: argmax₈(w·Δδ) → 1 flux · Multi: Σ₈ min(F_max, α·(Δδ)⁺) → 8 flux simultaneous</div>
              <div>κ={KAPPA} α={ALPHA_FLUX} F_max={F_MAX} · Σ|rot(J)| averaged one 20 last ticks</div>
            </div>
          </>}
        </>}

        {tab==="interactive"&&<>
          <div style={{display:"flex",flexWrap:"wrap",gap:3,marginBottom:5,alignItems:"center"}}>
            <button onClick={()=>setRun(!run)} style={B}>{run?"⏸":"▶"}</button>
            <button onClick={doTick} style={B}>+1</button>
            <button onClick={()=>doN(50)} style={B}>+50</button>
            <button onClick={()=>doN(200)} style={B}>+200</button>
            <button onClick={iReset} style={B}>↺</button>
            <input type="range" min={1} max={20} value={spd} onChange={e=>setSpd(+e.target.value)} style={{width:40,accentColor:"#4a7fdf"}}/>
            <span style={{fontSize:8,color:"#50586a"}}>×{spd}</span>
          </div>
          <div style={{display:"flex",flexWrap:"wrap",gap:3,marginBottom:5}}>
            {[["heat","🌡 δ"],["phase","◐ ∇R"],["flux","⇀ J"],["vort","⟳ rot(J)"]].map(([k,l])=>
              <button key={k} onClick={()=>setMode(k)} style={mode===k?BA:B}>{l}</button>)}
            <span style={{margin:"0 3px",fontSize:8,color:"#3e4656"}}>|</span>
            <button onClick={()=>setXferMode("mono")} style={xferMode==="mono"?{...BA,borderColor:"#44ff88"}:B}>Mono</button>
            <button onClick={()=>setXferMode("multi")} style={xferMode==="multi"?{...BA,borderColor:"#ff8844"}:B}>Multi</button>
          </div>
          <div style={{display:"flex",flexWrap:"wrap",gap:3,marginBottom:5}}>
            {[["static","Fixed"],["mobile","Mobile"],["quad","Quad"]].map(([k,l])=>
              <button key={k} onClick={()=>iPreset(k)} style={B}>{l}</button>)}
          </div>
          <div style={{background:"#0b0d14",border:"1px solid #1a1d26",borderRadius:3,padding:5,marginBottom:8,display:"flex",flexWrap:"wrap",gap:6,alignItems:"center"}}>
            <label style={{fontSize:8.5,display:"flex",alignItems:"center",gap:3}}>
              <input type="checkbox" checked={mobOn} onChange={e=>{setMobOn(e.target.checked);mRef.current.one=e.target.checked;}} style={{accentColor:"#ffcc00"}}/>
              <span style={{color:"#ffcc00",fontWeight:600}}>Mobile</span>
            </label>
            <label style={{fontSize:7.5,color:"#5a6478"}}>vx:<input type="range" min={-10} max={10} value={Math.round(mVx*10)} onChange={e=>{const v=e.target.value/10;setMVx(v);mRef.current.vx=v;}} style={{width:35,accentColor:"#ffcc00"}}/>{mVx.toFixed(1)}</label>
            <label style={{fontSize:7.5,color:"#5a6478"}}>vy:<input type="range" min={-10} max={10} value={Math.round(mVy*10)} onChange={e=>{const v=e.target.value/10;setMVy(v);mRef.current.vy=v;}} style={{width:35,accentColor:"#ffcc00"}}/>{mVy.toFixed(1)}</label>
            <label style={{fontSize:7.5,color:"#5a6478"}}>E:<input type="range" min={5} max={40} value={Math.round(mE*10)} onChange={e=>{const v=e.target.value/10;setME(v);mRef.current.e=v;}} style={{width:35,accentColor:"#ffcc00"}}/>{mE.toFixed(1)}</label>
          </div>
          <div style={{border:"1px solid #181c24",borderRadius:3,overflow:"hidden",display:"inline-block",cursor:"crosshair"}}>
            <canvas ref={cRef} width={SZ} height={SZ} onClick={e=>{const rect=cRef.current.getBoundingClientRect();const x=Math.floor((e.clientX-rect.left)/CL),y=Math.floor((e.clientY-rect.top)/CL);if(x>=0&&x<N&&y>=0&&y<N){setSrc(p=>{const n=[...p,{x,y,energy:1.5}];srcR.current=n;return n;});}}} style={{display:"block",width:SZ,height:SZ}}/>
          </div>
          <p style={{fontSize:7,color:"#333a48",margin:"2px 0 0"}}>
            Tick {tick} · {xferMode==="mono"?"MONO":"MULTI"} · rot⁺{ms.vp} rot⁻{ms.vm} · Σ|ω|={ms.total.toFixed(2)}
          </p>
        </>}
      </div>
    </div>
  );
}

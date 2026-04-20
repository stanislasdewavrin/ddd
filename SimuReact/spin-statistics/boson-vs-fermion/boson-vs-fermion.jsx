// ============================================================
// Original author: Stanislas Dewavrin
// Discrete Dynamic Drainage (DDD) — https://github.com/stanislasdewavrin/ddd
// ============================================================

import { useState, useEffect, useRef, useCallback } from "react";

// ════════════════════════════════════════════════════════
// DRAINAGE LATTICE — Discriminant test v4
// Boson vs Fermion side by side, same network
// centerIdx = node the more frustrated (not geometric center)
// ════════════════════════════════════════════════════════

const CW = 360, CH = 360, N_NODES = 50, N_BOUNDARY = 30;

const cxAdd=(a,b)=>[a[0]+b[0],a[1]+b[1]];
const cxMul=(a,b)=>[a[0]*b[0]-a[1]*b[1],a[0]*b[1]+a[1]*b[0]];
const cxScale=(a,s)=>[a[0]*s,a[1]*s];
const cxConj=(a)=>[a[0],-a[1]];
const cxAbs2=(a)=>a[0]*a[0]+a[1]*a[1];
const cxFromPolar=(r,th)=>[r*Math.cos(th),r*Math.sin(th)];
function norm(psi){let s=0;for(const c of psi)s+=cxAbs2(c);if(s<1e-30)return psi;const f=1/Math.sqrt(s);return psi.map(c=>cxScale(c,f));}
function entropy(psi){let S=0;for(const c of psi){const p=cxAbs2(c);if(p>1e-15)S-=p*Math.log2(p);}return S;}

// ── Delaunay (compact) ──
function computeCC(tris,pts){for(const t of tris){if(t.cx!==undefined)continue;
const[a,b,c]=t.v,ax=pts[a][0],ay=pts[a][1],bx=pts[b][0],by=pts[b][1],cx2=pts[c][0],cy2=pts[c][1];
const D=2*(ax*(by-cy2)+bx*(cy2-ay)+cx2*(ay-by));
if(Math.abs(D)<1e-10){t.cx=(ax+bx+cx2)/3;t.cy=(ay+by+cy2)/3;t.cr2=1e18;}
else{t.cx=((ax*ax+ay*ay)*(by-cy2)+(bx*bx+by*by)*(cy2-ay)+(cx2*cx2+cy2*cy2)*(ay-by))/D;
t.cy=((ax*ax+ay*ay)*(cx2-bx)+(bx*bx+by*by)*(ax-cx2)+(cx2*cx2+cy2*cy2)*(bx-ax))/D;
const dx=ax-t.cx,dy=ay-t.cy;t.cr2=dx*dx+dy*dy;}}}

function delaunay(points){const n=points.length;
const minX=Math.min(...points.map(p=>p[0])),minY=Math.min(...points.map(p=>p[1]));
const maxX=Math.max(...points.map(p=>p[0])),maxY=Math.max(...points.map(p=>p[1]));
const dm=Math.max(maxX-minX,maxY-minY)*10;
const st=[[minX-dm,minY-dm],[minX+dm*3,minY-dm],[minX-dm,minY+dm*3]];
const all=[...points,...st];let tris=[{v:[n,n+1,n+2]}];computeCC(tris,all);
for(let i=0;i<n;i++){const p=points[i],bad=[];
for(let t=0;t<tris.length;t++){const tr=tris[t];const dx=p[0]-tr.cx,dy=p[1]-tr.cy;if(dx*dx+dy*dy<tr.cr2)bad.push(t);}
const edges=[];for(const bi of bad){const tr=tris[bi];for(let e=0;e<3;e++){const a=tr.v[e],b=tr.v[(e+1)%3];
const ek=Math.min(a,b)+","+Math.max(a,b);let sh=false;
for(const bj of bad){if(bj===bi)continue;const t2=tris[bj];for(let e2=0;e2<3;e2++){
if(Math.min(t2.v[e2],t2.v[(e2+1)%3])+","+Math.max(t2.v[e2],t2.v[(e2+1)%3])===ek){sh=true;break;}}if(sh)break;}
if(!sh)edges.push([a,b]);}}
const nw=[];for(let t=0;t<tris.length;t++){if(!bad.includes(t))nw.push(tris[t]);}tris=nw;
for(const[a,b]of edges)tris.push({v:[i,a,b]});computeCC(tris,all);}
tris=tris.filter(t=>t.v.every(v=>v<n));
const es=new Set(),el=[];for(const t of tris){for(let e=0;e<3;e++){const a=t.v[e],b=t.v[(e+1)%3];
const k=Math.min(a,b)+","+Math.max(a,b);if(!es.has(k)){es.add(k);el.push([a,b]);}}}
const adj=Array.from({length:n},()=>[]);for(const[a,b]of el){adj[a].push(b);adj[b].push(a);}
return{edges:el,adj,triangles:tris};}

// ── States ──
function mkVortex(adj,pts,cx,cy){
  return pts.map((p,i)=>{const z=adj[i].length;const psi=Array.from({length:z},()=>[0,0]);if(z===0)return psi;
  const tang=Math.atan2(p[1]-cy,p[0]-cx)+Math.PI/2;
  let bk=0,bd=-Infinity;for(let k=0;k<z;k++){const j=adj[i][k];
  const d=Math.cos(Math.atan2(pts[j][1]-p[1],pts[j][0]-p[0])-tang);if(d>bd){bd=d;bk=k;}}
  psi[bk]=[1,0];return psi;});}

function mkHalf(adj,pts,cx,cy){
  return pts.map((p,i)=>{const z=adj[i].length;const psi=Array.from({length:z},()=>[0,0]);if(z===0)return psi;
  const tang=Math.atan2(p[1]-cy,p[0]-cx)+Math.PI/4;
  const sc=[];for(let k=0;k<z;k++){const j=adj[i][k];
  sc.push({k,d:Math.cos(Math.atan2(pts[j][1]-p[1],pts[j][0]-p[0])-tang)});}
  sc.sort((a,b)=>b.d-a.d);
  psi[sc[0].k]=cxFromPolar(Math.SQRT1_2,0);
  if(sc.length>1)psi[sc[1].k]=cxFromPolar(Math.SQRT1_2,Math.atan2(p[1]-cy,p[0]-cx)*0.3);
  return psi;});}

// ── Energy ──
function localEnergy(states,adj){
  const n=states.length,E=new Float64Array(n);
  for(let i=0;i<n;i++){const zi=adj[i].length;if(zi===0)continue;let sum=0;
  for(let k=0;k<zi;k++){const j=adj[i][k];const zj=adj[j].length;
  let kb=-1;for(let l=0;l<zj;l++){if(adj[j][l]===i){kb=l;break;}}if(kb<0)continue;
  sum+=(1-cxAbs2(states[i][k])*cxAbs2(states[j][kb]));}
  E[i]=sum/zi;}return E;}

function expectedDir(psi,adj_i,pts,iPos){
  let dx=0,dy=0;for(let k=0;k<psi.length;k++){const p=cxAbs2(psi[k]);
  if(p<1e-10||k>=adj_i.length)continue;const j=adj_i[k];
  const ex=pts[j][0]-iPos[0],ey=pts[j][1]-iPos[1],len=Math.sqrt(ex*ex+ey*ey);
  if(len<1e-6)continue;dx+=p*ex/len;dy+=p*ey/len;}
  return{dx,dy,len:Math.sqrt(dx*dx+dy*dy)};}

function countDefects(states,adj,triangles,pts){let c=0;
for(const t of triangles){const[a,b,cc]=t.v;
const da=expectedDir(states[a],adj[a],pts,pts[a]),db=expectedDir(states[b],adj[b],pts,pts[b]),dc=expectedDir(states[cc],adj[cc],pts,pts[cc]);
if(da.len<1e-6||db.len<1e-6||dc.len<1e-6)continue;
const aA=Math.atan2(da.dy,da.dx),aB=Math.atan2(db.dy,db.dx),aC=Math.atan2(dc.dy,dc.dx);
let d1=aB-aA,d2=aC-aB,d3=aA-aC;
while(d1>Math.PI)d1-=2*Math.PI;while(d1<-Math.PI)d1+=2*Math.PI;
while(d2>Math.PI)d2-=2*Math.PI;while(d2<-Math.PI)d2+=2*Math.PI;
while(d3>Math.PI)d3-=2*Math.PI;while(d3<-Math.PI)d3+=2*Math.PI;
if(Math.abs((d1+d2+d3)/(2*Math.PI))>0.3)c++;}return c;}

function measureAniso(pts,delta,cIdx,rMin,rMax,bins,isBoundary){
  const cx=pts[cIdx][0],cy=pts[cIdx][1],bw=(2*Math.PI)/bins;
  const counts=new Float64Array(bins),sums=new Float64Array(bins);
  for(let i=0;i<pts.length;i++){if(isBoundary[i])continue;
  const dx=pts[i][0]-cx,dy=pts[i][1]-cy,r=Math.sqrt(dx*dx+dy*dy);
  if(r<rMin||r>rMax)continue;let a=Math.atan2(dy,dx);if(a<0)a+=2*Math.PI;
  const b=Math.min(bins-1,Math.floor(a/bw));counts[b]++;sums[b]+=delta[i];}
  const vals=[];for(let b=0;b<bins;b++)vals.push(counts[b]>0?sums[b]/counts[b]:0);
  const m=vals.reduce((a,b)=>a+b,0)/vals.length;if(m<1e-12)return{cv:0,vals};
  return{cv:Math.sqrt(vals.reduce((a,v)=>a+(v-m)**2,0)/vals.length)/m,vals};}

// ── Shared network ──
function createNetwork(){
  const cx=CW/2,cy=CH/2,innerR=120,outerR=165;
  const pts=[];
  for(let i=0;i<N_NODES;i++){const r=innerR*Math.sqrt(Math.random()),a=Math.random()*2*Math.PI;
  pts.push([cx+r*Math.cos(a),cy+r*Math.sin(a)]);}
  for(let i=0;i<N_BOUNDARY;i++){const a=(i/N_BOUNDARY)*2*Math.PI;
  pts.push([cx+outerR*Math.cos(a),cy+outerR*Math.sin(a)]);}
  const{edges,adj,triangles}=delaunay(pts);
  const isBoundary=new Uint8Array(pts.length);
  for(let i=N_NODES;i<pts.length;i++)isBoundary[i]=1;
  return{pts,edges,adj,triangles,isBoundary};}

function createSim(net,defect){
  const{pts,edges,adj,triangles,isBoundary}=net;
  const cx=CW/2,cy=CH/2,n=pts.length;
  const states=defect==="boson"?mkVortex(adj,pts,cx,cy):mkHalf(adj,pts,cx,cy);
  const R0=1,Rmin=0.005;
  const R=new Float64Array(n).fill(R0),chi=new Float64Array(n).fill(1),delta=new Float64Array(n).fill(0);
  return{pts,edges,adj,triangles,states,R,chi,delta,R0,Rmin,isBoundary,
    kappa:0.015,alpha:1/(2*Math.PI),Fmax:0.0625};}

function simStep(sim,directional,dt){
  const{pts,adj,states,R,chi,delta,R0,Rmin,kappa,alpha:aF,Fmax,isBoundary}=sim;
  const n=pts.length;
  for(let i=0;i<n;i++){chi[i]=Math.max(0,Math.min(1,(R[i]-Rmin)/(R0-Rmin)));delta[i]=R0-R[i];}

  // Quantum evolution
  const next=states.map(psi=>psi.map(c=>[...c]));
  for(let i=0;i<n;i++){const lc=chi[i],zi=adj[i].length;
  for(let k=0;k<zi;k++){const j=adj[i][k];const zj=adj[j].length;
  let kb=-1;for(let l=0;l<zj;l++){if(adj[j][l]===i){kb=l;break;}}if(kb<0)continue;
  const coup=Math.sqrt(lc*chi[j]);let hk=cxScale(states[j][kb],coup);
  for(let l=0;l<zj;l++){if(l===kb)continue;hk=cxAdd(hk,cxScale(states[j][l],coup*0.1));}
  next[i][k]=cxAdd(next[i][k],cxScale([-hk[1],hk[0]],dt*Math.sqrt(lc)));}
  next[i]=norm(next[i]);}
  sim.states=next;

  // Drainage
  const E=localEnergy(next,adj);
  const dF=new Float64Array(n),dT=new Float64Array(n);
  for(let i=0;i<n;i++){if(E[i]<1e-6||isBoundary[i])continue;
  const base=kappa*E[i]*chi[i]*chi[i];dF[i]=base;
  if(directional){const zi=adj[i].length;let wt=0;
  for(let k=0;k<zi;k++)wt+=cxAbs2(next[i][k]);
  if(wt>1e-12)for(let k=0;k<zi;k++)dT[adj[i][k]]+=base*(cxAbs2(next[i][k])/wt);
  }else{const zi=adj[i].length;const sh=base/zi;for(let k=0;k<zi;k++)dT[adj[i][k]]+=sh;}}

  // Redistribution
  const oF=new Float64Array(n),iF=new Float64Array(n);
  for(let i=0;i<n;i++)for(const j of adj[i]){const f=Math.min(Fmax,aF*Math.max(delta[i]-delta[j],0));oF[i]+=f;iF[j]+=f;}

  // Update R
  for(let i=0;i<n;i++){if(isBoundary[i]){R[i]=R0;continue;}
  R[i]=Math.min(R0,Math.max(Rmin,R[i]-dF[i]-dT[i]-oF[i]+iF[i]));}
  sim.E_local=E;}

function measure(sim){
  const{pts,states,delta,chi,adj,triangles,isBoundary}=sim;
  const n=pts.length;let sumD=0,sumEnt=0,nFr=0,nAct=0;const chiA=[];
  // Find most frustrated node (not geometric center)
  const E=localEnergy(states,adj);
  let maxFrustIdx=0,maxFrust=0;
  for(let i=0;i<n;i++){if(isBoundary[i])continue;nAct++;sumD+=delta[i];sumEnt+=entropy(states[i]);
  chiA.push(chi[i]);if(chi[i]<0.01)nFr++;
  if(E[i]>maxFrust){maxFrust=E[i];maxFrustIdx=i;}}
  const defs=countDefects(states,adj,triangles,pts);
  chiA.sort((a,b)=>a-b);
  const chiMed=chiA.length>0?chiA[Math.floor(chiA.length/2)]:1;
  const Icore=Math.sqrt(chi[maxFrustIdx]);
  const aniso=measureAniso(pts,delta,maxFrustIdx,20,100,12,isBoundary);
  return{sumD,avgEnt:nAct>0?sumEnt/nAct:0,defs,Icore,chiMed,
    fracFr:nAct>0?nFr/nAct:0,nFr,nAct,anisoCV:aniso.cv,anisoVals:aniso.vals,
    deltaCore:delta[maxFrustIdx],coreIdx:maxFrustIdx};}

// ── Colors ──
const C={bg:"#08080e",panel:"#0e0e18",border:"#1a1a2e",text:"#b0b0c8",dim:"#555578",
  accent:"#6e5ce8",warm:"#e8785c",cold:"#5c8ee8",green:"#3aba6a",red:"#e84060"};
function heatCol(v){const t=Math.min(1,Math.max(0,v));
if(t<0.5){const u=t*2;return`rgb(${8+u*80|0},${8+u*20|0},${30+u*140|0})`;}
const u=(t-0.5)*2;return`rgb(${88+u*167|0},${28+u*100|0},${170-u*110|0})`;}

// ── Render one sim ──
function renderSim(canvas,sim,met,label){
  if(!canvas||!sim)return;
  const ctx=canvas.getContext("2d"),dpr=window.devicePixelRatio||1;
  canvas.width=CW*dpr;canvas.height=CH*dpr;ctx.setTransform(dpr,0,0,dpr,0,0);
  ctx.fillStyle=C.bg;ctx.fillRect(0,0,CW,CH);
  const s=sim,maxD=Math.max(...s.delta,0.0001);
  for(const[i,j]of s.edges){const st=s.E_local?((s.E_local[i]||0)+(s.E_local[j]||0))/4:0;
  const t=Math.min(1,st*0.5);ctx.strokeStyle=`rgba(${60+t*150|0},${40+t*30|0},${100+t*80|0},${0.1+t*0.3})`;
  ctx.lineWidth=0.3+t;ctx.beginPath();ctx.moveTo(s.pts[i][0],s.pts[i][1]);ctx.lineTo(s.pts[j][0],s.pts[j][1]);ctx.stroke();}
  for(let i=0;i<s.pts.length;i++){const[x,y]=s.pts[i];
  if(s.isBoundary[i]){ctx.strokeStyle="#ffffff10";ctx.lineWidth=0.4;ctx.beginPath();ctx.arc(x,y,2,0,Math.PI*2);ctx.stroke();continue;}
  const ent=entropy(s.states[i]),d=s.delta[i]/maxD,r=2.5+d*5;
  ctx.fillStyle=heatCol(d);ctx.beginPath();ctx.arc(x,y,r,0,Math.PI*2);ctx.fill();
  if(ent>0.3){ctx.strokeStyle=`rgba(110,92,232,${Math.min(0.7,ent*0.4)})`;ctx.lineWidth=1.2;ctx.beginPath();ctx.arc(x,y,r+1.5,0,Math.PI*2);ctx.stroke();}
  const dir=expectedDir(s.states[i],s.adj[i],s.pts,[x,y]);
  if(dir.len>0.05){const al=6+dir.len*8;ctx.strokeStyle=`rgba(255,255,255,${0.15+dir.len*0.4})`;ctx.lineWidth=0.7;
  ctx.beginPath();ctx.moveTo(x,y);ctx.lineTo(x+dir.dx/dir.len*al,y+dir.dy/dir.len*al);ctx.stroke();}
  // Probability dots one links
  for(let k=0;k<s.adj[i].length;k++){const p=cxAbs2(s.states[i][k]);if(p<0.08)continue;
  const j=s.adj[i][k],mx=x+(s.pts[j][0]-x)*0.25,my=y+(s.pts[j][1]-y)*0.25;
  ctx.fillStyle=`rgba(110,232,150,${p*0.6})`;ctx.beginPath();ctx.arc(mx,my,1+p*1.5,0,Math.PI*2);ctx.fill();}}
  // Core marker
  if(met){const ci=met.coreIdx;if(ci>=0&&ci<s.pts.length){
  ctx.strokeStyle=C.warm;ctx.lineWidth=2;ctx.beginPath();ctx.arc(s.pts[ci][0],s.pts[ci][1],10,0,Math.PI*2);ctx.stroke();}}
  ctx.fillStyle=C.accent;ctx.font="bold 10px monospace";ctx.textAlign="left";ctx.fillText(label,6,14);}

// ── Polar mini ──
function PolarMini({vals,color}){
  if(!vals||vals.length<3)return null;
  const max=Math.max(...vals,0.001),R=35,cx=40,cy=40;
  const pts2=vals.map((v,i)=>{const a=(i/vals.length)*Math.PI*2,r=(v/max)*R;
  return`${cx+Math.cos(a)*r},${cy+Math.sin(a)*r}`;}).join(" ");
  return(<svg width={80} height={80}>
    <circle cx={cx} cy={cy} r={R} fill="none" stroke="#ffffff0d" strokeWidth="0.5"/>
    <polygon points={pts2} fill={color+"25"} stroke={color} strokeWidth="1.2"/>
  </svg>);}

// ════════════════════════
// COMPONENT
// ════════════════════════
export default function TrameCompare(){
  const cBoson=useRef(null),cFermion=useRef(null);
  const[directional,setDirectional]=useState(true);
  const[running,setRunning]=useState(false);
  const[tick,setTick]=useState(0);
  const[seed,setSeed]=useState(0);
  const[mB,setMB]=useState(null);
  const[mF,setMF]=useState(null);
  const netRef=useRef(null),simB=useRef(null),simF=useRef(null);

  const init=useCallback(()=>{
    const net=createNetwork();netRef.current=net;
    simB.current=createSim(net,"boson");simF.current=createSim(net,"halfvortex");
    setTick(0);setRunning(false);
    setMB(measure(simB.current));setMF(measure(simF.current));
  },[seed]);

  useEffect(()=>{init();},[init]);

  const doStep=(nSteps)=>{
    if(!simB.current||!simF.current)return;
    for(let k=0;k<nSteps;k++){simStep(simB.current,directional,0.03);simStep(simF.current,directional,0.03);}
    setTick(t=>t+nSteps);setMB(measure(simB.current));setMF(measure(simF.current));};

  useEffect(()=>{
    if(!running)return;let raf,lt=tick;
    const loop=()=>{if(!simB.current)return;
    for(let k=0;k<3;k++){simStep(simB.current,directional,0.03);simStep(simF.current,directional,0.03);lt++;}
    setTick(lt);if(lt%6===0){setMB(measure(simB.current));setMF(measure(simF.current));}
    raf=requestAnimationFrame(loop);};
    raf=requestAnimationFrame(loop);return()=>cancelAnimationFrame(raf);
  },[running,directional]);

  useEffect(()=>{
    renderSim(cBoson.current,simB.current,mB,"BOSON (vortex +1)");
    renderSim(cFermion.current,simF.current,mF,"FERMION (½ vortex)");
  },[tick,mB,mF]);

  const ok=(v)=>({color:v?C.green:C.red,fontWeight:600,fontSize:"10px"});
  const btn=(a)=>({padding:"4px 12px",fontSize:"10px",fontFamily:"monospace",
    border:`1px solid ${a?C.accent:C.border}`,borderRadius:"3px",cursor:"pointer",
    background:a?C.accent+"30":C.panel,color:a?"#ddd":C.dim});
  const val=(v)=>({fontSize:"10px",color:C.text});
  const lab={fontSize:"9px",color:C.dim};
  const hdr={fontSize:"9px",color:C.accent,fontWeight:700,textTransform:"uppercase",letterSpacing:"0.5px",marginBottom:"4px"};

  const Row=({label,bVal,fVal,bOk,fOk})=>(
    <div style={{display:"flex",gap:"4px",marginBottom:"2px",alignItems:"baseline"}}>
      <span style={{...lab,width:90,flexShrink:0}}>{label}</span>
      <span style={ok(bOk)}>{bVal}</span>
      <span style={{...lab,margin:"0 2px"}}>vs</span>
      <span style={ok(fOk)}>{fVal}</span>
    </div>);

  return(
    <div style={{background:C.bg,color:C.text,fontFamily:"'JetBrains Mono',monospace",padding:"10px",minHeight:"100vh"}}>
      <div style={{fontSize:"13px",fontWeight:700,color:C.accent}}>DRAINAGE LATTICE — Boson vs Fermion</div>
      <div style={{fontSize:"9px",color:C.dim,marginBottom:"8px"}}>
        Same network, same parameters — only the topological default differs. tick {tick}
      </div>

      <div style={{display:"flex",gap:"5px",flexWrap:"wrap",marginBottom:"8px",alignItems:"center"}}>
        <button style={btn(directional)} onClick={()=>setDirectional(true)}>drain DIR</button>
        <button style={btn(!directional)} onClick={()=>setDirectional(false)}>drain ISO</button>
        <div style={{width:1,height:18,background:C.border}}/>
        <button style={btn(running)} onClick={()=>setRunning(!running)}>{running?"⏸":"▶"}</button>
        <button style={btn(false)} onClick={()=>doStep(1)}>+1</button>
        <button style={btn(false)} onClick={()=>doStep(10)}>+10</button>
        <button style={btn(false)} onClick={()=>doStep(100)}>+100</button>
        <button style={btn(false)} onClick={()=>doStep(1000)}>+1000</button>
        <div style={{width:1,height:18,background:C.border}}/>
        <button style={btn(false)} onClick={()=>setSeed(s=>s+1)}>nouveau</button>
        <button style={btn(false)} onClick={init}>reinit</button>
      </div>

      {/* Side by side canvases */}
      <div style={{display:"flex",gap:"6px",flexWrap:"wrap",marginBottom:"8px"}}>
        <div style={{border:`1px solid ${C.border}`,borderRadius:"4px",overflow:"hidden"}}>
          <canvas ref={cBoson} style={{width:CW,height:CH,display:"block"}}/>
        </div>
        <div style={{border:`1px solid ${C.border}`,borderRadius:"4px",overflow:"hidden"}}>
          <canvas ref={cFermion} style={{width:CW,height:CH,display:"block"}}/>
        </div>
      </div>

      {/* Comparison table */}
      {mB&&mF&&<div style={{display:"flex",gap:"8px",flexWrap:"wrap"}}>

        <div style={{background:C.panel,border:`1px solid ${C.border}`,borderRadius:"4px",padding:"8px",flex:1,minWidth:280}}>
          <div style={hdr}>Test 1 — Drainage</div>
          <Row label="sum_delta" bVal={mB.sumD.toFixed(1)} fVal={mF.sumD.toFixed(1)} bOk={mB.sumD>0.01} fOk={mF.sumD>0.01}/>
          <Row label="delta_core" bVal={mB.deltaCore.toFixed(4)} fVal={mF.deltaCore.toFixed(4)} bOk={mB.deltaCore>1e-5} fOk={mF.deltaCore>1e-5}/>
          <div style={{...lab,marginTop:"3px"}}>The two must drain. The cercle orange marque the coeur.</div>
        </div>

        <div style={{background:C.panel,border:`1px solid ${C.border}`,borderRadius:"4px",padding:"8px",flex:1,minWidth:280}}>
          <div style={hdr}>Test 2 — Saturation</div>
          <Row label="I_core" bVal={mB.Icore.toFixed(4)} fVal={mF.Icore.toFixed(4)} bOk={mB.Icore<0.999} fOk={mF.Icore<0.999}/>
          <Row label="frozen %" bVal={`${(mB.fracFr*100).toFixed(0)}%`} fVal={`${(mF.fracFr*100).toFixed(0)}%`} bOk={mB.fracFr<0.5} fOk={mF.fracFr<0.5}/>
          <Row label="chi_median" bVal={mB.chiMed.toFixed(4)} fVal={mF.chiMed.toFixed(4)} bOk={mB.chiMed>0.3} fOk={mF.chiMed>0.3}/>
          <div style={{...lab,marginTop:"3px"}}>Saturation of the coeur normale (§10.1). Lattice globalement saine.</div>
        </div>

        <div style={{background:C.panel,border:`1px solid ${C.border}`,borderRadius:"4px",padding:"8px",flex:1,minWidth:280}}>
          <div style={hdr}>Test 3 — Anisotropie (DISCRIMINANT)</div>
          <div style={{display:"flex",gap:"8px",alignItems:"center"}}>
            <div>
              <div style={{fontSize:"10px",color:C.cold}}>Boson: {mB.anisoCV.toFixed(4)}</div>
              <PolarMini vals={mB.anisoVals} color={C.cold}/>
            </div>
            <div>
              <div style={{fontSize:"10px",color:C.warm}}>Fermion: {mF.anisoCV.toFixed(4)}</div>
              <PolarMini vals={mF.anisoVals} color={C.warm}/>
            </div>
          </div>
          <div style={{fontSize:"10px",marginTop:"4px",...ok(mF.anisoCV>mB.anisoCV)}}>
            {mF.anisoCV>mB.anisoCV?"✓ fermion more anisotrope that boson":"✗ not of difference"}
          </div>
          <div style={{...lab,marginTop:"2px"}}>Prediction : fermion_CV &gt; boson_CV en drain directional</div>
        </div>

        <div style={{background:C.panel,border:`1px solid ${C.border}`,borderRadius:"4px",padding:"8px",flex:1,minWidth:280}}>
          <div style={hdr}>Test 4 — Survie of the demi-vortex</div>
          <Row label="n_defects" bVal={mB.defs} fVal={mF.defs} bOk={true} fOk={mF.defs>0}/>
          <Row label="S_mean" bVal={mB.avgEnt.toFixed(3)} fVal={mF.avgEnt.toFixed(3)} bOk={true} fOk={mF.avgEnt>0.05}/>
          <div style={{...lab,marginTop:"3px"}}>The fermion must survivre a its propre drainage (§13).</div>
        </div>

      </div>}
    </div>);
}

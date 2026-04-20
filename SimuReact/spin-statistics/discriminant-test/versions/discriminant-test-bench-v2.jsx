// ============================================================
// Original author: Stanislas Dewavrin
// Discrete Dynamic Drainage (DDD) — https://github.com/stanislasdewavrin/ddd
// ============================================================

import { useState, useEffect, useRef, useCallback } from "react";

// ════════════════════════════════════════════════════════════════
// DRAINAGE LATTICE — Test bench v2 (corrected)
// Each node drains the lattice proportionnellement to its energy
// oriented locale. The drainage is directional : the deficit is
// injected aux neighbors in the direction of the phase.
// ════════════════════════════════════════════════════════════════

const W = 560, H = 560;
const N_NODES = 80;
const GRID = 80;

// ── Complex ──
const cxAdd=(a,b)=>[a[0]+b[0],a[1]+b[1]];
const cxMul=(a,b)=>[a[0]*b[0]-a[1]*b[1],a[0]*b[1]+a[1]*b[0]];
const cxScale=(a,s)=>[a[0]*s,a[1]*s];
const cxConj=(a)=>[a[0],-a[1]];
const cxAbs2=(a)=>a[0]*a[0]+a[1]*a[1];
const cxFromPolar=(r,th)=>[r*Math.cos(th),r*Math.sin(th)];

// ── Delaunay ──
function genPoints(n,w,h,m){const pts=[];const cx=w/2,cy=h/2,R=Math.min(w,h)/2-m;
for(let i=0;i<n;i++){const r=R*Math.sqrt(Math.random());const a=Math.random()*2*Math.PI;pts.push([cx+r*Math.cos(a),cy+r*Math.sin(a)]);}return pts;}
function computeCC(tris,pts){for(const t of tris){if(t.cx!==undefined)continue;const[a,b,c]=t.v;
const ax=pts[a][0],ay=pts[a][1],bx=pts[b][0],by=pts[b][1],cx2=pts[c][0],cy2=pts[c][1];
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
for(let i=0;i<n;i++){const p=points[i];const bad=[];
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

// ── Quantum states ──
function mkState(N){const psi=[];let n2=0;for(let k=0;k<N;k++){const r=Math.random()-.5,i=Math.random()-.5;psi.push([r,i]);n2+=r*r+i*i;}const s=1/Math.sqrt(n2);return psi.map(c=>cxScale(c,s));}
function mkPure(N,k){const p=Array.from({length:N},()=>[0,0]);p[k%N]=[1,0];return p;}
function mkVortex(N,pts,cx,cy,ch){return pts.map(p=>{const a=Math.atan2(p[1]-cy,p[0]-cx)*ch;const st=(2*Math.PI)/N;const k=((Math.round(a/st)%N)+N)%N;const ps=Array.from({length:N},()=>[0,0]);ps[k]=[1,0];return ps;});}
function mkHalfVortex(N,pts,cx,cy){return pts.map(p=>{const a=Math.atan2(p[1]-cy,p[0]-cx)*0.5;const st=(2*Math.PI)/N;const kf=a/st;const k1=((Math.floor(kf)%N)+N)%N;const k2=(k1+1)%N;const fr=kf-Math.floor(kf);const ps=Array.from({length:N},()=>[0,0]);ps[k1]=cxFromPolar(Math.sqrt(1-fr),0);ps[k2]=cxFromPolar(Math.sqrt(fr),a*0.3);return ps;});}
function normalize(psi){let n=0;for(const c of psi)n+=cxAbs2(c);if(n<1e-30)return psi;const s=1/Math.sqrt(n);return psi.map(c=>cxScale(c,s));}
function stateAngle(psi,N){let sx=0,sy=0;const st=(2*Math.PI)/N;for(let k=0;k<N;k++){const p=cxAbs2(psi[k]);sx+=p*Math.cos(k*st);sy+=p*Math.sin(k*st);}return Math.atan2(sy,sx);}
function stateEntropy(psi){let S=0;for(const c of psi){const p=cxAbs2(c);if(p>1e-15)S-=p*Math.log2(p);}return S;}
function stateCoherence(psi){const N=psi.length;let c=0;for(let k=0;k<N;k++)for(let l=k+1;l<N;l++)c+=2*Math.sqrt(cxAbs2(cxMul(cxConj(psi[k]),psi[l])));return c;}

// ── Local oriented energy per node ──
// E_orient_i = sum over neighbors j of (1 - Re<ψi|Θij|ψj>)
function localOrientedEnergy(states, adj, linkPhases, pts, N) {
  const n = states.length;
  const E = new Float64Array(n);
  for (let i = 0; i < n; i++) {
    let sum = 0;
    for (const j of adj[i]) {
      const key = Math.min(i,j)+","+Math.max(i,j);
      const ph = linkPhases[key] || 0;
      const sign = i < j ? 1 : -1;
      const theta = cxFromPolar(1, sign * ph);
      let overlap = 0;
      for (let k = 0; k < N; k++) {
        const transported = cxMul(theta, states[j][k]);
        overlap += cxMul(cxConj(states[i][k]), transported)[0];
      }
      sum += (1 - Math.min(1, Math.max(-1, overlap)));
    }
    // Energy by lien : normalise by the coordinence locale
    // A node parfaitement aligned gives E_i = 0
    // A node maximalement frustrated gives E_i = 2 (cos Δ = -1)
    E[i] = adj[i].length > 0 ? sum / adj[i].length : 0;
  }
  return E;
}

// ════════════════════════════════════
// SIMULATION CORE
// ════════════════════════════════════

function initSim(N, defectType, noiseLevel) {
  const pts = genPoints(N_NODES, W, H, 30);
  const {edges, adj, triangles} = delaunay(pts);
  const cx = W/2, cy = H/2;

  let states;
  if (defectType === "vortex") states = mkVortex(N, pts, cx, cy, 1.0);
  else if (defectType === "halfvortex") states = mkHalfVortex(N, pts, cx, cy);
  else if (defectType === "random") states = pts.map(() => mkState(N));
  else states = pts.map(() => mkPure(N, Math.floor(Math.random()*N)));

  const R0 = 1.0, Rmin = 0.005;
  const R = new Float64Array(N_NODES).fill(R0);
  const chi = new Float64Array(N_NODES).fill(1.0);
  const delta = new Float64Array(N_NODES).fill(0.0);

  // Link phases from geometry
  const linkPhases = {};
  for (const [i,j] of edges) {
    const k = Math.min(i,j)+","+Math.max(i,j);
    linkPhases[k] = Math.atan2(pts[j][1]-pts[i][1], pts[j][0]-pts[i][0]) * 0.15;
  }

  // Center node
  let centerIdx = 0; let minD = Infinity;
  const maxRadius = Math.min(W, H) / 2 - 30;
  for (let i = 0; i < pts.length; i++) {
    const d = (pts[i][0]-cx)**2 + (pts[i][1]-cy)**2;
    if (d < minD) { minD = d; centerIdx = i; }
  }

  // Boundary flags: outer 20% of radius are fixed at R0
  const isBoundary = new Uint8Array(N_NODES);
  const boundaryThreshold = maxRadius * 0.80;
  for (let i = 0; i < pts.length; i++) {
    const r = Math.sqrt((pts[i][0]-cx)**2 + (pts[i][1]-cy)**2);
    if (r > boundaryThreshold) isBoundary[i] = 1;
  }

  return {
    pts, edges, adj, triangles, states, R, chi, delta,
    linkPhases, R0, Rmin, centerIdx, N, isBoundary,
    // Parameters derivatives of the structure of lattice (z=4, λ=1/2, D=1/(8π))
    // κ = λ/(4πD·z) = 0.25
    // α ≈ D·z = 1/(2π) ≈ 0.159
    // F_max = κ/z = 0.0625
    kappa: 0.25, alpha: 1/(2*Math.PI), Fmax: 0.0625,
    noiseLevel: noiseLevel || 0,
  };
}

function simStep(sim, directional, dt) {
  const {pts, edges, adj, states, R, chi, delta,
         linkPhases, R0, Rmin, kappa, alpha: alphaFlux, Fmax, N: Nz, noiseLevel, isBoundary} = sim;
  const n = pts.length;
  const angStep = (2*Math.PI)/Nz;

  // ──────────────────────────────────────
  // 1. Update chi, delta from current R
  // ──────────────────────────────────────
  for (let i = 0; i < n; i++) {
    chi[i] = Math.max(0, Math.min(1, (R[i] - Rmin) / (R0 - Rmin)));
    delta[i] = R0 - R[i];
  }

  // ──────────────────────────────────────
  // 2. QUANTUM EVOLUTION FIRST (before drainage)
  //    This lets the phases relax and the defect migrate
  //    The frustration pattern evolves dynamically
  // ──────────────────────────────────────
  const next = states.map(psi => psi.map(c => [...c]));
  for (let i = 0; i < n; i++) {
    const localChi = chi[i];
    for (let k = 0; k < Nz; k++) {
      let hk = [0,0];
      for (const j of adj[i]) {
        const key = Math.min(i,j)+","+Math.max(i,j);
        const ph = linkPhases[key] || 0;
        const sign = i < j ? 1 : -1;
        const theta = cxFromPolar(1, sign*ph);
        const coupling = Math.sqrt(localChi * chi[j]);
        hk = cxAdd(hk, cxScale(cxMul(theta, states[j][k]), coupling));
        const kp=(k+1)%Nz, km=(k-1+Nz)%Nz;
        hk = cxAdd(hk, cxScale(
          cxAdd(cxMul(theta, states[j][kp]), cxMul(theta, states[j][km])),
          coupling * 0.15
        ));
      }
      // LOCAL TIME DILATION: dt_local = dt * sqrt(chi_i)
      const dt_local = dt * Math.sqrt(localChi);
      next[i][k] = cxAdd(next[i][k], cxScale([-hk[1], hk[0]], dt_local));
    }
    if (noiseLevel > 0) {
      const noiseScale = Math.sqrt(localChi);
      for (let k = 0; k < Nz; k++) {
        next[i][k][0] += (Math.random()-0.5) * noiseLevel * noiseScale;
        next[i][k][1] += (Math.random()-0.5) * noiseLevel * noiseScale;
      }
    }
    next[i] = normalize(next[i]);
  }
  sim.states = next;

  // ──────────────────────────────────────
  // 3. Compute local oriented energy AFTER quantum evolution
  //    Now E_local reflects the current frustration pattern
  //    Only significantly frustrated nodes drain
  // ──────────────────────────────────────
  const E_local = localOrientedEnergy(next, adj, linkPhases, pts, Nz);

  // Find the frustration threshold: only the most frustrated nodes drain
  // This localizes the drainage to the defect core
  let E_max = 0;
  for (let i = 0; i < n; i++) if (E_local[i] > E_max) E_max = E_local[i];
  const E_threshold = E_max * 0.3; // only top 70% of frustration drains

  // Track defect center (maximum frustration)
  let defectX = 0, defectY = 0, defectW = 0;
  for (let i = 0; i < n; i++) {
    if (E_local[i] > E_threshold) {
      defectX += pts[i][0] * E_local[i];
      defectY += pts[i][1] * E_local[i];
      defectW += E_local[i];
    }
  }
  if (defectW > 0) {
    sim.defectPos = [defectX/defectW, defectY/defectW];
  }

  // ──────────────────────────────────────
  // 4. DRAINAGE: only frustrated nodes above threshold drain
  //    Directional along phase
  // ──────────────────────────────────────
  const drainFrom = new Float64Array(n);
  const drainTo = new Float64Array(n);

  for (let i = 0; i < n; i++) {
    if (E_local[i] < E_threshold) continue; // skip no-frustrated nodes
    if (isBoundary[i]) continue;

    const effectiveE = E_local[i] - E_threshold; // only excess frustration drains
    const baseDrain = kappa * effectiveE * chi[i] * chi[i];
    drainFrom[i] = baseDrain;

    if (directional) {
      const psi = next[i];
      const weights = [];
      let wTotal = 0;
      for (const j of adj[i]) {
        const linkAngle = Math.atan2(pts[j][1]-pts[i][1], pts[j][0]-pts[i][0]);
        let w = 0;
        for (let k = 0; k < Nz; k++) {
          const pk = cxAbs2(psi[k]);
          w += pk * Math.max(0, Math.cos(k * angStep - linkAngle));
        }
        weights.push(w);
        wTotal += w;
      }
      if (wTotal > 1e-12) {
        for (let ji = 0; ji < adj[i].length; ji++) {
          const j = adj[i][ji];
          drainTo[j] += baseDrain * (weights[ji] / wTotal);
        }
      }
    } else {
      const share = baseDrain / adj[i].length;
      for (const j of adj[i]) {
        drainTo[j] += share;
      }
    }
  }

  // ──────────────────────────────────────
  // 5. REDISTRIBUTION: passive isotropic flux (section 10.3)
  // ──────────────────────────────────────
  const outFlux = new Float64Array(n);
  const inFlux = new Float64Array(n);
  for (let i = 0; i < n; i++) {
    for (const j of adj[i]) {
      const f = Math.min(Fmax, alphaFlux * Math.max(delta[i] - delta[j], 0));
      outFlux[i] += f;
      inFlux[j] += f;
    }
  }

  // ──────────────────────────────────────
  // 6. UPDATE R
  // ──────────────────────────────────────
  for (let i = 0; i < n; i++) {
    if (isBoundary[i]) {
      R[i] = R0;
      continue;
    }
    const Rnext = R[i]
      - drainFrom[i]
      - drainTo[i]
      - outFlux[i]
      + inFlux[i];
    R[i] = Math.min(R0, Math.max(Rmin, Rnext));
  }

  // Track proper time rate per node: I = sqrt(chi)
  if (!sim.properTime) sim.properTime = new Float64Array(n);
  for (let i = 0; i < n; i++) {
    sim.properTime[i] = Math.sqrt(chi[i]);
  }

  // Store E_local for visualization
  sim.E_local = E_local;
}

// ── Measurements ──
function measureRadial(sim, bins) {
  const {pts, delta, centerIdx} = sim;
  const cx=pts[centerIdx][0], cy=pts[centerIdx][1], maxR=W/2-40, binW=maxR/bins;
  const counts=new Float64Array(bins), sums=new Float64Array(bins);
  for(let i=0;i<pts.length;i++){const r=Math.sqrt((pts[i][0]-cx)**2+(pts[i][1]-cy)**2);
  const b=Math.min(bins-1,Math.floor(r/binW));counts[b]++;sums[b]+=delta[i];}
  return Array.from({length:bins},(_,b)=>({r:(b+.5)*binW,delta:counts[b]>0?sums[b]/counts[b]:0}));
}
function measureAngular(sim, rMin, rMax, bins) {
  const {pts,delta,centerIdx}=sim;const cx=pts[centerIdx][0],cy=pts[centerIdx][1],bw=(2*Math.PI)/bins;
  const counts=new Float64Array(bins),sums=new Float64Array(bins);
  for(let i=0;i<pts.length;i++){const dx=pts[i][0]-cx,dy=pts[i][1]-cy,r=Math.sqrt(dx*dx+dy*dy);
  if(r<rMin||r>rMax)continue;let a=Math.atan2(dy,dx);if(a<0)a+=2*Math.PI;
  const b=Math.min(bins-1,Math.floor(a/bw));counts[b]++;sums[b]+=delta[i];}
  return Array.from({length:bins},(_,b)=>({angle:(b+.5)*bw,delta:counts[b]>0?sums[b]/counts[b]:0}));
}
function anisotropy(ap){if(!ap.length)return 0;const vs=ap.map(p=>p.delta);
const m=vs.reduce((a,b)=>a+b,0)/vs.length;if(m<1e-12)return 0;
return Math.sqrt(vs.reduce((a,v)=>a+(v-m)**2,0)/vs.length)/m;}
function fitInvR(rp){const v=rp.filter(p=>p.r>15&&p.delta>1e-7);if(v.length<3)return{exp:0,r2:0,A:0};
const lR=v.map(p=>Math.log(p.r)),lD=v.map(p=>Math.log(p.delta)),nn=lR.length;
const sx=lR.reduce((a,b)=>a+b,0),sy=lD.reduce((a,b)=>a+b,0);
const sxx=lR.reduce((a,b)=>a+b*b,0),sxy=lR.reduce((a,b,i)=>a+b*lD[i],0);
const sl=(nn*sxy-sx*sy)/(nn*sxx-sx*sx),ic=(sy-sl*sx)/nn;
const ym=sy/nn,sstot=lD.reduce((a,v)=>a+(v-ym)**2,0),ssres=lD.reduce((a,v,i)=>a+(v-(sl*lR[i]+ic))**2,0);
return{exp:sl,r2:sstot>0?1-ssres/sstot:0,A:Math.exp(ic)};}
function countDefects(states,triangles,N){let c=0;const st=(2*Math.PI)/N;
for(const t of triangles){const[a,b,cc]=t.v;
const angA=stateAngle(states[a],N),angB=stateAngle(states[b],N),angC=stateAngle(states[cc],N);
let d1=angB-angA;while(d1>Math.PI)d1-=2*Math.PI;while(d1<-Math.PI)d1+=2*Math.PI;
let d2=angC-angB;while(d2>Math.PI)d2-=2*Math.PI;while(d2<-Math.PI)d2+=2*Math.PI;
let d3=angA-angC;while(d3>Math.PI)d3-=2*Math.PI;while(d3<-Math.PI)d3+=2*Math.PI;
if(Math.abs((d1+d2+d3)/(2*Math.PI))>0.3)c++;}return c;}
function totalDeltaSum(sim){return sim.delta.reduce((a,b)=>a+b,0);}

// ── Colors ──
const C={bg:"#06060c",panel:"#0c0c16",border:"#181830",text:"#b0b0c8",dim:"#4a4a6a",
accent:"#6e5ce8",warm:"#e8785c",cold:"#5c8ee8",green:"#3aba6a",red:"#e84060",purple:"#a855f7"};
function heatColor(v){const t=Math.min(1,Math.max(0,v));
if(t<0.33)return`rgb(${Math.floor(8+t*3*60)},${Math.floor(8+t*3*20)},${Math.floor(30+t*3*130)})`;
if(t<0.66){const u=(t-.33)*3;return`rgb(${Math.floor(68+u*130)},${Math.floor(28+u*40)},${Math.floor(160+u*40)})`;}
const u=(t-.66)*3;return`rgb(${Math.floor(198+u*57)},${Math.floor(68+u*120)},${Math.floor(200-u*140)})`;}

// ═══════════════════════════
// COMPONENT
// ═══════════════════════════

export default function TrameBenchV2() {
  const canvasRef = useRef(null);
  const [N,setN]=useState(4);
  const [defect,setDefect]=useState("halfvortex");
  const [directional,setDirectional]=useState(true);
  const [noise,setNoise]=useState(0);
  const [running,setRunning]=useState(false);
  const [tick,setTick]=useState(0);
  const [speed,setSpeed]=useState(3);
  const [seed,setSeed]=useState(0);
  const [view,setView]=useState("heatmap");

  const [met,setMet]=useState({energy:0,defects:0,avgEnt:0,avgCoh:0,aniso:0,exp:0,r2:0,centerD:0,totalD:0,centerPT:1,minPT:1});
  const [rProf,setRProf]=useState([]);
  const [aProf,setAProf]=useState([]);
  const [eHist,setEHist]=useState([]);
  const [aHist,setAHist]=useState([]);
  const [dHist,setDHist]=useState([]);

  const simRef=useRef(null);

  const init=useCallback(()=>{
    simRef.current=initSim(N,defect,noise);
    setTick(0);setEHist([]);setAHist([]);setDHist([]);setRunning(false);
    measure(0);
  },[N,defect,noise,seed]);

  useEffect(()=>{init();},[init]);
  useEffect(()=>{if(simRef.current)simRef.current.noiseLevel=noise;},[noise]);

  const measure=(t)=>{
    const s=simRef.current;if(!s)return;
    const rp=measureRadial(s,25);const ap=measureAngular(s,40,180,24);
    const fit=fitInvR(rp);const ani=anisotropy(ap);
    const defs=countDefects(s.states,s.triangles,s.N);
    let tS=0,tC=0,tE=0;
    for(const psi of s.states){tS+=stateEntropy(psi);tC+=stateCoherence(psi);}
    // Oriented energy
    const Eloc=localOrientedEnergy(s.states,s.adj,s.linkPhases,s.pts,s.N);
    tE=Eloc.reduce((a,b)=>a+b,0);
    const td=totalDeltaSum(s);
    const centerPT = s.properTime ? s.properTime[s.centerIdx] : 1;
    const minPT = s.properTime ? Math.min(...s.properTime) : 1;
    setMet({energy:tE,defects:defs,avgEnt:tS/s.states.length,avgCoh:tC/s.states.length,
      aniso:ani,exp:fit.exp,r2:fit.r2,centerD:s.delta[s.centerIdx],totalD:td,centerPT,minPT});
    setRProf(rp);setAProf(ap);
  };

  useEffect(()=>{
    if(!running||!simRef.current)return;
    let raf,lt=tick;
    const step=()=>{const s=simRef.current;if(!s)return;
    for(let k=0;k<speed;k++){simStep(s,directional,0.03);lt++;}
    setTick(lt);
    if(lt%3===0){measure(lt);
      setEHist(p=>{const n=[...p,{t:lt,E:met.energy}];return n.length>150?n.slice(-150):n;});
      setAHist(p=>{const n=[...p,{t:lt,a:met.aniso}];return n.length>150?n.slice(-150):n;});
      setDHist(p=>{const n=[...p,{t:lt,d:met.totalD}];return n.length>150?n.slice(-150):n;});
    }
    raf=requestAnimationFrame(step);};
    raf=requestAnimationFrame(step);
    return()=>cancelAnimationFrame(raf);
  },[running,speed,directional]);

  // Render
  useEffect(()=>{
    const canvas=canvasRef.current;const s=simRef.current;
    if(!canvas||!s)return;
    const ctx=canvas.getContext("2d");const dpr=window.devicePixelRatio||1;
    canvas.width=W*dpr;canvas.height=H*dpr;ctx.setTransform(dpr,0,0,dpr,0,0);
    ctx.fillStyle=C.bg;ctx.fillRect(0,0,W,H);

    if(view==="heatmap"){
      const maxD=Math.max(...s.delta,0.0001);
      const gw=W/GRID,gh=H/GRID;
      for(let gx=0;gx<GRID;gx++){for(let gy=0;gy<GRID;gy++){
        const px=(gx+.5)*gw,py=(gy+.5)*gh;let wS=0,vS=0;
        for(let i=0;i<s.pts.length;i++){const dx=s.pts[i][0]-px,dy=s.pts[i][1]-py;
        const d2=dx*dx+dy*dy;if(d2<1){vS=s.delta[i];wS=1;break;}const w=1/d2;wS+=w;vS+=w*s.delta[i];}
        ctx.fillStyle=heatColor(wS>0?(vS/wS)/maxD:0);ctx.fillRect(gx*gw,gy*gh,gw+1,gh+1);}}
      // Nodes + phase arrows
      for(let i=0;i<s.pts.length;i++){const[x,y]=s.pts[i];
      if(s.isBoundary && s.isBoundary[i]){
        // Boundary node: small dim ring
        ctx.strokeStyle="rgba(100,100,100,0.3)";ctx.lineWidth=0.5;
        ctx.beginPath();ctx.arc(x,y,2,0,Math.PI*2);ctx.stroke();
        continue;
      }
      const a=stateAngle(s.states[i],s.N);
      const ent=stateEntropy(s.states[i]);const al=5+ent*5;
      ctx.strokeStyle=`rgba(255,255,255,${0.1+ent*0.2})`;ctx.lineWidth=0.7;
      ctx.beginPath();ctx.moveTo(x,y);ctx.lineTo(x+Math.cos(a)*al,y+Math.sin(a)*al);ctx.stroke();
      // Drain direction indicator
      if(directional&&s.delta[i]>maxD*0.05){
        ctx.fillStyle=`rgba(232,120,92,${Math.min(0.6,s.delta[i]/maxD)})`;
        ctx.beginPath();ctx.arc(x,y,2,0,Math.PI*2);ctx.fill();}}
      const cx2=s.pts[s.centerIdx][0],cy2=s.pts[s.centerIdx][1];
      ctx.strokeStyle=C.warm+"90";ctx.lineWidth=1.5;ctx.beginPath();ctx.arc(cx2,cy2,10,0,Math.PI*2);ctx.stroke();
      // Defect position marker (mobile)
      if (s.defectPos) {
        const [dx,dy] = s.defectPos;
        ctx.strokeStyle="#3aba6a";ctx.lineWidth=2;
        ctx.beginPath();ctx.moveTo(dx-8,dy);ctx.lineTo(dx+8,dy);ctx.stroke();
        ctx.beginPath();ctx.moveTo(dx,dy-8);ctx.lineTo(dx,dy+8);ctx.stroke();
        ctx.strokeStyle="#3aba6a50";ctx.lineWidth=1;
        ctx.beginPath();ctx.arc(dx,dy,14,0,Math.PI*2);ctx.stroke();
      }

    }else if(view==="radial"){
      const mg=50,pw=W-2*mg,ph=H-2*mg,rp=rProf;
      if(rp.length>0){const maxD=Math.max(...rp.map(p=>p.delta),1e-6),maxR=Math.max(...rp.map(p=>p.r),1);
      ctx.strokeStyle=C.dim;ctx.lineWidth=.5;ctx.beginPath();ctx.moveTo(mg,mg);ctx.lineTo(mg,H-mg);ctx.lineTo(W-mg,H-mg);ctx.stroke();
      ctx.fillStyle=C.dim;ctx.font="10px monospace";ctx.textAlign="center";ctx.fillText("r",W/2,H-mg+18);
      ctx.fillStyle=C.accent;
      for(const p of rp){const x=mg+(p.r/maxR)*pw,y=H-mg-(p.delta/maxD)*ph;ctx.beginPath();ctx.arc(x,y,3,0,Math.PI*2);ctx.fill();}
      const fit=fitInvR(rp);if(fit.A>0){ctx.strokeStyle=C.warm;ctx.lineWidth=1.5;ctx.setLineDash([4,3]);ctx.beginPath();
      for(let r=15;r<maxR;r+=2){const d=fit.A*Math.pow(r,fit.exp);const x=mg+(r/maxR)*pw,y=H-mg-(d/maxD)*ph;
      if(r===15)ctx.moveTo(x,y);else ctx.lineTo(x,y);}ctx.stroke();ctx.setLineDash([]);}
      ctx.fillStyle=C.accent;ctx.font="11px monospace";ctx.textAlign="left";
      ctx.fillText(`simulation (points)`,mg+10,mg+20);ctx.fillStyle=C.warm;
      ctx.fillText(`fit: delta ~ r^(${fit.exp.toFixed(3)})  R2=${fit.r2.toFixed(3)}`,mg+10,mg+36);
      ctx.fillStyle=fit.exp<-0.85&&fit.exp>-1.15?C.green:C.red;
      ctx.fillText(`expected: -1.000 ${Math.abs(fit.exp+1)<0.15?"✓":"✗"}`,mg+10,mg+52);}

    }else if(view==="angular"){
      const cx2=W/2,cy2=H/2,Rv=180,ap=aProf;
      if(ap.length>0){const maxD=Math.max(...ap.map(p=>p.delta),1e-6);
      ctx.strokeStyle=C.dim+"40";ctx.lineWidth=.5;
      for(let r=.25;r<=1;r+=.25){ctx.beginPath();ctx.arc(cx2,cy2,Rv*r,0,Math.PI*2);ctx.stroke();}
      for(let a=0;a<Math.PI*2;a+=Math.PI/4){ctx.beginPath();ctx.moveTo(cx2,cy2);ctx.lineTo(cx2+Math.cos(a)*Rv,cy2+Math.sin(a)*Rv);ctx.stroke();}
      ctx.fillStyle=C.accent+"40";ctx.strokeStyle=C.accent;ctx.lineWidth=2;ctx.beginPath();
      for(let i=0;i<=ap.length;i++){const p=ap[i%ap.length];const r=(p.delta/maxD)*Rv;
      const x=cx2+Math.cos(p.angle)*r,y=cy2+Math.sin(p.angle)*r;if(i===0)ctx.moveTo(x,y);else ctx.lineTo(x,y);}
      ctx.closePath();ctx.fill();ctx.stroke();
      const ani=anisotropy(ap);ctx.fillStyle=C.text;ctx.font="12px monospace";ctx.textAlign="center";
      ctx.fillText(`Anisotropie CV = ${ani.toFixed(4)}`,W/2,28);
      ctx.fillStyle=C.dim;ctx.font="10px monospace";
      ctx.fillText(`isotropic=0 | anisotrope>0.3`,W/2,46);
      ctx.fillText(`anneau r=[40,180]`,W/2,H-18);}

    }else if(view==="quantum"){
      const maxEnt=Math.log2(N);
      for(const[i,j]of s.edges){ctx.strokeStyle="rgba(80,80,140,0.06)";ctx.lineWidth=.3;
      ctx.beginPath();ctx.moveTo(s.pts[i][0],s.pts[i][1]);ctx.lineTo(s.pts[j][0],s.pts[j][1]);ctx.stroke();}
      for(let i=0;i<s.pts.length;i++){const[x,y]=s.pts[i];const ent=stateEntropy(s.states[i]);
      const t=ent/maxEnt;const rd=6+t*12;
      const grad=ctx.createRadialGradient(x,y,0,x,y,rd);
      grad.addColorStop(0,`rgba(${Math.floor(30+t*210)},${Math.floor(100-t*60)},${Math.floor(210-t*160)},0.8)`);
      grad.addColorStop(1,"rgba(0,0,0,0)");ctx.fillStyle=grad;ctx.beginPath();ctx.arc(x,y,rd,0,Math.PI*2);ctx.fill();
      // drain indicator: brightness = delta
      if(s.delta[i]>0.001){ctx.fillStyle=`rgba(232,120,92,${Math.min(0.8,s.delta[i]*30)})`;
      ctx.beginPath();ctx.arc(x,y,2,0,Math.PI*2);ctx.fill();}}
      ctx.fillStyle=C.text;ctx.font="10px monospace";ctx.textAlign="left";
      ctx.fillText("blue=pure state | red=superposed | orange dots=drained",10,18);

    }else if(view==="propertime"){
      // Proper time rate heatmap: dτ/dt = √χ
      const pt = s.properTime || new Float64Array(s.pts.length).fill(1);
      const gw=W/GRID,gh=H/GRID;
      for(let gx=0;gx<GRID;gx++){for(let gy=0;gy<GRID;gy++){
        const px=(gx+.5)*gw,py=(gy+.5)*gh;let wS=0,vS=0;
        for(let i=0;i<s.pts.length;i++){const dx=s.pts[i][0]-px,dy=s.pts[i][1]-py;
        const d2=dx*dx+dy*dy;if(d2<1){vS=pt[i];wS=1;break;}const w=1/d2;wS+=w;vS+=w*pt[i];}
        const val=wS>0?vS/wS:1;
        // Invert: slow=warm, fast=cool
        const t=1-Math.min(1,Math.max(0,val));
        const r=Math.floor(10+t*230),g=Math.floor(30+t*50),b=Math.floor(80+val*150);
        ctx.fillStyle=`rgb(${r},${g},${b})`;ctx.fillRect(gx*gw,gy*gh,gw+1,gh+1);}}
      // Nodes
      for(let i=0;i<s.pts.length;i++){const[x,y]=s.pts[i];
        const rate=pt[i]||1;
        ctx.fillStyle=`rgba(255,255,255,${0.15+rate*0.2})`;
        ctx.beginPath();ctx.arc(x,y,1.5+rate*2,0,Math.PI*2);ctx.fill();}
      // Center
      const cx2=s.pts[s.centerIdx][0],cy2=s.pts[s.centerIdx][1];
      ctx.strokeStyle=C.warm+"a0";ctx.lineWidth=1.5;ctx.beginPath();ctx.arc(cx2,cy2,10,0,Math.PI*2);ctx.stroke();
      // Legend
      ctx.fillStyle=C.text;ctx.font="10px monospace";ctx.textAlign="left";
      ctx.fillText("PROPER TIME  dτ/dt = √χ",10,18);
      ctx.fillStyle=C.dim;ctx.font="9px monospace";
      ctx.fillText("chaud=slowed (χ weak) | froid=fast (χ~1)",10,32);
      const centerRate = pt[s.centerIdx]||1;
      ctx.fillStyle=C.warm;
      ctx.fillText(`center: dτ/dt = ${centerRate.toFixed(4)}  (χ=${s.chi[s.centerIdx].toFixed(4)})`,10,46);
    }

    ctx.fillStyle=C.bg+"cc";ctx.fillRect(0,H-26,W,26);
    ctx.fillStyle=C.accent;ctx.font="bold 9px monospace";ctx.textAlign="left";
    ctx.fillText(`Z${N} | ${defect} | drain ${directional?"DIR":"ISO"} | bruit=${noise.toFixed(3)} | tick ${tick} | Σδ=${met.totalD.toFixed(3)}`,6,H-9);
  },[tick,view,N,defect,directional,noise,rProf,aProf,met]);

  const btn=(a)=>({padding:"4px 10px",fontSize:"10px",fontFamily:"'JetBrains Mono',monospace",
    border:`1px solid ${a?C.accent:C.border}`,borderRadius:"3px",cursor:"pointer",
    background:a?C.accent+"30":C.panel,color:a?"#ddd":C.dim,transition:"all .1s"});

  const miniChart=(data,key,color,w=155,h=34)=>{if(data.length<2) return (<div style={{color:C.dim,fontSize:"8px"}}>...</div>);
  const vs=data.map(d=>d[key]);const mx=Math.max(...vs,.001);
  const pts=data.map((d,i)=>`${(i/(data.length-1))*w},${h-(d[key]/mx)*(h-3)}`).join(" ");
  return (<svg width={w} height={h}><polyline points={pts} fill="none" stroke={color} strokeWidth="1.2"/></svg>);};

  return(
    <div style={{background:C.bg,color:C.text,fontFamily:"'JetBrains Mono','Fira Code',monospace",minHeight:"100vh",padding:"10px"}}>
      <div style={{fontSize:"13px",fontWeight:700,color:C.accent,letterSpacing:".3px"}}>DRAINAGE LATTICE — Test bench v2</div>
      <div style={{fontSize:"9px",color:C.dim,marginBottom:"8px"}}>
        Drainage by local oriented energy · directionality · profile 1/r · anisotropie · defects · decoherence
      </div>

      <div style={{display:"flex",gap:"5px",flexWrap:"wrap",marginBottom:"5px",alignItems:"center"}}>
        <span style={{fontSize:"9px",color:C.dim}}>N:</span>
        {[2,3,4,6].map(n=><button key={n} style={btn(N===n)} onClick={()=>setN(n)}>{n}</button>)}
        <div style={{width:1,height:18,background:C.border}}/>
        <span style={{fontSize:"9px",color:C.dim}}>default:</span>
        {[["vortex","boson"],["halfvortex","fermion"],["random","random"]].map(([m,l])=>
          <button key={m} style={btn(defect===m)} onClick={()=>setDefect(m)}>{l}</button>)}
        <div style={{width:1,height:18,background:C.border}}/>
        <button style={btn(directional)} onClick={()=>setDirectional(true)}>drain DIR</button>
        <button style={btn(!directional)} onClick={()=>setDirectional(false)}>drain ISO</button>
        <div style={{width:1,height:18,background:C.border}}/>
        <button style={btn(running)} onClick={()=>setRunning(!running)}>{running?"⏸":"▶"}</button>
        <button style={btn(false)} onClick={()=>setSeed(s=>s+1)}>↻</button>
        <button style={btn(false)} onClick={init}>↺</button>
        <span style={{fontSize:"9px",color:C.dim}}>×</span>
        {[1,3,10].map(s=><button key={s} style={btn(speed===s)} onClick={()=>setSpeed(s)}>{s}</button>)}
      </div>
      <div style={{display:"flex",gap:"6px",flexWrap:"wrap",marginBottom:"8px",alignItems:"center"}}>
        <span style={{fontSize:"9px",color:C.dim}}>bruit:</span>
        <input type="range" min="0" max="0.1" step="0.001" value={noise} onChange={e=>setNoise(+e.target.value)} style={{width:100,accentColor:C.accent}}/>
        <span style={{fontSize:"10px"}}>{noise.toFixed(3)}</span>
        <div style={{width:1,height:18,background:C.border}}/>
        <span style={{fontSize:"9px",color:C.dim}}>view:</span>
        {[["heatmap","deficit δ"],["radial","profile 1/r"],["angular","anisotropie"],["quantum","entropie Q"],["propertime","proper time"]].map(([m,l])=>
          <button key={m} style={btn(view===m)} onClick={()=>setView(m)}>{l}</button>)}
      </div>

      <div style={{display:"flex",gap:"8px",flexWrap:"wrap"}}>
        <div style={{border:`1px solid ${C.border}`,borderRadius:"4px",overflow:"hidden",flexShrink:0}}>
          <canvas ref={canvasRef} style={{width:W,height:H,display:"block"}}/>
        </div>

        <div style={{display:"flex",flexDirection:"column",gap:"5px",minWidth:210,flex:1}}>
          {/* Verdicts */}
          <div style={{background:C.panel,border:`1px solid ${C.border}`,borderRadius:"4px",padding:"8px"}}>
            <div style={{fontSize:"9px",color:C.accent,textTransform:"uppercase",letterSpacing:"1px",marginBottom:"5px"}}>Verdicts</div>
            {[
              [`sum_delta = ${met.totalD.toFixed(2)}`, met.totalD>0.01, "must croitre (drain active under the nodes)"],
              [`delta_center = ${met.centerD.toFixed(6)}`, met.centerD>1e-6, "the coeur of the defaut se creuse"],
              [`I_center = sqrt(chi_center) = ${met.centerPT.toFixed(4)}`, 
                met.centerPT<0.9999 && met.centerPT > 0.001,
                "slows (< 1) without geler (> 0)"],
              [`I_min = sqrt(chi_min) = ${met.minPT.toFixed(4)}`,
                met.minPT > 0.001,
                "none node does not must etre totalement gele"],
              [`delta_center vs I_center`,
                met.totalD>0.01 ? met.centerPT < 0.999 : true,
                "more of deficit = more of slowdown"],
              [`aniso_CV = ${met.aniso.toFixed(4)}`,true,
                directional?"drain DIR : signature directional expected":"drain ISO : trend isotropic"],
              [`n_defects = ${met.defects}`,
                defect==="halfvortex"?met.defects>0:true,
                defect==="halfvortex"?"half_vortex must survivre malgre the drain":""],
              [`S_mean = ${met.avgEnt.toFixed(3)}`,
                defect==="halfvortex"?met.avgEnt>0.05:true,
                defect==="halfvortex"?"coherence required for stabilize the fermion":""],
              [`C_mean = ${met.avgCoh.toFixed(3)}`,
                true, "measure the qualite of the superposition"],
            ].map(([text,ok,hint],i)=>(
              <div key={i} style={{display:"flex",gap:"5px",alignItems:"flex-start",marginBottom:"3px"}}>
                <span style={{fontSize:"11px",flexShrink:0,lineHeight:"13px"}}>{ok?"✓":"✗"}</span>
                <div><div style={{fontSize:"9px",color:ok?C.green:C.red,fontWeight:600}}>{text}</div>
                <div style={{fontSize:"8px",color:C.dim}}>{hint}</div></div>
              </div>))}
          </div>

          {/* Charts */}
          <div style={{background:C.panel,border:`1px solid ${C.border}`,borderRadius:"4px",padding:"7px"}}>
            <div style={{fontSize:"8px",color:C.dim,marginBottom:"2px"}}>Σδ(t) — deficit total</div>
            {miniChart(dHist,"d",C.warm)}
          </div>
          <div style={{background:C.panel,border:`1px solid ${C.border}`,borderRadius:"4px",padding:"7px"}}>
            <div style={{fontSize:"8px",color:C.dim,marginBottom:"2px"}}>Anisotropie(t)</div>
            {miniChart(aHist,"a",C.purple)}
          </div>
          <div style={{background:C.panel,border:`1px solid ${C.border}`,borderRadius:"4px",padding:"7px"}}>
            <div style={{fontSize:"8px",color:C.dim,marginBottom:"2px"}}>E oriented(t)</div>
            {miniChart(eHist,"E",C.cold)}
          </div>

          {/* Guide */}
          <div style={{background:C.panel,border:`1px solid ${C.border}`,borderRadius:"4px",padding:"7px",fontSize:"8px",color:C.dim,lineHeight:1.5}}>
            <div style={{color:C.accent,textTransform:"uppercase",letterSpacing:"1px",marginBottom:"3px",fontSize:"8px"}}>Tests to faire</div>
            <div><b style={{color:C.text}}>1.</b> Launch ▶ : Σδ must to grow = the lattice se creuse under the frustration</div>
            <div><b style={{color:C.text}}>2.</b> View "proper time" : the drained regions (chaud) ralentissent</div>
            <div><b style={{color:C.text}}>3.</b> Fermion vs Boson : comparer l'anisotropie en drain DIR</div>
            <div><b style={{color:C.text}}>4.</b> Monter the bruit : threshold where the ½ vortex s'effondre</div>
            <div><b style={{color:C.text}}>5.</b> Drain DIR vs ISO : anisotropie must differ</div>
            <div style={{marginTop:"4px",color:C.text,fontStyle:"italic",fontSize:"7px"}}>
              The profile 1/r is validated separately (§12.2, grid 41³). Here one teste the coupling oriented ↔ thermo.
            </div>
            <div style={{marginTop:"4px",color:C.text}}>
              {defect==="halfvortex"?"Fermion : the frustration drains the lattice → dτ/dt baisse → the dynamics freezes → self-trapping (§13)"
              :defect==="vortex"?"Boson : phases couvrent 2π → wake quasi-isotropic → not of gel local"
              :"Random : observe quels nodes se drainent (those with the more of frustration)"}
            </div>
          </div>
        </div>
      </div>
    </div>
  );
}

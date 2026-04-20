// ============================================================
// Original author: Stanislas Dewavrin
// Discrete Dynamic Drainage (DDD) — https://github.com/stanislasdewavrin/ddd
// ============================================================

import { useState, useEffect, useRef, useCallback } from "react";

// ════════════════════════════════════════════════════════
// DRAINAGE LATTICE — Discriminant test v3
// |k⟩ = oriented toward the k-th neighbor (not a angle absolute)
// The phase is relationnelle, not spatiale
// ════════════════════════════════════════════════════════

const W = 480, H = 480, N_NODES = 60;

// ── Complex ──
const cxAdd=(a,b)=>[a[0]+b[0],a[1]+b[1]];
const cxMul=(a,b)=>[a[0]*b[0]-a[1]*b[1],a[0]*b[1]+a[1]*b[0]];
const cxScale=(a,s)=>[a[0]*s,a[1]*s];
const cxConj=(a)=>[a[0],-a[1]];
const cxAbs2=(a)=>a[0]*a[0]+a[1]*a[1];
const cxFromPolar=(r,th)=>[r*Math.cos(th),r*Math.sin(th)];
function normalize(psi){let s=0;for(const c of psi)s+=cxAbs2(c);if(s<1e-30)return psi;const f=1/Math.sqrt(s);return psi.map(c=>cxScale(c,f));}

// ── Delaunay ──
function genPoints(n,w,h,m){
  const pts=[],cx=w/2,cy=h/2,R=Math.min(w,h)/2-m;
  for(let i=0;i<n;i++){const r=R*Math.sqrt(Math.random()),a=Math.random()*2*Math.PI;
  pts.push([cx+r*Math.cos(a),cy+r*Math.sin(a)]);}return pts;}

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

// ════════════════════════════════════════
// QUANTUM STATES ON LINKS
// |ψ_i⟩ = Σ_k a_k |neighbor_k⟩
// Each amplitude corresponds to a neighbor
// z_i = number of neighbors of node i
// ════════════════════════════════════════

// Create vortex: each node points toward the neighbor
// that is most tangential (perpendicular to radial direction)
function mkVortex(adj, pts, cx, cy, charge) {
  return pts.map((p, i) => {
    const z = adj[i].length;
    const psi = Array.from({length: z}, () => [0, 0]);
    if (z === 0) return psi;
    // Vortex direction at this point: tangential
    const radial = Math.atan2(p[1]-cy, p[0]-cx);
    const tangent = radial + (Math.PI/2) * charge;
    // Find neighbor closest to tangential direction
    let bestK = 0, bestDot = -Infinity;
    for (let k = 0; k < z; k++) {
      const j = adj[i][k];
      const linkAngle = Math.atan2(pts[j][1]-p[1], pts[j][0]-p[0]);
      const dot = Math.cos(linkAngle - tangent);
      if (dot > bestDot) { bestDot = dot; bestK = k; }
    }
    psi[bestK] = [1, 0];
    return psi;
  });
}

// Half-vortex: superposition of two neighbors
function mkHalfVortex(adj, pts, cx, cy) {
  return pts.map((p, i) => {
    const z = adj[i].length;
    const psi = Array.from({length: z}, () => [0, 0]);
    if (z === 0) return psi;
    const radial = Math.atan2(p[1]-cy, p[0]-cx);
    const tangent = radial + Math.PI/4; // half-angle
    // Find two best neighbors
    const scores = [];
    for (let k = 0; k < z; k++) {
      const j = adj[i][k];
      const the = Math.atan2(pts[j][1]-p[1], pts[j][0]-p[0]);
      scores.push({k, dot: Math.cos(the - tangent)});
    }
    scores.sort((a, b) => b.dot - a.dot);
    // Superposition of top 2
    psi[scores[0].k] = cxFromPolar(Math.SQRT1_2, 0);
    if (scores.length > 1) psi[scores[1].k] = cxFromPolar(Math.SQRT1_2, radial * 0.3);
    return psi;
  });
}

// Entropy
function stateEntropy(psi) {
  let S = 0;
  for (const c of psi) { const p = cxAbs2(c); if (p > 1e-15) S -= p * Math.log2(p); }
  return S;
}

// Dominant direction: which neighbor has highest probability?
function dominantDir(psi, adj_i, pts, i_pts) {
  let bestK = 0, bestP = 0;
  for (let k = 0; k < psi.length; k++) {
    const p = cxAbs2(psi[k]);
    if (p > bestP) { bestP = p; bestK = k; }
  }
  if (bestP < 1e-6 || !adj_i[bestK]) return null;
  const j = adj_i[bestK];
  return { j, p: bestP, k: bestK };
}

// Expected direction vector (weighted by probabilities)
function expectedDir(psi, adj_i, pts, iPos) {
  let dx = 0, dy = 0;
  for (let k = 0; k < psi.length; k++) {
    const p = cxAbs2(psi[k]);
    if (p < 1e-10 || k >= adj_i.length) continue;
    const j = adj_i[k];
    const ex = pts[j][0] - iPos[0], ey = pts[j][1] - iPos[1];
    const len = Math.sqrt(ex*ex + ey*ey);
    if (len < 1e-6) continue;
    dx += p * ex / len;
    dy += p * ey / len;
  }
  return { dx, dy, len: Math.sqrt(dx*dx + dy*dy) };
}

// ── Local energy: frustration with neighbors ──
// For each neighbor k of node i, compute overlap between
// ψ_i projected toward k and ψ_j projected toward i
function localEnergy(states, adj) {
  const n = states.length;
  const E = new Float64Array(n);
  for (let i = 0; i < n; i++) {
    const zi = adj[i].length;
    if (zi === 0) continue;
    let sum = 0;
    for (let k = 0; k < zi; k++) {
      const j = adj[i][k];
      const zj = adj[j].length;
      let kBack = -1;
      for (let l = 0; l < zj; l++) { if (adj[j][l] === i) { kBack = l; break; } }
      if (kBack < 0) continue;
      const pi_k = cxAbs2(states[i][k]);
      const pj_k = cxAbs2(states[j][kBack]);
      sum += (1 - pi_k * pj_k);
    }
    // Normalize by coordination: E_i in [0, 2] like a unit source
    E[i] = sum / zi;
  }
  return E;
}

// ── Defects: winding one triangles ──
function countDefects(states, adj, triangles, pts) {
  let count = 0;
  for (const t of triangles) {
    const [a, b, c] = t.v;
    // For each vertex, find the direction it points (expected angle)
    const da = expectedDir(states[a], adj[a], pts, pts[a]);
    const db = expectedDir(states[b], adj[b], pts, pts[b]);
    const dc = expectedDir(states[c], adj[c], pts, pts[c]);
    if (da.len < 1e-6 || db.len < 1e-6 || dc.len < 1e-6) continue;
    const angA = Math.atan2(da.dy, da.dx);
    const angB = Math.atan2(db.dy, db.dx);
    const angC = Math.atan2(dc.dy, dc.dx);
    let d1=angB-angA, d2=angC-angB, d3=angA-angC;
    while(d1>Math.PI)d1-=2*Math.PI;while(d1<-Math.PI)d1+=2*Math.PI;
    while(d2>Math.PI)d2-=2*Math.PI;while(d2<-Math.PI)d2+=2*Math.PI;
    while(d3>Math.PI)d3-=2*Math.PI;while(d3<-Math.PI)d3+=2*Math.PI;
    if (Math.abs((d1+d2+d3)/(2*Math.PI)) > 0.3) count++;
  }
  return count;
}

// ── Anisotropy ──
function measureAniso(pts, delta, centerIdx, rMin, rMax, bins) {
  const cx = pts[centerIdx][0], cy = pts[centerIdx][1], bw = (2*Math.PI)/bins;
  const counts = new Float64Array(bins), sums = new Float64Array(bins);
  for (let i = 0; i < pts.length; i++) {
    const dx = pts[i][0]-cx, dy = pts[i][1]-cy, r = Math.sqrt(dx*dx+dy*dy);
    if (r < rMin || r > rMax) continue;
    let a = Math.atan2(dy, dx); if (a < 0) a += 2*Math.PI;
    const b = Math.min(bins-1, Math.floor(a/bw));
    counts[b]++; sums[b] += delta[i];
  }
  const vals = [];
  for (let b = 0; b < bins; b++) vals.push(counts[b]>0 ? sums[b]/counts[b] : 0);
  const m = vals.reduce((a,b) => a+b, 0) / vals.length;
  if (m < 1e-12) return {cv: 0, vals};
  return {cv: Math.sqrt(vals.reduce((a,v) => a+(v-m)**2, 0)/vals.length)/m, vals};
}

// ════════════════════════════════
// SIMULATION
// ════════════════════════════════

function createSim(defect) {
  const cx = W/2, cy = H/2;
  const innerR = 160, outerR = 220, N_BOUNDARY = 40;

  const pts = [];
  for (let i = 0; i < N_NODES; i++) {
    const r = innerR * Math.sqrt(Math.random()), a = Math.random()*2*Math.PI;
    pts.push([cx + r*Math.cos(a), cy + r*Math.sin(a)]);
  }
  for (let i = 0; i < N_BOUNDARY; i++) {
    const a = (i/N_BOUNDARY)*2*Math.PI;
    pts.push([cx + outerR*Math.cos(a), cy + outerR*Math.sin(a)]);
  }

  const totalN = pts.length;
  const {edges, adj, triangles} = delaunay(pts);

  // States: z_i amplitudes per node (one per neighbor)
  let states;
  if (defect === "boson") {
    const allStates = mkVortex(adj, pts, cx, cy, 1);
    states = allStates;
  } else {
    const allStates = mkHalfVortex(adj, pts, cx, cy);
    states = allStates;
  }

  const R0 = 1, Rmin = 0.005;
  const R = new Float64Array(totalN).fill(R0);
  const chi = new Float64Array(totalN).fill(1);
  const delta = new Float64Array(totalN).fill(0);

  let centerIdx = 0, minD = Infinity;
  for (let i = 0; i < N_NODES; i++) {
    const d = (pts[i][0]-cx)**2 + (pts[i][1]-cy)**2;
    if (d < minD) { minD = d; centerIdx = i; }
  }

  const isBoundary = new Uint8Array(totalN);
  for (let i = N_NODES; i < totalN; i++) isBoundary[i] = 1;

  return {pts, edges, adj, triangles, states, R, chi, delta,
    R0, Rmin, centerIdx, isBoundary, nActive: N_NODES, nTotal: totalN,
    kappa: 0.015, alpha: 1/(2*Math.PI), Fmax: 0.0625};
}

function simStep(sim, directional, dt) {
  const {pts, edges, adj, states, R, chi, delta,
    R0, Rmin, kappa, alpha: aF, Fmax, isBoundary} = sim;
  const n = pts.length;

  // 1. chi, delta
  for (let i = 0; i < n; i++) {
    chi[i] = Math.max(0, Math.min(1, (R[i]-Rmin)/(R0-Rmin)));
    delta[i] = R0 - R[i];
  }

  // 2. Quantum evolution
  // Each node's state has z_i amplitudes (one per neighbor)
  // Coupling: neighbor j's amplitude pointing back at i influences i's amplitude toward j
  const next = states.map(psi => psi.map(c => [...c]));
  for (let i = 0; i < n; i++) {
    const zi = adj[i].length;
    const lc = chi[i];
    for (let k = 0; k < zi; k++) {
      const j = adj[i][k];
      // Find j's index pointing back to i
      const zj = adj[j].length;
      let kBack = -1;
      for (let l = 0; l < zj; l++) { if (adj[j][l] === i) { kBack = l; break; } }
      if (kBack < 0) continue;

      const coupling = Math.sqrt(lc * chi[j]);

      // j's amplitude toward i influences i's amplitude toward j
      // This is the quantum coupling: alignment tendency
      let hk = cxScale(states[j][kBack], coupling);

      // Also couple to j's other directions (shift coupling)
      for (let l = 0; l < zj; l++) {
        if (l === kBack) continue;
        hk = cxAdd(hk, cxScale(states[j][l], coupling * 0.1));
      }

      const dt_local = dt * Math.sqrt(lc);
      next[i][k] = cxAdd(next[i][k], cxScale([-hk[1], hk[0]], dt_local));
    }
    next[i] = normalize(next[i]);
  }
  sim.states = next;

  // 3. Drainage: D_i = kappa * E_i * chi^2 (§10.2)
  const E = localEnergy(next, adj);
  const drainFrom = new Float64Array(n);
  const drainTo = new Float64Array(n);

  for (let i = 0; i < n; i++) {
    if (E[i] < 1e-6 || isBoundary[i]) continue;
    const base = kappa * E[i] * chi[i] * chi[i];
    drainFrom[i] = base;

    if (directional) {
      // Drain goes toward neighbors proportional to |a_k|^2
      // This IS the directional drainage — no angle conversion needed
      let wTotal = 0;
      const zi = adj[i].length;
      for (let k = 0; k < zi; k++) wTotal += cxAbs2(next[i][k]);
      if (wTotal > 1e-12) {
        for (let k = 0; k < zi; k++) {
          const j = adj[i][k];
          drainTo[j] += base * (cxAbs2(next[i][k]) / wTotal);
        }
      }
    } else {
      const zi = adj[i].length;
      const share = base / zi;
      for (let k = 0; k < zi; k++) drainTo[adj[i][k]] += share;
    }
  }

  // 4. Redistribution
  const oF = new Float64Array(n), iF = new Float64Array(n);
  for (let i = 0; i < n; i++) {
    for (const j of adj[i]) {
      const f = Math.min(Fmax, aF * Math.max(delta[i]-delta[j], 0));
      oF[i] += f; iF[j] += f;
    }
  }

  // 5. Update R
  for (let i = 0; i < n; i++) {
    if (isBoundary[i]) { R[i] = R0; continue; }
    R[i] = Math.min(R0, Math.max(Rmin, R[i] - drainFrom[i] - drainTo[i] - oF[i] + iF[i]));
  }

  sim.E_local = E;
}

// ── Measure ──
function measure(sim) {
  const {pts, states, delta, chi, adj, triangles, centerIdx, isBoundary} = sim;
  const n = pts.length;
  let sumD = 0, sumEnt = 0, nFrozen = 0, nActive = 0;
  const chiActive = [];
  for (let i = 0; i < n; i++) {
    if (isBoundary[i]) continue;
    nActive++; sumD += delta[i]; sumEnt += stateEntropy(states[i]);
    chiActive.push(chi[i]); if (chi[i] < 0.01) nFrozen++;
  }
  const defs = countDefects(states, adj, triangles, pts);
  const chiCenter = chi[centerIdx];
  const Icenter = Math.sqrt(chiCenter);
  chiActive.sort((a,b) => a-b);
  const chiMedian = chiActive.length > 0 ? chiActive[Math.floor(chiActive.length/2)] : 1;
  const fracFrozen = nActive > 0 ? nFrozen/nActive : 0;
  const aniso = measureAniso(pts, delta, centerIdx, 30, 120, 16);
  return {sumD, avgEnt: nActive>0 ? sumEnt/nActive : 0, defs, Icenter,
    Imin: Math.sqrt(chiActive[0]||0), chiMedian, fracFrozen, nFrozen, nActive,
    anisoCV: aniso.cv, anisoVals: aniso.vals, deltaCenter: delta[centerIdx]};
}

// ── Colors ──
const C = {bg:"#08080e", panel:"#0e0e18", border:"#1a1a2e", text:"#b0b0c8", dim:"#555578",
  accent:"#6e5ce8", warm:"#e8785c", cold:"#5c8ee8", green:"#3aba6a", red:"#e84060"};

function heatCol(v) {
  const t = Math.min(1, Math.max(0, v));
  if (t < 0.5) { const u=t*2; return `rgb(${8+u*80|0},${8+u*20|0},${30+u*140|0})`; }
  const u = (t-0.5)*2; return `rgb(${88+u*167|0},${28+u*100|0},${170-u*110|0})`;
}

// ════════════════════════════════
// COMPONENT
// ════════════════════════════════
export default function TrameTest() {
  const canvasRef = useRef(null);
  const [defect, setDefect] = useState("fermion");
  const [directional, setDirectional] = useState(true);
  const [running, setRunning] = useState(false);
  const [tick, setTick] = useState(0);
  const [seed, setSeed] = useState(0);
  const [met, setMet] = useState(null);
  const simRef = useRef(null);

  const init = useCallback(() => {
    simRef.current = createSim(defect === "boson" ? "boson" : "halfvortex");
    setTick(0); setRunning(false); setMet(measure(simRef.current));
  }, [defect, seed]);

  useEffect(() => { init(); }, [init]);

  const doStep = (nSteps) => {
    if (!simRef.current) return;
    for (let k = 0; k < nSteps; k++) simStep(simRef.current, directional, 0.03);
    setTick(t => t + nSteps);
    setMet(measure(simRef.current));
  };

  useEffect(() => {
    if (!running || !simRef.current) return;
    let raf, lt = tick;
    const loop = () => {
      const s = simRef.current; if (!s) return;
      for (let k = 0; k < 3; k++) { simStep(s, directional, 0.03); lt++; }
      setTick(lt);
      if (lt % 6 === 0) setMet(measure(s));
      raf = requestAnimationFrame(loop);
    };
    raf = requestAnimationFrame(loop);
    return () => cancelAnimationFrame(raf);
  }, [running, directional]);

  // Render
  useEffect(() => {
    const cv = canvasRef.current, s = simRef.current;
    if (!cv || !s) return;
    const ctx = cv.getContext("2d"), dpr = window.devicePixelRatio || 1;
    cv.width = W*dpr; cv.height = H*dpr;
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    ctx.fillStyle = C.bg; ctx.fillRect(0, 0, W, H);

    const maxD = Math.max(...s.delta, 0.0001);

    // Edges
    for (const [i, j] of s.edges) {
      const stress = s.E_local ? ((s.E_local[i]||0)+(s.E_local[j]||0))/4 : 0;
      const t = Math.min(1, stress * 0.5);
      ctx.strokeStyle = `rgba(${60+t*150|0},${40+t*30|0},${100+t*80|0},${0.12+t*0.3})`;
      ctx.lineWidth = 0.4 + t * 1.2;
      ctx.beginPath(); ctx.moveTo(s.pts[i][0], s.pts[i][1]); ctx.lineTo(s.pts[j][0], s.pts[j][1]); ctx.stroke();
    }

    // Nodes
    for (let i = 0; i < s.pts.length; i++) {
      const [x, y] = s.pts[i];
      if (s.isBoundary[i]) {
        ctx.strokeStyle = "#ffffff15"; ctx.lineWidth = 0.5;
        ctx.beginPath(); ctx.arc(x, y, 3, 0, Math.PI*2); ctx.stroke();
        continue;
      }

      const ent = stateEntropy(s.states[i]);
      const d = s.delta[i] / maxD;
      const r = 3 + d * 6;

      // Fill: deficit
      ctx.fillStyle = heatCol(d);
      ctx.beginPath(); ctx.arc(x, y, r, 0, Math.PI*2); ctx.fill();

      // Ring: superposition
      if (ent > 0.3) {
        ctx.strokeStyle = `rgba(110,92,232,${Math.min(0.8, ent*0.4)})`;
        ctx.lineWidth = 1.5;
        ctx.beginPath(); ctx.arc(x, y, r+2, 0, Math.PI*2); ctx.stroke();
      }

      // Arrow: expected direction (weighted by probabilities toward actual neighbors)
      const dir = expectedDir(s.states[i], s.adj[i], s.pts, [x, y]);
      if (dir.len > 0.05) {
        const al = 8 + dir.len * 10;
        ctx.strokeStyle = `rgba(255,255,255,${0.2 + dir.len * 0.5})`;
        ctx.lineWidth = 1;
        ctx.beginPath(); ctx.moveTo(x, y);
        ctx.lineTo(x + dir.dx/dir.len * al, y + dir.dy/dir.len * al);
        ctx.stroke();
        // Arrowhead
        const ang = Math.atan2(dir.dy, dir.dx);
        const ax = x + dir.dx/dir.len * al, ay = y + dir.dy/dir.len * al;
        ctx.beginPath();
        ctx.moveTo(ax, ay);
        ctx.lineTo(ax + Math.cos(ang+2.6)*4, ay + Math.sin(ang+2.6)*4);
        ctx.moveTo(ax, ay);
        ctx.lineTo(ax + Math.cos(ang-2.6)*4, ay + Math.sin(ang-2.6)*4);
        ctx.stroke();
      }

      // Small dots showing probability per neighbor
      const zi = s.adj[i].length;
      for (let k = 0; k < zi; k++) {
        const p = cxAbs2(s.states[i][k]);
        if (p < 0.05) continue;
        const j = s.adj[i][k];
        const jx = s.pts[j][0], jy = s.pts[j][1];
        const mx = x + (jx-x)*0.3, my = y + (jy-y)*0.3;
        ctx.fillStyle = `rgba(110,232,150,${p*0.7})`;
        ctx.beginPath(); ctx.arc(mx, my, 1.5 + p*2, 0, Math.PI*2); ctx.fill();
      }
    }

    ctx.fillStyle = C.accent; ctx.font = "bold 11px monospace"; ctx.textAlign = "left";
    ctx.fillText(`${defect} | drain ${directional?"DIR":"ISO"} | tick ${tick}`, 8, 18);
    ctx.fillStyle = C.dim; ctx.font = "9px monospace";
    ctx.fillText("arrow = expected direction | green dots = |a_k|^2 per neighbor", 8, 32);

  }, [tick, defect, directional, met]);

  const ok = (v) => ({color: v ? C.green : C.red, fontWeight: 700});
  const btn = (a) => ({padding:"5px 14px", fontSize:"11px", fontFamily:"monospace",
    border:`1px solid ${a ? C.accent : C.border}`, borderRadius:"3px", cursor:"pointer",
    background: a ? C.accent+"30" : C.panel, color: a ? "#ddd" : C.dim});

  const polarChart = (vals) => {
    if (!vals || vals.length < 3) return null;
    const max = Math.max(...vals, 0.001), R = 50, pcx = 60, pcy = 60;
    const pts2 = vals.map((v, i) => {
      const a = (i/vals.length)*Math.PI*2, r = (v/max)*R;
      return `${pcx+Math.cos(a)*r},${pcy+Math.sin(a)*r}`;
    }).join(" ");
    return (
      <svg width={120} height={120}>
        <circle cx={pcx} cy={pcy} r={R} fill="none" stroke="#ffffff10" strokeWidth="0.5"/>
        <circle cx={pcx} cy={pcy} r={R*0.5} fill="none" stroke="#ffffff08" strokeWidth="0.5"/>
        <polygon points={pts2} fill={C.accent+"30"} stroke={C.accent} strokeWidth="1.5"/>
      </svg>
    );
  };

  return (
    <div style={{background:C.bg, color:C.text, fontFamily:"'JetBrains Mono',monospace", padding:"12px", minHeight:"100vh"}}>
      <div style={{fontSize:"14px", fontWeight:700, color:C.accent}}>DRAINAGE LATTICE — Discriminant test v3</div>
      <div style={{fontSize:"9px", color:C.dim, marginBottom:"10px"}}>
        |k⟩ = oriented toward the k-th neighbor — the phase is relationnelle, not spatiale
      </div>

      <div style={{display:"flex", gap:"6px", flexWrap:"wrap", marginBottom:"10px", alignItems:"center"}}>
        {[["boson","boson (vortex +1)"],["fermion","fermion (½ vortex)"]].map(([m,l]) =>
          <button key={m} style={btn(defect===m)} onClick={() => setDefect(m)}>{l}</button>)}
        <div style={{width:1, height:20, background:C.border}}/>
        <button style={btn(directional)} onClick={() => setDirectional(true)}>drain DIR</button>
        <button style={btn(!directional)} onClick={() => setDirectional(false)}>drain ISO</button>
        <div style={{width:1, height:20, background:C.border}}/>
        <button style={btn(running)} onClick={() => setRunning(!running)}>{running ? "⏸ pause" : "▶ launch"}</button>
        <button style={btn(false)} onClick={() => doStep(1)}>⏭ 1 tick</button>
        <button style={btn(false)} onClick={() => doStep(10)}>⏭ 10</button>
        <button style={btn(false)} onClick={() => doStep(100)}>⏭ 100</button>
        <button style={btn(false)} onClick={() => setSeed(s => s+1)}>nouveau</button>
        <button style={btn(false)} onClick={init}>reinit</button>
      </div>

      <div style={{display:"flex", gap:"10px", flexWrap:"wrap"}}>
        <div style={{border:`1px solid ${C.border}`, borderRadius:"4px", overflow:"hidden", flexShrink:0}}>
          <canvas ref={canvasRef} style={{width:W, height:H, display:"block"}}/>
        </div>

        {met && <div style={{display:"flex", flexDirection:"column", gap:"8px", minWidth:260, flex:1}}>

          <div style={{background:C.panel, border:`1px solid ${C.border}`, borderRadius:"4px", padding:"10px"}}>
            <div style={{fontSize:"10px", color:C.accent, fontWeight:700, marginBottom:"6px"}}>TEST 1 — The frustration drains-t-it the lattice ?</div>
            <div style={{fontSize:"11px", ...ok(met.sumD > 0.01)}}>
              sum_delta = {met.sumD.toFixed(3)} {met.sumD > 0.01 ? "✓ yes" : "✗ no"}
            </div>
            <div style={{fontSize:"11px", ...ok(met.deltaCenter > 1e-5)}}>
              delta_center = {met.deltaCenter.toFixed(6)} {met.deltaCenter > 1e-5 ? "✓" : "✗"}
            </div>
            <div style={{fontSize:"8px", color:C.dim, marginTop:"2px"}}>
              E_orient drains R — the lattice se creuse under the frustration
            </div>
          </div>

          <div style={{background:C.panel, border:`1px solid ${C.border}`, borderRadius:"4px", padding:"10px"}}>
            <div style={{fontSize:"10px", color:C.accent, fontWeight:700, marginBottom:"6px"}}>TEST 2 — Saturation localisee + slowdown</div>
            <div style={{fontSize:"11px", ...ok(met.Icenter < 0.999)}}>
              I_center = {met.Icenter.toFixed(4)} {met.Icenter < 0.999 ? "✓ center slowed" : "✗"}
            </div>
            <div style={{fontSize:"11px", ...ok(met.fracFrozen < 0.5)}}>
              frozen = {met.nFrozen}/{met.nActive} ({(met.fracFrozen*100).toFixed(0)}%) {met.fracFrozen < 0.5 ? "✓ localise" : "✗ massif"}
            </div>
            <div style={{fontSize:"11px", ...ok(met.chiMedian > 0.3)}}>
              chi_median = {met.chiMedian.toFixed(4)} {met.chiMedian > 0.3 ? "✓ lattice saine" : "✗ epuisee"}
            </div>
            <div style={{fontSize:"8px", color:C.dim, marginTop:"2px"}}>
              §10.1 : R_min regularise the coeur. Saturation localisee = normal.
            </div>
          </div>

          <div style={{background:C.panel, border:`1px solid ${C.border}`, borderRadius:"4px", padding:"10px"}}>
            <div style={{fontSize:"10px", color:C.accent, fontWeight:700, marginBottom:"6px"}}>TEST 3 — The wake is it anisotrope ?</div>
            <div style={{fontSize:"11px", ...ok(directional ? met.anisoCV > 0.05 : true)}}>
              aniso_CV = {met.anisoCV.toFixed(4)}
              {directional ? (met.anisoCV > 0.05 ? " ✓ directional" : " ✗ isotropic") : " (drain ISO)"}
            </div>
            <div style={{marginTop:"6px"}}>{polarChart(met.anisoVals)}</div>
            <div style={{fontSize:"8px", color:C.dim}}>
              {defect === "boson"
                ? "Boson : wake quasi-isotropic expected"
                : "Fermion : wake anisotrope expected"}
            </div>
          </div>

          <div style={{background:C.panel, border:`1px solid ${C.border}`, borderRadius:"4px", padding:"10px"}}>
            <div style={{fontSize:"10px", color:C.accent, fontWeight:700, marginBottom:"6px"}}>TEST 4 — The demi-vortex survit-it ?</div>
            <div style={{fontSize:"11px", ...ok(defect === "fermion" ? met.defs > 0 : true)}}>
              n_defects = {met.defs} {defect === "fermion" ? (met.defs > 0 ? " ✓ survit" : " ✗ effondre") : " (boson)"}
            </div>
            <div style={{fontSize:"11px", ...ok(met.avgEnt > 0.05)}}>
              S_mean = {met.avgEnt.toFixed(3)} {met.avgEnt > 0.05 ? "✓ coherence" : "✗ decohered"}
            </div>
            <div style={{fontSize:"8px", color:C.dim, marginTop:"2px"}}>
              The fermion survit a its propre drainage — auto-piegeage §13
            </div>
          </div>

        </div>}
      </div>
    </div>
  );
}

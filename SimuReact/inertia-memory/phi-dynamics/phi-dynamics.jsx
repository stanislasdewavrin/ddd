// ============================================================
// Original author: Stanislas Dewavrin
// Discrete Dynamic Drainage (DDD) — https://github.com/stanislasdewavrin/ddd
// ============================================================

import { useState, useEffect, useRef, useCallback } from "react";

// ============================================================
// DRAINAGE LATTICE - DIRECTIONAL MEMORY - DYNAMIC phi
// ============================================================
// phi is a variable d'etat propre a each object (ch.20)
// The speed T = sqrt(chi)*sin(phi) is entierement emergente
//
// Ch.12 : D = kappa*E*chi^2*gauss(sigma)
// Ch.13 : F = min(Fmax, alpha*delta_diff)
// Ch.6  : T^2 + I^2 = chi_i
// Ch.7  : T = sqrt(chi)*sin(phi)   I = sqrt(chi)*cos(phi)
// Ch.8  : v/c = sin(phi)
// Ch.10 : C_i = lambdaR*R_i
//         Avec_i = Sum_j (C_j - C_i) * e_ij
// Ch.20 : dphi/dt = lambda*cos(phi) - mu*sin(phi) + gammaA*(With.nperp)
//
// ============================================================

const N = 151;
const R0   = 1.0;
const RMIN = 0.005;
const KAPPA = 0.015;
const ALPHA = 0.15;
const FMAX  = 0.02;
const BUF_W    = 25;
const BUF_RATE = 0.1;
const BATCH    = 50;
const CONV_THR = 2e-9;
const CONV_MIN = 4000;
const LAMBDA_R = 1.0;
const A_RAD = 4;
const A_SAM = 8;
const MASS_SIG = 3.0;
const TRAJ_MAX = 600;

const COLORS = [
  { stroke: "#00ff88", fill: "rgba(0,255,136,0.22)",  traj: "0,255,136"   },
  { stroke: "#00cfff", fill: "rgba(0,207,255,0.22)",  traj: "0,207,255"   },
  { stroke: "#ff9900", fill: "rgba(255,153,0,0.22)",  traj: "255,153,0"   },
  { stroke: "#cc44ff", fill: "rgba(204,68,255,0.22)", traj: "204,68,255"  },
  { stroke: "#ff4488", fill: "rgba(255,68,136,0.22)", traj: "255,68,136"  },
  { stroke: "#aaff00", fill: "rgba(170,255,0,0.22)",  traj: "170,255,0"   },
  { stroke: "#ff6644", fill: "rgba(255,102,68,0.22)", traj: "255,102,68"  },
  { stroke: "#44ffee", fill: "rgba(68,255,238,0.22)", traj: "68,255,238"  },
];
let _cidx = 0;

function chiF(R) { return Math.max(0, (R - RMIN) / (R0 - RMIN)); }
function dte(i, j) { return Math.min(i, j, N - 1 - i, N - 1 - j); }

// --- Buffer boundaries ---
let _br = null;
function getBR() {
  if (_br) return _br;
  _br = new Float64Array(N * N);
  for (let i = 0; i < N; i++)
    for (let j = 0; j < N; j++) {
      const d = dte(i, j);
      if (d < BUF_W) { const t = 1 - d / BUF_W; _br[i*N+j] = BUF_RATE*t*t; }
    }
  return _br;
}

// --- Neighbors 4-connexes ---
let _nbIdx = null, _nbCnt = null;
function initNB() {
  if (_nbIdx) return;
  _nbCnt = new Uint8Array(N * N);
  _nbIdx = new Int32Array(N * N * 4);
  for (let i = 0; i < N; i++)
    for (let j = 0; j < N; j++) {
      const k = i*N+j; let c = 0;
      if (i > 0)     { _nbIdx[k*4+c]=(i-1)*N+j; c++; }
      if (i < N-1)   { _nbIdx[k*4+c]=(i+1)*N+j; c++; }
      if (j > 0)     { _nbIdx[k*4+c]=i*N+(j-1); c++; }
      if (j < N-1)   { _nbIdx[k*4+c]=i*N+(j+1); c++; }
      _nbCnt[k] = c;
    }
}

function makeGrid() { const g = new Float64Array(N*N); g.fill(R0); return g; }

// ============================================================
// Vecteur of retention asymetrique A (ch.10)
// A_i = Sum_{j~i} (C_j - C_i) * e_ij   C_i = lambdaR*R_i
// ============================================================
function computeA(pi, pj, grid) {
  const ri = Math.max(0, Math.min(N-1, Math.round(pi)));
  const rj = Math.max(0, Math.min(N-1, Math.round(pj)));
  const Ci = LAMBDA_R * grid[ri*N+rj];
  let Ai = 0, Aj = 0;
  const dirs = [[-1,0],[1,0],[0,-1],[0,1]];
  for (const [di, dj] of dirs) {
    const ni = ri+di, nj = rj+dj;
    if (ni<0||ni>=N||nj<0||nj>=N) continue;
    const Cj = LAMBDA_R * grid[ni*N+nj];
    Ai += (Cj-Ci)*di; Aj += (Cj-Ci)*dj;
  }
  for (let s = 2; s <= A_RAD; s++) {
    const w = 1.0/s;
    for (let a = 0; a < A_SAM; a++) {
      const ang = (a/A_SAM)*2*Math.PI;
      const rdi = Math.cos(ang), rdj = Math.sin(ang);
      const ni = Math.round(pi+rdi*s), nj = Math.round(pj+rdj*s);
      if (ni<0||ni>=N||nj<0||nj>=N) continue;
      const Cj = LAMBDA_R * grid[ni*N+nj];
      Ai += (Cj-Ci)*rdi*w; Aj += (Cj-Ci)*rdj*w;
    }
  }
  return { Ai, Aj };
}

// ============================================================
// Tick physique ch.12 + ch.13
// ============================================================
function stepGrid(grid, mi, mj, Esrc, objs, Eobj, sigObj) {
  const nn = N*N;
  const brs = getBR(); initNB();
  const delta = new Float64Array(nn);
  for (let k = 0; k < nn; k++) delta[k] = R0 - grid[k];

  const fn = new Float64Array(nn);
  for (let k = 0; k < nn; k++) {
    const dk = delta[k], cnt = _nbCnt[k], base = k*4;
    for (let n = 0; n < cnt; n++) {
      const nk = _nbIdx[base+n];
      const diff = dk - delta[nk];
      if (diff > 0) { const ff = Math.min(FMAX, ALPHA*diff); fn[k]+=ff; fn[nk]-=ff; }
    }
  }

  const ng = new Float64Array(nn);
  for (let k = 0; k < nn; k++) ng[k] = grid[k] + fn[k];

  // Drain M
  const sig2M = 2*MASS_SIG*MASS_SIG;
  for (let i = 0; i < N; i++)
    for (let j = 0; j < N; j++) {
      const di=i-mi, dj=j-mj;
      const w = Math.exp(-(di*di+dj*dj)/sig2M);
      if (w < 1e-6) continue;
      const k = i*N+j; const c = chiF(ng[k]);
      ng[k] -= KAPPA*Esrc*c*c*w;
    }

  // Drain objects
  const sig2O = 2*sigObj*sigObj;
  for (const o of objs) {
    if (o.captured) continue;
    for (let i = 0; i < N; i++)
      for (let j = 0; j < N; j++) {
        const di=i-o.pi, dj=j-o.pj;
        const w = Math.exp(-(di*di+dj*dj)/sig2O);
        if (w < 1e-6) continue;
        const k = i*N+j; const c = chiF(ng[k]);
        ng[k] -= KAPPA*Eobj*c*c*w;
      }
  }

  let bi = 0;
  for (let k = 0; k < nn; k++) {
    const br = brs[k];
    if (br > 0) { const c2 = br*(R0-ng[k]); ng[k]+=c2; bi+=c2; }
    if (ng[k] < RMIN) ng[k] = RMIN;
    else if (ng[k] > R0) ng[k] = R0;
  }
  return { grid: ng, bi };
}

// ============================================================
// Propagation object - phi variable d'etat (ch.20)
// dphi/dt = lambda*cos(phi) - mu*sin(phi) + gammaA*(A.nperp)
// T = sqrt(chi)*sin(phi)  [ch.7]
// ============================================================
function propagateObj(obj, grid, lambda, mu, gammaA) {
  if (!obj || obj.captured) return obj;

  const oi = Math.max(1, Math.min(N-2, Math.round(obj.pi)));
  const oj = Math.max(1, Math.min(N-2, Math.round(obj.pj)));
  const chiLoc = chiF(grid[oi*N+oj]);

  const { Ai, Aj } = computeA(obj.pi, obj.pj, grid);
  const Amag = Math.sqrt(Ai*Ai+Aj*Aj);

  const ni = obj.di, nj = obj.dj;
  const pi = -nj, pj = ni; // nperp left

  const A_perp = Ai*pi + Aj*pj;
  const A_long = Ai*ni + Aj*nj;

  // Ch.20 Euler dt=1
  // A pointe toward high R (strong retention). L'object va toward least retention,
  // either the direction OPPOSITE a A => signe negatif one A_perp (ch.10.4)
  const phi = obj.phi;
  const dPhi = lambda*Math.cos(phi) - mu*Math.sin(phi) - gammaA*A_perp;
  const newPhi = Math.max(0, Math.min(Math.PI/2 - 1e-6, phi+dPhi));

  // Ch.7 speed emergente
  const sqrtChi = Math.sqrt(Math.max(0, chiLoc));
  const T      = sqrtChi * Math.sin(newPhi);
  const I_comp = sqrtChi * Math.cos(newPhi);



  // Mise a jour direction : runs toward least retention = -A_perp
  let newDi = ni - gammaA*A_perp*pi;
  let newDj = nj - gammaA*A_perp*pj;
  const normD = Math.sqrt(newDi*newDi+newDj*newDj);
  if (normD > 1e-10) { newDi/=normD; newDj/=normD; }
  else { newDi=ni; newDj=nj; }

  // Deplacement T*n
  let newPi = obj.pi + newDi*T;
  let newPj = obj.pj + newDj*T;
  let fdi = newDi, fdj = newDj;

  if (newPi < 3)     { newPi=3;     fdi= Math.abs(fdi); }
  if (newPi > N-4)   { newPi=N-4;   fdi=-Math.abs(fdi); }
  if (newPj < 3)     { newPj=3;     fdj= Math.abs(fdj); }
  if (newPj > N-4)   { newPj=N-4;   fdj=-Math.abs(fdj); }

  return { ...obj, pi:newPi, pj:newPj, di:fdi, dj:fdj, phi:newPhi, chiLoc, T, I_comp, Amag, A_perp, A_long };
}

// ============================================================
// Colormap 5 segments identique Drainage_R_0_999
// ============================================================
function cmap(t) {
  let r,g,b;
  if (t < 0.15)      { const s=t/0.15;        r=6;        g=10+10*s;  b=30+50*s;  }
  else if (t < 0.40) { const s=(t-0.15)/0.25; r=6+10*s;   g=20+120*s; b=80+130*s; }
  else if (t < 0.65) { const s=(t-0.40)/0.25; r=16+180*s; g=140+80*s; b=210-140*s;}
  else if (t < 0.85) { const s=(t-0.65)/0.20; r=196+50*s; g=220+20*s; b=70-40*s;  }
  else               { const s=(t-0.85)/0.15; r=246+9*s;  g=240+15*s; b=30+225*s; }
  return [Math.max(0,Math.min(255,r|0)), Math.max(0,Math.min(255,g|0)), Math.max(0,Math.min(255,b|0))];
}

// ============================================================
// Rendu canvas (function pure, appelable since useEffect and RAF)
// ============================================================
function drawCanvas(cv, grid, mi, mj, objsArr, trajsMap, selId, showTraj, showA) {
  if (!cv || !grid) return;
  const W = cv.width, H = cv.height;
  if (W === 0 || H === 0) return;
  const ctx = cv.getContext("2d");
  const cw = W/N, ch = H/N;

  // Heatmap
  let dmin = Infinity, dmax = -Infinity;
  for (let k = 0; k < N*N; k++) {
    const d = R0 - grid[k];
    if (d < dmin) dmin = d;
    if (d > dmax) dmax = d;
  }
  const rng = dmax - dmin;
  if (rng < 1e-15) {
    ctx.fillStyle = "#080c18"; ctx.fillRect(0,0,W,H);
    ctx.fillStyle = "#445"; ctx.font = "14px monospace"; ctx.textAlign = "center";
    ctx.fillText("Launch Run", W/2, H/2);
    return;
  }

  const img = ctx.createImageData(W, H);
  for (let i = 0; i < N; i++)
    for (let j = 0; j < N; j++) {
      const d = R0 - grid[i*N+j];
      const t = (d-dmin)/rng;
      let [r,g,b] = cmap(t);
      const of = dte(i,j);
      if (of < BUF_W) { const bf=(1-of/BUF_W)*0.15; r=Math.round(r*(1-bf)+120*bf); g=Math.round(g*(1-bf)+40*bf); }
      const x0=Math.floor(j*cw), y0=Math.floor(i*ch);
      const x1=Math.min(W,Math.floor((j+1)*cw)), y1=Math.min(H,Math.floor((i+1)*ch));
      for (let py=y0; py<y1; py++)
        for (let px=x0; px<x1; px++) {
          const idx=(py*W+px)*4;
          img.data[idx]=r; img.data[idx+1]=g; img.data[idx+2]=b; img.data[idx+3]=255;
        }
    }
  ctx.putImageData(img, 0, 0);

  // Trajectoires
  if (showTraj) {
    for (const [id, traj] of trajsMap.entries()) {
      if (traj.length < 2) continue;
      const obj = objsArr.find(o => o.id === id);
      if (!obj) continue;
      const rgb = obj.color.traj;
      const isSel = id === selId;
      for (let t = 1; t < traj.length; t++) {
        const alpha = (t/traj.length)*(isSel?0.9:0.4)+0.05;
        const p=traj[t], pp=traj[t-1];
        ctx.beginPath();
        ctx.moveTo(pp.pj*cw+cw/2, pp.pi*ch+ch/2);
        ctx.lineTo(p.pj*cw+cw/2,  p.pi*ch+ch/2);
        ctx.strokeStyle = `rgba(${rgb},${alpha})`;
        ctx.lineWidth = isSel ? 2.0 : 1.2;
        ctx.stroke();
      }
    }
  }

  // Vecteur A (object selectionne)
  if (showA && selId !== null) {
    const o = objsArr.find(ob => ob.id===selId);
    if (o && !o.captured && o.Amag > 0) {
      const ox=o.pj*cw+cw/2, oy=o.pi*ch+ch/2;
      const { Ai, Aj } = computeA(o.pi, o.pj, grid);
      const mag = Math.sqrt(Ai*Ai+Aj*Aj);
      if (mag > 1e-8) {
        const scale = Math.min(cw*8, mag*cw*30);
        const aN=Ai/mag, bN=Aj/mag;
        ctx.beginPath(); ctx.moveTo(ox,oy); ctx.lineTo(ox+bN*scale, oy+aN*scale);
        ctx.strokeStyle="rgba(255,210,0,0.9)"; ctx.lineWidth=2.5; ctx.stroke();
        ctx.beginPath(); ctx.arc(ox+bN*scale, oy+aN*scale, 4, 0, Math.PI*2);
        ctx.fillStyle="#ffd200"; ctx.fill();
      }
    }
  }

  // Mass M
  const mox=mj*cw+cw/2, moy=mi*ch+ch/2;
  ctx.beginPath(); ctx.arc(mox,moy,cw*3,0,Math.PI*2); ctx.fillStyle="rgba(255,220,0,0.10)"; ctx.fill();
  ctx.beginPath(); ctx.arc(mox,moy,cw*2,0,Math.PI*2); ctx.strokeStyle="rgba(255,220,0,0.85)"; ctx.lineWidth=2; ctx.stroke();
  ctx.fillStyle="#ffdd00"; ctx.font=`bold ${Math.max(9,Math.round(cw*1.4))}px monospace`;
  ctx.textAlign="center"; ctx.textBaseline="middle"; ctx.fillText("M",mox,moy);

  // Objects
  for (const o of objsArr) {
    const ox=o.pj*cw+cw/2, oy=o.pi*ch+ch/2;
    const isSel = o.id===selId;
    if (!o.captured) {
      ctx.beginPath(); ctx.arc(ox-o.dj*cw*2, oy-o.di*ch*2, cw*2.5,0,Math.PI*2);
      ctx.fillStyle=o.color.fill.replace("0.22","0.05"); ctx.fill();
      ctx.beginPath(); ctx.moveTo(ox,oy); ctx.lineTo(ox+o.dj*cw*6, oy+o.di*ch*6);
      ctx.strokeStyle=o.color.stroke+"cc"; ctx.lineWidth=isSel?2.2:1.5; ctx.stroke();
      ctx.beginPath(); ctx.arc(ox,oy,cw*(isSel?2.4:1.8),0,Math.PI*2);
      ctx.fillStyle=o.color.fill; ctx.fill();
      ctx.strokeStyle=o.color.stroke; ctx.lineWidth=isSel?2.5:1.5; ctx.stroke();
      ctx.fillStyle=o.color.stroke; ctx.font=`bold ${Math.max(7,Math.round(cw))}px monospace`;
      ctx.textAlign="center"; ctx.textBaseline="middle"; ctx.fillText(o.label,ox,oy);
      if (isSel) { ctx.beginPath(); ctx.arc(ox,oy,cw*3.2,0,Math.PI*2); ctx.strokeStyle=o.color.stroke+"44"; ctx.lineWidth=1; ctx.stroke(); }
      if (o.phi>0.01) { ctx.beginPath(); ctx.arc(ox,oy,cw*1.1,-Math.PI/2,-Math.PI/2+o.phi); ctx.strokeStyle="rgba(0,200,255,0.7)"; ctx.lineWidth=1.5; ctx.stroke(); }
    } else {
      ctx.beginPath(); ctx.arc(ox,oy,cw*1.8,0,Math.PI*2); ctx.fillStyle="rgba(255,40,40,0.30)"; ctx.fill();
      ctx.strokeStyle="#ff3333"; ctx.lineWidth=1.5; ctx.stroke();
      ctx.fillStyle="#ff6666"; ctx.font=`bold ${Math.max(7,Math.round(cw))}px monospace`;
      ctx.textAlign="center"; ctx.textBaseline="middle"; ctx.fillText(o.label,ox,oy);
    }
  }

  // Colorbar
  const bx=W-22, by=30, bh=H-60;
  for (let py=0; py<bh; py++) {
    const [r2,g2,b2] = cmap(1-py/bh);
    ctx.fillStyle=`rgb(${r2},${g2},${b2})`; ctx.fillRect(bx,by+py,10,1);
  }
  ctx.fillStyle="#8899aa"; ctx.font="9px monospace"; ctx.textAlign="right";
  ctx.fillText(dmax.toExponential(2), bx-2, by+8);
  ctx.fillText(dmin.toExponential(2), bx-2, by+bh);
  ctx.strokeStyle="rgba(100,255,100,0.15)"; ctx.setLineDash([4,4]);
  ctx.strokeRect(BUF_W*cw, BUF_W*ch, W-2*BUF_W*cw, H-2*BUF_W*ch);
  ctx.setLineDash([]);
}

// ============================================================
// COMPONENT MAIN
// ============================================================
export default function MemDirPhi() {
  const [grid,    setGrid]    = useState(null);
  const [tick,    setTick]    = useState(0);
  const [running, setRunning] = useState(false);
  const [convg,   setConvg]   = useState(false);
  const [cons,    setCons]    = useState(null);
  const [cBuf,    setCBuf]    = useState(0);
  const [ctrD,    setCtrD]    = useState(0);

  const [Esrc,    setEsrc]    = useState(20);
  const [massI,   setMassI]   = useState(75);
  const [massJ,   setMassJ]   = useState(50);

  const [lambda,  setLambda]  = useState(0.02);
  const [mu,      setMu]      = useState(0.01);
  const [gammaA,  setGammaA]  = useState(0.5);

  const [Eobj,    setEobj]    = useState(5.0);
  const [sigObj,  setSigObj]  = useState(3.0);
  const [phi0deg, setPhi0deg] = useState(30);
  const [dirDeg,  setDirDeg]  = useState(315);

  const [showTraj, setShowTraj] = useState(true);
  const [showA,    setShowA]    = useState(false);
  const [objsDisp, setObjsDisp] = useState([]);
  const [selId,    setSelId]    = useState(null);

  const cvRef    = useRef(null);
  const animRef  = useRef(null);
  const gRef     = useRef(null);
  const tRef     = useRef(0);
  const cbRef    = useRef(0);
  const pcRef    = useRef(R0);
  const objsRef  = useRef([]);
  const trajsRef = useRef(new Map());

  const rEsrc    = useRef(Esrc);
  const rMassI   = useRef(massI);
  const rMassJ   = useRef(massJ);
  const rEobj    = useRef(Eobj);
  const rSigObj  = useRef(sigObj);
  const rLambda  = useRef(lambda);
  const rMu      = useRef(mu);
  const rGammaA  = useRef(gammaA);
  const rSelId   = useRef(selId);
  const rShowT   = useRef(showTraj);
  const rShowA   = useRef(showA);

  useEffect(() => { rEsrc.current   = Esrc;    }, [Esrc]);
  useEffect(() => { rMassI.current  = massI;   }, [massI]);
  useEffect(() => { rMassJ.current  = massJ;   }, [massJ]);
  useEffect(() => { rEobj.current   = Eobj;    }, [Eobj]);
  useEffect(() => { rSigObj.current = sigObj;  }, [sigObj]);
  useEffect(() => { rLambda.current = lambda;  }, [lambda]);
  useEffect(() => { rMu.current     = mu;      }, [mu]);
  useEffect(() => { rGammaA.current = gammaA;  }, [gammaA]);
  useEffect(() => { rSelId.current  = selId;   }, [selId]);
  useEffect(() => { rShowT.current  = showTraj;}, [showTraj]);
  useEffect(() => { rShowA.current  = showA;   }, [showA]);

  useEffect(() => {
    initNB(); getBR();
    const g = makeGrid();
    gRef.current = g; tRef.current=0; cbRef.current=0; pcRef.current=R0;
    setGrid(g);
  }, []);

  // Render canvas
  useEffect(() => {
    const cv = cvRef.current; if (!cv) return;
    if (cv.width === 0) { cv.width=600; cv.height=600; }
    drawCanvas(cv, gRef.current, rMassI.current, rMassJ.current,
               objsRef.current, trajsRef.current, rSelId.current,
               rShowT.current, rShowA.current);
  }, [grid, objsDisp, selId, showTraj, showA, massI, massJ]);

  const doStep = useCallback(() => {
    let g = gRef.current; if (!g) return true;
    for (let s = 0; s < BATCH; s++) {
      const r = stepGrid(g, rMassI.current, rMassJ.current, rEsrc.current,
                          objsRef.current, rEobj.current, rSigObj.current);
      g = r.grid; cbRef.current += r.bi;
    }
    for (let i = 0; i < objsRef.current.length; i++) {
      const o = objsRef.current[i];
      const u = propagateObj(o, g, rLambda.current, rMu.current, rGammaA.current);
      objsRef.current[i] = u;
      const tr = trajsRef.current.get(o.id)||[];
      tr.push({pi:u.pi, pj:u.pj});
      if (tr.length > TRAJ_MAX) tr.shift();
      trajsRef.current.set(o.id, tr);
    }
    tRef.current += BATCH; gRef.current = g;
    setGrid(g); setTick(tRef.current); setCBuf(cbRef.current);
    setCtrD(R0 - g[rMassI.current*N+rMassJ.current]);
    setObjsDisp(objsRef.current.map(o => ({...o})));
    const cval = g[rMassI.current*N+rMassJ.current];
    const dch = Math.abs(cval - pcRef.current); pcRef.current = cval;
    if (tRef.current>=CONV_MIN && dch<CONV_THR) {
      let eT=0; for(let k=0;k<N*N;k++) eT+=g[k];
      setCons({eT, def:R0*N*N-eT}); setConvg(true); setRunning(false); return false;
    }
    if (tRef.current%500===0) { let eT=0; for(let k=0;k<N*N;k++) eT+=g[k]; setCons({eT,def:R0*N*N-eT}); }
    return true;
  }, []);

  useEffect(() => {
    if (!running) { if (animRef.current) cancelAnimationFrame(animRef.current); return; }
    const loop = () => { if (doStep()&&running) animRef.current=requestAnimationFrame(loop); };
    animRef.current = requestAnimationFrame(loop);
    return () => { if (animRef.current) cancelAnimationFrame(animRef.current); };
  }, [running, doStep]);

  const s500 = () => {
    let g = gRef.current; if (!g) return;
    for (let s=0; s<500; s++) {
      const r = stepGrid(g,rMassI.current,rMassJ.current,rEsrc.current,objsRef.current,rEobj.current,rSigObj.current);
      g=r.grid; cbRef.current+=r.bi;
      for (let i=0; i<objsRef.current.length; i++) {
        const o=objsRef.current[i];
        const u=propagateObj(o,g,rLambda.current,rMu.current,rGammaA.current);
        objsRef.current[i]=u;
        const tr=trajsRef.current.get(o.id)||[];tr.push({pi:u.pi,pj:u.pj});if(tr.length>TRAJ_MAX)tr.shift();trajsRef.current.set(o.id,tr);
      }
    }
    tRef.current+=500; gRef.current=g;
    setGrid(g); setTick(tRef.current); setCBuf(cbRef.current);
    let eT=0; for(let k=0;k<N*N;k++) eT+=g[k]; setCons({eT,def:R0*N*N-eT});
    setCtrD(R0-g[rMassI.current*N+rMassJ.current]);
    setObjsDisp(objsRef.current.map(o=>({...o})));
  };

  const reset = () => {
    setRunning(false); if(animRef.current) cancelAnimationFrame(animRef.current);
    const g=makeGrid();
    gRef.current=g; tRef.current=0; cbRef.current=0; pcRef.current=R0;
    objsRef.current=[]; trajsRef.current=new Map(); _cidx=0;
    setGrid(g); setTick(0); setCBuf(0); setCtrD(0);
    setConvg(false); setCons(null); setObjsDisp([]); setSelId(null);
  };

  const spawnObj = () => {
    const rad = dirDeg*Math.PI/180;
    const phi0 = phi0deg*Math.PI/180;
    const color = COLORS[_cidx%COLORS.length]; _cidx++;
    const id = Date.now()+Math.random();
    const o = { id, label:`O${objsRef.current.length+1}`, color,
      pi:Math.round(N*0.80), pj:Math.round(N*0.50),
      di:Math.cos(rad), dj:Math.sin(rad),
      phi:phi0, chiLoc:1, T:0, I_comp:1, Amag:0, A_perp:0, A_long:0 };
    objsRef.current=[...objsRef.current, o];
    trajsRef.current.set(id,[]);
    setObjsDisp(objsRef.current.map(x=>({...x}))); setSelId(id);
  };

  const removeObj = (id) => {
    objsRef.current=objsRef.current.filter(o=>o.id!==id);
    trajsRef.current.delete(id);
    setObjsDisp(objsRef.current.map(o=>({...o})));
    setSelId(prev=>prev===id?null:prev);
  };

  const onMouseDown = (e) => {
    e.preventDefault();
    const cv=cvRef.current; if(!cv) return;
    const rect=cv.getBoundingClientRect();
    const cw=cv.width/N, ch=cv.height/N;
    const j=Math.max(3,Math.min(N-4,Math.round((e.clientX-rect.left)/cw)));
    const i=Math.max(3,Math.min(N-4,Math.round((e.clientY-rect.top)/ch)));
    if (e.button===2) {
      setMassI(i); setMassJ(j); rMassI.current=i; rMassJ.current=j;
      drawCanvas(cv,gRef.current,i,j,objsRef.current,trajsRef.current,rSelId.current,rShowT.current,rShowA.current);
    } else if (e.button===0 && selId!==null) {
      const idx=objsRef.current.findIndex(o=>o.id===selId);
      if (idx>=0) {
        objsRef.current[idx]={...objsRef.current[idx],pi:i,pj:j};
        trajsRef.current.set(selId,[]);
        setObjsDisp(objsRef.current.map(o=>({...o})));
      }
    }
  };

  const sel = objsDisp.find(o=>o.id===selId)||null;

  return (
    <div style={{fontFamily:"'IBM Plex Mono','Fira Code',monospace",background:"#060a14",color:"#b8c8e0",minHeight:"100vh",padding:"16px 20px"}}>

      <div style={{borderBottom:"1px solid #1a2540",paddingBottom:12,marginBottom:14}}>
        <h1 style={{fontSize:16,fontWeight:700,color:"#dce4f0",margin:0}}>
          Drainage Lattice - phi dynamics - Speed emergente - Multi-objects
        </h1>
        <p style={{fontSize:9,color:"#3a5070",margin:"4px 0 0",lineHeight:1.7}}>
          {N}x{N} kappa={KAPPA} alpha={ALPHA} Fmax={FMAX} lambdaR={LAMBDA_R}
          &nbsp;- dphi/dt = lambda*cos(phi) - mu*sin(phi) + gammaA*(A.nperp) [ch.20]
          &nbsp;- T=sqrt(chi)*sin(phi) [ch.7] - A=Sum(Cj-Ci)*eij [ch.10]
        </p>
      </div>

      <div style={{display:"flex",gap:8,marginBottom:12,flexWrap:"wrap"}}>
        <Btn onClick={()=>setRunning(true)}  off={running||convg}>{running?"Computation...":convg?"Converge":"Run"}</Btn>
        <Btn onClick={()=>setRunning(false)} off={!running}>Pause</Btn>
        <Btn onClick={s500} off={running}>+500</Btn>
        <Btn onClick={reset}>Reset</Btn>
        <Btn onClick={spawnObj} accent>+ Spawn</Btn>
      </div>

      <div style={{display:"flex",gap:16,flexWrap:"wrap",alignItems:"flex-start"}}>

        <div style={{flex:"1 1 480px",minWidth:320,maxWidth:660}}>
          <canvas ref={cvRef} width={600} height={600}
            style={{width:"100%",maxWidth:600,border:"1px solid #1a2540",borderRadius:3,background:"#080c18",cursor:"crosshair",display:"block"}}
            onMouseDown={onMouseDown}
            onContextMenu={e=>{e.preventDefault();onMouseDown(e);}}
          />
          <p style={{fontSize:9,color:"#2a4060",marginTop:5,lineHeight:1.5}}>
            Clic droit : repositionner M - Clic left : repositionner object selectionne - Arc cyan = phi current
          </p>
        </div>

        <div style={{flex:"0 0 270px",fontSize:11}}>

          <Pn t="STATE LATTICE">
            <Rw l="Tick"     v={tick} />
            <Rw l="delta M"  v={ctrD.toExponential(4)} />
            <Rw l="Buffer"   v={cBuf.toExponential(4)} />
            <Rw l="Converge" v={convg?"YES":"NO"} c={convg?"#4caf50":"#ff9800"} />
            {cons&&<Rw l="Deficit" v={cons.def.toExponential(4)} />}
          </Pn>

          <Pn t="MASS FIXED M">
            <SR label="E_source" min={1}   max={80}   step={1}  val={Esrc}  set={setEsrc} />
            <SR label="pos i"    min={10}  max={N-10} step={1}  val={massI} set={v=>{setMassI(v);rMassI.current=v;}} />
            <SR label="pos j"    min={10}  max={N-10} step={1}  val={massJ} set={v=>{setMassJ(v);rMassJ.current=v;}} />
          </Pn>

          <Pn t="CH.20 hot-swap">
            <SR label="lambda"  min={0.001} max={0.1}  step={0.001} val={lambda}  set={setLambda} />
            <SR label="mu"      min={0}     max={0.05} step={0.001} val={mu}      set={setMu}     />
            <SR label="gammaA"  min={0}     max={2.0}  step={0.01}  val={gammaA}  set={setGammaA} />
            <div style={{fontSize:9,color:"#2a4860",marginTop:4,fontStyle:"italic",lineHeight:1.8}}>
              dphi/dt = lambda*cos(phi) - mu*sin(phi) + gammaA*(A.nperp)<br/>
              T = sqrt(chi)*sin(phi) [ch.7] v=sin(phi) [ch.8]<br/>
              A = Sum(Cj-Ci)*eij Ci=lambdaR*Ri [ch.10]
            </div>
          </Pn>

          <Pn t="SPAWN">
            <SR label="E_obj"   min={0.5} max={30}  step={0.5} val={Eobj}    set={setEobj}    />
            <SR label="sigma"   min={1.0} max={7.0} step={0.5} val={sigObj}  set={setSigObj}  />
            <SR label="phi0 d"  min={1}   max={89}  step={1}   val={phi0deg} set={setPhi0deg} unit="deg" />
            <SR label="dir deg" min={0}   max={355} step={5}   val={dirDeg}  set={setDirDeg}  unit="deg" />
            <div style={{fontSize:9,color:"#2a4860",marginTop:3,fontStyle:"italic"}}>
              phi0 = etat cinematique initial (variable d'etat, not v0)
            </div>
          </Pn>

          <Pn t={`OBJECTS (${objsDisp.length})`}>
            {objsDisp.length===0&&<div style={{fontSize:10,color:"#2a4060",fontStyle:"italic"}}>None - cliquer Spawn</div>}
            <div style={{maxHeight:145,overflowY:"auto"}}>
              {objsDisp.map(o=>(
                <div key={o.id} onClick={()=>setSelId(o.id)} style={{
                  display:"flex",alignItems:"center",gap:7,
                  padding:"4px 6px",marginBottom:3,cursor:"pointer",borderRadius:3,
                  background:selId===o.id?"#141e34":"transparent",
                  border:`1px solid ${selId===o.id?o.color.stroke+"55":"#151e30"}`,
                }}>
                  <div style={{width:8,height:8,borderRadius:"50%",background:o.captured?"#ff3333":o.color.stroke,flexShrink:0}} />
                  <span style={{flex:1,color:o.captured?"#ff5555":o.color.stroke,fontWeight:600}}>{o.label}</span>
                  <span style={{fontSize:9,color:"#4a6080",minWidth:78}}>
                    {o.captured?"CAPTURE":`p=${(o.phi*180/Math.PI).toFixed(1)}d T=${o.T?.toFixed(3)}`}
                  </span>
                  <button onClick={e=>{e.stopPropagation();removeObj(o.id);}}
                    style={{background:"none",border:"none",color:"#3a5070",cursor:"pointer",fontSize:13,padding:"0 2px"}}>x</button>
                </div>
              ))}
            </div>
          </Pn>

          {sel&&(
            <Pn t={`STATE - ${sel.label}`}>
              <Rw l="phi (deg)"          v={(sel.phi*180/Math.PI).toFixed(3)+"d"} c="#00bcd4" b />
              <Rw l="T=sqrt(chi)*sin(p)" v={sel.T?.toFixed(5)} c="#00e5ff" b />
              <Rw l="I=sqrt(chi)*cos(p)" v={sel.I_comp?.toFixed(5)} />
              <Rw l="chi local"          v={sel.chiLoc?.toFixed(5)} />
              <Rw l="|A| (ch.10)"        v={sel.Amag?.toFixed(5)} />
              <Rw l="A.nperp"            v={sel.A_perp?.toFixed(5)} c="#ffd200" />
              <Rw l="A.npara"            v={sel.A_long?.toFixed(5)} />
              <Rw l="v=sin(phi)"         v={Math.sin(sel.phi).toFixed(5)} c="#00e5ff" />
              <Rw l="Capture"            v={sel.captured?"YES":"no"} c={sel.captured?"#ff4444":"#4caf50"} b={sel.captured} />
            </Pn>
          )}

          <Pn t="DISPLAY">
            <label style={chkS}>
              <input type="checkbox" checked={showTraj} onChange={e=>setShowTraj(e.target.checked)} style={{accentColor:"#00e5ff"}} />
              Trajectoires
            </label>
            <label style={chkS}>
              <input type="checkbox" checked={showA} onChange={e=>setShowA(e.target.checked)} style={{accentColor:"#00e5ff"}} />
              Vecteur A (ch.10)
            </label>
          </Pn>

          <Pn t="PARAMS FIXED">
            <Rw l="kappa"    v={KAPPA} />
            <Rw l="alpha"    v={ALPHA} />
            <Rw l="Fmax"     v={FMAX} />
            <Rw l="lambdaR"  v={LAMBDA_R} />
            <Rw l="r_A"      v={`${A_RAD} nodes`} />
            <Rw l="CFL"      v="alpha<1/4 OK" c="#4caf50" />
          </Pn>
        </div>
      </div>

      <div style={{marginTop:16,padding:12,background:"#0a0e1c",border:"1px solid #151e30",borderRadius:3,fontSize:9,color:"#3a5070",lineHeight:1.8}}>
        <span style={{color:"#5a7aa0",fontWeight:700}}>phi variable d'etat dynamics</span> -
        None v0 injecte. Speed T=sqrt(chi)*sin(phi) determinee by phi and the field chi local.
        phi evolue per dphi/dt=lambda*cos(phi)-mu*sin(phi)+gammaA*(A.nperp) (ch.20).
        Direction n runs via A_perp (ch.10). Memoire directional emergente of the wake.
      </div>
    </div>
  );
}

const chkS = {display:"flex",alignItems:"center",gap:7,cursor:"pointer",fontSize:11,color:"#6888a8",marginBottom:5};

function SR({ label, min, max, step, val, set, unit="" }) {
  return (
    <div style={{display:"flex",alignItems:"center",gap:8,marginBottom:5}}>
      <span style={{minWidth:62,fontSize:10,color:"#5a7a98"}}>{label}</span>
      <input type="range" min={min} max={max} step={step} value={val}
        onChange={e=>set(parseFloat(e.target.value))} style={{flex:1,accentColor:"#00e5ff"}} />
      <span style={{minWidth:42,fontSize:11,color:"#b0c8e8",textAlign:"right"}}>{val}{unit}</span>
    </div>
  );
}

function Btn({ onClick, off, accent, children }) {
  return (
    <button onClick={onClick} disabled={off} style={{
      padding:"7px 14px",
      background:off?"#0a0e1a":accent?"#0a2040":"#141e34",
      color:off?"#2a3a50":accent?"#00e5ff":"#7aa0c0",
      border:`1px solid ${off?"#1a2540":accent?"#00e5ff55":"#1a2540"}`,
      borderRadius:3, cursor:off?"default":"pointer",
      fontSize:12, fontFamily:"'IBM Plex Mono',monospace",
    }}>{children}</button>
  );
}

function Pn({ t, children }) {
  return (
    <div style={{background:"#0a0e1c",border:"1px solid #151e30",borderRadius:3,padding:10,marginBottom:8}}>
      <div style={{fontSize:10,color:"#5878a0",fontWeight:700,marginBottom:6,letterSpacing:"0.06em"}}>{t}</div>
      {children}
    </div>
  );
}

function Rw({ l, v, c, b }) {
  return (
    <div style={{display:"flex",justifyContent:"space-between",marginBottom:2,color:"#6878a0",fontSize:11}}>
      <span>{l}</span>
      <span style={{color:c||"#b0c8e8",fontWeight:b?700:500,fontSize:b?13:11}}>{v}</span>
    </div>
  );
}

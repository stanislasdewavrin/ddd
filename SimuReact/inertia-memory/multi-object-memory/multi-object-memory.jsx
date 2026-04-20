// ============================================================
// Original author: Stanislas Dewavrin
// Discrete Dynamic Drainage (DDD) — https://github.com/stanislasdewavrin/ddd
// ============================================================

import { useState, useEffect, useRef, useCallback } from "react";

// ============================================================
// DRAINAGE LATTICE — DIRECTIONAL MEMORY — MULTI-OBJECTS
// ============================================================
//
// Based one Drainage_R_0_999.jsx (architecture stable)
// + kinematic layer multi-objects — ch.6, 7, 10, 12, 13, 20
//
// LOCAL PHYSICS (by tick) :
//   Ch.12 : D_i = κ·E·χᵢ²·gauss(σ)      saturable Gaussian drain
//   Ch.13 : F_{i→j} = min(F_max, α·Δδ₊)  causal conservative flux
//   Ch.6  : T² + I² = χᵢ                 kinematic budget
//   Ch.7  : φ = arcsin(v₀/√χᵢ)           conserve v₀ exact
//   Ch.10 : A⃗_i = Σ(C_j−C_i)·e_{ij}      asymmetric retention
//   Ch.20 : d_new = d + γ_A·(∇δ·n̂⊥)·n̂⊥   directional curvature
//   Capture : χᵢ < v₀² ⟹ sin(φ)>1 impossible ⟹ stop
//
// ============================================================

const N = 151;
const R_0 = 1.0;
const R_MIN = 0.005;
const KAPPA = 0.015;
const ALPHA = 0.15;
const F_MAX = 0.02;
const BUFFER_WIDTH = 25;
const BUFFER_RATE = 0.1;
const BATCH = 50;
const CONV_THRESHOLD = 2e-9;
const CONV_MIN_TICKS = 4000;
const GRAD_RADIUS = 4;
const GRAD_SAMPLES = 8;
const TRAJ_MAX = 600;
const MASS_SIGMA = 3.0;

// Palette couleurs for the objects (cyclique)
const OBJ_COLORS = [
  { stroke: "#00ff88", fill: "rgba(0,255,136,0.25)",  traj: "0,255,136"   },
  { stroke: "#00cfff", fill: "rgba(0,207,255,0.25)",  traj: "0,207,255"   },
  { stroke: "#ff9900", fill: "rgba(255,153,0,0.25)",  traj: "255,153,0"   },
  { stroke: "#cc44ff", fill: "rgba(204,68,255,0.25)", traj: "204,68,255"  },
  { stroke: "#ff4488", fill: "rgba(255,68,136,0.25)", traj: "255,68,136"  },
  { stroke: "#aaff00", fill: "rgba(170,255,0,0.25)",  traj: "170,255,0"   },
  { stroke: "#ff6644", fill: "rgba(255,102,68,0.25)", traj: "255,102,68"  },
  { stroke: "#44ffee", fill: "rgba(68,255,238,0.25)", traj: "68,255,238"  },
];

let _colorIdx = 0;

// ---- HELPERS ----
function chi(R) { return Math.max(0, (R - R_MIN) / (R_0 - R_MIN)); }
function dte(i, j) { return Math.min(i, j, N - 1 - i, N - 1 - j); }

// ---- BUFFER EDGES ----
let _br = null;
function BR() {
  if (_br) return _br;
  _br = new Float64Array(N * N);
  for (let i = 0; i < N; i++)
    for (let j = 0; j < N; j++) {
      const d = dte(i, j);
      if (d < BUFFER_WIDTH) { const t = 1 - d / BUFFER_WIDTH; _br[i * N + j] = BUFFER_RATE * t * t; }
    }
  return _br;
}

// ---- NEIGHBORS 4-CONNECTED ----
let _nbIdx = null, _nbCnt = null;
function initNB() {
  if (_nbIdx) return;
  _nbCnt = new Uint8Array(N * N);
  _nbIdx = new Int32Array(N * N * 4);
  for (let i = 0; i < N; i++)
    for (let j = 0; j < N; j++) {
      const k = i * N + j; let c = 0;
      if (i > 0)     { _nbIdx[k * 4 + c] = (i - 1) * N + j; c++; }
      if (i < N - 1) { _nbIdx[k * 4 + c] = (i + 1) * N + j; c++; }
      if (j > 0)     { _nbIdx[k * 4 + c] = i * N + (j - 1); c++; }
      if (j < N - 1) { _nbIdx[k * 4 + c] = i * N + (j + 1); c++; }
      _nbCnt[k] = c;
    }
}

function initG() { const g = new Float64Array(N * N); g.fill(R_0); return g; }

// ============================================================
// TICK PHYSICS — supporte a table d'objects
// ============================================================
function step(grid, massI, massJ, E_src, objs, E_obj, sig_obj) {
  const nn = N * N;
  const brs = BR(); initNB();

  const delta = new Float64Array(nn);
  for (let k = 0; k < nn; k++) delta[k] = R_0 - grid[k];

  // Ch.13 — Flux causal
  const fn = new Float64Array(nn);
  for (let k = 0; k < nn; k++) {
    const dk = delta[k], cnt = _nbCnt[k], base = k * 4;
    for (let n = 0; n < cnt; n++) {
      const nk = _nbIdx[base + n];
      const diff = dk - delta[nk];
      if (diff > 0) {
        const ff = Math.min(F_MAX, ALPHA * diff);
        fn[k] += ff;
        fn[nk] -= ff;
      }
    }
  }

  const ng = new Float64Array(nn);
  for (let k = 0; k < nn; k++) ng[k] = grid[k] + fn[k];

  // Ch.12 — Drain gaussian mass fixed M
  for (let i = 0; i < N; i++)
    for (let j = 0; j < N; j++) {
      const di = i - massI, dj = j - massJ;
      const r2 = di * di + dj * dj;
      const w = Math.exp(-r2 / (2 * MASS_SIGMA * MASS_SIGMA));
      if (w < 1e-6) continue;
      const k = i * N + j;
      const c = chi(ng[k]);
      ng[k] -= KAPPA * E_src * c * c * w;
    }

  // Ch.12 — Drain gaussian each object mobile
  for (const o of objs) {
    if (o.captured) continue;
    const sig2 = 2 * sig_obj * sig_obj;
    for (let i = 0; i < N; i++)
      for (let j = 0; j < N; j++) {
        const di = i - o.pi, dj = j - o.pj;
        const r2 = di * di + dj * dj;
        const w = Math.exp(-r2 / sig2);
        if (w < 1e-6) continue;
        const k = i * N + j;
        const c = chi(ng[k]);
        ng[k] -= KAPPA * E_obj * c * c * w;
      }
  }

  // Buffer + saturation
  let bi = 0;
  for (let k = 0; k < nn; k++) {
    const r = brs[k];
    if (r > 0) { const c2 = r * (R_0 - ng[k]); ng[k] += c2; bi += c2; }
    if (ng[k] < R_MIN) ng[k] = R_MIN;
    else if (ng[k] > R_0) ng[k] = R_0;
  }

  return { grid: ng, bi };
}

// ============================================================
// PROPAGATION OBJECT — ch.6, 7, 10, 20
// ============================================================
function propagateObj(obj, grid, gamma_A) {
  if (!obj || obj.captured) return obj;

  const oi = Math.max(0, Math.min(N - 1, Math.round(obj.pi)));
  const oj = Math.max(0, Math.min(N - 1, Math.round(obj.pj)));
  const chiLoc = chi(grid[oi * N + oj]);
  const vesc = Math.sqrt(Math.max(0, chiLoc));
  const v0 = obj.v0;

  // Test capture : χᵢ < v₀²
  if (chiLoc < v0 * v0) {
    return { ...obj, captured: true, chiLoc, vesc, phi: Math.PI / 2 };
  }

  // φ = arcsin(v₀/√χᵢ) — conservation stricte of v₀
  const phi = Math.asin(Math.min(1.0, v0 / vesc));

  const dx = obj.di, dy = obj.dj;
  const perpI = -dy, perpJ = dx;

  // ∇δ lateral to r = GRAD_RADIUS nodes
  let gradPerp = 0;
  for (let s = 1; s <= GRAD_SAMPLES; s++) {
    const frac = s / GRAD_SAMPLES;
    const pi_p = Math.round(obj.pi + perpI * GRAD_RADIUS * frac);
    const pj_p = Math.round(obj.pj + perpJ * GRAD_RADIUS * frac);
    const pi_m = Math.round(obj.pi - perpI * GRAD_RADIUS * frac);
    const pj_m = Math.round(obj.pj - perpJ * GRAD_RADIUS * frac);
    if (pi_p >= 0 && pi_p < N && pj_p >= 0 && pj_p < N &&
        pi_m >= 0 && pi_m < N && pj_m >= 0 && pj_m < N) {
      gradPerp += (R_0 - grid[pi_p * N + pj_p] - (R_0 - grid[pi_m * N + pj_m])) / GRAD_SAMPLES;
    }
  }

  // Ch.20 : d_new = d + γ_A·(∇δ·n̂⊥)·n̂⊥
  const dth = gamma_A * gradPerp;
  const rawI = dx + dth * perpI;
  const rawJ = dy + dth * perpJ;
  const norm = Math.sqrt(rawI * rawI + rawJ * rawJ);
  const newDI = rawI / norm;
  const newDJ = rawJ / norm;

  let pi = obj.pi + newDI * v0;
  let pj = obj.pj + newDJ * v0;
  let fdi = newDI, fdj = newDJ;

  if (pi < 3)     { pi = 3;     fdi =  Math.abs(fdi); }
  if (pi > N - 4) { pi = N - 4; fdi = -Math.abs(fdi); }
  if (pj < 3)     { pj = 3;     fdj =  Math.abs(fdj); }
  if (pj > N - 4) { pj = N - 4; fdj = -Math.abs(fdj); }

  return { ...obj, pi, pj, di: fdi, dj: fdj, phi, chiLoc, vesc, gradPerp, dth };
}

function consv(grid) {
  let e = 0;
  for (let k = 0; k < N * N; k++) e += grid[k];
  return { eT: e, def: R_0 * N * N - e };
}

// ============================================================
// REACT
// ============================================================
export default function MemDirectionnelle() {

  // ---- State lattice ----
  const [grid, setGrid]       = useState(null);
  const [tick, setTick]       = useState(0);
  const [running, setRunning] = useState(false);
  const [convg, setConvg]     = useState(false);
  const [cons, setCons]       = useState(null);
  const [cBuf, setCBuf]       = useState(0);
  const [ctrD, setCtrD]       = useState(0);

  // ---- Parameters mass ----
  const [E_src, setE_src] = useState(20);
  const [massI, setMassI] = useState(75);
  const [massJ, setMassJ] = useState(50);

  // ---- Parameters spawn (communs to all the nouveaux objects) ----
  const [E_obj,   setE_obj]   = useState(5.0);
  const [v0,      setV0]      = useState(0.15);
  const [dirDeg,  setDirDeg]  = useState(315);
  const [gamma_A, setGamma_A] = useState(1.0);
  const [sig_obj, setSig_obj] = useState(3.0);

  // ---- Display ----
  const [showTraj, setShowTraj] = useState(true);
  const [showGrad, setShowGrad] = useState(false);

  // ---- Liste objects for display panneau ----
  const [objsDisplay, setObjsDisplay] = useState([]);
  const [selectedId,  setSelectedId]  = useState(null);

  // ---- Refs internes ----
  const cvG  = useRef(null);
  const anim = useRef(null);
  const gR   = useRef(null);
  const tR   = useRef(0);
  const cbR  = useRef(0);
  const pcR  = useRef(R_0);
  // table d'objects physique (mutable, never re-created)
  const objsR = useRef([]);
  // trajectoires by id : Map<id, [{pi,pj}]>
  const trajsR = useRef(new Map());

  // Refs params hot-swap
  const E_srcRef   = useRef(E_src);
  const massIRef   = useRef(massI);
  const massJRef   = useRef(massJ);
  const E_objRef   = useRef(E_obj);
  const gamma_ARef = useRef(gamma_A);
  const sig_objRef = useRef(sig_obj);
  const showTrajRef = useRef(showTraj);
  const showGradRef = useRef(showGrad);

  useEffect(() => { E_srcRef.current   = E_src;   }, [E_src]);
  useEffect(() => { massIRef.current   = massI;   }, [massI]);
  useEffect(() => { massJRef.current   = massJ;   }, [massJ]);
  useEffect(() => { E_objRef.current   = E_obj;   }, [E_obj]);
  useEffect(() => { gamma_ARef.current = gamma_A; }, [gamma_A]);
  useEffect(() => { sig_objRef.current = sig_obj; }, [sig_obj]);
  useEffect(() => { showTrajRef.current = showTraj; }, [showTraj]);
  useEffect(() => { showGradRef.current = showGrad; }, [showGrad]);

  // ---- Init ----
  useEffect(() => {
    initNB(); BR();
    const g = initG();
    gR.current = g; tR.current = 0; cbR.current = 0; pcR.current = R_0;
    setGrid(g);
  }, []);

  // ---- doStep ----
  const doStep = useCallback(() => {
    let g = gR.current; if (!g) return true;

    for (let s = 0; s < BATCH; s++) {
      const r = step(
        g,
        massIRef.current, massJRef.current,
        E_srcRef.current,
        objsR.current,
        E_objRef.current, sig_objRef.current
      );
      g = r.grid;
      cbR.current += r.bi;
    }

    // Propager each object
    for (let i = 0; i < objsR.current.length; i++) {
      const o = objsR.current[i];
      if (o.captured) continue;
      const updated = propagateObj(o, g, gamma_ARef.current);
      objsR.current[i] = updated;
      if (!updated.captured) {
        const traj = trajsR.current.get(o.id) || [];
        traj.push({ pi: updated.pi, pj: updated.pj });
        if (traj.length > TRAJ_MAX) traj.shift();
        trajsR.current.set(o.id, traj);
      }
    }

    tR.current += BATCH;
    gR.current = g;
    setGrid(g);
    setTick(tR.current);
    setCBuf(cbR.current);
    setCtrD(R_0 - g[massIRef.current * N + massJRef.current]);
    // snapshot display (shallow copy)
    setObjsDisplay(objsR.current.map(o => ({ ...o })));

    const cval = g[massIRef.current * N + massJRef.current];
    const ch = Math.abs(cval - pcR.current);
    pcR.current = cval;
    if (tR.current >= CONV_MIN_TICKS && ch < CONV_THRESHOLD) {
      setCons(consv(g));
      setConvg(true);
      setRunning(false);
      return false;
    }
    if (tR.current % 500 === 0) setCons(consv(g));
    return true;
  }, []);

  // ---- RAF ----
  useEffect(() => {
    if (!running) { if (anim.current) cancelAnimationFrame(anim.current); return; }
    const loop = () => { if (doStep() && running) anim.current = requestAnimationFrame(loop); };
    anim.current = requestAnimationFrame(loop);
    return () => { if (anim.current) cancelAnimationFrame(anim.current); };
  }, [running, doStep]);

  // ---- +500 ----
  const s500 = () => {
    let g = gR.current;
    for (let s = 0; s < 500; s++) {
      const r = step(g, massIRef.current, massJRef.current, E_srcRef.current,
                     objsR.current, E_objRef.current, sig_objRef.current);
      g = r.grid; cbR.current += r.bi;
      for (let i = 0; i < objsR.current.length; i++) {
        const o = objsR.current[i];
        if (o.captured) continue;
        const u = propagateObj(o, g, gamma_ARef.current);
        objsR.current[i] = u;
        if (!u.captured) {
          const traj = trajsR.current.get(o.id) || [];
          traj.push({ pi: u.pi, pj: u.pj });
          if (traj.length > TRAJ_MAX) traj.shift();
          trajsR.current.set(o.id, traj);
        }
      }
    }
    tR.current += 500; gR.current = g;
    setGrid(g); setTick(tR.current); setCBuf(cbR.current);
    setCons(consv(g)); setCtrD(R_0 - g[massIRef.current * N + massJRef.current]);
    setObjsDisplay(objsR.current.map(o => ({ ...o })));
  };

  // ---- Reset ----
  const reset = () => {
    setRunning(false);
    if (anim.current) cancelAnimationFrame(anim.current);
    const g = initG();
    gR.current = g; tR.current = 0; cbR.current = 0; pcR.current = R_0;
    objsR.current = []; trajsR.current = new Map(); _colorIdx = 0;
    setGrid(g); setTick(0); setCBuf(0); setCtrD(0);
    setConvg(false); setCons(null);
    setObjsDisplay([]); setSelectedId(null);
  };

  // ---- Spawn object ----
  const spawnObj = () => {
    const rad = dirDeg * Math.PI / 180;
    const color = OBJ_COLORS[_colorIdx % OBJ_COLORS.length];
    _colorIdx++;
    const id = Date.now() + Math.random();
    const newObj = {
      id,
      label: `O${objsR.current.length + 1}`,
      color,
      pi: Math.round(N * 0.8),
      pj: Math.round(N * 0.5),
      di: Math.cos(rad),
      dj: Math.sin(rad),
      v0: v0,
      captured: false,
      phi: 0, chiLoc: 1, vesc: 1, gradPerp: 0, dth: 0,
    };
    objsR.current = [...objsR.current, newObj];
    trajsR.current.set(id, []);
    setObjsDisplay(objsR.current.map(o => ({ ...o })));
    setSelectedId(id);
  };

  // ---- Supprimer object ----
  const removeObj = (id) => {
    objsR.current = objsR.current.filter(o => o.id !== id);
    trajsR.current.delete(id);
    setObjsDisplay(objsR.current.map(o => ({ ...o })));
    setSelectedId(prev => prev === id ? null : prev);
  };

  // ---- Supprimer all captured ----
  const clearCaptured = () => {
    const captured = objsR.current.filter(o => o.captured).map(o => o.id);
    objsR.current = objsR.current.filter(o => !o.captured);
    captured.forEach(id => trajsR.current.delete(id));
    setObjsDisplay(objsR.current.map(o => ({ ...o })));
    setSelectedId(prev => captured.includes(prev) ? null : prev);
  };

  // ---- Clic canvas ----
  const onCanvasMouseDown = (e) => {
    e.preventDefault();
    const cv = cvG.current; if (!cv) return;
    const rect = cv.getBoundingClientRect();
    const cw = cv.width / N, ch = cv.height / N;
    const j = Math.max(3, Math.min(N - 4, Math.round((e.clientX - rect.left) / cw)));
    const i = Math.max(3, Math.min(N - 4, Math.round((e.clientY - rect.top)  / ch)));
    if (e.button === 2) {
      setMassI(i); setMassJ(j);
      massIRef.current = i; massJRef.current = j;
    } else if (e.button === 0 && selectedId !== null) {
      const idx = objsR.current.findIndex(o => o.id === selectedId);
      if (idx >= 0 && !objsR.current[idx].captured) {
        objsR.current[idx] = { ...objsR.current[idx], pi: i, pj: j };
        trajsR.current.set(selectedId, []);
        setObjsDisplay(objsR.current.map(o => ({ ...o })));
      }
    }
  };

  // ============================================================
  // HEATMAP
  // ============================================================
  useEffect(() => {
    if (!grid) return;
    const cv = cvG.current; if (!cv) return;
    const ctx = cv.getContext("2d");
    const W = cv.width, H = cv.height;

    let mn = Infinity, mx = -Infinity;
    for (let k = 0; k < N * N; k++) {
      const d = R_0 - grid[k];
      if (d < mn) mn = d;
      if (d > mx) mx = d;
    }
    const rng = mx - mn;
    if (rng < 1e-15) {
      ctx.fillStyle = "#080c18"; ctx.fillRect(0, 0, W, H);
      ctx.fillStyle = "#445"; ctx.font = "14px monospace"; ctx.textAlign = "center";
      ctx.fillText("Launch ▶", W / 2, H / 2);
      return;
    }

    const cw = W / N, ch2 = H / N;
    const img = ctx.createImageData(W, H);

    for (let i = 0; i < N; i++)
      for (let j = 0; j < N; j++) {
        const d = R_0 - grid[i * N + j];
        const t = (d - mn) / rng;
        let r, g, b;
        if (t < 0.15)      { const s = t / 0.15;          r = 6;           g = 10 + 10 * s;  b = 30 + 50 * s;  }
        else if (t < 0.40) { const s = (t - 0.15) / 0.25; r = 6 + 10 * s;  g = 20 + 120 * s; b = 80 + 130 * s; }
        else if (t < 0.65) { const s = (t - 0.40) / 0.25; r = 16 + 180 * s; g = 140 + 80 * s; b = 210 - 140 * s; }
        else if (t < 0.85) { const s = (t - 0.65) / 0.20; r = 196 + 50 * s; g = 220 + 20 * s; b = 70 - 40 * s;  }
        else               { const s = (t - 0.85) / 0.15; r = 246 + 9 * s;  g = 240 + 15 * s; b = 30 + 225 * s; }
        const of = dte(i, j);
        if (of < BUFFER_WIDTH) { const bf = (1 - of / BUFFER_WIDTH) * 0.15; r = r * (1 - bf) + 120 * bf; g = g * (1 - bf) + 40 * bf; }
        r = Math.max(0, Math.min(255, Math.round(r)));
        g = Math.max(0, Math.min(255, Math.round(g)));
        b = Math.max(0, Math.min(255, Math.round(b)));
        const x0 = Math.floor(j * cw), y0 = Math.floor(i * ch2);
        const x1 = Math.min(W, Math.floor((j + 1) * cw));
        const y1 = Math.min(H, Math.floor((i + 1) * ch2));
        for (let py = y0; py < y1; py++)
          for (let px = x0; px < x1; px++) {
            const idx = (py * W + px) * 4;
            img.data[idx] = r; img.data[idx + 1] = g; img.data[idx + 2] = b; img.data[idx + 3] = 255;
          }
      }
    ctx.putImageData(img, 0, 0);

    // Trajectoires
    if (showTrajRef.current) {
      for (const [id, traj] of trajsR.current.entries()) {
        if (traj.length < 2) continue;
        const obj = objsR.current.find(o => o.id === id);
        if (!obj) continue;
        const rgb = obj.color.traj;
        const isSel = id === selectedId;
        for (let t = 1; t < traj.length; t++) {
          const alpha = (t / traj.length) * (isSel ? 0.9 : 0.45) + 0.05;
          const p = traj[t], pp = traj[t - 1];
          ctx.beginPath();
          ctx.moveTo(pp.pj * cw + cw / 2, pp.pi * ch2 + ch2 / 2);
          ctx.lineTo(p.pj  * cw + cw / 2, p.pi  * ch2 + ch2 / 2);
          ctx.strokeStyle = `rgba(${rgb},${alpha})`;
          ctx.lineWidth = isSel ? 2.0 : 1.2;
          ctx.stroke();
        }
      }
    }

    // Gradient ∇δ⊥ (object selected seulement)
    if (showGradRef.current && selectedId !== null) {
      const o = objsR.current.find(ob => ob.id === selectedId);
      if (o && !o.captured && o.gradPerp !== undefined) {
        const ox = o.pj * cw + cw / 2, oy = o.pi * ch2 + ch2 / 2;
        const perpI = -o.dj, perpJ = o.di;
        const mag = Math.min(cw * 7, Math.abs(o.gradPerp) * cw * 50);
        const sgn = o.gradPerp >= 0 ? 1 : -1;
        ctx.beginPath();
        ctx.moveTo(ox, oy);
        ctx.lineTo(ox + perpJ * mag * sgn, oy + perpI * mag * sgn);
        ctx.strokeStyle = "rgba(255,210,0,0.9)";
        ctx.lineWidth = 2.5;
        ctx.stroke();
        ctx.beginPath();
        ctx.arc(ox + perpJ * mag * sgn, oy + perpI * mag * sgn, 4, 0, Math.PI * 2);
        ctx.fillStyle = "#ffd200";
        ctx.fill();
      }
    }

    // Mass M
    const mx2 = massJRef.current * cw + cw / 2;
    const my2 = massIRef.current * ch2 + ch2 / 2;
    ctx.beginPath(); ctx.arc(mx2, my2, cw * 3.0, 0, Math.PI * 2);
    ctx.fillStyle = "rgba(255,220,0,0.10)"; ctx.fill();
    ctx.beginPath(); ctx.arc(mx2, my2, cw * 2.0, 0, Math.PI * 2);
    ctx.strokeStyle = "rgba(255,220,0,0.85)"; ctx.lineWidth = 2; ctx.stroke();
    ctx.fillStyle = "#ffdd00";
    ctx.font = `bold ${Math.max(9, Math.round(cw * 1.4))}px 'IBM Plex Mono',monospace`;
    ctx.textAlign = "center"; ctx.textBaseline = "middle";
    ctx.fillText("M", mx2, my2);

    // All the objects
    for (const o of objsR.current) {
      const ox = o.pj * cw + cw / 2, oy = o.pi * ch2 + ch2 / 2;
      const isSel = o.id === selectedId;
      if (!o.captured) {
        // wake
        ctx.beginPath();
        ctx.arc(ox - o.dj * cw * 2, oy - o.di * ch2 * 2, cw * 2.5, 0, Math.PI * 2);
        ctx.fillStyle = o.color.fill.replace("0.25", "0.06"); ctx.fill();
        // vecteur direction
        ctx.beginPath();
        ctx.moveTo(ox, oy);
        ctx.lineTo(ox + o.dj * cw * 6, oy + o.di * ch2 * 6);
        ctx.strokeStyle = o.color.stroke + "cc"; ctx.lineWidth = isSel ? 2.2 : 1.5; ctx.stroke();
        // corps
        ctx.beginPath(); ctx.arc(ox, oy, cw * (isSel ? 2.4 : 1.8), 0, Math.PI * 2);
        ctx.fillStyle = o.color.fill; ctx.fill();
        ctx.strokeStyle = o.color.stroke;
        ctx.lineWidth = isSel ? 2.5 : 1.5; ctx.stroke();
        // label
        ctx.fillStyle = o.color.stroke;
        ctx.font = `bold ${Math.max(7, Math.round(cw * 1.0))}px 'IBM Plex Mono',monospace`;
        ctx.textAlign = "center"; ctx.textBaseline = "middle";
        ctx.fillText(o.label, ox, oy);
        // anneau selection
        if (isSel) {
          ctx.beginPath(); ctx.arc(ox, oy, cw * 3.2, 0, Math.PI * 2);
          ctx.strokeStyle = o.color.stroke + "55"; ctx.lineWidth = 1; ctx.stroke();
        }
      } else {
        ctx.beginPath(); ctx.arc(ox, oy, cw * 1.8, 0, Math.PI * 2);
        ctx.fillStyle = "rgba(255,40,40,0.30)"; ctx.fill();
        ctx.strokeStyle = "#ff3333"; ctx.lineWidth = 1.5; ctx.stroke();
        ctx.fillStyle = "#ff6666";
        ctx.font = `bold ${Math.max(7, Math.round(cw * 1.0))}px 'IBM Plex Mono',monospace`;
        ctx.textAlign = "center"; ctx.textBaseline = "middle";
        ctx.fillText(o.label, ox, oy);
      }
    }

    // Colorbar
    const bx = W - 22, by = 30, bh = H - 60;
    for (let py = 0; py < bh; py++) {
      const t = 1 - py / bh;
      let r2, g2, b2;
      if (t < 0.15)      { const s = t / 0.15;          r2 = 6;           g2 = 10 + 10 * s;  b2 = 30 + 50 * s;  }
      else if (t < 0.40) { const s = (t - 0.15) / 0.25; r2 = 6 + 10 * s;  g2 = 20 + 120 * s; b2 = 80 + 130 * s; }
      else if (t < 0.65) { const s = (t - 0.40) / 0.25; r2 = 16 + 180 * s; g2 = 140 + 80 * s; b2 = 210 - 140 * s; }
      else if (t < 0.85) { const s = (t - 0.65) / 0.20; r2 = 196 + 50 * s; g2 = 220 + 20 * s; b2 = 70 - 40 * s;  }
      else               { const s = (t - 0.85) / 0.15; r2 = 246 + 9 * s;  g2 = 240 + 15 * s; b2 = 30 + 225 * s; }
      ctx.fillStyle = `rgb(${Math.round(r2)},${Math.round(g2)},${Math.round(b2)})`;
      ctx.fillRect(bx, by + py, 10, 1);
    }
    ctx.fillStyle = "#8899aa"; ctx.font = "9px monospace"; ctx.textAlign = "right";
    ctx.fillText(mx.toExponential(2), bx - 2, by + 8);
    ctx.fillText(mn.toExponential(2), bx - 2, by + bh);

    ctx.strokeStyle = "rgba(100,255,100,0.15)"; ctx.setLineDash([4, 4]);
    ctx.strokeRect(BUFFER_WIDTH * cw, BUFFER_WIDTH * ch2,
                   W - 2 * BUFFER_WIDTH * cw, H - 2 * BUFFER_WIDTH * ch2);
    ctx.setLineDash([]);

  }, [grid, showTraj, showGrad, massI, massJ, objsDisplay, selectedId]);

  // ============================================================
  // RENDER
  // ============================================================
  const capturedCount = objsDisplay.filter(o => o.captured).length;
  const selectedObj   = objsDisplay.find(o => o.id === selectedId) || null;

  return (
    <div style={{ fontFamily: "'IBM Plex Mono','Fira Code',monospace", background: "#060a14", color: "#b8c8e0", minHeight: "100vh", padding: "16px 20px" }}>

      {/* Header */}
      <div style={{ borderBottom: "1px solid #1a2540", paddingBottom: 12, marginBottom: 14 }}>
        <h1 style={{ fontSize: 17, fontWeight: 700, color: "#dce4f0", margin: 0 }}>
          Drainage Lattice — Memory Directional · Multi-objects
        </h1>
        <p style={{ fontSize: 9, color: "#3a5070", margin: "4px 0 0", lineHeight: 1.7 }}>
          {N}×{N} · κ={KAPPA} · α={ALPHA} · F_max={F_MAX} · R₀={R_0} · R_min={R_MIN}
          &nbsp;·&nbsp;T²+I²=χᵢ &nbsp;·&nbsp; φ=arcsin(v₀/√χᵢ) &nbsp;·&nbsp; d_new=d+γ_A·(∇δ·n̂⊥)·n̂⊥
        </p>
      </div>

      {/* Boutons principaux */}
      <div style={{ display: "flex", gap: 8, marginBottom: 12, flexWrap: "wrap" }}>
        <Btn onClick={() => setRunning(true)}  off={running || convg}>{running ? "▶ Computation…" : convg ? "✓ Converged" : "▶ Run"}</Btn>
        <Btn onClick={() => setRunning(false)} off={!running}>⏸ Pause</Btn>
        <Btn onClick={s500} off={running}>+500</Btn>
        <Btn onClick={reset}>↺ Reset</Btn>
        <Btn onClick={spawnObj} accent>+ Spawn object</Btn>
        {capturedCount > 0 && <Btn onClick={clearCaptured}>✕ Effacer captured ({capturedCount})</Btn>}
      </div>

      {/* Layout */}
      <div style={{ display: "flex", gap: 16, flexWrap: "wrap", alignItems: "flex-start" }}>

        {/* Canvas */}
        <div style={{ flex: "1 1 480px", minWidth: 320, maxWidth: 660 }}>
          <canvas
            ref={cvG}
            width={600} height={600}
            style={{ width: "100%", maxWidth: 600, border: "1px solid #1a2540", borderRadius: 3, background: "#080c18", cursor: "crosshair", display: "block" }}
            onMouseDown={onCanvasMouseDown}
            onContextMenu={e => { e.preventDefault(); onCanvasMouseDown(e); }}
          />
          <p style={{ fontSize: 9, color: "#2a4060", marginTop: 5, lineHeight: 1.5 }}>
            Clic droit : move M · Clic left : repositionner l'object selected (highlighted)
          </p>
        </div>

        {/* Panneau droit */}
        <div style={{ flex: "0 0 272px", fontSize: 11 }}>

          {/* State lattice */}
          <Pn t="ÉTAT LATTICE">
            <Rw l="Tick"       v={tick} />
            <Rw l="δ center M" v={ctrD.toExponential(4)} />
            <Rw l="Buffer Σ"   v={cBuf.toExponential(4)} />
            <Rw l="Converged"   v={convg ? "YES" : "NO"} c={convg ? "#4caf50" : "#ff9800"} />
            {cons && <Rw l="Deficit" v={cons.def.toExponential(4)} />}
          </Pn>

          {/* Mass */}
          <Pn t="MASS FIXED M">
            <SliderRow label="E_source" min={1}    max={80}   step={1}   value={E_src}  onChange={setE_src} />
            <SliderRow label="pos i"    min={10}   max={N-10} step={1}   value={massI}  onChange={v => { setMassI(v); massIRef.current = v; }} />
            <SliderRow label="pos j"    min={10}   max={N-10} step={1}   value={massJ}  onChange={v => { setMassJ(v); massJRef.current = v; }} />
            <div style={{ fontSize: 9, color: "#2a4860", marginTop: 3, fontStyle: "italic" }}>D=κ·E·χᵢ²·gauss(σ=3) (ch.12)</div>
          </Pn>

          {/* Parameters spawn */}
          <Pn t="PARAMETERS SPAWN">
            <SliderRow label="E_obj"  min={0.5}  max={30}   step={0.5} value={E_obj}   onChange={setE_obj}   />
            <SliderRow label="v₀"     min={0.02} max={0.45} step={0.01} value={v0}     onChange={setV0}      />
            <SliderRow label="dir θ°" min={0}    max={355}  step={5}   value={dirDeg}  onChange={setDirDeg}  unit="°" />
            <SliderRow label="γ_A"    min={0.1}  max={5.0}  step={0.1} value={gamma_A} onChange={setGamma_A} />
            <SliderRow label="σ_obj"  min={1.0}  max={7.0}  step={0.5} value={sig_obj} onChange={setSig_obj} />
            <div style={{ fontSize: 9, color: "#2a4860", marginTop: 3, fontStyle: "italic", lineHeight: 1.7 }}>
              Applied at the prochain spawn · γ_A hot-swap all objects
            </div>
          </Pn>

          {/* Liste objects */}
          <Pn t={`OBJECTS (${objsDisplay.length})`}>
            {objsDisplay.length === 0 && (
              <div style={{ fontSize: 10, color: "#2a4060", fontStyle: "italic" }}>None object — cliquer "+ Spawn"</div>
            )}
            <div style={{ maxHeight: 160, overflowY: "auto" }}>
              {objsDisplay.map(o => (
                <div
                  key={o.id}
                  onClick={() => setSelectedId(o.id)}
                  style={{
                    display: "flex", alignItems: "center", gap: 7,
                    padding: "4px 6px", marginBottom: 3, cursor: "pointer",
                    borderRadius: 3,
                    background: selectedId === o.id ? "#141e34" : "transparent",
                    border: `1px solid ${selectedId === o.id ? o.color.stroke + "55" : "#151e30"}`,
                    transition: "background .1s",
                  }}
                >
                  <div style={{ width: 8, height: 8, borderRadius: "50%", background: o.captured ? "#ff3333" : o.color.stroke, flexShrink: 0 }} />
                  <span style={{ flex: 1, color: o.captured ? "#ff5555" : o.color.stroke, fontWeight: 600 }}>
                    {o.label}
                  </span>
                  <span style={{ fontSize: 9, color: "#4a6080", minWidth: 60 }}>
                    {o.captured ? "CAPTURÉ" : `φ=${(o.phi * 180 / Math.PI).toFixed(1)}°`}
                  </span>
                  <button
                    onClick={e => { e.stopPropagation(); removeObj(o.id); }}
                    style={{ background: "none", border: "none", color: "#3a5070", cursor: "pointer", fontSize: 12, padding: "0 2px", lineHeight: 1 }}
                  >×</button>
                </div>
              ))}
            </div>
          </Pn>

          {/* State object selected */}
          {selectedObj && (
            <Pn t={`ÉTAT — ${selectedObj.label}`}>
              <div style={{ width: 10, height: 10, borderRadius: "50%", background: selectedObj.color.stroke, display: "inline-block", marginBottom: 5 }} />
              <Rw l="φ (°)"      v={(selectedObj.phi * 180 / Math.PI).toFixed(2) + "°"} c="#00bcd4" />
              <Rw l="χᵢ local"   v={selectedObj.chiLoc.toFixed(5)} />
              <Rw l="v_esc=√χᵢ"  v={selectedObj.vesc.toFixed(5)} />
              <Rw l="v₀"         v={selectedObj.v0.toFixed(3)} c={selectedObj.chiLoc < selectedObj.v0 * selectedObj.v0 ? "#ff4444" : "#00e5ff"} b />
              <Rw l="|∇δ⊥|"     v={selectedObj.gradPerp?.toFixed(6)} />
              <Rw l="Δθ (rad)"   v={selectedObj.dth?.toFixed(6)} />
              <Rw
                l="Captured"
                v={selectedObj.captured ? "YES — χᵢ<v₀²" : "no"}
                c={selectedObj.captured ? "#ff4444" : "#4caf50"}
                b={selectedObj.captured}
              />
            </Pn>
          )}

          {/* Display */}
          <Pn t="DISPLAY">
            <label style={chkStyle}>
              <input type="checkbox" checked={showTraj} onChange={e => setShowTraj(e.target.checked)} style={{ accentColor: "#00e5ff" }} />
              Trajectoires
            </label>
            <label style={chkStyle}>
              <input type="checkbox" checked={showGrad} onChange={e => setShowGrad(e.target.checked)} style={{ accentColor: "#00e5ff" }} />
              Gradient ∇δ⊥ (object selected)
            </label>
          </Pn>

          <Pn t="PARAMETERS FIXED">
            <Rw l="κ (KAPPA)"   v={KAPPA} />
            <Rw l="α (ALPHA)"   v={ALPHA} />
            <Rw l="F_max"       v={F_MAX} />
            <Rw l="r_grad"      v={`${GRAD_RADIUS} nodes`} />
            <Rw l="CFL : α<1/4" v="✓ stable" c="#4caf50" />
          </Pn>

        </div>
      </div>

      {/* Note bottom */}
      <div style={{ marginTop: 16, padding: 12, background: "#0a0e1c", border: "1px solid #151e30", borderRadius: 3, fontSize: 9, color: "#3a5070", lineHeight: 1.8 }}>
        <span style={{ color: "#5a7aa0", fontWeight: 700 }}>Memory directional emergent</span> — Each object drains the lattice localement (ch.12) and receives
        a correction directional via ∇δ⊥ (ch.20). They interact all via the field scalar shared Rᵢ.
      </div>
    </div>
  );
}

// ============================================================
// COMPONENTS UI
// ============================================================
const chkStyle = {
  display: "flex", alignItems: "center", gap: 7,
  cursor: "pointer", fontSize: 11, color: "#6888a8", marginBottom: 5,
};

function SliderRow({ label, min, max, step, value, onChange, unit = "" }) {
  return (
    <div style={{ display: "flex", alignItems: "center", gap: 8, marginBottom: 5 }}>
      <span style={{ minWidth: 55, fontSize: 10, color: "#5a7a98" }}>{label}</span>
      <input
        type="range" min={min} max={max} step={step} value={value}
        onChange={e => onChange(parseFloat(e.target.value))}
        style={{ flex: 1, accentColor: "#00e5ff" }}
      />
      <span style={{ minWidth: 38, fontSize: 11, color: "#b0c8e8", textAlign: "right" }}>
        {value}{unit}
      </span>
    </div>
  );
}

function Btn({ onClick, off, accent, children }) {
  return (
    <button
      onClick={onClick} disabled={off}
      style={{
        padding: "7px 14px",
        background: off ? "#0a0e1a" : accent ? "#0a2040" : "#141e34",
        color: off ? "#2a3a50" : accent ? "#00e5ff" : "#7aa0c0",
        border: `1px solid ${off ? "#1a2540" : accent ? "#00e5ff55" : "#1a2540"}`,
        borderRadius: 3, cursor: off ? "default" : "pointer",
        fontSize: 12, fontFamily: "'IBM Plex Mono',monospace",
      }}
    >{children}</button>
  );
}

function Pn({ t, children }) {
  return (
    <div style={{ background: "#0a0e1c", border: "1px solid #151e30", borderRadius: 3, padding: 10, marginBottom: 8 }}>
      <div style={{ fontSize: 10, color: "#5878a0", fontWeight: 700, marginBottom: 6, letterSpacing: "0.06em" }}>{t}</div>
      {children}
    </div>
  );
}

function Rw({ l, v, c, b }) {
  return (
    <div style={{ display: "flex", justifyContent: "space-between", marginBottom: 2, color: "#6878a0", fontSize: 11 }}>
      <span>{l}</span>
      <span style={{ color: c || "#b0c8e8", fontWeight: b ? 700 : 500, fontSize: b ? 14 : 11 }}>{v}</span>
    </div>
  );
}

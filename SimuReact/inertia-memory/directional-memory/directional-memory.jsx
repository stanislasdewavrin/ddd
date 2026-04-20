// ============================================================
// Original author: Stanislas Dewavrin
// Discrete Dynamic Drainage (DDD) — https://github.com/stanislasdewavrin/ddd
// ============================================================

import { useState, useEffect, useRef, useCallback } from "react";

// ============================================================
// DRAINAGE LATTICE — EMERGENT DIRECTIONAL MEMORY
// ============================================================
//
// Based one Drainage_R_0_999.jsx (architecture stable)
// + moving-object kinematic layer — ch.6, 7, 10, 12, 13, 20
//
// LOCAL PHYSICS (by tick) :
//   Ch.12 : D_i = κ·E·χᵢ²·gauss(σ)     saturable Gaussian drain
//   Ch.13 : F_{i→j} = min(F_max, α·Δδ₊)  causal conservative flux
//   Ch.6  : T² + I² = χᵢ                kinematic budget
//   Ch.7  : φ = arcsin(v₀/√χᵢ)          conserve v₀ exact
//   Ch.10 : A⃗_i = Σ(C_j−C_i)·e_{ij}     asymmetric retention
//   Ch.20 : d_new = d + γ_A·(∇δ·n̂⊥)·n̂⊥  directional curvature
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

// Object : radius d'sampling of the gradient lateral (ch.4 synthesis)
const GRAD_RADIUS = 4;
const GRAD_SAMPLES = 8;
const TRAJ_MAX = 1000;
const MASS_SIGMA = 3.0;  // σ gaussian mass fixed M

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
// TICK PHYSICS COMPLETE
// ============================================================
function step(grid, massI, massJ, E_src, obj, E_obj, sig_obj) {
  const nn = N * N;
  const brs = BR(); initNB();

  // δᵢ = R₀ − Rᵢ
  const delta = new Float64Array(nn);
  for (let k = 0; k < nn; k++) delta[k] = R_0 - grid[k];

  // Ch.13 — Flux causal F_{i→j} = min(F_max, α·(δᵢ−δⱼ)₊)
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

  // Ch.12 — Drain gaussian mass fixed M : D = κ·E·χᵢ²·gauss(σ_M)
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

  // Ch.12 — Drain gaussian object mobile (it drains also the lattice)
  if (obj && !obj.captured) {
    for (let i = 0; i < N; i++)
      for (let j = 0; j < N; j++) {
        const di = i - obj.pi, dj = j - obj.pj;
        const r2 = di * di + dj * dj;
        const w = Math.exp(-r2 / (2 * sig_obj * sig_obj));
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

  // Test capture : χᵢ < v₀² ⟹ sin(φ)>1 impossible (ch.6)
  if (chiLoc < v0 * v0) {
    return { ...obj, captured: true, chiLoc, vesc, phi: Math.PI / 2 };
  }

  // φ = arcsin(v₀/√χᵢ) — conservation stricte of v₀ (ch.7)
  const phi = Math.asin(Math.min(1.0, v0 / vesc));

  // n̂⊥ = perpendicular to left of the direction current (ch.10)
  const dx = obj.di, dy = obj.dj;       // direction normed
  const perpI = -dy, perpJ = dx;        // n̂⊥

  // Lateral ∇δ : mean of the deficit differential along the ⊥ axis
  // Evaluated at r = GRAD_RADIUS nodes (ch.4 synthesis, §4)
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

  // Ch.20 : d_new = d + γ_A·(∇δ·n̂⊥)·n̂⊥  then renormalisation
  const dth = gamma_A * gradPerp;
  const rawI = dx + dth * perpI;
  const rawJ = dy + dth * perpJ;
  const norm = Math.sqrt(rawI * rawI + rawJ * rawJ);
  const newDI = rawI / norm;
  const newDJ = rawJ / norm;

  // Avance of v₀ not (composante translationnelle T of the budget)
  let pi = obj.pi + newDI * v0;
  let pj = obj.pj + newDJ * v0;
  let fdi = newDI, fdj = newDJ;

  // Rebonds boundaries
  if (pi < 3)     { pi = 3;     fdi =  Math.abs(fdi); }
  if (pi > N - 4) { pi = N - 4; fdi = -Math.abs(fdi); }
  if (pj < 3)     { pj = 3;     fdj =  Math.abs(fdj); }
  if (pj > N - 4) { pj = N - 4; fdj = -Math.abs(fdj); }

  return { ...obj, pi, pj, di: fdi, dj: fdj, phi, chiLoc, vesc, gradPerp, dth };
}

// ---- Conservation ----
function consv(grid) {
  let e = 0;
  for (let k = 0; k < N * N; k++) e += grid[k];
  return { eT: e, eI: R_0 * N * N, def: R_0 * N * N - e };
}

// ============================================================
// REACT
// ============================================================
export default function MemDirectionnelle() {

  // ---- State lattice ----
  const [grid, setGrid]     = useState(null);
  const [tick, setTick]     = useState(0);
  const [running, setRunning] = useState(false);
  const [convg, setConvg]   = useState(false);
  const [cons, setCons]     = useState(null);
  const [cBuf, setCBuf]     = useState(0);
  const [ctrD, setCtrD]     = useState(0);
  const [tab, setTab]       = useState("grid");

  // ---- Parameters mass (controlled by sliders) ----
  const [E_src, setE_src]   = useState(20);
  const [massI, setMassI]   = useState(75);
  const [massJ, setMassJ]   = useState(50);

  // ---- Object ----
  const [objState, setObjState] = useState(null);   // copie display
  const [hasObj, setHasObj]     = useState(false);
  const [E_obj, setE_obj]   = useState(5.0);
  const [v0, setV0]         = useState(0.15);
  const [dirDeg, setDirDeg] = useState(315);
  const [gamma_A, setGamma_A] = useState(1.0);
  const [sig_obj, setSig_obj] = useState(3.0);
  // Display
  const [showTraj, setShowTraj] = useState(true);
  const [showGrad, setShowGrad] = useState(false);

  // ---- Refs internes ----
  const cvG  = useRef(null);
  const anim = useRef(null);
  const gR   = useRef(null);
  const tR   = useRef(0);
  const cbR  = useRef(0);
  const pcR  = useRef(R_0);
  const objR = useRef(null);
  const trajR = useRef([]);
  // Refs params (hot-swap in the loop)
  const E_srcRef  = useRef(E_src);
  const massIRef  = useRef(massI);
  const massJRef  = useRef(massJ);
  const E_objRef  = useRef(E_obj);
  const v0Ref     = useRef(v0);
  const gamma_ARef = useRef(gamma_A);
  const sig_objRef = useRef(sig_obj);

  useEffect(() => { E_srcRef.current  = E_src;   }, [E_src]);
  useEffect(() => { massIRef.current  = massI;   }, [massI]);
  useEffect(() => { massJRef.current  = massJ;   }, [massJ]);
  useEffect(() => { E_objRef.current  = E_obj;   }, [E_obj]);
  useEffect(() => { v0Ref.current     = v0;      }, [v0]);
  useEffect(() => { gamma_ARef.current = gamma_A; }, [gamma_A]);
  useEffect(() => { sig_objRef.current = sig_obj; }, [sig_obj]);

  // ---- Init ----
  useEffect(() => {
    initNB(); BR();
    const g = initG();
    gR.current = g; tR.current = 0; cbR.current = 0; pcR.current = R_0;
    setGrid(g); setTick(0); setCBuf(0); setCtrD(0); setConvg(false);
  }, []);

  // ---- Tick unique (BATCH ticks lattice + 1 tick object) ----
  const doStep = useCallback(() => {
    let g = gR.current; if (!g) return true;

    for (let s = 0; s < BATCH; s++) {
      const r = step(
        g,
        massIRef.current, massJRef.current,
        E_srcRef.current,
        objR.current, E_objRef.current, sig_objRef.current
      );
      g = r.grid;
      cbR.current += r.bi;
    }

    // Propagation object (1 fois by batch)
    if (objR.current && !objR.current.captured) {
      objR.current = propagateObj(objR.current, g, gamma_ARef.current);
      if (!objR.current.captured) {
        trajR.current.push({ pi: objR.current.pi, pj: objR.current.pj });
        if (trajR.current.length > TRAJ_MAX) trajR.current.shift();
      }
    }

    tR.current += BATCH;
    gR.current = g;
    setGrid(g);
    setTick(tR.current);
    setCBuf(cbR.current);
    setCtrD(R_0 - g[massIRef.current * N + massJRef.current]);
    setObjState(objR.current ? { ...objR.current } : null);

    // Test convergence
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

  // ---- Loop RAF ----
  useEffect(() => {
    if (!running) { if (anim.current) cancelAnimationFrame(anim.current); return; }
    const loop = () => { if (doStep() && running) anim.current = requestAnimationFrame(loop); };
    anim.current = requestAnimationFrame(loop);
    return () => { if (anim.current) cancelAnimationFrame(anim.current); };
  }, [running, doStep]);

  // ---- +500 ticks manuels ----
  const s500 = () => {
    let g = gR.current;
    for (let s = 0; s < 500; s++) {
      const r = step(g, massIRef.current, massJRef.current, E_srcRef.current,
                     objR.current, E_objRef.current, sig_objRef.current);
      g = r.grid; cbR.current += r.bi;
      if (objR.current && !objR.current.captured) {
        objR.current = propagateObj(objR.current, g, gamma_ARef.current);
        if (!objR.current.captured) {
          trajR.current.push({ pi: objR.current.pi, pj: objR.current.pj });
          if (trajR.current.length > TRAJ_MAX) trajR.current.shift();
        }
      }
    }
    tR.current += 500; gR.current = g;
    setGrid(g); setTick(tR.current); setCBuf(cbR.current);
    setCons(consv(g)); setCtrD(R_0 - g[massIRef.current * N + massJRef.current]);
    setObjState(objR.current ? { ...objR.current } : null);
  };

  // ---- Reset ----
  const reset = () => {
    setRunning(false);
    const g = initG();
    gR.current = g; tR.current = 0; cbR.current = 0; pcR.current = R_0;
    objR.current = null; trajR.current = [];
    setGrid(g); setTick(0); setCBuf(0); setCtrD(0);
    setConvg(false); setCons(null);
    setObjState(null); setHasObj(false);
  };

  // ---- Instancier object ----
  const spawnObj = () => {
    const rad = dirDeg * Math.PI / 180;
    const startI = Math.round(N * 0.8);
    const startJ = Math.round(N * 0.5);
    objR.current = {
      pi: startI, pj: startJ,
      di: Math.cos(rad), dj: Math.sin(rad),
      v0: v0Ref.current,
      captured: false,
      phi: 0, chiLoc: 1, vesc: 1, gradPerp: 0, dth: 0,
    };
    trajR.current = [];
    setHasObj(true);
    setObjState({ ...objR.current });
  };

  const clearObj = () => {
    objR.current = null; trajR.current = [];
    setHasObj(false); setObjState(null);
  };

  // ---- Clic canvas : clic left = move object, clic droit = move mass ----
  const onCanvasMouseDown = (e) => {
    e.preventDefault();
    const cv = cvG.current; if (!cv) return;
    const rect = cv.getBoundingClientRect();
    const cw = cv.width / N, ch = cv.height / N;
    const j = Math.max(3, Math.min(N - 4, Math.round((e.clientX - rect.left) / cw)));
    const i = Math.max(3, Math.min(N - 4, Math.round((e.clientY - rect.top)  / ch)));
    if (e.button === 2) {
      // move M
      setMassI(i); setMassJ(j);
      massIRef.current = i; massJRef.current = j;
    } else if (e.button === 0 && objR.current && !objR.current.captured) {
      // move O
      objR.current = { ...objR.current, pi: i, pj: j };
      trajR.current = [];
      setObjState({ ...objR.current });
    }
  };

  // ============================================================
  // HEATMAP — same colormap that Drainage_R_0_999
  // ============================================================
  useEffect(() => {
    if (!grid || tab !== "grid") return;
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
        if (t < 0.15)      { const s = t / 0.15;        r = 6;           g = 10 + 10 * s;  b = 30 + 50 * s;  }
        else if (t < 0.40) { const s = (t - 0.15) / 0.25; r = 6 + 10 * s;  g = 20 + 120 * s; b = 80 + 130 * s; }
        else if (t < 0.65) { const s = (t - 0.40) / 0.25; r = 16 + 180 * s; g = 140 + 80 * s; b = 210 - 140 * s; }
        else if (t < 0.85) { const s = (t - 0.65) / 0.20; r = 196 + 50 * s; g = 220 + 20 * s; b = 70 - 40 * s;  }
        else               { const s = (t - 0.85) / 0.15; r = 246 + 9 * s;  g = 240 + 15 * s; b = 30 + 225 * s; }
        // teinte buffer boundary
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

    // Trajectoire
    if (showTraj && trajR.current.length > 1) {
      for (let t = 1; t < trajR.current.length; t++) {
        const alpha = (t / trajR.current.length) * 0.8 + 0.1;
        const p = trajR.current[t], pp = trajR.current[t - 1];
        ctx.beginPath();
        ctx.moveTo(pp.pj * cw + cw / 2, pp.pi * ch2 + ch2 / 2);
        ctx.lineTo(p.pj  * cw + cw / 2, p.pi  * ch2 + ch2 / 2);
        ctx.strokeStyle = `rgba(0,255,136,${alpha})`;
        ctx.lineWidth = 1.8;
        ctx.stroke();
      }
    }

    // Gradient ∇δ⊥
    const o = objR.current;
    if (showGrad && o && !o.captured && o.gradPerp !== undefined) {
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

    // Mass M
    const mx2 = massJ * cw + cw / 2, my2 = massI * ch2 + ch2 / 2;
    ctx.beginPath(); ctx.arc(mx2, my2, cw * 3.0, 0, Math.PI * 2);
    ctx.fillStyle = "rgba(255,220,0,0.10)"; ctx.fill();
    ctx.beginPath(); ctx.arc(mx2, my2, cw * 2.0, 0, Math.PI * 2);
    ctx.strokeStyle = "rgba(255,220,0,0.85)"; ctx.lineWidth = 2; ctx.stroke();
    ctx.fillStyle = "#ffdd00";
    ctx.font = `bold ${Math.max(9, Math.round(cw * 1.4))}px 'IBM Plex Mono',monospace`;
    ctx.textAlign = "center"; ctx.textBaseline = "middle";
    ctx.fillText("M", mx2, my2);

    // Object O
    if (o) {
      const ox = o.pj * cw + cw / 2, oy = o.pi * ch2 + ch2 / 2;
      if (!o.captured) {
        // wake
        ctx.beginPath();
        ctx.arc(ox - o.dj * cw * 2, oy - o.di * ch2 * 2, cw * 3.0, 0, Math.PI * 2);
        ctx.fillStyle = "rgba(0,255,136,0.06)"; ctx.fill();
        // vecteur direction
        ctx.beginPath();
        ctx.moveTo(ox, oy);
        ctx.lineTo(ox + o.dj * cw * 6, oy + o.di * ch2 * 6);
        ctx.strokeStyle = "rgba(0,255,136,0.9)"; ctx.lineWidth = 1.8; ctx.stroke();
        // corps
        ctx.beginPath(); ctx.arc(ox, oy, cw * 2.0, 0, Math.PI * 2);
        ctx.fillStyle = "rgba(0,255,136,0.25)"; ctx.fill();
        ctx.strokeStyle = "#00ff88"; ctx.lineWidth = 2; ctx.stroke();
        ctx.fillStyle = "#00ff88";
        ctx.font = `bold ${Math.max(8, Math.round(cw * 1.1))}px 'IBM Plex Mono',monospace`;
        ctx.textAlign = "center"; ctx.textBaseline = "middle";
        ctx.fillText("O", ox, oy);
      } else {
        ctx.beginPath(); ctx.arc(ox, oy, cw * 2.0, 0, Math.PI * 2);
        ctx.fillStyle = "rgba(255,40,40,0.35)"; ctx.fill();
        ctx.strokeStyle = "#ff2222"; ctx.lineWidth = 2; ctx.stroke();
        ctx.fillStyle = "#ff6666";
        ctx.font = `bold ${Math.max(8, Math.round(cw * 1.1))}px 'IBM Plex Mono',monospace`;
        ctx.textAlign = "center"; ctx.textBaseline = "middle";
        ctx.fillText("×", ox, oy);
      }
    }

    // Colorbar
    const bx = W - 22, by = 30, bh = H - 60;
    for (let py = 0; py < bh; py++) {
      const t = 1 - py / bh;
      let r2, g2, b2;
      if (t < 0.15)      { const s = t / 0.15;        r2 = 6;           g2 = 10 + 10 * s;  b2 = 30 + 50 * s;  }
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

    // Bordure buffer
    ctx.strokeStyle = "rgba(100,255,100,0.15)"; ctx.setLineDash([4, 4]);
    ctx.strokeRect(BUFFER_WIDTH * cw, BUFFER_WIDTH * ch2,
                   W - 2 * BUFFER_WIDTH * cw, H - 2 * BUFFER_WIDTH * ch2);
    ctx.setLineDash([]);

  }, [grid, tab, showTraj, showGrad, massI, massJ, objState]);

  // ============================================================
  // RENDER
  // ============================================================
  const o = objState;
  const captured = o?.captured;

  return (
    <div style={{ fontFamily: "'IBM Plex Mono','Fira Code',monospace", background: "#060a14", color: "#b8c8e0", minHeight: "100vh", padding: "16px 20px" }}>

      {/* Header */}
      <div style={{ borderBottom: "1px solid #1a2540", paddingBottom: 12, marginBottom: 14 }}>
        <h1 style={{ fontSize: 17, fontWeight: 700, color: "#dce4f0", margin: 0 }}>
          Drainage Lattice — Memory Directional Émergente
        </h1>
        <p style={{ fontSize: 9, color: "#3a5070", margin: "4px 0 0", lineHeight: 1.7 }}>
          {N}×{N} · κ={KAPPA} · α={ALPHA} · F_max={F_MAX} · R₀={R_0} · R_min={R_MIN}
          &nbsp;·&nbsp;T²+I²=χᵢ &nbsp;·&nbsp; φ=arcsin(v₀/√χᵢ) &nbsp;·&nbsp; d_new=d+γ_A·(∇δ·n̂⊥)·n̂⊥
        </p>
      </div>

      {/* Boutons */}
      <div style={{ display: "flex", gap: 8, marginBottom: 12, flexWrap: "wrap" }}>
        <Btn onClick={() => setRunning(true)}  off={running || convg}>{running ? "▶ Computation…" : convg ? "✓ Converged" : "▶ Run"}</Btn>
        <Btn onClick={() => setRunning(false)} off={!running}>⏸</Btn>
        <Btn onClick={s500} off={running}>+500</Btn>
        <Btn onClick={reset}>↺ Reset</Btn>
        <Btn onClick={spawnObj} accent>+ Instancier O</Btn>
        {hasObj && <Btn onClick={clearObj}>✕ Obj</Btn>}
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
            Clic left : repositionner O · Clic droit : repositionner M · Parameters hot-swap en time real
          </p>
        </div>

        {/* Panneau droit */}
        <div style={{ flex: "0 0 265px", fontSize: 11 }}>

          <Pn t="ÉTAT LATTICE">
            <Rw l="Tick"       v={tick} />
            <Rw l="δ center M" v={ctrD.toExponential(4)} />
            <Rw l="Buffer Σ"   v={cBuf.toExponential(4)} />
            <Rw l="Converged"   v={convg ? "YES" : "NO"} c={convg ? "#4caf50" : "#ff9800"} />
          </Pn>

          {cons && (
            <Pn t="CONSERVATION">
              <Rw l="E_trame" v={cons.eT.toFixed(4)} />
              <Rw l="Deficit" v={cons.def.toExponential(4)} />
            </Pn>
          )}

          <Pn t="MASS FIXED M">
            <SliderRow label="E_source" min={1}   max={80}  step={1}   value={E_src}  onChange={setE_src}  />
            <SliderRow label="pos i"    min={10}  max={N-10} step={1}  value={massI}  onChange={v => { setMassI(v); massIRef.current = v; }} />
            <SliderRow label="pos j"    min={10}  max={N-10} step={1}  value={massJ}  onChange={v => { setMassJ(v); massJRef.current = v; }} />
            <div style={{ fontSize: 9, color: "#2a4860", marginTop: 3, fontStyle: "italic" }}>
              D=κ·E·χᵢ²·gauss(σ_M=3) (ch.12)
            </div>
          </Pn>

          <Pn t="OBJECT MOBILE O">
            <SliderRow label="E_obj"  min={0.5} max={30}  step={0.5} value={E_obj}   onChange={setE_obj}  />
            <SliderRow label="v₀"     min={0.02} max={0.45} step={0.01} value={v0}   onChange={setV0}     />
            <SliderRow label="dir θ°" min={0}   max={355}  step={5}   value={dirDeg} onChange={setDirDeg} unit="°" />
            <SliderRow label="γ_A"    min={0.1} max={5.0}  step={0.1} value={gamma_A} onChange={setGamma_A} />
            <SliderRow label="σ_obj"  min={1.0} max={7.0}  step={0.5} value={sig_obj} onChange={setSig_obj} />
            <div style={{ fontSize: 9, color: "#2a4860", marginTop: 3, fontStyle: "italic", lineHeight: 1.7 }}>
              T²+I²=χᵢ (ch.6) · φ=arcsin(v₀/√χᵢ) (ch.7)<br />
              d+=γ_A·(∇δ·n̂⊥)·n̂⊥ (ch.20)<br />
              Capture: χᵢ&lt;v₀² · v_esc=√χᵢ
            </div>
          </Pn>

          <Pn t="ÉTAT OBJECT">
            <Rw l="φ (°)"     v={o ? (o.phi * 180 / Math.PI).toFixed(2) + "°" : "—"} c="#00bcd4" />
            <Rw l="χᵢ local"  v={o ? o.chiLoc.toFixed(5) : "—"} />
            <Rw l="v_esc=√χᵢ" v={o ? o.vesc.toFixed(5) : "—"} />
            <Rw l="v₀"        v={v0.toFixed(3)} c={o && o.chiLoc < v0 * v0 ? "#ff4444" : "#00e5ff"} b />
            <Rw l="|∇δ⊥|"    v={o ? o.gradPerp?.toFixed(6) : "—"} />
            <Rw l="Δθ (rad)"  v={o ? o.dth?.toFixed(6) : "—"} />
            <Rw
              l="Captured"
              v={o ? (captured ? "YES — χᵢ<v₀²" : "no") : "—"}
              c={o ? (captured ? "#ff4444" : "#4caf50") : "#5a7898"}
              b={!!captured}
            />
          </Pn>

          <Pn t="DISPLAY">
            <label style={chkStyle}>
              <input type="checkbox" checked={showTraj} onChange={e => setShowTraj(e.target.checked)} style={{ accentColor: "#00e5ff" }} />
              Trajectoire O
            </label>
            <label style={chkStyle}>
              <input type="checkbox" checked={showGrad} onChange={e => setShowGrad(e.target.checked)} style={{ accentColor: "#00e5ff" }} />
              Gradient ∇δ⊥ (arrow jaune)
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
        <span style={{ color: "#5a7aa0", fontWeight: 700 }}>Memory directional emergent</span> — The field scalar unique Rᵢ encode simultaneously
        the gravity (profile stationary δ), the speed conserved (T²+I²=χᵢ, angle φ absorbe the drain without slow down v₀)
        and the direction (gradient lateral ∇δ⊥ coupled via γ_A). None vecteur directional primitif.
      </div>
    </div>
  );
}

// ============================================================
// COMPONENTS UI — same style that Drainage_R_0_999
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

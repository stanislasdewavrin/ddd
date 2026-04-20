// ============================================================
// Original author: Stanislas Dewavrin
// Discrete Dynamic Drainage (DDD) — https://github.com/stanislasdewavrin/ddd
// ============================================================

import { useState, useEffect, useRef, useCallback } from "react";

// ============================================================
// DRAINAGE LATTICE — MOVING OBJECT
// ============================================================
//
// SAME LOCAL PHYSICS : κ=0.015, α=0.15, F_MAX=0.02
//
// The source of drainage se moves horizontalement to speed v.
// v is expressed en nodes/tick. The maximum propagation speed
// one the lattice is c = 1 node/tick (ch.3).
//
// PREDICTIONS TESTED :
// - Ch.10 : memory directional emergent by asymmetric retention
//   → the deficit wake creates a asymmetry before/rear
// - Ch.19 : inertia like relaxation time of the wake
//   → the profile met a time τ_ret to se reconfigurer
// - L'asymmetry must to grow with v/c

const N = 151;
const R_0 = 1.0;
const R_MIN = 0.005;
const KAPPA = 0.015;
const ALPHA = 0.15;
const F_MAX = 0.02;
const E_SOURCE = 1.0;
const BUFFER_WIDTH = 25;
const BUFFER_RATE = 0.1;

const ROW = 75; // the source se moves the long of the line i=75

function initG() { const g = new Float64Array(N * N); g.fill(R_0); return g; }
function chi(R) { return Math.max(0, (R - R_MIN) / (R_0 - R_MIN)); }
function dte(i, j) { return Math.min(i, j, N - 1 - i, N - 1 - j); }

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
let _nbIdx = null, _nbCnt = null;
function initNB() {
  if (_nbIdx) return;
  _nbCnt = new Uint8Array(N * N);
  _nbIdx = new Int32Array(N * N * 4);
  for (let i = 0; i < N; i++)
    for (let j = 0; j < N; j++) {
      const k = i * N + j; let c = 0;
      if (i > 0) { _nbIdx[k * 4 + c] = (i - 1) * N + j; c++; }
      if (i < N - 1) { _nbIdx[k * 4 + c] = (i + 1) * N + j; c++; }
      if (j > 0) { _nbIdx[k * 4 + c] = i * N + (j - 1); c++; }
      if (j < N - 1) { _nbIdx[k * 4 + c] = i * N + (j + 1); c++; }
      _nbCnt[k] = c;
    }
}

// Step with source mobile : srcJ is the position fractionnaire of the source
function step(grid, srcJ) {
  const nn = N * N;
  const brs = BR(); initNB();
  const delta = new Float64Array(nn);
  for (let k = 0; k < nn; k++) delta[k] = R_0 - grid[k];

  // Source : drainage distributed one the 2 nodes encadrant srcJ
  // for permettre of the speeds no-integers
  const jLow = Math.floor(srcJ);
  const jHigh = Math.ceil(srcJ);
  const frac = srcJ - jLow;

  let Dc = 0;
  const drainNodes = [];
  if (jLow >= 0 && jLow < N) {
    const k = ROW * N + jLow;
    const c = chi(grid[k]);
    const d = KAPPA * E_SOURCE * c * c * (1 - frac);
    drainNodes.push({ k, d });
    Dc += d;
  }
  if (jHigh !== jLow && jHigh >= 0 && jHigh < N) {
    const k = ROW * N + jHigh;
    const c = chi(grid[k]);
    const d = KAPPA * E_SOURCE * c * c * frac;
    drainNodes.push({ k, d });
    Dc += d;
  }

  // Flux — identique
  const fn = new Float64Array(nn);
  for (let k = 0; k < nn; k++) {
    const dk = delta[k], cnt = _nbCnt[k], base = k * 4;
    for (let n = 0; n < cnt; n++) {
      const nk = _nbIdx[base + n];
      const diff = dk - delta[nk];
      if (diff > 0) {
        const f = diff * ALPHA;
        const ff = f < F_MAX ? f : F_MAX;
        fn[k] += ff; fn[nk] -= ff;
      }
    }
  }

  const ng = new Float64Array(nn);
  for (let k = 0; k < nn; k++) ng[k] = grid[k] + fn[k];
  for (const { k, d } of drainNodes) ng[k] -= d;

  let bi = 0;
  for (let k = 0; k < nn; k++) {
    const r = brs[k];
    if (r > 0) { const c2 = r * (R_0 - ng[k]); ng[k] += c2; bi += c2; }
  }
  for (let k = 0; k < nn; k++) {
    if (ng[k] < R_MIN) ng[k] = R_MIN;
    else if (ng[k] > R_0) ng[k] = R_0;
  }
  return { grid: ng, Dc, bi };
}

// ---- ANALYSIS ----

// Coupe horizontale the long of ROW, centered one the source
function cutHorizontal(grid, srcJ) {
  const pts = [];
  for (let j = BUFFER_WIDTH + 2; j < N - BUFFER_WIDTH - 2; j++) {
    const dm = R_0 - grid[ROW * N + j];
    pts.push({ j, rj: j - srcJ, dm }); // rj = distance signed (negative = rear)
  }
  return pts;
}

// Measure of asymmetry : ratio δ_behind / δ_ahead at a given distance
function measureAsymmetry(grid, srcJ, dist) {
  const jBehind = Math.round(srcJ - dist);
  const jAhead = Math.round(srcJ + dist);
  if (jBehind < 0 || jBehind >= N || jAhead < 0 || jAhead >= N) return null;
  const dBehind = R_0 - grid[ROW * N + jBehind];
  const dAhead = R_0 - grid[ROW * N + jAhead];
  if (dAhead < 1e-14) return null;
  return { dBehind, dAhead, ratio: dBehind / dAhead, dist };
}

// Coupe transversale (perpendicular at the motion, to the position of the source)
function cutTransverse(grid, srcJ) {
  const j = Math.round(srcJ);
  if (j < 0 || j >= N) return [];
  const pts = [];
  for (let i = BUFFER_WIDTH + 2; i < N - BUFFER_WIDTH - 2; i++) {
    const dm = R_0 - grid[i * N + j];
    pts.push({ ri: i - ROW, dm });
  }
  return pts;
}

// ---- REACT ----

const SPEEDS = [
  { label: "v = 0.02c", v: 0.02 },
  { label: "v = 0.05c", v: 0.05 },
  { label: "v = 0.1c", v: 0.1 },
  { label: "v = 0.2c", v: 0.2 },
  { label: "v = 0.5c", v: 0.5 },
];

export default function App() {
  const [grid, setGrid] = useState(null);
  const [tick, setTick] = useState(0);
  const [running, setRunning] = useState(false);
  const [tab, setTab] = useState("grid");
  const [speedIdx, setSpeedIdx] = useState(2); // default 0.1c
  const [srcJ, setSrcJ] = useState(40);
  const [cut, setCut] = useState([]);
  const [asym, setAsym] = useState([]);
  const [phase, setPhase] = useState("moving"); // moving | stopped

  const cvG = useRef(null), cvP = useRef(null), cvA = useRef(null);
  const anim = useRef(null);
  const gR = useRef(null), tR = useRef(0), sjR = useRef(40);

  const v = SPEEDS[speedIdx].v;

  const analyze = useCallback((g, sj) => {
    setCut(cutHorizontal(g, sj));
    const asymPts = [];
    for (let d = 5; d <= 40; d += 1) {
      const m = measureAsymmetry(g, sj, d);
      if (m) asymPts.push(m);
    }
    setAsym(asymPts);
  }, []);

  useEffect(() => {
    const g = initG(); gR.current = g; tR.current = 0; sjR.current = 40;
    setGrid(g); setTick(0); setSrcJ(40); setPhase("moving"); analyze(g, 40);
  }, []);

  const doStep = useCallback(() => {
    let g = gR.current; if (!g) return true;
    let sj = sjR.current;

    // Simulation : BATCH ticks by frame
    const B = 20;
    for (let s = 0; s < B; s++) {
      // Move the source si en phase "moving" and not at the bout
      if (phase === "moving" && sj < N - BUFFER_WIDTH - 5) {
        sj += v;
      }
      const r = step(g, sj);
      g = r.grid;
    }
    tR.current += B; sjR.current = sj; gR.current = g;
    setGrid(g); setTick(tR.current); setSrcJ(sj);

    if (tR.current % 100 === 0) analyze(g, sj);

    // Auto-stop when the source reaches the region of buffer
    if (sj >= N - BUFFER_WIDTH - 5) {
      setRunning(false); analyze(g, sj); return false;
    }
    return true;
  }, [analyze, v, phase]);

  useEffect(() => {
    if (!running) { if (anim.current) cancelAnimationFrame(anim.current); return; }
    const loop = () => { if (doStep() && running) anim.current = requestAnimationFrame(loop); };
    anim.current = requestAnimationFrame(loop);
    return () => { if (anim.current) cancelAnimationFrame(anim.current); };
  }, [running, doStep]);

  const reset = () => {
    setRunning(false);
    const g = initG(); gR.current = g; tR.current = 0; sjR.current = 40;
    setGrid(g); setTick(0); setSrcJ(40); setPhase("moving"); analyze(g, 40);
  };

  const startMoving = () => { setPhase("moving"); setRunning(true); };

  // ===== HEATMAP =====
  useEffect(() => {
    if (!grid || tab !== "grid") return;
    const cv = cvG.current; if (!cv) return;
    const ctx = cv.getContext("2d"); const W = cv.width, H = cv.height;
    let mn = Infinity, mx = -Infinity;
    for (let k = 0; k < N * N; k++) { const d = R_0 - grid[k]; if (d < mn) mn = d; if (d > mx) mx = d; }
    const rng = mx - mn;
    if (rng < 1e-15) {
      ctx.fillStyle = "#080c18"; ctx.fillRect(0, 0, W, H);
      ctx.fillStyle = "#445"; ctx.font = "14px monospace"; ctx.textAlign = "center";
      ctx.fillText("Launch ▶", W / 2, H / 2); return;
    }
    const cw = W / N, ch = H / N;
    const img = ctx.createImageData(W, H);
    for (let i = 0; i < N; i++)
      for (let j = 0; j < N; j++) {
        const d = R_0 - grid[i * N + j], t = (d - mn) / rng;
        let r, g, b;
        if (t < 0.15) { const s = t / 0.15; r = 6; g = 10 + 10 * s; b = 30 + 50 * s; }
        else if (t < 0.4) { const s = (t - 0.15) / 0.25; r = 6 + 10 * s; g = 20 + 120 * s; b = 80 + 130 * s; }
        else if (t < 0.65) { const s = (t - 0.4) / 0.25; r = 16 + 180 * s; g = 140 + 80 * s; b = 210 - 140 * s; }
        else if (t < 0.85) { const s = (t - 0.65) / 0.2; r = 196 + 50 * s; g = 220 + 20 * s; b = 70 - 40 * s; }
        else { const s = (t - 0.85) / 0.15; r = 246 + 9 * s; g = 240 + 15 * s; b = 30 + 225 * s; }
        const of = dte(i, j);
        if (of < BUFFER_WIDTH) { const bf = (1 - of / BUFFER_WIDTH) * 0.15; r = r * (1 - bf) + 120 * bf; g = g * (1 - bf) + 50 * bf; }
        r = Math.max(0, Math.min(255, Math.round(r)));
        g = Math.max(0, Math.min(255, Math.round(g)));
        b = Math.max(0, Math.min(255, Math.round(b)));
        const x0 = Math.floor(j * cw), y0 = Math.floor(i * ch);
        const x1 = Math.min(W, Math.floor((j + 1) * cw)), y1 = Math.min(H, Math.floor((i + 1) * ch));
        for (let py = y0; py < y1; py++)
          for (let px = x0; px < x1; px++) {
            const idx = (py * W + px) * 4;
            img.data[idx] = r; img.data[idx + 1] = g; img.data[idx + 2] = b; img.data[idx + 3] = 255;
          }
      }
    ctx.putImageData(img, 0, 0);
    // Source marker
    const cx = srcJ * cw + cw / 2, cy = ROW * ch + ch / 2;
    ctx.strokeStyle = "#ff4444"; ctx.lineWidth = 2;
    ctx.beginPath(); ctx.arc(cx, cy, 6, 0, Math.PI * 2); ctx.stroke();
    ctx.fillStyle = "#ff4444"; ctx.beginPath(); ctx.arc(cx, cy, 2.5, 0, Math.PI * 2); ctx.fill();
    // Velocity arrow
    ctx.strokeStyle = "#ffaa00"; ctx.lineWidth = 2;
    ctx.beginPath(); ctx.moveTo(cx + 10, cy); ctx.lineTo(cx + 35, cy); ctx.stroke();
    ctx.beginPath(); ctx.moveTo(cx + 35, cy); ctx.lineTo(cx + 28, cy - 5); ctx.moveTo(cx + 35, cy); ctx.lineTo(cx + 28, cy + 5); ctx.stroke();
    ctx.fillStyle = "#ffaa00"; ctx.font = "bold 10px monospace"; ctx.textAlign = "left";
    ctx.fillText(`v=${v}c`, cx + 38, cy + 4);
    // Trajectory line
    ctx.strokeStyle = "rgba(255,255,100,0.2)"; ctx.setLineDash([3, 3]);
    ctx.beginPath(); ctx.moveTo(0, cy); ctx.lineTo(W, cy); ctx.stroke(); ctx.setLineDash([]);
    // Buffer
    ctx.strokeStyle = "rgba(255,100,100,0.15)"; ctx.setLineDash([4, 4]);
    const bp = BUFFER_WIDTH * cw;
    ctx.strokeRect(bp, bp, W - 2 * bp, H - 2 * bp); ctx.setLineDash([]);
  }, [grid, tab, srcJ, v]);

  // ===== WAKE PROFILE =====
  useEffect(() => {
    if (tab !== "wake" || !cut.length) return;
    const cv = cvP.current; if (!cv) return;
    const ctx = cv.getContext("2d"); const W = cv.width, H = cv.height;
    const P = { t: 55, r: 40, b: 60, l: 85 }, pw = W - P.l - P.r, ph = H - P.t - P.b;
    ctx.fillStyle = "#080c18"; ctx.fillRect(0, 0, W, H);

    const rjMin = Math.min(...cut.map(q => q.rj));
    const rjMax = Math.max(...cut.map(q => q.rj));
    const mD = Math.max(...cut.map(q => q.dm), 1e-10);

    // Grid
    ctx.strokeStyle = "#151e30"; ctx.lineWidth = 0.5;
    for (let i = 1; i <= 5; i++) { const y = P.t + ph - (i / 5) * ph; ctx.beginPath(); ctx.moveTo(P.l, y); ctx.lineTo(P.l + pw, y); ctx.stroke(); }
    ctx.strokeStyle = "#2a3a55"; ctx.lineWidth = 1;
    ctx.beginPath(); ctx.moveTo(P.l, P.t); ctx.lineTo(P.l, P.t + ph); ctx.lineTo(P.l + pw, P.t + ph); ctx.stroke();

    ctx.fillStyle = "#7888a8"; ctx.font = "12px 'IBM Plex Mono',monospace"; ctx.textAlign = "center";
    ctx.fillText("distance to the source (nodes) — rear ← 0 → before", P.l + pw / 2, H - 12);
    ctx.save(); ctx.translate(20, P.t + ph / 2); ctx.rotate(-Math.PI / 2); ctx.fillText("δ", 0, 0); ctx.restore();

    ctx.font = "10px 'IBM Plex Mono',monospace"; ctx.fillStyle = "#4a5a78"; ctx.textAlign = "center";
    for (let rj = Math.ceil(rjMin / 10) * 10; rj <= rjMax; rj += 10) {
      const x = P.l + ((rj - rjMin) / (rjMax - rjMin)) * pw;
      ctx.fillText(rj + "", x, P.t + ph + 18);
    }
    ctx.textAlign = "right";
    for (let i = 0; i <= 5; i++) ctx.fillText(((i / 5) * mD).toExponential(2), P.l - 6, P.t + ph - (i / 5) * ph + 4);

    // Source position (rj=0)
    const x0 = P.l + ((0 - rjMin) / (rjMax - rjMin)) * pw;
    ctx.strokeStyle = "rgba(255,80,80,0.4)"; ctx.lineWidth = 1; ctx.setLineDash([3, 3]);
    ctx.beginPath(); ctx.moveTo(x0, P.t); ctx.lineTo(x0, P.t + ph); ctx.stroke(); ctx.setLineDash([]);
    ctx.fillStyle = "rgba(255,100,100,0.6)"; ctx.font = "10px 'IBM Plex Mono',monospace"; ctx.textAlign = "center";
    ctx.fillText("source", x0, P.t + ph + 32);

    // Labels before/rear
    ctx.fillStyle = "rgba(100,200,255,0.3)"; ctx.font = "10px 'IBM Plex Mono',monospace";
    ctx.textAlign = "left"; ctx.fillText("← rear (wake)", P.l + 10, P.t + 16);
    ctx.textAlign = "right"; ctx.fillText("before →", P.l + pw - 10, P.t + 16);

    // Curve
    ctx.strokeStyle = "#00e5ff"; ctx.lineWidth = 2.5; ctx.beginPath();
    let f = true;
    for (const q of cut) {
      const x = P.l + ((q.rj - rjMin) / (rjMax - rjMin)) * pw;
      const y = P.t + ph - (q.dm / mD) * ph;
      if (f) { ctx.moveTo(x, y); f = false; } else ctx.lineTo(x, y);
    }
    ctx.stroke();

    // Asymmetry annotations at specific distances
    const dists = [10, 20, 30];
    for (const d of dists) {
      const a = asym.find(q => q.dist === d);
      if (!a) continue;
      const xB = P.l + ((-d - rjMin) / (rjMax - rjMin)) * pw;
      const xA = P.l + ((d - rjMin) / (rjMax - rjMin)) * pw;
      const yB = P.t + ph - (a.dBehind / mD) * ph;
      const yA = P.t + ph - (a.dAhead / mD) * ph;
      // Connecting line
      ctx.strokeStyle = "rgba(255,180,0,0.3)"; ctx.lineWidth = 0.5; ctx.setLineDash([2, 2]);
      ctx.beginPath(); ctx.moveTo(xB, yB); ctx.lineTo(xA, yA); ctx.stroke(); ctx.setLineDash([]);
      // Ratio label
      ctx.fillStyle = "#ffb040"; ctx.font = "9px 'IBM Plex Mono',monospace"; ctx.textAlign = "center";
      if (a.ratio > 1.01) {
        ctx.fillText(`×${a.ratio.toFixed(2)}`, xB, yB - 6);
      }
    }

    ctx.fillStyle = "#c8d4e8"; ctx.font = "bold 14px 'IBM Plex Mono',monospace"; ctx.textAlign = "center";
    ctx.fillText(`Wake — v = ${v}c`, W / 2, 28);
  }, [cut, asym, tab, v]);

  // ===== ASYMMETRY vs DISTANCE =====
  useEffect(() => {
    if (tab !== "asym" || !asym.length) return;
    const cv = cvA.current; if (!cv) return;
    const ctx = cv.getContext("2d"); const W = cv.width, H = cv.height;
    const P = { t: 55, r: 40, b: 60, l: 85 }, pw = W - P.l - P.r, ph = H - P.t - P.b;
    ctx.fillStyle = "#080c18"; ctx.fillRect(0, 0, W, H);

    const validAsym = asym.filter(a => a.ratio > 0 && isFinite(a.ratio) && a.dist >= 5);
    if (!validAsym.length) return;

    const maxD = Math.max(...validAsym.map(a => a.dist));
    const maxRatio = Math.max(...validAsym.map(a => a.ratio), 1.5);
    const minRatio = Math.min(...validAsym.map(a => a.ratio), 0.8);
    const rngR = maxRatio - minRatio;

    // Grid
    ctx.strokeStyle = "#151e30"; ctx.lineWidth = 0.5;
    for (let i = 1; i <= 5; i++) { const y = P.t + ph - (i / 5) * ph; ctx.beginPath(); ctx.moveTo(P.l, y); ctx.lineTo(P.l + pw, y); ctx.stroke(); }
    ctx.strokeStyle = "#2a3a55"; ctx.lineWidth = 1;
    ctx.beginPath(); ctx.moveTo(P.l, P.t); ctx.lineTo(P.l, P.t + ph); ctx.lineTo(P.l + pw, P.t + ph); ctx.stroke();

    // Ratio = 1 line (symmetric)
    const y1line = P.t + ph - ((1 - minRatio) / rngR) * ph;
    ctx.strokeStyle = "rgba(100,255,100,0.25)"; ctx.setLineDash([3, 3]);
    ctx.beginPath(); ctx.moveTo(P.l, y1line); ctx.lineTo(P.l + pw, y1line); ctx.stroke(); ctx.setLineDash([]);
    ctx.fillStyle = "rgba(100,255,100,0.4)"; ctx.font = "10px 'IBM Plex Mono',monospace"; ctx.textAlign = "right";
    ctx.fillText("symmetric (ratio=1)", P.l + pw - 5, y1line - 6);

    ctx.fillStyle = "#7888a8"; ctx.font = "12px 'IBM Plex Mono',monospace"; ctx.textAlign = "center";
    ctx.fillText("distance r (nodes)", P.l + pw / 2, H - 12);
    ctx.save(); ctx.translate(20, P.t + ph / 2); ctx.rotate(-Math.PI / 2); ctx.fillText("δ_behind / δ_ahead", 0, 0); ctx.restore();

    ctx.font = "10px 'IBM Plex Mono',monospace"; ctx.fillStyle = "#4a5a78"; ctx.textAlign = "center";
    for (let d = 5; d <= maxD; d += 5) ctx.fillText(d + "", P.l + (d / maxD) * pw, P.t + ph + 18);
    ctx.textAlign = "right";
    for (let i = 0; i <= 5; i++) {
      const val = minRatio + (i / 5) * rngR;
      ctx.fillText(val.toFixed(2), P.l - 6, P.t + ph - (i / 5) * ph + 4);
    }

    // Curve
    ctx.strokeStyle = "#ff9800"; ctx.lineWidth = 2.5; ctx.beginPath();
    let f = true;
    for (const a of validAsym) {
      const x = P.l + (a.dist / maxD) * pw;
      const y = P.t + ph - ((a.ratio - minRatio) / rngR) * ph;
      if (f) { ctx.moveTo(x, y); f = false; } else ctx.lineTo(x, y);
    }
    ctx.stroke();

    // Mean ratio
    const meanRatio = validAsym.reduce((s, a) => s + a.ratio, 0) / validAsym.length;
    ctx.fillStyle = "#ff9800"; ctx.font = "bold 14px 'IBM Plex Mono',monospace"; ctx.textAlign = "left";
    ctx.fillText(`Ratio medium = ${meanRatio.toFixed(4)}`, P.l + 15, P.t + 25);
    ctx.fillStyle = meanRatio > 1.01 ? "#4caf50" : "#7888a8";
    ctx.font = "12px 'IBM Plex Mono',monospace";
    ctx.fillText(meanRatio > 1.01 ? "Asymmetry detected → wake" : "Quasi-symmetric", P.l + 15, P.t + 43);

    ctx.fillStyle = "#c8d4e8"; ctx.font = "bold 14px 'IBM Plex Mono',monospace"; ctx.textAlign = "center";
    ctx.fillText(`Asymmetry before/rear — v = ${v}c`, W / 2, 28);
  }, [asym, tab, v]);

  return (
    <div style={{ fontFamily: "'IBM Plex Mono','Fira Code',monospace", background: "#060a14", color: "#b8c8e0", minHeight: "100vh", padding: "16px 20px" }}>
      <div style={{ borderBottom: "1px solid #1a2540", paddingBottom: 12, marginBottom: 14 }}>
        <h1 style={{ fontSize: 18, fontWeight: 700, color: "#dce4f0", margin: 0 }}>Drainage Lattice — Object en motion</h1>
        <p style={{ fontSize: 10, color: "#4a5a78", margin: "4px 0 0" }}>
          {N}×{N} · κ={KAPPA} · α={ALPHA} · F_max={F_MAX} · Memory directional (ch.10) · Inertia (ch.19)
        </p>
      </div>

      {/* Speed selector */}
      <div style={{ display: "flex", gap: 6, marginBottom: 10, flexWrap: "wrap", alignItems: "center" }}>
        <span style={{ fontSize: 11, color: "#5878a0", marginRight: 4 }}>Speed :</span>
        {SPEEDS.map((s, idx) => (
          <button key={idx} onClick={() => { setSpeedIdx(idx); reset(); }} style={{
            padding: "5px 10px", fontSize: 11, fontFamily: "inherit",
            background: idx === speedIdx ? "#1a3050" : "transparent",
            color: idx === speedIdx ? "#00e5ff" : "#4a6080",
            border: `1px solid ${idx === speedIdx ? "#00e5ff" : "#1a2540"}`,
            borderRadius: 3, cursor: "pointer"
          }}>{s.label}</button>
        ))}
      </div>

      <div style={{ display: "flex", gap: 8, marginBottom: 12, flexWrap: "wrap" }}>
        <Btn onClick={startMoving} off={running}>▶ Launch</Btn>
        <Btn onClick={() => setRunning(false)} off={!running}>⏸</Btn>
        <Btn onClick={() => analyze(gR.current, sjR.current)}>Analyser</Btn>
        <Btn onClick={reset}>↺</Btn>
        <span style={{ fontSize: 11, color: "#5878a0", padding: "7px 0" }}>
          Tick {tick} · Source j={Math.round(srcJ)}
        </span>
      </div>

      <div style={{ display: "flex", gap: 0, marginBottom: 12 }}>
        {[["grid", "Carte + trajectoire"], ["wake", "Profile wake"], ["asym", "Asymmetry"]].map(([k, l]) => (
          <button key={k} onClick={() => setTab(k)} style={{
            padding: "7px 16px", background: tab === k ? "#141e34" : "transparent",
            color: tab === k ? "#00e5ff" : "#4a5a78", border: "1px solid #1a2540",
            borderBottom: tab === k ? "2px solid #00e5ff" : "1px solid #1a2540",
            cursor: "pointer", fontSize: 12, fontFamily: "inherit"
          }}>{l}</button>
        ))}
      </div>

      <div style={{ display: "flex", gap: 16, flexWrap: "wrap", alignItems: "flex-start" }}>
        <div style={{ flex: "1 1 480px", minWidth: 320, maxWidth: 660 }}>
          {tab === "grid" && <canvas ref={cvG} width={600} height={600} style={{ width: "100%", maxWidth: 600, border: "1px solid #1a2540", borderRadius: 3, background: "#080c18" }} />}
          {tab === "wake" && <canvas ref={cvP} width={760} height={480} style={{ width: "100%", maxWidth: 760, border: "1px solid #1a2540", borderRadius: 3 }} />}
          {tab === "asym" && <canvas ref={cvA} width={760} height={480} style={{ width: "100%", maxWidth: 760, border: "1px solid #1a2540", borderRadius: 3 }} />}
        </div>
        <div style={{ flex: "0 0 260px", fontSize: 11 }}>
          <Pn t="MOTION">
            <Rw l="v/c" v={v} c="#ffb040" b />
            <Rw l="Position j" v={Math.round(srcJ)} />
            <Rw l="Tick" v={tick} />
          </Pn>
          <Pn t="ASYMÉTRIE">
            {asym.length > 0 && (() => {
              const a10 = asym.find(a => a.dist === 10);
              const a20 = asym.find(a => a.dist === 20);
              const mean = asym.filter(a => a.dist >= 5).reduce((s, a) => s + a.ratio, 0) / asym.filter(a => a.dist >= 5).length;
              return <>
                {a10 && <Rw l="ratio r=10" v={a10.ratio.toFixed(4)} />}
                {a20 && <Rw l="ratio r=20" v={a20.ratio.toFixed(4)} />}
                <Rw l="ratio medium" v={mean.toFixed(4)} c={mean > 1.01 ? "#4caf50" : "#7888a8"} b />
                <div style={{ fontSize: 9, color: "#3a5a78", marginTop: 5 }}>
                  ratio {">"} 1 → wake more profond thau front
                </div>
              </>;
            })()}
          </Pn>
          <Pn t="PREDICTIONS TESTED">
            <div style={{ fontSize: 9, color: "#5a7a98", lineHeight: 1.8, fontStyle: "italic" }}>
              <span style={{ color: "#ff9800" }}>Ch.10</span> — Memory directional :
              the wake creates a asymmetry of retention.<br />
              <span style={{ color: "#ff9800" }}>Ch.19</span> — Inertia :
              the wake persiste after l'stop (τ_ret).<br />
              <span style={{ color: "#ff9800" }}>Ch.20</span> — The dynamics of φ
              depends of the anisotropie locale.
            </div>
          </Pn>
          <Pn t="LOCAL PHYSICS">
            <div style={{ fontSize: 9, color: "#5a7a98", lineHeight: 1.7, fontStyle: "italic" }}>
              D = κ·E·χ² (identique)<br />
              F = min(F_max, α·Δδ₊) (identique)<br />
              None force added.<br />
              The wake is ÉMERGENT.
            </div>
          </Pn>
        </div>
      </div>
      <div style={{ marginTop: 16, padding: 12, background: "#0a0e1c", border: "1px solid #151e30", borderRadius: 3, fontSize: 10, color: "#3a5070", lineHeight: 1.7 }}>
        <span style={{ color: "#5a7aa0", fontWeight: 700 }}>Wake and memory directional</span> — The source se moves to v={v}c.
        Behind it, the nodes recently drained do not have eu the time of se refill completely → the deficit is more strong at the rear qu'at the before.
        This asymmetry is the memory directional emergent of the ch.10 : the direction of least retention = direction of motion.
        Changez the speed for see l'effet : more v is large, more the wake is pronounced.
      </div>
    </div>
  );
}

function Btn({ onClick, off, children }) {
  return <button onClick={onClick} disabled={off} style={{
    padding: "7px 14px", background: off ? "#0a0e1a" : "#141e34", color: off ? "#2a3a50" : "#7aa0c0",
    border: "1px solid #1a2540", borderRadius: 3, cursor: off ? "default" : "pointer", fontSize: 12, fontFamily: "'IBM Plex Mono',monospace"
  }}>{children}</button>;
}
function Pn({ t, children }) {
  return <div style={{ background: "#0a0e1c", border: "1px solid #151e30", borderRadius: 3, padding: 10, marginBottom: 8 }}>
    <div style={{ fontSize: 10, color: "#5878a0", fontWeight: 700, marginBottom: 6, letterSpacing: "0.06em" }}>{t}</div>{children}
  </div>;
}
function Rw({ l, v, c, b }) {
  return <div style={{ display: "flex", justifyContent: "space-between", marginBottom: 2, color: "#6878a0", fontSize: 11 }}>
    <span>{l}</span><span style={{ color: c || "#b0c8e8", fontWeight: b ? 700 : 500, fontSize: b ? 14 : 11 }}>{v}</span>
  </div>;
}

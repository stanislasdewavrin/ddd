// ============================================================
// Original author: Stanislas Dewavrin
// Discrete Dynamic Drainage (DDD) — https://github.com/stanislasdewavrin/ddd
// ============================================================

import { useState, useEffect, useRef, useCallback } from "react";

// ============================================================
// DISCRETE DYNAMIC DRAINAGE THEORY — 2D LATTICE DRAINAGE
// ============================================================
//
// NUMERICAL STABILITY :
//   One grid 2D to 4 neighbors, the condition CFL imposes α < 1/4.
//   With α=0.15, F_MAX=0.02 the diffusion is stable and the profile
//   converge toward a stationary state isotropic and smooth.
//
// PHYSICS :
//   D_i = κ·E·χ_i²       saturable drainage (ch.12)
//   F = min(F_max, α·Δδ₊) flux of deficit (ch.13)
//   Refill : reserve j→i when δ_i > δ_j
//   Gauss 2D : δ(r) ~ A·ln(R/r) + B (ch.16)

const N = 151;
const CENTER = 75;
const R_0 = 1.0;
const R_MIN = 0.005;

// Parameters stable (CFL-safe : α < 0.25)
const KAPPA = 0.015;
const ALPHA = 0.15;
const F_MAX = 0.02;
const E_SOURCE = 1.0;

const BUFFER_WIDTH = 25;
const BUFFER_RATE = 0.1;
const R_ANALYSIS_MAX = 55;
const R_FIT_MIN = 5;
const R_FIT_MAX = 50;

const CONV_THRESHOLD = 2e-9;
const CONV_MIN_TICKS = 4000;
const BATCH = 50;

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

// Flat neighbor storage for performance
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

function step(grid) {
  const nn = N * N, ck = CENTER * N + CENTER;
  const brs = BR(); initNB();

  const delta = new Float64Array(nn);
  for (let k = 0; k < nn; k++) delta[k] = R_0 - grid[k];

  const c = chi(grid[ck]);
  const Dc = KAPPA * E_SOURCE * c * c;

  // Flux : when δ_k > δ_nk, reserve coule of nk → k
  const fn = new Float64Array(nn);
  for (let k = 0; k < nn; k++) {
    const dk = delta[k], cnt = _nbCnt[k], base = k * 4;
    for (let n = 0; n < cnt; n++) {
      const nk = _nbIdx[base + n];
      const diff = dk - delta[nk];
      if (diff > 0) {
        const f = diff * ALPHA;
        const ff = f < F_MAX ? f : F_MAX;
        fn[k] += ff;   // k receives (more drained)
        fn[nk] -= ff;  // nk gives (less drained)
      }
    }
  }

  const ng = new Float64Array(nn);
  for (let k = 0; k < nn; k++) ng[k] = grid[k] + fn[k];
  ng[ck] -= Dc;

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

function radialProfile(grid) {
  const mx = R_ANALYSIS_MAX;
  const cnt = new Float64Array(mx + 1), sum = new Float64Array(mx + 1);
  for (let i = 0; i < N; i++)
    for (let j = 0; j < N; j++) {
      const r = Math.sqrt((i - CENTER) ** 2 + (j - CENTER) ** 2);
      const ri = Math.round(r);
      if (ri <= mx) { cnt[ri]++; sum[ri] += grid[i * N + j]; }
    }
  const p = [];
  for (let r = 0; r <= mx; r++)
    if (cnt[r] > 0) p.push({ r, dm: R_0 - sum[r] / cnt[r] });
  return p;
}

// complete OLS : δ = A·ln(rRef/r) + B
function fitLog(prof) {
  const pts = prof.filter(p => p.r >= R_FIT_MIN && p.r <= R_FIT_MAX && p.dm > 1e-14);
  if (pts.length < 5) return { A: 0, B: 0, rRef: R_FIT_MAX, r2: 0, fitted: [] };
  const rRef = R_FIT_MAX;
  const x = pts.map(p => Math.log(rRef / p.r));
  const y = pts.map(p => p.dm);
  const n = pts.length;
  let sx = 0, sy = 0, sxx = 0, sxy = 0;
  for (let i = 0; i < n; i++) { sx += x[i]; sy += y[i]; sxx += x[i] * x[i]; sxy += x[i] * y[i]; }
  const det = n * sxx - sx * sx;
  const A = det !== 0 ? (n * sxy - sx * sy) / det : 0;
  const B = det !== 0 ? (sxx * sy - sx * sxy) / det : 0;
  const ym = sy / n;
  let ssR = 0, ssT = 0;
  const fitted = [];
  for (let i = 0; i < n; i++) {
    const yp = A * x[i] + B;
    ssR += (y[i] - yp) ** 2; ssT += (y[i] - ym) ** 2;
    fitted.push({ r: pts[i].r, ds: y[i], dt: yp });
  }
  return { A, B, rRef, r2: ssT > 0 ? 1 - ssR / ssT : 0, fitted };
}

function consv(grid) {
  let e = 0; for (let k = 0; k < N * N; k++) e += grid[k];
  return { eT: e, eI: R_0 * N * N, def: R_0 * N * N - e };
}

// ---- REACT ----

export default function App() {
  const [grid, setGrid] = useState(null);
  const [tick, setTick] = useState(0);
  const [running, setRunning] = useState(false);
  const [profile, setProfile] = useState([]);
  const [fit, setFit] = useState(null);
  const [cons, setCons] = useState(null);
  const [convg, setConvg] = useState(false);
  const [tab, setTab] = useState("grid");
  const [cBuf, setCBuf] = useState(0);
  const [cDr, setCDr] = useState(0);
  const [ctrD, setCtrD] = useState(0);

  const cvG = useRef(null), cvP = useRef(null), cvR = useRef(null);
  const anim = useRef(null);
  const gR = useRef(null), tR = useRef(0);
  const cbR = useRef(0), cdR = useRef(0), pcR = useRef(R_0);

  const analyze = useCallback((g) => {
    const p = radialProfile(g);
    setProfile(p); setFit(fitLog(p)); setCons(consv(g));
    setCtrD(R_0 - g[CENTER * N + CENTER]);
  }, []);

  useEffect(() => {
    const g = initG();
    gR.current = g; tR.current = 0;
    cbR.current = 0; cdR.current = 0; pcR.current = R_0;
    setGrid(g); setTick(0); setCBuf(0); setCDr(0); setCtrD(0);
    setConvg(false); analyze(g);
  }, []);

  const doStep = useCallback(() => {
    let g = gR.current; if (!g) return true;
    for (let s = 0; s < BATCH; s++) {
      const r = step(g); g = r.grid; cbR.current += r.bi; cdR.current += r.Dc;
    }
    tR.current += BATCH; gR.current = g;
    setGrid(g); setTick(tR.current); setCBuf(cbR.current); setCDr(cdR.current);
    const cR = g[CENTER * N + CENTER];
    const ch = Math.abs(cR - pcR.current); pcR.current = cR;
    if (tR.current >= CONV_MIN_TICKS && ch < CONV_THRESHOLD) {
      setConvg(true); setRunning(false); analyze(g); return false;
    }
    if (tR.current % 500 === 0) analyze(g);
    return true;
  }, [analyze]);

  useEffect(() => {
    if (!running) { if (anim.current) cancelAnimationFrame(anim.current); return; }
    const loop = () => { if (doStep() && running) anim.current = requestAnimationFrame(loop); };
    anim.current = requestAnimationFrame(loop);
    return () => { if (anim.current) cancelAnimationFrame(anim.current); };
  }, [running, doStep]);

  const reset = () => {
    setRunning(false);
    const g = initG(); gR.current = g; tR.current = 0;
    cbR.current = 0; cdR.current = 0; pcR.current = R_0;
    setGrid(g); setTick(0); setCBuf(0); setCDr(0); setCtrD(0); setConvg(false); analyze(g);
  };

  const s500 = () => {
    let g = gR.current;
    for (let s = 0; s < 500; s++) {
      const r = step(g); g = r.grid; cbR.current += r.bi; cdR.current += r.Dc;
    }
    tR.current += 500; gR.current = g;
    setGrid(g); setTick(tR.current); setCBuf(cbR.current); setCDr(cdR.current); analyze(g);
  };

  // ===== HEATMAP AUTO-CONTRAST =====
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
    const cw = W / N, ch2 = H / N;
    const img = ctx.createImageData(W, H);
    for (let i = 0; i < N; i++)
      for (let j = 0; j < N; j++) {
        const d = R_0 - grid[i * N + j], t = (d - mn) / rng;
        // Colormap: dark navy → blue → cyan → yellow → white
        let r, g, b;
        if (t < 0.15) { const s = t / 0.15; r = 6; g = 10 + 10 * s; b = 30 + 50 * s; }
        else if (t < 0.4) { const s = (t - 0.15) / 0.25; r = 6 + 10 * s; g = 20 + 120 * s; b = 80 + 130 * s; }
        else if (t < 0.65) { const s = (t - 0.4) / 0.25; r = 16 + 180 * s; g = 140 + 80 * s; b = 210 - 140 * s; }
        else if (t < 0.85) { const s = (t - 0.65) / 0.2; r = 196 + 50 * s; g = 220 + 20 * s; b = 70 - 40 * s; }
        else { const s = (t - 0.85) / 0.15; r = 246 + 9 * s; g = 240 + 15 * s; b = 30 + 225 * s; }
        // Buffer tint
        const of = dte(i, j);
        if (of < BUFFER_WIDTH) { const bf = (1 - of / BUFFER_WIDTH) * 0.15; r = r * (1 - bf) + 120 * bf; g = g * (1 - bf) + 40 * bf; }
        r = Math.max(0, Math.min(255, Math.round(r)));
        g = Math.max(0, Math.min(255, Math.round(g)));
        b = Math.max(0, Math.min(255, Math.round(b)));
        const x0 = Math.floor(j * cw), y0 = Math.floor(i * ch2);
        const x1 = Math.min(W, Math.floor((j + 1) * cw)), y1 = Math.min(H, Math.floor((i + 1) * ch2));
        for (let py = y0; py < y1; py++)
          for (let px = x0; px < x1; px++) {
            const idx = (py * W + px) * 4;
            img.data[idx] = r; img.data[idx + 1] = g; img.data[idx + 2] = b; img.data[idx + 3] = 255;
          }
      }
    ctx.putImageData(img, 0, 0);
    const cx = CENTER * cw + cw / 2, cy = CENTER * ch2 + ch2 / 2;
    ctx.strokeStyle = "#ff4444"; ctx.lineWidth = 2;
    ctx.beginPath(); ctx.arc(cx, cy, 5, 0, Math.PI * 2); ctx.stroke();
    ctx.strokeStyle = "rgba(255,100,100,0.3)"; ctx.setLineDash([4, 4]);
    ctx.strokeRect(BUFFER_WIDTH * cw, BUFFER_WIDTH * ch2, W - 2 * BUFFER_WIDTH * cw, H - 2 * BUFFER_WIDTH * ch2);
    ctx.setLineDash([]);
    ctx.strokeStyle = "rgba(100,255,100,0.2)";
    ctx.beginPath(); ctx.arc(cx, cy, R_ANALYSIS_MAX * cw, 0, Math.PI * 2); ctx.stroke();
    // Colorbar
    const bx = W - 22, by = 30, bh = H - 60, bw = 10;
    for (let py = 0; py < bh; py++) {
      const t = 1 - py / bh; let r2, g2, b2;
      if (t < 0.15) { const s = t / 0.15; r2 = 6; g2 = 10 + 10 * s; b2 = 30 + 50 * s; }
      else if (t < 0.4) { const s = (t - 0.15) / 0.25; r2 = 6 + 10 * s; g2 = 20 + 120 * s; b2 = 80 + 130 * s; }
      else if (t < 0.65) { const s = (t - 0.4) / 0.25; r2 = 16 + 180 * s; g2 = 140 + 80 * s; b2 = 210 - 140 * s; }
      else if (t < 0.85) { const s = (t - 0.65) / 0.2; r2 = 196 + 50 * s; g2 = 220 + 20 * s; b2 = 70 - 40 * s; }
      else { const s = (t - 0.85) / 0.15; r2 = 246 + 9 * s; g2 = 240 + 15 * s; b2 = 30 + 225 * s; }
      ctx.fillStyle = `rgb(${Math.round(r2)},${Math.round(g2)},${Math.round(b2)})`;
      ctx.fillRect(bx, by + py, bw, 1);
    }
    ctx.fillStyle = "#8899aa"; ctx.font = "9px monospace"; ctx.textAlign = "right";
    ctx.fillText(mx.toExponential(2), bx - 2, by + 8);
    ctx.fillText(mn.toExponential(2), bx - 2, by + bh);
  }, [grid, tab]);

  // ===== RADIAL PROFILE =====
  useEffect(() => {
    if (tab !== "profile" || !profile.length) return;
    const cv = cvP.current; if (!cv) return;
    const ctx = cv.getContext("2d"); const W = cv.width, H = cv.height;
    const pad = { t: 55, r: 40, b: 60, l: 85 }, pw = W - pad.l - pad.r, ph = H - pad.t - pad.b;
    ctx.fillStyle = "#080c18"; ctx.fillRect(0, 0, W, H);
    const mR = R_ANALYSIS_MAX;
    const vis = profile.filter(q => q.r <= mR);
    const mD = Math.max(...vis.map(q => q.dm), 1e-10);

    // Grid lines
    ctx.strokeStyle = "#151e30"; ctx.lineWidth = 0.5;
    for (let i = 1; i <= 5; i++) { const y = pad.t + ph - (i / 5) * ph; ctx.beginPath(); ctx.moveTo(pad.l, y); ctx.lineTo(pad.l + pw, y); ctx.stroke(); }
    for (let r = 10; r <= mR; r += 10) { const x = pad.l + (r / mR) * pw; ctx.beginPath(); ctx.moveTo(x, pad.t); ctx.lineTo(x, pad.t + ph); ctx.stroke(); }
    // Axes
    ctx.strokeStyle = "#2a3a55"; ctx.lineWidth = 1;
    ctx.beginPath(); ctx.moveTo(pad.l, pad.t); ctx.lineTo(pad.l, pad.t + ph); ctx.lineTo(pad.l + pw, pad.t + ph); ctx.stroke();
    // Labels
    ctx.fillStyle = "#7888a8"; ctx.font = "12px 'IBM Plex Mono',monospace"; ctx.textAlign = "center";
    ctx.fillText("r (nodes)", pad.l + pw / 2, H - 12);
    ctx.save(); ctx.translate(20, pad.t + ph / 2); ctx.rotate(-Math.PI / 2); ctx.fillText("δ(r) = R₀ − R̄(r)", 0, 0); ctx.restore();
    ctx.font = "10px 'IBM Plex Mono',monospace"; ctx.fillStyle = "#4a5a78"; ctx.textAlign = "center";
    for (let r = 0; r <= mR; r += 10) ctx.fillText(r + "", pad.l + (r / mR) * pw, pad.t + ph + 18);
    ctx.textAlign = "right";
    for (let i = 0; i <= 5; i++) ctx.fillText(((i / 5) * mD).toExponential(2), pad.l - 6, pad.t + ph - (i / 5) * ph + 4);

    // Saturation region highlight
    const xFitL = pad.l + (R_FIT_MIN / mR) * pw;
    ctx.fillStyle = "rgba(255,70,70,0.06)"; ctx.fillRect(pad.l, pad.t, xFitL - pad.l, ph);
    ctx.strokeStyle = "rgba(255,100,100,0.3)"; ctx.setLineDash([3, 3]);
    ctx.beginPath(); ctx.moveTo(xFitL, pad.t); ctx.lineTo(xFitL, pad.t + ph); ctx.stroke(); ctx.setLineDash([]);
    ctx.fillStyle = "rgba(255,120,120,0.4)"; ctx.font = "9px 'IBM Plex Mono',monospace"; ctx.textAlign = "center";
    ctx.fillText("sat. χ²", pad.l + (xFitL - pad.l) / 2, pad.t + ph - 8);

    // Fit region highlight
    const xFitR = pad.l + (R_FIT_MAX / mR) * pw;
    ctx.fillStyle = "rgba(80,255,80,0.03)"; ctx.fillRect(xFitL, pad.t, xFitR - xFitL, ph);

    // Sim curve (cyan)
    ctx.strokeStyle = "#00e5ff"; ctx.lineWidth = 2.5; ctx.beginPath();
    let f = true;
    for (const q of vis) { const x = pad.l + (q.r / mR) * pw, y = pad.t + ph - (q.dm / mD) * ph; if (f) { ctx.moveTo(x, y); f = false; } else ctx.lineTo(x, y); }
    ctx.stroke();

    // Theory fit (orange dashed)
    if (fit && fit.fitted.length > 0) {
      ctx.strokeStyle = "#ff9800"; ctx.lineWidth = 2; ctx.setLineDash([8, 4]); ctx.beginPath(); f = true;
      for (const q of fit.fitted) { const x = pad.l + (q.r / mR) * pw, y = pad.t + ph - (q.dt / mD) * ph; if (f) { ctx.moveTo(x, y); f = false; } else ctx.lineTo(x, y); }
      ctx.stroke(); ctx.setLineDash([]);

      // Extrapolation (faint)
      ctx.strokeStyle = "rgba(255,152,0,0.2)"; ctx.lineWidth = 1; ctx.setLineDash([3, 3]); ctx.beginPath(); f = true;
      for (const q of vis) {
        if (q.r >= R_FIT_MIN && q.r <= R_FIT_MAX) continue;
        const xv = Math.log(fit.rRef / q.r), yp = fit.A * xv + fit.B;
        if (yp < 0 || yp > mD * 2) continue;
        const x = pad.l + (q.r / mR) * pw, y = pad.t + ph - (yp / mD) * ph;
        if (f) { ctx.moveTo(x, y); f = false; } else ctx.lineTo(x, y);
      }
      ctx.stroke(); ctx.setLineDash([]);
    }

    // Legend box
    const lx = pad.l + pw - 295, ly = pad.t + 16;
    ctx.fillStyle = "rgba(8,12,24,0.92)"; ctx.fillRect(lx - 8, ly - 12, 303, 65);
    ctx.strokeStyle = "#1a2540"; ctx.strokeRect(lx - 8, ly - 12, 303, 65);
    ctx.fillStyle = "#00e5ff"; ctx.fillRect(lx, ly, 18, 3);
    ctx.fillStyle = "#a0dce8"; ctx.font = "11px 'IBM Plex Mono',monospace"; ctx.textAlign = "left";
    ctx.fillText("δ(r) simulation drainage lattice", lx + 24, ly + 4);
    ctx.strokeStyle = "#ff9800"; ctx.lineWidth = 2; ctx.setLineDash([6, 3]);
    ctx.beginPath(); ctx.moveTo(lx, ly + 20); ctx.lineTo(lx + 18, ly + 20); ctx.stroke(); ctx.setLineDash([]);
    ctx.fillStyle = "#d0a860";
    ctx.fillText(`A·ln(r_ref/r)+B  [r∈${R_FIT_MIN}..${R_FIT_MAX}]`, lx + 24, ly + 24);
    if (fit) { ctx.fillStyle = "#7a8a9a"; ctx.font = "10px 'IBM Plex Mono',monospace"; ctx.fillText(`A=${fit.A.toExponential(3)}  B=${fit.B.toExponential(3)}`, lx + 24, ly + 42); }

    // Title & R²
    ctx.fillStyle = "#c8d4e8"; ctx.font = "bold 14px 'IBM Plex Mono',monospace"; ctx.textAlign = "center";
    ctx.fillText("Coupe radiale — Profile of deficit δ(r)", W / 2, 28);
    if (fit) {
      ctx.fillStyle = fit.r2 > 0.99 ? "#4caf50" : fit.r2 > 0.95 ? "#ff9800" : "#f44336";
      ctx.font = "bold 15px 'IBM Plex Mono',monospace"; ctx.textAlign = "left";
      ctx.fillText(`R² = ${fit.r2.toFixed(6)}`, pad.l + 10, pad.t + 20);
    }
  }, [profile, fit, tab]);

  // ===== R² SCATTER =====
  useEffect(() => {
    if (tab !== "cmp" || !fit || !fit.fitted.length) return;
    const cv = cvR.current; if (!cv) return;
    const ctx = cv.getContext("2d"); const W = cv.width, H = cv.height;
    const pad = { t: 55, r: 40, b: 60, l: 85 }, pw = W - pad.l - pad.r, ph = H - pad.t - pad.b;
    ctx.fillStyle = "#080c18"; ctx.fillRect(0, 0, W, H);
    const mv = Math.max(...fit.fitted.map(q => q.ds), ...fit.fitted.map(q => q.dt), 1e-10) * 1.08;

    // Grid
    ctx.strokeStyle = "#151e30"; ctx.lineWidth = 0.5;
    for (let i = 1; i <= 4; i++) {
      const y = pad.t + ph - (i / 4) * ph, x = pad.l + (i / 4) * pw;
      ctx.beginPath(); ctx.moveTo(pad.l, y); ctx.lineTo(pad.l + pw, y); ctx.stroke();
      ctx.beginPath(); ctx.moveTo(x, pad.t); ctx.lineTo(x, pad.t + ph); ctx.stroke();
    }
    ctx.strokeStyle = "#2a3a55"; ctx.lineWidth = 1;
    ctx.beginPath(); ctx.moveTo(pad.l, pad.t); ctx.lineTo(pad.l, pad.t + ph); ctx.lineTo(pad.l + pw, pad.t + ph); ctx.stroke();
    // Identity
    ctx.strokeStyle = "rgba(255,255,255,0.1)";
    ctx.beginPath(); ctx.moveTo(pad.l, pad.t + ph); ctx.lineTo(pad.l + pw, pad.t); ctx.stroke();
    // Points
    for (const q of fit.fitted) {
      const x = pad.l + (q.dt / mv) * pw, y = pad.t + ph - (q.ds / mv) * ph;
      ctx.fillStyle = "#00e5ff"; ctx.beginPath(); ctx.arc(x, y, 3.5, 0, Math.PI * 2); ctx.fill();
    }
    // Labels
    ctx.fillStyle = "#7888a8"; ctx.font = "12px 'IBM Plex Mono',monospace"; ctx.textAlign = "center";
    ctx.fillText("δ theoretical = A·ln(r_ref/r) + B", pad.l + pw / 2, H - 12);
    ctx.save(); ctx.translate(20, pad.t + ph / 2); ctx.rotate(-Math.PI / 2); ctx.fillText("δ simulation", 0, 0); ctx.restore();
    ctx.font = "10px 'IBM Plex Mono',monospace"; ctx.fillStyle = "#4a5a78"; ctx.textAlign = "center";
    for (let i = 0; i <= 4; i++) ctx.fillText(((i / 4) * mv).toExponential(1), pad.l + (i / 4) * pw, pad.t + ph + 18);
    ctx.textAlign = "right";
    for (let i = 0; i <= 4; i++) ctx.fillText(((i / 4) * mv).toExponential(1), pad.l - 6, pad.t + ph - (i / 4) * ph + 4);
    // Metrics
    const bx = pad.l + 15, by = pad.t + 15;
    ctx.fillStyle = "rgba(8,12,24,0.92)"; ctx.fillRect(bx, by, 260, 130);
    ctx.strokeStyle = "#1a2540"; ctx.strokeRect(bx, by, 260, 130);
    ctx.textAlign = "left";
    ctx.fillStyle = fit.r2 > 0.99 ? "#4caf50" : fit.r2 > 0.95 ? "#ff9800" : "#f44336";
    ctx.font = "bold 22px 'IBM Plex Mono',monospace";
    ctx.fillText(`R² = ${fit.r2.toFixed(6)}`, bx + 14, by + 32);
    ctx.fillStyle = "#ff9800"; ctx.font = "12px 'IBM Plex Mono',monospace";
    ctx.fillText(`A = ${fit.A.toExponential(5)}`, bx + 14, by + 55);
    ctx.fillText(`B = ${fit.B.toExponential(5)}`, bx + 14, by + 73);
    ctx.fillText(`r_ref = ${fit.rRef}`, bx + 14, by + 91);
    ctx.fillText(`N = ${fit.fitted.length} pts [${R_FIT_MIN}..${R_FIT_MAX}]`, bx + 14, by + 109);
    // Title
    ctx.fillStyle = "#c8d4e8"; ctx.font = "bold 14px 'IBM Plex Mono',monospace"; ctx.textAlign = "center";
    ctx.fillText("δ_sim vs. δ_theory (Newton 2D)", W / 2, 30);
  }, [fit, tab]);

  return (
    <div style={{ fontFamily: "'IBM Plex Mono','Fira Code',monospace", background: "#060a14", color: "#b8c8e0", minHeight: "100vh", padding: "16px 20px" }}>
      <div style={{ borderBottom: "1px solid #1a2540", paddingBottom: 12, marginBottom: 14 }}>
        <h1 style={{ fontSize: 18, fontWeight: 700, color: "#dce4f0", margin: 0 }}>Theory of the Drainage Lattice — Drainage 2D</h1>
        <p style={{ fontSize: 10, color: "#4a5a78", margin: "4px 0 0" }}>
          {N}×{N} · κ={KAPPA} · α={ALPHA} · F_max={F_MAX} · E={E_SOURCE} · Fit [{R_FIT_MIN},{R_FIT_MAX}]
        </p>
      </div>
      <div style={{ display: "flex", gap: 8, marginBottom: 12, flexWrap: "wrap" }}>
        <Btn onClick={() => setRunning(true)} off={running || convg}>{running ? "▶ Computation…" : convg ? "✓ Converged" : "▶ Simuler"}</Btn>
        <Btn onClick={() => setRunning(false)} off={!running}>⏸</Btn>
        <Btn onClick={s500} off={running}>+500</Btn>
        <Btn onClick={() => analyze(gR.current)}>Analyser</Btn>
        <Btn onClick={reset}>↺</Btn>
      </div>
      <div style={{ display: "flex", gap: 0, marginBottom: 12 }}>
        {[["grid", "Carte δ(r)"], ["profile", "Coupe radiale"], ["cmp", "R²"]].map(([k, l]) => (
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
          {tab === "profile" && <canvas ref={cvP} width={760} height={480} style={{ width: "100%", maxWidth: 760, border: "1px solid #1a2540", borderRadius: 3 }} />}
          {tab === "cmp" && <canvas ref={cvR} width={760} height={560} style={{ width: "100%", maxWidth: 760, border: "1px solid #1a2540", borderRadius: 3 }} />}
        </div>
        <div style={{ flex: "0 0 260px", fontSize: 11 }}>
          <Pn t="ÉTAT"><Rw l="Tick" v={tick} /><Rw l="δ center" v={ctrD.toExponential(4)} /><Rw l="Converged" v={convg ? "YES" : "NO"} c={convg ? "#4caf50" : "#ff9800"} /></Pn>
          <Pn t="CONSERVATION">{cons && <><Rw l="E_trame" v={cons.eT.toFixed(4)} /><Rw l="E_init" v={cons.eI.toFixed(4)} /><Rw l="Deficit" v={cons.def.toExponential(4)} /><Rw l="Drained Σ" v={cDr.toExponential(4)} /><Rw l="Buffer Σ" v={cBuf.toExponential(4)} /></>}</Pn>
          <Pn t="FIT LOG δ=A·ln(r/r)+B">
            {fit && <><Rw l="A" v={fit.A.toExponential(4)} /><Rw l="B" v={fit.B.toExponential(4)} /><Rw l="r_ref" v={fit.rRef} /><Rw l="R²" v={fit.r2.toFixed(6)} c={fit.r2 > 0.99 ? "#4caf50" : fit.r2 > 0.95 ? "#ff9800" : "#f44336"} b /><Rw l="Pts" v={fit.fitted.length} /></>}
          </Pn>
          <Pn t="PHYSICS"><div style={{ fontSize: 9, color: "#5a7a98", lineHeight: 1.7, fontStyle: "italic" }}>
            D = κ·E·χ² (sat.)<br />F = min(F_max, α·Δδ₊)<br />Refill j→i si δ_i{">"} δ_j<br />CFL : α {"<"} 1/4 ✓<br />Gauss 2D : δ ∝ ln(R/r)
          </div></Pn>
        </div>
      </div>
      <div style={{ marginTop: 16, padding: 12, background: "#0a0e1c", border: "1px solid #151e30", borderRadius: 3, fontSize: 10, color: "#3a5070", lineHeight: 1.6 }}>
        <span style={{ color: "#5a7aa0", fontWeight: 700 }}>Note</span> — α={ALPHA} {"<"} 1/4 garantit the stability CFL.
        Region red = saturation χ² (regularization ch.17). Fit OLS with offset B one [{R_FIT_MIN},{R_FIT_MAX}].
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

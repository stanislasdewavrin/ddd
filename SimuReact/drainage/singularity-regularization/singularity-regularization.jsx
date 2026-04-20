// ============================================================
// Original author: Stanislas Dewavrin
// Discrete Dynamic Drainage (DDD) — https://github.com/stanislasdewavrin/ddd
// ============================================================

import { useState, useEffect, useRef, useCallback } from "react";

// ============================================================
// DRAINAGE LATTICE — SINGULARITY REGULARIZATION
// ============================================================
//
// SAME PHYSICS : κ=0.015, α=0.15, F_MAX=0.02
// Source unique at the center.
//
// DÉMONSTRATION : the saturation χ² (ch.11/17) prevents the puits
// of drainage of diverger. The profile δ(r) remains FINITE at the center
// there where the Newtonian potential continu diverge en ln(1/r)→∞.
//
// One measure :
// - δ_max : maximum deficit at center (fini)
// - r_reg : radius below which δ detaches of the log
// - χ_center : residual capacity at the center
// - The profile of χ(r) shows the saturation region

const N = 151;
const CENTER = 75;
const R_0 = 1.0;
const R_MIN = 0.005;
const KAPPA = 0.015;
const ALPHA = 0.15;
const F_MAX = 0.02;
const E_SOURCE = 1.0;
const BUFFER_WIDTH = 25;
const BUFFER_RATE = 0.1;
const BATCH = 50;
const CONV_THRESHOLD = 2e-9;
const CONV_MIN_TICKS = 4000;
const R_ANALYSIS = 55;
const R_FIT_MIN = 5;
const R_FIT_MAX = 50;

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

function step(grid) {
  const nn = N * N, ck = CENTER * N + CENTER;
  const brs = BR(); initNB();
  const delta = new Float64Array(nn);
  for (let k = 0; k < nn; k++) delta[k] = R_0 - grid[k];
  const c = chi(grid[ck]);
  const Dc = KAPPA * E_SOURCE * c * c;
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
  const mx = R_ANALYSIS;
  const cnt = new Float64Array(mx + 1), sum = new Float64Array(mx + 1);
  const sumChi = new Float64Array(mx + 1);
  for (let i = 0; i < N; i++)
    for (let j = 0; j < N; j++) {
      const r = Math.sqrt((i - CENTER) ** 2 + (j - CENTER) ** 2);
      const ri = Math.round(r);
      if (ri <= mx) {
        cnt[ri]++;
        sum[ri] += grid[i * N + j];
        sumChi[ri] += chi(grid[i * N + j]);
      }
    }
  const p = [];
  for (let r = 0; r <= mx; r++)
    if (cnt[r] > 0) p.push({
      r,
      dm: R_0 - sum[r] / cnt[r],
      chiMean: sumChi[r] / cnt[r],
      Rmean: sum[r] / cnt[r]
    });
  return p;
}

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
  for (let i = 0; i < n; i++) {
    const yp = A * x[i] + B;
    ssR += (y[i] - yp) ** 2; ssT += (y[i] - ym) ** 2;
  }
  return { A, B, rRef, r2: ssT > 0 ? 1 - ssR / ssT : 0 };
}

// Find r_reg : radius where simulation deviates from log by more than 5%
function findRreg(prof, A, B, rRef) {
  for (let idx = prof.length - 1; idx >= 0; idx--) {
    const p = prof[idx];
    if (p.r < 1 || p.r > R_FIT_MAX) continue;
    const logVal = A * Math.log(rRef / p.r) + B;
    if (logVal <= 0) continue;
    const relErr = Math.abs(p.dm - logVal) / logVal;
    if (relErr > 0.05) return p.r;
  }
  return 0;
}

// ---- REACT ----

export default function App() {
  const [grid, setGrid] = useState(null);
  const [tick, setTick] = useState(0);
  const [running, setRunning] = useState(false);
  const [profile, setProfile] = useState([]);
  const [fit, setFit] = useState(null);
  const [convg, setConvg] = useState(false);
  const [tab, setTab] = useState("full");
  const [rreg, setRreg] = useState(0);

  const cvF = useRef(null), cvZ = useRef(null), cvC = useRef(null);
  const anim = useRef(null);
  const gR = useRef(null), tR = useRef(0), pcR = useRef(R_0);

  const analyze = useCallback((g) => {
    const p = radialProfile(g);
    setProfile(p);
    const f = fitLog(p);
    setFit(f);
    if (f.A > 0) setRreg(findRreg(p, f.A, f.B, f.rRef));
  }, []);

  useEffect(() => {
    const g = initG(); gR.current = g; tR.current = 0; pcR.current = R_0;
    setGrid(g); setTick(0); setConvg(false); analyze(g);
  }, []);

  const doStep = useCallback(() => {
    let g = gR.current; if (!g) return true;
    for (let s = 0; s < BATCH; s++) { const r = step(g); g = r.grid; }
    tR.current += BATCH; gR.current = g;
    setGrid(g); setTick(tR.current);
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
    const g = initG(); gR.current = g; tR.current = 0; pcR.current = R_0;
    setGrid(g); setTick(0); setConvg(false); analyze(g);
  };
  const s500 = () => {
    let g = gR.current;
    for (let s = 0; s < 500; s++) { const r = step(g); g = r.grid; }
    tR.current += 500; gR.current = g;
    setGrid(g); setTick(tR.current); analyze(g);
  };

  const p0 = profile.find(p => p.r === 0);
  const deltaMax = p0 ? p0.dm : 0;
  const chiCenter = p0 ? p0.chiMean : 1;
  const Rcenter = p0 ? p0.Rmean : R_0;

  // ===== FULL PROFILE =====
  useEffect(() => {
    if (tab !== "full" || !profile.length || !fit) return;
    const cv = cvF.current; if (!cv) return;
    const ctx = cv.getContext("2d"); const W = cv.width, H = cv.height;
    const P = { t: 55, r: 40, b: 60, l: 85 }, pw = W - P.l - P.r, ph = H - P.t - P.b;
    ctx.fillStyle = "#080c18"; ctx.fillRect(0, 0, W, H);
    const mR = R_ANALYSIS;
    const vis = profile.filter(q => q.r <= mR);
    // Max for Y : include Newton divergence for visual impact
    const newtonAt1 = fit.A > 0 ? fit.A * Math.log(fit.rRef / 1) + fit.B : 0;
    const mD = Math.max(Math.max(...vis.map(q => q.dm)), newtonAt1 * 0.7, 1e-10);

    // Grid
    ctx.strokeStyle = "#151e30"; ctx.lineWidth = 0.5;
    for (let i = 1; i <= 5; i++) { const y = P.t + ph - (i / 5) * ph; ctx.beginPath(); ctx.moveTo(P.l, y); ctx.lineTo(P.l + pw, y); ctx.stroke(); }
    for (let r = 5; r <= mR; r += 5) { const x = P.l + (r / mR) * pw; ctx.beginPath(); ctx.moveTo(x, P.t); ctx.lineTo(x, P.t + ph); ctx.stroke(); }
    ctx.strokeStyle = "#2a3a55"; ctx.lineWidth = 1;
    ctx.beginPath(); ctx.moveTo(P.l, P.t); ctx.lineTo(P.l, P.t + ph); ctx.lineTo(P.l + pw, P.t + ph); ctx.stroke();
    // Labels
    ctx.fillStyle = "#7888a8"; ctx.font = "12px 'IBM Plex Mono',monospace"; ctx.textAlign = "center";
    ctx.fillText("r (nodes)", P.l + pw / 2, H - 12);
    ctx.save(); ctx.translate(20, P.t + ph / 2); ctx.rotate(-Math.PI / 2); ctx.fillText("δ(r)", 0, 0); ctx.restore();
    ctx.font = "10px 'IBM Plex Mono',monospace"; ctx.fillStyle = "#4a5a78"; ctx.textAlign = "center";
    for (let r = 0; r <= mR; r += 10) ctx.fillText(r + "", P.l + (r / mR) * pw, P.t + ph + 18);
    ctx.textAlign = "right";
    for (let i = 0; i <= 5; i++) ctx.fillText(((i / 5) * mD).toExponential(2), P.l - 6, P.t + ph - (i / 5) * ph + 4);

    // Newton continuous (DIVERGES at r→0)
    if (fit.A > 0) {
      ctx.strokeStyle = "#f44336"; ctx.lineWidth = 1.5; ctx.setLineDash([4, 3]); ctx.beginPath();
      let f = true;
      for (let r = 0.5; r <= mR; r += 0.5) {
        const val = fit.A * Math.log(fit.rRef / r) + fit.B;
        if (val > mD * 1.2 || val < 0) { f = true; continue; }
        const x = P.l + (r / mR) * pw, y = P.t + ph - (val / mD) * ph;
        if (f) { ctx.moveTo(x, y); f = false; } else ctx.lineTo(x, y);
      }
      ctx.stroke(); ctx.setLineDash([]);
    }

    // r_reg region
    if (rreg > 0) {
      const xReg = P.l + (rreg / mR) * pw;
      ctx.fillStyle = "rgba(255,160,0,0.06)";
      ctx.fillRect(P.l, P.t, xReg - P.l, ph);
      ctx.strokeStyle = "rgba(255,160,0,0.4)"; ctx.lineWidth = 1; ctx.setLineDash([4, 3]);
      ctx.beginPath(); ctx.moveTo(xReg, P.t); ctx.lineTo(xReg, P.t + ph); ctx.stroke(); ctx.setLineDash([]);
      ctx.fillStyle = "rgba(255,180,60,0.6)"; ctx.font = "10px 'IBM Plex Mono',monospace"; ctx.textAlign = "center";
      ctx.fillText(`r_reg ≈ ${rreg}`, (P.l + xReg) / 2, P.t + 16);
    }

    // Simulation curve (FINITE everywhere)
    ctx.strokeStyle = "#00e5ff"; ctx.lineWidth = 2.5; ctx.beginPath();
    let f2 = true;
    for (const q of vis) {
      const x = P.l + (q.r / mR) * pw, y = P.t + ph - (q.dm / mD) * ph;
      if (f2) { ctx.moveTo(x, y); f2 = false; } else ctx.lineTo(x, y);
    }
    ctx.stroke();

    // δ_max annotation
    if (deltaMax > 0) {
      const yMax = P.t + ph - (deltaMax / mD) * ph;
      ctx.strokeStyle = "rgba(0,229,255,0.3)"; ctx.setLineDash([2, 2]);
      ctx.beginPath(); ctx.moveTo(P.l, yMax); ctx.lineTo(P.l + 40, yMax); ctx.stroke(); ctx.setLineDash([]);
      ctx.fillStyle = "#00e5ff"; ctx.font = "10px 'IBM Plex Mono',monospace"; ctx.textAlign = "left";
      ctx.fillText(`δ_max = ${deltaMax.toExponential(3)}`, P.l + 44, yMax + 4);
    }

    // Legend
    const lx = P.l + pw - 270, ly = P.t + 55;
    ctx.fillStyle = "rgba(8,12,24,0.92)"; ctx.fillRect(lx - 8, ly - 12, 278, 68);
    ctx.strokeStyle = "#1a2540"; ctx.strokeRect(lx - 8, ly - 12, 278, 68);
    ctx.fillStyle = "#00e5ff"; ctx.fillRect(lx, ly, 18, 3);
    ctx.fillStyle = "#a0dce8"; ctx.font = "11px 'IBM Plex Mono',monospace"; ctx.textAlign = "left";
    ctx.fillText("δ(r) drainage lattice (fini)", lx + 24, ly + 4);
    ctx.strokeStyle = "#f44336"; ctx.lineWidth = 1.5; ctx.setLineDash([4, 3]);
    ctx.beginPath(); ctx.moveTo(lx, ly + 20); ctx.lineTo(lx + 18, ly + 20); ctx.stroke(); ctx.setLineDash([]);
    ctx.fillStyle = "#f08080";
    ctx.fillText("Newton continu (diverge en r→0)", lx + 24, ly + 24);
    ctx.fillStyle = "rgba(255,180,60,0.7)"; ctx.fillRect(lx, ly + 35, 18, 10);
    ctx.fillStyle = "#d0a860";
    ctx.fillText("Region of regularization r < r_reg", lx + 24, ly + 44);

    // Title
    ctx.fillStyle = "#c8d4e8"; ctx.font = "bold 14px 'IBM Plex Mono',monospace"; ctx.textAlign = "center";
    ctx.fillText("Regularization of the singularity — δ(r) fini vs Newton ∞", W / 2, 28);
    if (fit) {
      ctx.fillStyle = "#4caf50"; ctx.font = "bold 13px 'IBM Plex Mono',monospace"; ctx.textAlign = "left";
      ctx.fillText(`R² = ${fit.r2.toFixed(6)} (region log r>${R_FIT_MIN})`, P.l + 10, P.t + 20);
    }
  }, [profile, fit, tab, rreg, deltaMax]);

  // ===== ZOOM CENTER =====
  useEffect(() => {
    if (tab !== "zoom" || !profile.length || !fit) return;
    const cv = cvZ.current; if (!cv) return;
    const ctx = cv.getContext("2d"); const W = cv.width, H = cv.height;
    const P = { t: 55, r: 40, b: 60, l: 85 }, pw = W - P.l - P.r, ph = H - P.t - P.b;
    ctx.fillStyle = "#080c18"; ctx.fillRect(0, 0, W, H);

    const ZOOM_R = 15; // zoom to r ∈ [0, 15]
    const vis = profile.filter(q => q.r <= ZOOM_R);
    const newtonMax = fit.A > 0 ? fit.A * Math.log(fit.rRef / 0.5) + fit.B : 1;
    const mD = Math.max(Math.max(...vis.map(q => q.dm)) * 1.15, newtonMax * 0.5);

    // Grid
    ctx.strokeStyle = "#151e30"; ctx.lineWidth = 0.5;
    for (let i = 1; i <= 5; i++) { const y = P.t + ph - (i / 5) * ph; ctx.beginPath(); ctx.moveTo(P.l, y); ctx.lineTo(P.l + pw, y); ctx.stroke(); }
    for (let r = 0; r <= ZOOM_R; r += 2) { const x = P.l + (r / ZOOM_R) * pw; ctx.beginPath(); ctx.moveTo(x, P.t); ctx.lineTo(x, P.t + ph); ctx.stroke(); }
    ctx.strokeStyle = "#2a3a55"; ctx.lineWidth = 1;
    ctx.beginPath(); ctx.moveTo(P.l, P.t); ctx.lineTo(P.l, P.t + ph); ctx.lineTo(P.l + pw, P.t + ph); ctx.stroke();
    ctx.fillStyle = "#7888a8"; ctx.font = "12px 'IBM Plex Mono',monospace"; ctx.textAlign = "center";
    ctx.fillText("r (nodes) — zoom center", P.l + pw / 2, H - 12);
    ctx.save(); ctx.translate(20, P.t + ph / 2); ctx.rotate(-Math.PI / 2); ctx.fillText("δ(r)", 0, 0); ctx.restore();
    ctx.font = "10px 'IBM Plex Mono',monospace"; ctx.fillStyle = "#4a5a78"; ctx.textAlign = "center";
    for (let r = 0; r <= ZOOM_R; r += 2) ctx.fillText(r + "", P.l + (r / ZOOM_R) * pw, P.t + ph + 18);
    ctx.textAlign = "right";
    for (let i = 0; i <= 5; i++) ctx.fillText(((i / 5) * mD).toExponential(2), P.l - 6, P.t + ph - (i / 5) * ph + 4);

    // Newton (diverges, goes off chart)
    if (fit.A > 0) {
      ctx.strokeStyle = "#f44336"; ctx.lineWidth = 1.5; ctx.setLineDash([4, 3]); ctx.beginPath();
      let f = true;
      for (let r = 0.3; r <= ZOOM_R; r += 0.2) {
        const val = fit.A * Math.log(fit.rRef / r) + fit.B;
        const y = P.t + ph - (val / mD) * ph;
        if (y < P.t - 5) { f = true; continue; }
        const x = P.l + (r / ZOOM_R) * pw;
        if (f) { ctx.moveTo(x, Math.max(P.t, y)); f = false; } else ctx.lineTo(x, y);
      }
      ctx.stroke(); ctx.setLineDash([]);

      // Arrow showing divergence
      ctx.fillStyle = "#f44336"; ctx.font = "bold 12px 'IBM Plex Mono',monospace"; ctx.textAlign = "left";
      ctx.fillText("→ ∞", P.l + 15, P.t + 16);
    }

    // r_reg marker
    if (rreg > 0 && rreg <= ZOOM_R) {
      const xReg = P.l + (rreg / ZOOM_R) * pw;
      ctx.fillStyle = "rgba(255,160,0,0.08)";
      ctx.fillRect(P.l, P.t, xReg - P.l, ph);
      ctx.strokeStyle = "rgba(255,160,0,0.5)"; ctx.lineWidth = 1.5; ctx.setLineDash([4, 3]);
      ctx.beginPath(); ctx.moveTo(xReg, P.t); ctx.lineTo(xReg, P.t + ph); ctx.stroke(); ctx.setLineDash([]);
      ctx.fillStyle = "#ffb040"; ctx.font = "bold 11px 'IBM Plex Mono',monospace"; ctx.textAlign = "center";
      ctx.fillText(`r_reg ≈ ${rreg}`, xReg, P.t + ph - 10);
    }

    // Simulation (FLAT at center — regularized)
    ctx.strokeStyle = "#00e5ff"; ctx.lineWidth = 3; ctx.beginPath();
    let f2 = true;
    for (const q of vis) {
      const x = P.l + (q.r / ZOOM_R) * pw, y = P.t + ph - (q.dm / mD) * ph;
      if (f2) { ctx.moveTo(x, y); f2 = false; } else ctx.lineTo(x, y);
    }
    ctx.stroke();

    // δ_max point
    if (deltaMax > 0) {
      const yM = P.t + ph - (deltaMax / mD) * ph;
      ctx.fillStyle = "#00e5ff";
      ctx.beginPath(); ctx.arc(P.l, yM, 5, 0, Math.PI * 2); ctx.fill();
      ctx.fillStyle = "#00e5ff"; ctx.font = "bold 11px 'IBM Plex Mono',monospace"; ctx.textAlign = "left";
      ctx.fillText(`δ_max = ${deltaMax.toExponential(3)}`, P.l + 12, yM - 8);
      ctx.fillStyle = "#7888a8"; ctx.font = "10px 'IBM Plex Mono',monospace";
      ctx.fillText(`(R_center = ${Rcenter.toExponential(3)}, χ = ${chiCenter.toFixed(4)})`, P.l + 12, yM + 8);
    }

    // Legend
    const lx = P.l + pw - 290, ly = P.t + 55;
    ctx.fillStyle = "rgba(8,12,24,0.92)"; ctx.fillRect(lx - 8, ly - 12, 298, 52);
    ctx.strokeStyle = "#1a2540"; ctx.strokeRect(lx - 8, ly - 12, 298, 52);
    ctx.fillStyle = "#00e5ff"; ctx.fillRect(lx, ly, 18, 3);
    ctx.fillStyle = "#a0dce8"; ctx.font = "11px 'IBM Plex Mono',monospace"; ctx.textAlign = "left";
    ctx.fillText("Lattice discrete (regularized)", lx + 24, ly + 4);
    ctx.strokeStyle = "#f44336"; ctx.lineWidth = 1.5; ctx.setLineDash([4, 3]);
    ctx.beginPath(); ctx.moveTo(lx, ly + 20); ctx.lineTo(lx + 18, ly + 20); ctx.stroke(); ctx.setLineDash([]);
    ctx.fillStyle = "#f08080";
    ctx.fillText("Newton continu (singular)", lx + 24, ly + 24);

    ctx.fillStyle = "#c8d4e8"; ctx.font = "bold 14px 'IBM Plex Mono',monospace"; ctx.textAlign = "center";
    ctx.fillText("Zoom central — Singularity resolved", W / 2, 28);
  }, [profile, fit, tab, rreg, deltaMax, chiCenter, Rcenter]);

  // ===== CHI PROFILE =====
  useEffect(() => {
    if (tab !== "chi" || !profile.length) return;
    const cv = cvC.current; if (!cv) return;
    const ctx = cv.getContext("2d"); const W = cv.width, H = cv.height;
    const P = { t: 55, r: 40, b: 60, l: 85 }, pw = W - P.l - P.r, ph = H - P.t - P.b;
    ctx.fillStyle = "#080c18"; ctx.fillRect(0, 0, W, H);

    const mR = 30;
    const vis = profile.filter(q => q.r <= mR);

    // Grid
    ctx.strokeStyle = "#151e30"; ctx.lineWidth = 0.5;
    for (let i = 1; i <= 5; i++) { const y = P.t + ph - (i / 5) * ph; ctx.beginPath(); ctx.moveTo(P.l, y); ctx.lineTo(P.l + pw, y); ctx.stroke(); }
    for (let r = 5; r <= mR; r += 5) { const x = P.l + (r / mR) * pw; ctx.beginPath(); ctx.moveTo(x, P.t); ctx.lineTo(x, P.t + ph); ctx.stroke(); }
    ctx.strokeStyle = "#2a3a55"; ctx.lineWidth = 1;
    ctx.beginPath(); ctx.moveTo(P.l, P.t); ctx.lineTo(P.l, P.t + ph); ctx.lineTo(P.l + pw, P.t + ph); ctx.stroke();
    ctx.fillStyle = "#7888a8"; ctx.font = "12px 'IBM Plex Mono',monospace"; ctx.textAlign = "center";
    ctx.fillText("r (nodes)", P.l + pw / 2, H - 12);
    ctx.save(); ctx.translate(20, P.t + ph / 2); ctx.rotate(-Math.PI / 2); ctx.fillText("χ(r) = (R−R_min)/(R₀−R_min)", 0, 0); ctx.restore();
    ctx.font = "10px 'IBM Plex Mono',monospace"; ctx.fillStyle = "#4a5a78"; ctx.textAlign = "center";
    for (let r = 0; r <= mR; r += 5) ctx.fillText(r + "", P.l + (r / mR) * pw, P.t + ph + 18);
    ctx.textAlign = "right";
    for (let i = 0; i <= 5; i++) ctx.fillText((i / 5).toFixed(2), P.l - 6, P.t + ph - (i / 5) * ph + 4);

    // χ = 1 line
    ctx.strokeStyle = "rgba(100,255,100,0.2)"; ctx.setLineDash([3, 3]);
    const y1 = P.t + ph - ph;
    ctx.beginPath(); ctx.moveTo(P.l, y1); ctx.lineTo(P.l + pw, y1); ctx.stroke(); ctx.setLineDash([]);
    ctx.fillStyle = "rgba(100,255,100,0.4)"; ctx.font = "10px 'IBM Plex Mono',monospace"; ctx.textAlign = "left";
    ctx.fillText("χ=1 (intact)", P.l + pw - 100, y1 + 14);

    // χ = 0 line
    ctx.strokeStyle = "rgba(255,80,80,0.2)"; ctx.setLineDash([3, 3]);
    ctx.beginPath(); ctx.moveTo(P.l, P.t + ph); ctx.lineTo(P.l + pw, P.t + ph); ctx.stroke(); ctx.setLineDash([]);
    ctx.fillStyle = "rgba(255,80,80,0.4)";
    ctx.fillText("χ=0 (saturated)", P.l + pw - 100, P.t + ph - 6);

    // Saturation region
    if (rreg > 0 && rreg <= mR) {
      const xReg = P.l + (rreg / mR) * pw;
      ctx.fillStyle = "rgba(255,100,50,0.06)";
      ctx.fillRect(P.l, P.t, xReg - P.l, ph);
    }

    // χ(r) curve
    ctx.strokeStyle = "#ff9800"; ctx.lineWidth = 2.5; ctx.beginPath();
    let f = true;
    for (const q of vis) {
      const x = P.l + (q.r / mR) * pw, y = P.t + ph - q.chiMean * ph;
      if (f) { ctx.moveTo(x, y); f = false; } else ctx.lineTo(x, y);
    }
    ctx.stroke();

    // χ_center annotation
    if (chiCenter < 1) {
      const yC = P.t + ph - chiCenter * ph;
      ctx.fillStyle = "#ff9800";
      ctx.beginPath(); ctx.arc(P.l, yC, 5, 0, Math.PI * 2); ctx.fill();
      ctx.fillStyle = "#ff9800"; ctx.font = "bold 11px 'IBM Plex Mono',monospace"; ctx.textAlign = "left";
      ctx.fillText(`χ_center = ${chiCenter.toFixed(4)}`, P.l + 12, yC - 8);
      ctx.fillStyle = "#7888a8"; ctx.font = "10px 'IBM Plex Mono',monospace";
      ctx.fillText(`Drainage effectif : D ∝ χ² = ${(chiCenter * chiCenter).toFixed(4)}`, P.l + 12, yC + 8);
    }

    ctx.fillStyle = "#c8d4e8"; ctx.font = "bold 14px 'IBM Plex Mono',monospace"; ctx.textAlign = "center";
    ctx.fillText("Profile χ(r) — Mechanism of regularization", W / 2, 28);

    ctx.fillStyle = "#7888a8"; ctx.font = "11px 'IBM Plex Mono',monospace"; ctx.textAlign = "center";
    ctx.fillText("χ small → drainage slows → deficit does not fewt not diverger", W / 2, P.t + 20);
  }, [profile, tab, rreg, chiCenter]);

  return (
    <div style={{ fontFamily: "'IBM Plex Mono','Fira Code',monospace", background: "#060a14", color: "#b8c8e0", minHeight: "100vh", padding: "16px 20px" }}>
      <div style={{ borderBottom: "1px solid #1a2540", paddingBottom: 12, marginBottom: 14 }}>
        <h1 style={{ fontSize: 18, fontWeight: 700, color: "#dce4f0", margin: 0 }}>Drainage Lattice — Regularization of the singularity</h1>
        <p style={{ fontSize: 10, color: "#4a5a78", margin: "4px 0 0" }}>
          {N}×{N} · κ={KAPPA} · α={ALPHA} · F_max={F_MAX} · R_min={R_MIN} · Chapitre 17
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
        {[["full", "Profile complet"], ["zoom", "Zoom center"], ["chi", "Profile χ(r)"]].map(([k, l]) => (
          <button key={k} onClick={() => setTab(k)} style={{
            padding: "7px 16px", background: tab === k ? "#141e34" : "transparent",
            color: tab === k ? "#00e5ff" : "#4a5a78", border: "1px solid #1a2540",
            borderBottom: tab === k ? "2px solid #00e5ff" : "1px solid #1a2540",
            cursor: "pointer", fontSize: 12, fontFamily: "inherit"
          }}>{l}</button>
        ))}
      </div>
      <div style={{ display: "flex", gap: 16, flexWrap: "wrap", alignItems: "flex-start" }}>
        <div style={{ flex: "1 1 480px", minWidth: 320, maxWidth: 680 }}>
          {tab === "full" && <canvas ref={cvF} width={760} height={480} style={{ width: "100%", maxWidth: 760, border: "1px solid #1a2540", borderRadius: 3 }} />}
          {tab === "zoom" && <canvas ref={cvZ} width={760} height={480} style={{ width: "100%", maxWidth: 760, border: "1px solid #1a2540", borderRadius: 3 }} />}
          {tab === "chi" && <canvas ref={cvC} width={760} height={480} style={{ width: "100%", maxWidth: 760, border: "1px solid #1a2540", borderRadius: 3 }} />}
        </div>
        <div style={{ flex: "0 0 260px", fontSize: 11 }}>
          <Pn t="ÉTAT"><Rw l="Tick" v={tick} /><Rw l="Converged" v={convg ? "YES" : "NO"} c={convg ? "#4caf50" : "#ff9800"} /></Pn>
          <Pn t="SINGULARITY RÉSOLUE">
            <Rw l="δ_max (center)" v={deltaMax.toExponential(4)} c="#00e5ff" b />
            <Rw l="Newton predicts" v="∞ (diverge)" c="#f44336" b />
            <Rw l="R_center" v={Rcenter.toExponential(4)} />
            <Rw l="χ_center" v={chiCenter.toFixed(4)} c="#ff9800" />
            <Rw l="χ²_center" v={(chiCenter * chiCenter).toFixed(4)} c="#ff9800" />
            <Rw l="r_reg" v={rreg > 0 ? `≈ ${rreg} nodes` : "—"} c="#ffb040" />
          </Pn>
          <Pn t="MÉCANISME (CH.17)">
            <div style={{ fontSize: 9, color: "#5a7a98", lineHeight: 1.8 }}>
              <span style={{ color: "#ff9800" }}>1.</span> The source drains : D = κ·E·χ²<br />
              <span style={{ color: "#ff9800" }}>2.</span> R decreases → χ decreases<br />
              <span style={{ color: "#ff9800" }}>3.</span> χ small → D decreases (χ²)<br />
              <span style={{ color: "#ff9800" }}>4.</span> The drainage <em>s'auto-limite</em><br />
              <span style={{ color: "#ff9800" }}>5.</span> The deficit s'spreads aux neighbors<br />
              <span style={{ color: "#ff9800" }}>6.</span> Not of puits infinity possible<br />
              <br />
              <span style={{ color: "#4caf50" }}>→ Singularity resolved without ingredient additional</span>
            </div>
          </Pn>
          <Pn t="FIT LOG (ZONE r > r_reg)">
            {fit && <>
              <Rw l="A" v={fit.A.toExponential(4)} />
              <Rw l="B" v={fit.B.toExponential(4)} />
              <Rw l="R²" v={fit.r2.toFixed(6)} c={fit.r2 > 0.99 ? "#4caf50" : "#ff9800"} b />
            </>}
          </Pn>
        </div>
      </div>
      <div style={{ marginTop: 16, padding: 12, background: "#0a0e1c", border: "1px solid #151e30", borderRadius: 3, fontSize: 10, color: "#3a5070", lineHeight: 1.7 }}>
        <span style={{ color: "#5a7aa0", fontWeight: 700 }}>Chapitre 17 — Regularization naturelle</span> —
        In the potentiels continus purs, the center diverge. In the lattice, the saturation χ² prevents this creusement infinity.
        When R apclose R_min, the drainage slows fortement (D ∝ χ²), and the deficit must s'spread toward the neighbors.
        It appears ainsi a region centrale regular, without singularity physique. The radius r_reg marque the transition
        between the regime logarithmique (newtonien) and the regime regularized (plateau). This mechanism is intrinsic
        to the theory — it does not requires none cutoff ad hoc, none physique additional.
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

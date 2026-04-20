// ============================================================
// Original author: Stanislas Dewavrin
// Discrete Dynamic Drainage (DDD) — https://github.com/stanislasdewavrin/ddd
// ============================================================

import { useState, useEffect, useRef, useCallback } from "react";

// ============================================================
// DRAINAGE LATTICE — SUPERPOSITION OF TWO MASSES
// ============================================================
//
// SAME LOCAL PHYSICS thau simulation 1-source validated (R²=0.999)
// Parameters IDENTICAL : κ=0.015, α=0.15, F_MAX=0.02
//
// TEST : two sources of drainage one the grid.
// PREDICTION (ch.14) : the resulting field = superposition of the
// two potentiels individuels, without computation global.
//
// THEORY : δ_th(x,y) = A·[ln(r_ref/r₁) + ln(r_ref/r₂)] + B
// where r₁,r₂ = distances aux two sources.
//
// The R² measure si the superposition newtonienne emerges
// of the seules rules locales of drainage + flux.

const N = 151;
const R_0 = 1.0;
const R_MIN = 0.005;
const KAPPA = 0.015;
const ALPHA = 0.15;
const F_MAX = 0.02;
const E_SOURCE = 1.0;
const BUFFER_WIDTH = 25;
const BUFFER_RATE = 0.1;
const CONV_THRESHOLD = 2e-9;
const CONV_MIN_TICKS = 5000;
const BATCH = 50;

// Two sources symmetric with respect to the center
const SRC1 = { i: 75, j: 50 };  // mass 1 (left)
const SRC2 = { i: 75, j: 100 }; // mass 2 (right)
const SRC1K = SRC1.i * N + SRC1.j;
const SRC2K = SRC2.i * N + SRC2.j;

// Analyse : coupe the long of the axe y=75 (between the 2 sources)
const CUT_ROW = 75;
const FIT_MARGIN = 8; // exclure FIT_MARGIN nodes around each source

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

// SAME step function — only the drainage changes (2 sources)
function step(grid) {
  const nn = N * N;
  const brs = BR(); initNB();
  const delta = new Float64Array(nn);
  for (let k = 0; k < nn; k++) delta[k] = R_0 - grid[k];

  // Drainage saturable aux TWO sources
  const c1 = chi(grid[SRC1K]);
  const D1 = KAPPA * E_SOURCE * c1 * c1;
  const c2 = chi(grid[SRC2K]);
  const D2 = KAPPA * E_SOURCE * c2 * c2;

  // Flux locaux — IDENTICAL to the simulation 1-source
  const fn = new Float64Array(nn);
  for (let k = 0; k < nn; k++) {
    const dk = delta[k], cnt = _nbCnt[k], base = k * 4;
    for (let n = 0; n < cnt; n++) {
      const nk = _nbIdx[base + n];
      const diff = dk - delta[nk];
      if (diff > 0) {
        const f = diff * ALPHA;
        const ff = f < F_MAX ? f : F_MAX;
        fn[k] += ff;
        fn[nk] -= ff;
      }
    }
  }

  const ng = new Float64Array(nn);
  for (let k = 0; k < nn; k++) ng[k] = grid[k] + fn[k];
  ng[SRC1K] -= D1;
  ng[SRC2K] -= D2;

  let bi = 0;
  for (let k = 0; k < nn; k++) {
    const r = brs[k];
    if (r > 0) { const c2b = r * (R_0 - ng[k]); ng[k] += c2b; bi += c2b; }
  }
  for (let k = 0; k < nn; k++) {
    if (ng[k] < R_MIN) ng[k] = R_MIN;
    else if (ng[k] > R_0) ng[k] = R_0;
  }
  return { grid: ng, D1, D2, bi };
}

// ---- ANALYSIS ----

// Coupe the long of the line CUT_ROW
function cutProfile(grid) {
  const pts = [];
  for (let j = BUFFER_WIDTH + 2; j < N - BUFFER_WIDTH - 2; j++) {
    pts.push({ j, dm: R_0 - grid[CUT_ROW * N + j] });
  }
  return pts;
}

// Theory superposed : δ_th = A·[ln(rRef/r1) + ln(rRef/r2)] + B
// OLS one the parameters A and B
function fitSuperposed(grid) {
  const pts = [];
  const rRef = 55;
  // Échantillonner every the grid hors buffer and hors voisinage immediate of the sources
  for (let i = BUFFER_WIDTH + 3; i < N - BUFFER_WIDTH - 3; i++)
    for (let j = BUFFER_WIDTH + 3; j < N - BUFFER_WIDTH - 3; j++) {
      const r1 = Math.sqrt((i - SRC1.i) ** 2 + (j - SRC1.j) ** 2);
      const r2 = Math.sqrt((i - SRC2.i) ** 2 + (j - SRC2.j) ** 2);
      if (r1 < FIT_MARGIN || r2 < FIT_MARGIN) continue; // exclure saturation
      if (r1 > rRef && r2 > rRef) continue; // too much far of the two
      const dm = R_0 - grid[i * N + j];
      if (dm < 1e-14) continue;
      const x = Math.log(rRef / r1) + Math.log(rRef / r2);
      pts.push({ i, j, dm, x, r1, r2 });
    }

  if (pts.length < 10) return { A: 0, B: 0, r2: 0, fitted: [], rRef };

  const n = pts.length;
  const xv = pts.map(p => p.x);
  const yv = pts.map(p => p.dm);
  let sx = 0, sy = 0, sxx = 0, sxy = 0;
  for (let i = 0; i < n; i++) { sx += xv[i]; sy += yv[i]; sxx += xv[i] * xv[i]; sxy += xv[i] * yv[i]; }
  const det = n * sxx - sx * sx;
  const A = det !== 0 ? (n * sxy - sx * sy) / det : 0;
  const B = det !== 0 ? (sxx * sy - sx * sxy) / det : 0;
  const ym = sy / n;
  let ssR = 0, ssT = 0;
  const fitted = [];
  for (let i = 0; i < n; i++) {
    const yp = A * xv[i] + B;
    ssR += (yv[i] - yp) ** 2; ssT += (yv[i] - ym) ** 2;
    fitted.push({ ds: yv[i], dt: yp });
  }
  return { A, B, r2: ssT > 0 ? 1 - ssR / ssT : 0, fitted, rRef, nPts: n };
}

// Theory for the coupe
function cutTheory(A, B, rRef) {
  const pts = [];
  for (let j = BUFFER_WIDTH + 2; j < N - BUFFER_WIDTH - 2; j++) {
    const r1 = Math.abs(j - SRC1.j);
    const r2 = Math.abs(j - SRC2.j);
    if (r1 < 1) continue;
    if (r2 < 1) continue;
    const val = A * (Math.log(rRef / r1) + Math.log(rRef / r2)) + B;
    pts.push({ j, dt: Math.max(0, val) });
  }
  return pts;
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
  const [cut, setCut] = useState([]);
  const [fit, setFit] = useState(null);
  const [cons, setCons] = useState(null);
  const [convg, setConvg] = useState(false);
  const [tab, setTab] = useState("grid");
  const [cBuf, setCBuf] = useState(0);

  const cvG = useRef(null), cvP = useRef(null), cvR = useRef(null);
  const anim = useRef(null);
  const gR = useRef(null), tR = useRef(0);
  const cbR = useRef(0), pcR = useRef(R_0);

  const analyze = useCallback((g) => {
    setCut(cutProfile(g));
    setFit(fitSuperposed(g));
    setCons(consv(g));
  }, []);

  useEffect(() => {
    const g = initG(); gR.current = g; tR.current = 0; cbR.current = 0; pcR.current = R_0;
    setGrid(g); setTick(0); setCBuf(0); setConvg(false); analyze(g);
  }, []);

  const doStep = useCallback(() => {
    let g = gR.current; if (!g) return true;
    for (let s = 0; s < BATCH; s++) {
      const r = step(g); g = r.grid; cbR.current += r.bi;
    }
    tR.current += BATCH; gR.current = g;
    setGrid(g); setTick(tR.current); setCBuf(cbR.current);
    const cR = g[SRC1K];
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
    const g = initG(); gR.current = g; tR.current = 0; cbR.current = 0; pcR.current = R_0;
    setGrid(g); setTick(0); setCBuf(0); setConvg(false); analyze(g);
  };

  const s500 = () => {
    let g = gR.current;
    for (let s = 0; s < 500; s++) { const r = step(g); g = r.grid; cbR.current += r.bi; }
    tR.current += 500; gR.current = g;
    setGrid(g); setTick(tR.current); setCBuf(cbR.current); analyze(g);
  };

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
    // Source markers
    const drawSrc = (si, sj, label) => {
      const cx = sj * cw + cw / 2, cy = si * ch + ch / 2;
      ctx.strokeStyle = "#ff4444"; ctx.lineWidth = 2;
      ctx.beginPath(); ctx.arc(cx, cy, 6, 0, Math.PI * 2); ctx.stroke();
      ctx.fillStyle = "#ff4444"; ctx.beginPath(); ctx.arc(cx, cy, 2.5, 0, Math.PI * 2); ctx.fill();
      ctx.fillStyle = "#ff8888"; ctx.font = "bold 11px monospace"; ctx.textAlign = "center";
      ctx.fillText(label, cx, cy - 12);
    };
    drawSrc(SRC1.i, SRC1.j, "M₁");
    drawSrc(SRC2.i, SRC2.j, "M₂");
    // Cut line
    ctx.strokeStyle = "rgba(255,255,100,0.35)"; ctx.lineWidth = 1; ctx.setLineDash([4, 4]);
    const cy = CUT_ROW * ch + ch / 2;
    ctx.beginPath(); ctx.moveTo(0, cy); ctx.lineTo(W, cy); ctx.stroke(); ctx.setLineDash([]);
    // Buffer
    ctx.strokeStyle = "rgba(255,100,100,0.2)"; ctx.setLineDash([4, 4]);
    const bp = BUFFER_WIDTH * cw;
    ctx.strokeRect(bp, bp, W - 2 * bp, H - 2 * bp); ctx.setLineDash([]);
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

  // ===== CROSS-SECTION =====
  useEffect(() => {
    if (tab !== "cut" || !cut.length) return;
    const cv = cvP.current; if (!cv) return;
    const ctx = cv.getContext("2d"); const W = cv.width, H = cv.height;
    const P = { t: 55, r: 40, b: 60, l: 85 }, pw = W - P.l - P.r, ph = H - P.t - P.b;
    ctx.fillStyle = "#080c18"; ctx.fillRect(0, 0, W, H);

    const jMin = cut[0].j, jMax = cut[cut.length - 1].j;
    const mD = Math.max(...cut.map(q => q.dm), 1e-10);

    // Grid
    ctx.strokeStyle = "#151e30"; ctx.lineWidth = 0.5;
    for (let i = 1; i <= 5; i++) { const y = P.t + ph - (i / 5) * ph; ctx.beginPath(); ctx.moveTo(P.l, y); ctx.lineTo(P.l + pw, y); ctx.stroke(); }
    for (let j = jMin; j <= jMax; j += 10) { const x = P.l + ((j - jMin) / (jMax - jMin)) * pw; ctx.beginPath(); ctx.moveTo(x, P.t); ctx.lineTo(x, P.t + ph); ctx.stroke(); }
    ctx.strokeStyle = "#2a3a55"; ctx.lineWidth = 1;
    ctx.beginPath(); ctx.moveTo(P.l, P.t); ctx.lineTo(P.l, P.t + ph); ctx.lineTo(P.l + pw, P.t + ph); ctx.stroke();

    // Labels
    ctx.fillStyle = "#7888a8"; ctx.font = "12px 'IBM Plex Mono',monospace"; ctx.textAlign = "center";
    ctx.fillText("j (position one l'axe between M₁ and M₂)", P.l + pw / 2, H - 12);
    ctx.save(); ctx.translate(20, P.t + ph / 2); ctx.rotate(-Math.PI / 2); ctx.fillText("δ(j)", 0, 0); ctx.restore();
    ctx.font = "10px 'IBM Plex Mono',monospace"; ctx.fillStyle = "#4a5a78"; ctx.textAlign = "center";
    for (let j = jMin; j <= jMax; j += 10) ctx.fillText(j + "", P.l + ((j - jMin) / (jMax - jMin)) * pw, P.t + ph + 18);
    ctx.textAlign = "right";
    for (let i = 0; i <= 5; i++) ctx.fillText(((i / 5) * mD).toExponential(2), P.l - 6, P.t + ph - (i / 5) * ph + 4);

    // Source positions
    const x1 = P.l + ((SRC1.j - jMin) / (jMax - jMin)) * pw;
    const x2 = P.l + ((SRC2.j - jMin) / (jMax - jMin)) * pw;
    ctx.strokeStyle = "rgba(255,80,80,0.3)"; ctx.setLineDash([3, 3]);
    ctx.beginPath(); ctx.moveTo(x1, P.t); ctx.lineTo(x1, P.t + ph); ctx.stroke();
    ctx.beginPath(); ctx.moveTo(x2, P.t); ctx.lineTo(x2, P.t + ph); ctx.stroke();
    ctx.setLineDash([]);
    ctx.fillStyle = "rgba(255,100,100,0.6)"; ctx.font = "10px 'IBM Plex Mono',monospace"; ctx.textAlign = "center";
    ctx.fillText("M₁", x1, P.t + ph + 32);
    ctx.fillText("M₂", x2, P.t + ph + 32);

    // Sim curve
    ctx.strokeStyle = "#00e5ff"; ctx.lineWidth = 2.5; ctx.beginPath();
    let f = true;
    for (const q of cut) {
      const x = P.l + ((q.j - jMin) / (jMax - jMin)) * pw;
      const y = P.t + ph - (q.dm / mD) * ph;
      if (f) { ctx.moveTo(x, y); f = false; } else ctx.lineTo(x, y);
    }
    ctx.stroke();

    // Theory curve
    if (fit && fit.A > 0) {
      const theo = cutTheory(fit.A, fit.B, fit.rRef);
      ctx.strokeStyle = "#ff9800"; ctx.lineWidth = 2; ctx.setLineDash([8, 4]); ctx.beginPath(); f = true;
      for (const q of theo) {
        const x = P.l + ((q.j - jMin) / (jMax - jMin)) * pw;
        const y = P.t + ph - (q.dt / mD) * ph;
        if (y < P.t || y > P.t + ph) continue;
        if (f) { ctx.moveTo(x, y); f = false; } else ctx.lineTo(x, y);
      }
      ctx.stroke(); ctx.setLineDash([]);
    }

    // Legend
    const lx = P.l + pw - 310, ly = P.t + 16;
    ctx.fillStyle = "rgba(8,12,24,0.92)"; ctx.fillRect(lx - 8, ly - 12, 318, 52);
    ctx.strokeStyle = "#1a2540"; ctx.strokeRect(lx - 8, ly - 12, 318, 52);
    ctx.fillStyle = "#00e5ff"; ctx.fillRect(lx, ly, 18, 3);
    ctx.fillStyle = "#a0dce8"; ctx.font = "11px 'IBM Plex Mono',monospace"; ctx.textAlign = "left";
    ctx.fillText("δ(j) simulation drainage lattice", lx + 24, ly + 4);
    ctx.strokeStyle = "#ff9800"; ctx.lineWidth = 2; ctx.setLineDash([6, 3]);
    ctx.beginPath(); ctx.moveTo(lx, ly + 20); ctx.lineTo(lx + 18, ly + 20); ctx.stroke(); ctx.setLineDash([]);
    ctx.fillStyle = "#d0a860";
    ctx.fillText("A·[ln(r_ref/r₁)+ln(r_ref/r₂)]+B superposition", lx + 24, ly + 24);

    // Title & R²
    ctx.fillStyle = "#c8d4e8"; ctx.font = "bold 14px 'IBM Plex Mono',monospace"; ctx.textAlign = "center";
    ctx.fillText("Coupe horizontale — Axe between M₁ and M₂", W / 2, 28);
    if (fit) {
      ctx.fillStyle = fit.r2 > 0.99 ? "#4caf50" : fit.r2 > 0.95 ? "#ff9800" : "#f44336";
      ctx.font = "bold 15px 'IBM Plex Mono',monospace"; ctx.textAlign = "left";
      ctx.fillText(`R² = ${fit.r2.toFixed(6)}`, P.l + 10, P.t + 20);
    }
  }, [cut, fit, tab]);

  // ===== R² SCATTER =====
  useEffect(() => {
    if (tab !== "r2" || !fit || !fit.fitted.length) return;
    const cv = cvR.current; if (!cv) return;
    const ctx = cv.getContext("2d"); const W = cv.width, H = cv.height;
    const P = { t: 55, r: 40, b: 60, l: 85 }, pw = W - P.l - P.r, ph = H - P.t - P.b;
    ctx.fillStyle = "#080c18"; ctx.fillRect(0, 0, W, H);

    const mv = Math.max(...fit.fitted.map(q => q.ds), ...fit.fitted.map(q => q.dt), 1e-10) * 1.08;

    ctx.strokeStyle = "#151e30"; ctx.lineWidth = 0.5;
    for (let i = 1; i <= 4; i++) {
      const y = P.t + ph - (i / 4) * ph, x = P.l + (i / 4) * pw;
      ctx.beginPath(); ctx.moveTo(P.l, y); ctx.lineTo(P.l + pw, y); ctx.stroke();
      ctx.beginPath(); ctx.moveTo(x, P.t); ctx.lineTo(x, P.t + ph); ctx.stroke();
    }
    ctx.strokeStyle = "#2a3a55"; ctx.lineWidth = 1;
    ctx.beginPath(); ctx.moveTo(P.l, P.t); ctx.lineTo(P.l, P.t + ph); ctx.lineTo(P.l + pw, P.t + ph); ctx.stroke();
    ctx.strokeStyle = "rgba(255,255,255,0.1)";
    ctx.beginPath(); ctx.moveTo(P.l, P.t + ph); ctx.lineTo(P.l + pw, P.t); ctx.stroke();

    // Subsample for perf (fit has potentially thousands of pts)
    const stride = Math.max(1, Math.floor(fit.fitted.length / 800));
    for (let i = 0; i < fit.fitted.length; i += stride) {
      const q = fit.fitted[i];
      const x = P.l + (q.dt / mv) * pw, y = P.t + ph - (q.ds / mv) * ph;
      ctx.fillStyle = "rgba(0,229,255,0.35)";
      ctx.beginPath(); ctx.arc(x, y, 2, 0, Math.PI * 2); ctx.fill();
    }

    ctx.fillStyle = "#7888a8"; ctx.font = "12px 'IBM Plex Mono',monospace"; ctx.textAlign = "center";
    ctx.fillText("δ theoretical (superposition Newton 2D)", P.l + pw / 2, H - 12);
    ctx.save(); ctx.translate(20, P.t + ph / 2); ctx.rotate(-Math.PI / 2); ctx.fillText("δ simulation", 0, 0); ctx.restore();
    ctx.font = "10px 'IBM Plex Mono',monospace"; ctx.fillStyle = "#4a5a78"; ctx.textAlign = "center";
    for (let i = 0; i <= 4; i++) ctx.fillText(((i / 4) * mv).toExponential(1), P.l + (i / 4) * pw, P.t + ph + 18);
    ctx.textAlign = "right";
    for (let i = 0; i <= 4; i++) ctx.fillText(((i / 4) * mv).toExponential(1), P.l - 6, P.t + ph - (i / 4) * ph + 4);

    const bx = P.l + 15, by = P.t + 15;
    ctx.fillStyle = "rgba(8,12,24,0.92)"; ctx.fillRect(bx, by, 280, 130);
    ctx.strokeStyle = "#1a2540"; ctx.strokeRect(bx, by, 280, 130);
    ctx.textAlign = "left";
    ctx.fillStyle = fit.r2 > 0.99 ? "#4caf50" : fit.r2 > 0.95 ? "#ff9800" : "#f44336";
    ctx.font = "bold 22px 'IBM Plex Mono',monospace";
    ctx.fillText(`R² = ${fit.r2.toFixed(6)}`, bx + 14, by + 32);
    ctx.fillStyle = "#ff9800"; ctx.font = "12px 'IBM Plex Mono',monospace";
    ctx.fillText(`A = ${fit.A.toExponential(5)}`, bx + 14, by + 55);
    ctx.fillText(`B = ${fit.B.toExponential(5)}`, bx + 14, by + 73);
    ctx.fillText(`N = ${fit.nPts} points (grid 2D)`, bx + 14, by + 91);
    ctx.fillText(`Excl. r < ${FIT_MARGIN} of each source`, bx + 14, by + 109);

    ctx.fillStyle = "#c8d4e8"; ctx.font = "bold 14px 'IBM Plex Mono',monospace"; ctx.textAlign = "center";
    ctx.fillText("Superposition : δ_sim vs. A·Σ ln(r_ref/r_i) + B", W / 2, 30);
  }, [fit, tab]);

  return (
    <div style={{ fontFamily: "'IBM Plex Mono','Fira Code',monospace", background: "#060a14", color: "#b8c8e0", minHeight: "100vh", padding: "16px 20px" }}>
      <div style={{ borderBottom: "1px solid #1a2540", paddingBottom: 12, marginBottom: 14 }}>
        <h1 style={{ fontSize: 18, fontWeight: 700, color: "#dce4f0", margin: 0 }}>Drainage Lattice — Superposition of two masses</h1>
        <p style={{ fontSize: 10, color: "#4a5a78", margin: "4px 0 0" }}>
          {N}×{N} · κ={KAPPA} · α={ALPHA} · F_max={F_MAX} · M₁({SRC1.i},{SRC1.j}) · M₂({SRC2.i},{SRC2.j}) · Same rules locales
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
        {[["grid", "Carte δ(x,y)"], ["cut", "Coupe M₁↔M₂"], ["r2", "R² superposition"]].map(([k, l]) => (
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
          {tab === "cut" && <canvas ref={cvP} width={760} height={480} style={{ width: "100%", maxWidth: 760, border: "1px solid #1a2540", borderRadius: 3 }} />}
          {tab === "r2" && <canvas ref={cvR} width={760} height={560} style={{ width: "100%", maxWidth: 760, border: "1px solid #1a2540", borderRadius: 3 }} />}
        </div>
        <div style={{ flex: "0 0 260px", fontSize: 11 }}>
          <Pn t="ÉTAT"><Rw l="Tick" v={tick} /><Rw l="Converged" v={convg ? "YES" : "NO"} c={convg ? "#4caf50" : "#ff9800"} /></Pn>
          <Pn t="CONSERVATION">{cons && <><Rw l="E_trame" v={cons.eT.toFixed(4)} /><Rw l="Deficit" v={cons.def.toExponential(4)} /><Rw l="Buffer Σ" v={cBuf.toExponential(4)} /></>}</Pn>
          <Pn t="SUPERPOSITION">
            <div style={{ fontSize: 9, color: "#4a5a78", marginBottom: 5 }}>
              δ = A·[ln(r_ref/r₁) + ln(r_ref/r₂)] + B
            </div>
            {fit && <><Rw l="A" v={fit.A.toExponential(5)} /><Rw l="B" v={fit.B.toExponential(5)} /><Rw l="R²" v={fit.r2.toFixed(6)} c={fit.r2 > 0.99 ? "#4caf50" : fit.r2 > 0.95 ? "#ff9800" : "#f44336"} b /><Rw l="Points" v={fit.nPts || 0} /></>}
          </Pn>
          <Pn t="PRINCIPLE (CH.14)">
            <div style={{ fontSize: 9, color: "#5a7a98", lineHeight: 1.7, fontStyle: "italic" }}>
              Each mass modifie localement the lattice.
              This modification se transmits of close en close.
              The oneivers integer is coupled by the structure commune of the deficit.
              <br /><br />
              The coherence globale does not have besoin d'be computed globalement.
            </div>
          </Pn>
          <Pn t="LOCAL PHYSICS">
            <div style={{ fontSize: 9, color: "#5a7a98", lineHeight: 1.7, fontStyle: "italic" }}>
              D = κ·E·χ² (identique)<br />
              F = min(F_max, α·Δδ₊) (identique)<br />
              Refill j→i si δ_i{">"} δ_j<br />
              None modification
            </div>
          </Pn>
        </div>
      </div>
      <div style={{ marginTop: 16, padding: 12, background: "#0a0e1c", border: "1px solid #151e30", borderRadius: 3, fontSize: 10, color: "#3a5070", lineHeight: 1.7 }}>
        <span style={{ color: "#5a7aa0", fontWeight: 700 }}>Test of superposition</span> — Two sources of drainage M₁({SRC1.i},{SRC1.j}) and M₂({SRC2.i},{SRC2.j})
        with the MÊMES rules locales thau simulation 1-source (R²=0.999).
        If the principe of superposition emerges of the laws locales,
        then δ_sim(x,y) ≈ A·[ln(r_ref/r₁)+ln(r_ref/r₂)]+B one every the grid.
        The R² is computed one ~{fit ? fit.nPts : '...'} points 2D (hors saturation and buffer).
        The coupe horizontale crosses l'axe reliant the two masses, montrant the two puits and the pont of deficit between eux.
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

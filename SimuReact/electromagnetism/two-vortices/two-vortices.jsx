// ============================================================
// Original author: Stanislas Dewavrin
// Discrete Dynamic Drainage (DDD) — https://github.com/stanislasdewavrin/ddd
// ============================================================

import { useState, useEffect, useRef, useCallback } from "react";

// ============================================================
// DRAINAGE LATTICE — TWO VORTICES (Ch. 26)
// ============================================================
//
// TEST 2 of the oriented sector: do two vortices of charges (q₁,q₂)
// interact like two 2D Coulomb charges?
//
// Prediction : E_total(d) = A·ln(d) + B
//   with A_theory = -2π·J·q₁·q₂
//
//   (+,-)  →  A = +2π ≈ +6.283  (energy ↑ with d → attraction)
//   (+,+)  →  A = -2π ≈ -6.283  (energy ↓ with d → repulsion)
//
// NO constant is tuned. The 2π factor must emerge on its
// own of the relaxational dynamics dα/dt ∝ Σ sin(Δα).
//
// Python validation :
//   N=161  (+,-) : A=+6.016 (deviation -4.3%)   (+,+) : A=-6.264 (+0.3%)
//   N=201  (+,-) : A=+6.118 (deviation -2.6%)   (+,+) : A=-6.257 (+0.4%)
//   → Finite-size convergence : (+,-) more sensitive at the boundary (winding global = 0)
// ============================================================

const N = 161;
const J = 1.0;
const TAU = 1.0;
const DT = 0.15;
const BORDER = 4;
const TWO_PI = 2 * Math.PI;
const PI = Math.PI;

const I0 = (N - 1) / 2;
const J0 = (N - 1) / 2;

// Distances swept for the fit
const DISTANCES = [12, 16, 20, 24, 28, 32, 36, 40, 48, 56];
const RELAX_TICKS_PER_BATCH = 200;
const MAX_RELAX_TICKS = 8000;
const REL_TOL = 1e-7;

function wrap(x) {
  let y = x - TWO_PI * Math.floor((x + PI) / TWO_PI);
  if (y <= -PI) y += TWO_PI;
  return y;
}

// Init : two vortices centered at (I0, J0 ± d/2), charges q1 and q2
function initTwoVortices(d, q1, q2) {
  const a = new Float64Array(N * N);
  const j1 = J0 - d / 2;
  const j2 = J0 + d / 2;
  for (let i = 0; i < N; i++) {
    for (let j = 0; j < N; j++) {
      a[i * N + j] = q1 * Math.atan2(i - I0, j - j1) + q2 * Math.atan2(i - I0, j - j2);
    }
  }
  return a;
}

let _border = null;
function borderMask() {
  if (_border) return _border;
  _border = new Uint8Array(N * N);
  for (let i = 0; i < N; i++)
    for (let j = 0; j < N; j++)
      if (i < BORDER || j < BORDER || i >= N - BORDER || j >= N - BORDER)
        _border[i * N + j] = 1;
  return _border;
}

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

function step(alpha) {
  const nn = N * N;
  initNB();
  const bd = borderMask();
  const na = new Float64Array(nn);
  for (let k = 0; k < nn; k++) {
    if (bd[k]) { na[k] = alpha[k]; continue; }
    const cnt = _nbCnt[k], base = k * 4;
    let force = 0;
    const ak = alpha[k];
    for (let n = 0; n < cnt; n++) force += Math.sin(alpha[_nbIdx[base + n]] - ak);
    na[k] = ak + DT * (J / TAU) * force;
  }
  return na;
}

function totalEnergy(alpha) {
  let E = 0;
  for (let i = 0; i < N; i++) {
    for (let j = 0; j < N; j++) {
      const k = i * N + j;
      if (i < N - 1) E += J * (1 - Math.cos(alpha[(i + 1) * N + j] - alpha[k]));
      if (j < N - 1) E += J * (1 - Math.cos(alpha[i * N + (j + 1)] - alpha[k]));
    }
  }
  return E;
}

function energyDensity(alpha) {
  const nn = N * N;
  initNB();
  const e = new Float64Array(nn);
  for (let k = 0; k < nn; k++) {
    const cnt = _nbCnt[k], base = k * 4;
    let s = 0;
    const ak = alpha[k];
    for (let n = 0; n < cnt; n++) s += J * (1 - Math.cos(alpha[_nbIdx[base + n]] - ak));
    e[k] = s * 0.5;
  }
  return e;
}

// Winding on a square contour centered at (ic, jc)
function windingOnSquare(alpha, ic, jc, half) {
  const iMin = Math.floor(ic - half), iMax = Math.floor(ic + half);
  const jMin = Math.floor(jc - half), jMax = Math.floor(jc + half);
  if (iMin < 0 || jMin < 0 || iMax >= N || jMax >= N) return null;
  const c = [];
  for (let j = jMin; j <= jMax; j++) c.push(alpha[iMin * N + j]);
  for (let i = iMin + 1; i <= iMax; i++) c.push(alpha[i * N + jMax]);
  for (let j = jMax - 1; j >= jMin; j--) c.push(alpha[iMax * N + j]);
  for (let i = iMax - 1; i > iMin; i--) c.push(alpha[i * N + jMin]);
  c.push(c[0]);
  let s = 0;
  for (let k = 0; k < c.length - 1; k++) s += wrap(c[k + 1] - c[k]);
  return s / TWO_PI;
}

// OLS Fit : E = A·ln(d) + B
function fitLog(results) {
  const n = results.length;
  if (n < 2) return null;
  let sx = 0, sy = 0, sxx = 0, sxy = 0;
  for (const { d, E } of results) {
    const x = Math.log(d);
    sx += x; sy += E; sxx += x * x; sxy += x * E;
  }
  const A = (n * sxy - sx * sy) / (n * sxx - sx * sx);
  const B = (sy - A * sx) / n;
  let ssRes = 0, ssTot = 0;
  const yMean = sy / n;
  for (const { d, E } of results) {
    const x = Math.log(d);
    const yp = A * x + B;
    ssRes += (E - yp) ** 2;
    ssTot += (E - yMean) ** 2;
  }
  return { A, B, r2: 1 - ssRes / ssTot, n };
}

// ============================================================
// COMPONENT
// ============================================================

export default function DeuxVortex() {
  const [tab, setTab] = useState("alpha");
  const [signs, setSigns] = useState("pm"); // "pm" = (+,-)  |  "pp" = (+,+)
  const [d, setD] = useState(24);
  const [tick, setTick] = useState(0);
  const [running, setRunning] = useState(false);
  const [stats, setStats] = useState(null);
  const [sweepResults, setSweepResults] = useState(null);
  const [sweepFit, setSweepFit] = useState(null);
  const [sweeping, setSweeping] = useState(false);
  const [sweepProgress, setSweepProgress] = useState("");

  const aR = useRef(null);
  const cvA = useRef(null);
  const cvE = useRef(null);
  const cvS = useRef(null);

  const [q1, q2] = signs === "pm" ? [+1, -1] : [+1, +1];

  const reinit = useCallback(() => {
    aR.current = initTwoVortices(d, q1, q2);
    setTick(0);
    setRunning(false);
    analyze(aR.current);
  // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [d, q1, q2]);

  const analyze = useCallback((alpha) => {
    const E = totalEnergy(alpha);
    const eDens = energyDensity(alpha);
    // winding measured around each vortex one a small contour
    const j1 = J0 - d / 2, j2 = J0 + d / 2;
    const half = Math.min(8, Math.floor(d / 2) - 2);
    const W1 = half >= 3 ? windingOnSquare(alpha, I0, j1, half) : null;
    const W2 = half >= 3 ? windingOnSquare(alpha, I0, j2, half) : null;
    let eMax = 0;
    for (let k = 0; k < eDens.length; k++) if (eDens[k] > eMax) eMax = eDens[k];
    setStats({ E, eMax, W1, W2 });
    aR.eDens = eDens;
  }, [d]);

  // Init on mount and at each parameter change
  useEffect(() => { reinit(); }, [reinit]);

  // Loop of relaxation
  useEffect(() => {
    if (!running || sweeping) return;
    let id = 0;
    const loop = () => {
      let a = aR.current;
      for (let b = 0; b < 30; b++) a = step(a);
      aR.current = a;
      setTick(t => t + 30);
      analyze(a);
      id = requestAnimationFrame(loop);
    };
    id = requestAnimationFrame(loop);
    return () => cancelAnimationFrame(id);
  }, [running, sweeping, analyze]);

  // SWEEP : measure E(d) for all the distances
  const runSweep = useCallback(async () => {
    setSweeping(true);
    setRunning(false);
    setSweepResults(null);
    setSweepFit(null);
    const results = [];
    for (let i = 0; i < DISTANCES.length; i++) {
      const dd = DISTANCES[i];
      setSweepProgress(`Distance ${dd}  (${i + 1}/${DISTANCES.length})`);
      // init + relaxation
      let a = initTwoVortices(dd, q1, q2);
      let Eprev = totalEnergy(a);
      let converged = false;
      for (let t = 0; t < MAX_RELAX_TICKS; t += RELAX_TICKS_PER_BATCH) {
        for (let b = 0; b < RELAX_TICKS_PER_BATCH; b++) a = step(a);
        const En = totalEnergy(a);
        const rel = Math.abs(En - Eprev) / Math.max(Math.abs(Eprev), 1e-12);
        if (rel < REL_TOL) { converged = true; break; }
        Eprev = En;
        // laisse respirer the navigateur
        if (t % 600 === 0) await new Promise(r => setTimeout(r, 0));
      }
      results.push({ d: dd, E: totalEnergy(a), converged });
      setSweepResults([...results]);
      const fit = fitLog(results);
      setSweepFit(fit);
    }
    setSweepProgress("");
    setSweeping(false);
  }, [q1, q2]);

  // ===== MAP α(x,y) with arrows =====
  useEffect(() => {
    if (tab !== "alpha" || !aR.current) return;
    const cv = cvA.current; if (!cv) return;
    const ctx = cv.getContext("2d");
    const W = cv.width, H = cv.height;
    const cell = Math.min(W, H) / N;
    const a = aR.current;
    const img = ctx.createImageData(W, H);
    for (let py = 0; py < H; py++) {
      const i = Math.floor(py / cell);
      if (i >= N) continue;
      for (let px = 0; px < W; px++) {
        const j = Math.floor(px / cell);
        if (j >= N) continue;
        const ang = a[i * N + j];
        const h = ((ang % TWO_PI) + TWO_PI) % TWO_PI / TWO_PI;
        const k = (px + py * W) * 4;
        const [r, g, b] = hsv2rgb(h, 0.85, 1.0);
        img.data[k] = r; img.data[k + 1] = g; img.data[k + 2] = b; img.data[k + 3] = 255;
      }
    }
    ctx.putImageData(img, 0, 0);

    // arrows
    const stride = 9;
    const arrLen = cell * stride * 0.55;
    const head = arrLen * 0.28;
    ctx.lineCap = "round";
    for (let i = Math.floor(stride / 2); i < N; i += stride) {
      for (let j = Math.floor(stride / 2); j < N; j += stride) {
        const ang = a[i * N + j];
        const cx = j * cell + cell / 2, cy = i * cell + cell / 2;
        const dx = Math.cos(ang) * arrLen / 2, dy = Math.sin(ang) * arrLen / 2;
        const x1 = cx - dx, y1 = cy - dy, x2 = cx + dx, y2 = cy + dy;
        const ah = Math.atan2(dy, dx);
        ctx.strokeStyle = "rgba(0,0,0,0.55)"; ctx.lineWidth = 2.2;
        ctx.beginPath(); ctx.moveTo(x1, y1); ctx.lineTo(x2, y2); ctx.stroke();
        ctx.beginPath();
        ctx.moveTo(x2, y2);
        ctx.lineTo(x2 - head * Math.cos(ah - 0.5), y2 - head * Math.sin(ah - 0.5));
        ctx.moveTo(x2, y2);
        ctx.lineTo(x2 - head * Math.cos(ah + 0.5), y2 - head * Math.sin(ah + 0.5));
        ctx.stroke();
        ctx.strokeStyle = "rgba(255,255,255,0.92)"; ctx.lineWidth = 1.1;
        ctx.beginPath(); ctx.moveTo(x1, y1); ctx.lineTo(x2, y2); ctx.stroke();
        ctx.beginPath();
        ctx.moveTo(x2, y2);
        ctx.lineTo(x2 - head * Math.cos(ah - 0.5), y2 - head * Math.sin(ah - 0.5));
        ctx.moveTo(x2, y2);
        ctx.lineTo(x2 - head * Math.cos(ah + 0.5), y2 - head * Math.sin(ah + 0.5));
        ctx.stroke();
      }
    }

    // marqueurs centers
    const j1 = J0 - d / 2, j2 = J0 + d / 2;
    [[I0, j1, q1], [I0, j2, q2]].forEach(([ii, jj, qq]) => {
      const cx = jj * cell + cell / 2, cy = ii * cell + cell / 2;
      ctx.strokeStyle = qq > 0 ? "#f44336" : "#2196f3";
      ctx.lineWidth = 3;
      ctx.beginPath(); ctx.arc(cx, cy, 8, 0, TWO_PI); ctx.stroke();
      ctx.fillStyle = qq > 0 ? "#f44336" : "#2196f3";
      ctx.font = "bold 14px 'IBM Plex Mono',monospace";
      ctx.textAlign = "center"; ctx.textBaseline = "middle";
      ctx.fillText(qq > 0 ? "+" : "−", cx, cy);
    });
  }, [tab, tick, d, q1, q2]);

  // ===== DENSITÉ d'energy =====
  useEffect(() => {
    if (tab !== "energy" || !aR.eDens) return;
    const cv = cvE.current; if (!cv) return;
    const ctx = cv.getContext("2d");
    const W = cv.width, H = cv.height;
    const cell = Math.min(W, H) / N;
    const e = aR.eDens;
    let mx = 0;
    for (let k = 0; k < e.length; k++) if (e[k] > mx) mx = e[k];
    if (mx < 1e-15) mx = 1;
    const img = ctx.createImageData(W, H);
    for (let py = 0; py < H; py++) {
      const i = Math.floor(py / cell);
      if (i >= N) continue;
      for (let px = 0; px < W; px++) {
        const j = Math.floor(px / cell);
        if (j >= N) continue;
        const v = Math.log(1 + 50 * e[i * N + j] / mx) / Math.log(51);
        const k = (px + py * W) * 4;
        const [r, g, bl] = viridis(v);
        img.data[k] = r; img.data[k + 1] = g; img.data[k + 2] = bl; img.data[k + 3] = 255;
      }
    }
    ctx.putImageData(img, 0, 0);
    // marqueurs
    const j1 = J0 - d / 2, j2 = J0 + d / 2;
    [[I0, j1, q1], [I0, j2, q2]].forEach(([ii, jj, qq]) => {
      ctx.strokeStyle = qq > 0 ? "#ff5252" : "#42a5f5";
      ctx.lineWidth = 2;
      ctx.beginPath(); ctx.arc(jj * cell + cell / 2, ii * cell + cell / 2, 10, 0, TWO_PI); ctx.stroke();
    });
  }, [tab, tick, d, q1, q2]);

  // ===== SWEEP : E(d) with fit ln(d) =====
  useEffect(() => {
    if (tab !== "sweep") return;
    const cv = cvS.current; if (!cv) return;
    const ctx = cv.getContext("2d");
    const W = cv.width, H = cv.height;
    const P = { t: 60, r: 40, b: 60, l: 80 };
    const pw = W - P.l - P.r, ph = H - P.t - P.b;
    ctx.fillStyle = "#080c18"; ctx.fillRect(0, 0, W, H);

    if (!sweepResults || sweepResults.length === 0) {
      ctx.fillStyle = "#5878a0";
      ctx.font = "13px 'IBM Plex Mono',monospace";
      ctx.textAlign = "center";
      ctx.fillText("Cliquer ▶ Balayage for mesurer E(d) one 10 distances", W / 2, H / 2);
      return;
    }

    const xs = sweepResults.map(r => Math.log(r.d));
    const ys = sweepResults.map(r => r.E);
    const xMin = Math.log(DISTANCES[0]) - 0.2;
    const xMax = Math.log(DISTANCES[DISTANCES.length - 1]) + 0.2;
    let yMin = Math.min(...ys), yMax = Math.max(...ys);
    const yPad = (yMax - yMin) * 0.15 || 1;
    yMin -= yPad; yMax += yPad;
    const X = x => P.l + ((x - xMin) / (xMax - xMin)) * pw;
    const Y = y => P.t + ph - ((y - yMin) / (yMax - yMin)) * ph;

    // grid
    ctx.strokeStyle = "#151e30"; ctx.lineWidth = 0.5;
    for (let g = 0; g <= 4; g++) {
      const xx = P.l + (g / 4) * pw, yy = P.t + (g / 4) * ph;
      ctx.beginPath(); ctx.moveTo(xx, P.t); ctx.lineTo(xx, P.t + ph); ctx.stroke();
      ctx.beginPath(); ctx.moveTo(P.l, yy); ctx.lineTo(P.l + pw, yy); ctx.stroke();
    }
    ctx.strokeStyle = "#2a3a55"; ctx.lineWidth = 1;
    ctx.beginPath();
    ctx.moveTo(P.l, P.t); ctx.lineTo(P.l, P.t + ph); ctx.lineTo(P.l + pw, P.t + ph);
    ctx.stroke();

    // right of fit
    if (sweepFit) {
      ctx.strokeStyle = "#ff9800"; ctx.lineWidth = 2; ctx.setLineDash([6, 3]);
      ctx.beginPath();
      ctx.moveTo(X(xMin), Y(sweepFit.A * xMin + sweepFit.B));
      ctx.lineTo(X(xMax), Y(sweepFit.A * xMax + sweepFit.B));
      ctx.stroke();
      ctx.setLineDash([]);
    }

    // points
    ctx.fillStyle = "#00e5ff";
    for (let i = 0; i < sweepResults.length; i++) {
      ctx.beginPath();
      ctx.arc(X(xs[i]), Y(ys[i]), 5, 0, TWO_PI);
      ctx.fill();
    }

    // labels
    ctx.fillStyle = "#7888a8";
    ctx.font = "11px 'IBM Plex Mono',monospace";
    ctx.textAlign = "center";
    ctx.fillText("ln(d)", P.l + pw / 2, H - 12);
    ctx.save();
    ctx.translate(20, P.t + ph / 2); ctx.rotate(-Math.PI / 2);
    ctx.fillText("E_total relaxed", 0, 0);
    ctx.restore();
    // ticks x : values of d
    ctx.font = "9px 'IBM Plex Mono',monospace"; ctx.fillStyle = "#4a5a78";
    for (const dd of [12, 20, 32, 56]) {
      const x = X(Math.log(dd));
      if (x >= P.l && x <= P.l + pw)
        ctx.fillText(`d=${dd}`, x, P.t + ph + 14);
    }

    // box metrics
    if (sweepFit) {
      const bx = P.l + 12, by = P.t + 12;
      const A_th = -TWO_PI * J * q1 * q2;
      const errPct = (sweepFit.A - A_th) / A_th * 100;
      const ok = Math.abs(errPct) < 6 && sweepFit.r2 > 0.99;
      ctx.fillStyle = "rgba(8,12,24,0.94)";
      ctx.fillRect(bx, by, 290, 145);
      ctx.strokeStyle = "#1a2540"; ctx.strokeRect(bx, by, 290, 145);
      ctx.textAlign = "left";
      ctx.fillStyle = ok ? "#4caf50" : "#ff9800";
      ctx.font = "bold 18px 'IBM Plex Mono',monospace";
      ctx.fillText(`A = ${sweepFit.A >= 0 ? "+" : ""}${sweepFit.A.toFixed(4)}`, bx + 12, by + 30);
      ctx.fillStyle = "#8899aa";
      ctx.font = "11px 'IBM Plex Mono',monospace";
      ctx.fillText(`A theoretical  = ${A_th >= 0 ? "+" : ""}${A_th.toFixed(4)}  (= -2π·J·q₁q₂)`, bx + 12, by + 50);
      ctx.fillText(`deviation        = ${errPct >= 0 ? "+" : ""}${errPct.toFixed(2)}%`, bx + 12, by + 67);
      ctx.fillStyle = sweepFit.r2 > 0.999 ? "#4caf50" : sweepFit.r2 > 0.99 ? "#ff9800" : "#f44336";
      ctx.fillText(`R² = ${sweepFit.r2.toFixed(6)}`, bx + 12, by + 86);
      ctx.fillStyle = "#8899aa";
      ctx.fillText(`B  = ${sweepFit.B.toFixed(4)}`, bx + 12, by + 103);
      ctx.fillText(`N points = ${sweepFit.n} / ${DISTANCES.length}`, bx + 12, by + 120);
    }

    ctx.fillStyle = "#c8d4e8";
    ctx.font = "bold 13px 'IBM Plex Mono',monospace"; ctx.textAlign = "center";
    const titre = signs === "pm"
      ? "Coulomb 2D — even (+,−) : attraction"
      : "Coulomb 2D — even (+,+) : repulsion";
    ctx.fillText(titre, W / 2, 30);
  }, [tab, sweepResults, sweepFit, signs, q1, q2]);

  return (
    <div style={{ fontFamily: "'IBM Plex Mono','Fira Code',monospace", background: "#060a14", color: "#b8c8e0", minHeight: "100vh", padding: "16px 20px" }}>
      <div style={{ borderBottom: "1px solid #1a2540", paddingBottom: 12, marginBottom: 14 }}>
        <h1 style={{ fontSize: 18, fontWeight: 700, color: "#dce4f0", margin: 0 }}>Drainage Lattice — Two vortex / Coulomb 2D (Ch. 26)</h1>
        <p style={{ fontSize: 10, color: "#4a5a78", margin: "4px 0 0" }}>
          {N}×{N} · J={J} · τ={TAU} · dt={DT} · Dirichlet boundary={BORDER} · even ({q1 > 0 ? "+" : "−"},{q2 > 0 ? "+" : "−"})
        </p>
      </div>

      <div style={{ display: "flex", gap: 8, marginBottom: 12, flexWrap: "wrap", alignItems: "center" }}>
        <Btn onClick={() => setRunning(true)} off={running || sweeping}>{running ? "▶ Computation…" : "▶ Relaxer"}</Btn>
        <Btn onClick={() => setRunning(false)} off={!running}>⏸</Btn>
        <Btn onClick={reinit} off={sweeping}>↺ Reset</Btn>
        <Btn onClick={runSweep} off={sweeping || running}>{sweeping ? "⏳ Balayage…" : "▶ Balayage E(d)"}</Btn>
        <div style={{ width: 1, height: 24, background: "#1a2540", margin: "0 4px" }} />
        <span style={{ fontSize: 11, color: "#5878a0" }}>Signes :</span>
        <Btn onClick={() => setSigns("pm")} off={signs === "pm" || sweeping}>(+,−)</Btn>
        <Btn onClick={() => setSigns("pp")} off={signs === "pp" || sweeping}>(+,+)</Btn>
        <div style={{ width: 1, height: 24, background: "#1a2540", margin: "0 4px" }} />
        <span style={{ fontSize: 11, color: "#5878a0" }}>d = {d}</span>
        <input type="range" min="12" max="56" step="2" value={d}
          onChange={e => setD(parseInt(e.target.value))}
          disabled={sweeping}
          style={{ width: 140 }} />
        {sweepProgress && <span style={{ fontSize: 11, color: "#ff9800", marginLeft: 8 }}>{sweepProgress}</span>}
      </div>

      <div style={{ display: "flex", gap: 0, marginBottom: 12 }}>
        {[
          ["alpha",  "Carte α(x,y)"],
          ["energy", "Density e(x,y)"],
          ["sweep",  "Balayage E(d)"],
        ].map(([k, l]) => (
          <button key={k} onClick={() => setTab(k)} style={{
            padding: "7px 16px", background: tab === k ? "#141e34" : "transparent",
            color: tab === k ? "#00e5ff" : "#4a5a78", border: "1px solid #1a2540",
            borderBottom: tab === k ? "2px solid #00e5ff" : "1px solid #1a2540",
            cursor: "pointer", fontSize: 12, fontFamily: "inherit"
          }}>{l}</button>
        ))}
      </div>

      <div style={{ display: "flex", gap: 16, flexWrap: "wrap", alignItems: "flex-start" }}>
        <div style={{ flex: "1 1 480px", minWidth: 320, maxWidth: 720 }}>
          {tab === "alpha"  && <canvas ref={cvA} width={640} height={640} style={{ width: "100%", maxWidth: 640, border: "1px solid #1a2540", borderRadius: 3, background: "#080c18" }} />}
          {tab === "energy" && <canvas ref={cvE} width={640} height={640} style={{ width: "100%", maxWidth: 640, border: "1px solid #1a2540", borderRadius: 3, background: "#080c18" }} />}
          {tab === "sweep"  && <canvas ref={cvS} width={760} height={520} style={{ width: "100%", maxWidth: 760, border: "1px solid #1a2540", borderRadius: 3 }} />}
        </div>
        <div style={{ flex: "0 0 280px", fontSize: 11 }}>
          <Pn t="ÉTAT">
            <Rw l="Tick" v={tick} />
            <Rw l="Distance d" v={d} />
            <Rw l="Charges" v={`${q1 > 0 ? "+" : "−"}1 , ${q2 > 0 ? "+" : "−"}1`} c="#00e5ff" />
          </Pn>
          <Pn t="ENERGY CURRENT">
            {stats && <>
              <Rw l="E_total" v={stats.E.toFixed(4)} b />
              <Rw l="e_max" v={stats.eMax.toExponential(3)} />
            </>}
          </Pn>
          <Pn t="WINDING DE EACH VORTEX">
            <div style={{ fontSize: 9, color: "#4a5a78", marginBottom: 5 }}>
              small contour around each center
            </div>
            {stats && <>
              <Rw l="W₁ (left)" v={stats.W1 !== null ? stats.W1.toFixed(6) : "—"} c={stats.W1 !== null && Math.abs(stats.W1 - q1) < 1e-3 ? "#4caf50" : "#ff9800"} />
              <Rw l="W₂ (right)" v={stats.W2 !== null ? stats.W2.toFixed(6) : "—"} c={stats.W2 !== null && Math.abs(stats.W2 - q2) < 1e-3 ? "#4caf50" : "#ff9800"} />
            </>}
          </Pn>
          <Pn t="PREDICTION COULOMB 2D">
            <div style={{ fontSize: 9, color: "#4a5a78", marginBottom: 5, lineHeight: 1.5 }}>
              E(d) = A·ln(d) + B<br />
              A_theory = −2π·J·q₁q₂
            </div>
            <Rw l="A theoretical" v={(-TWO_PI * J * q1 * q2).toFixed(4)} c="#ff9800" b />
            {sweepFit && <>
              <Rw l="A measured" v={sweepFit.A.toFixed(4)} c={Math.abs((sweepFit.A + TWO_PI * J * q1 * q2) / (TWO_PI * J)) < 0.06 ? "#4caf50" : "#ff9800"} b />
              <Rw l="R²" v={sweepFit.r2.toFixed(5)} c={sweepFit.r2 > 0.999 ? "#4caf50" : "#ff9800"} />
              <Rw l="N points" v={`${sweepFit.n}/${DISTANCES.length}`} />
            </>}
          </Pn>
          <Pn t="LOCAL PHYSICS">
            <div style={{ fontSize: 9, color: "#5a7a98", lineHeight: 1.7, fontStyle: "italic" }}>
              E = Σ J[1−cos(α_j−α_i)]<br />
              dα/dt = (J/τ) Σ sin(Δα)<br />
              Boundary α frozen (Dirichlet)<br />
              None autre rule
            </div>
          </Pn>
        </div>
      </div>

      <div style={{ marginTop: 16, padding: 12, background: "#0a0e1c", border: "1px solid #151e30", borderRadius: 3, fontSize: 10, color: "#3a5070", lineHeight: 1.7 }}>
        <span style={{ color: "#5a7aa0", fontWeight: 700 }}>Test 2 of the oriented sector (Ch. 26)</span> — Two vortices of charges (q₁,q₂) do they interact like two Coulomb charges 2D ?
        The balayage initialise + relaxe the lattice for 10 separations different, measure l'energy totale stabilized at each fois,
        and fitte E = A·ln(d) + B. <span style={{ color: "#7aa0c0" }}>None constante is not tuned.</span> If A retrouve the value theoretical <span style={{ color: "#7aa0c0" }}>−2π·J·q₁q₂</span>,
        the relaxational dynamics of the angle product exactement the law of Coulomb 2D — which transforme the winding of the test 1 en true charge interagissante.
        Python validation to N={N} : (+,+) sort to 0.3% of −2π, (+,−) to 4% (effet of boundary more strong, converge toward 0 when N grows).
      </div>
    </div>
  );
}

// === HELPERS ===
function hsv2rgb(h, s, v) {
  const i = Math.floor(h * 6), f = h * 6 - i;
  const p = v * (1 - s), q = v * (1 - f * s), t = v * (1 - (1 - f) * s);
  let r, g, b;
  switch (i % 6) {
    case 0: r=v;g=t;b=p;break;
    case 1: r=q;g=v;b=p;break;
    case 2: r=p;g=v;b=t;break;
    case 3: r=p;g=q;b=v;break;
    case 4: r=t;g=p;b=v;break;
    case 5: r=v;g=p;b=q;break;
    default: r=g=b=0;
  }
  return [Math.round(r*255), Math.round(g*255), Math.round(b*255)];
}
function viridis(t) {
  t = Math.max(0, Math.min(1, t));
  const r = Math.round(255 * (0.267 + t * (0.127 + t * (-1.6 + t * 2.5))));
  const g = Math.round(255 * (0.005 + t * (1.4 + t * (-0.9 + t * 0.4))));
  const b = Math.round(255 * (0.329 + t * (1.0 + t * (-2.5 + t * 1.3))));
  return [Math.max(0, Math.min(255, r)), Math.max(0, Math.min(255, g)), Math.max(0, Math.min(255, b))];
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

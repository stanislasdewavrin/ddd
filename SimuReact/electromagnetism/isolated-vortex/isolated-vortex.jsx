// ============================================================
// Original author: Stanislas Dewavrin
// Discrete Dynamic Drainage (DDD) — https://github.com/stanislasdewavrin/ddd
// ============================================================

import { useState, useEffect, useRef, useCallback } from "react";

// ============================================================
// DRAINAGE LATTICE — ISOLATED VORTEX (Ch. 26)
// ============================================================
//
// TEST 1 of the oriented sector : a winding ±1 of α is it a state
// stable, localized, to conserved topological charge ?
//
// Variables : α_i ∈ ℝ one each node (mod 2π)
// Liens nus : ψ_ij = 0 (one isole the mechanism pur)
//
// Energy locale :
//   E = Σ_⟨ij⟩ J · [1 - cos(α_j - α_i)]
//
// Dynamics relaxationnelle (gradient descent) :
//   dα_i/dt = -(1/τ) ∂E/∂α_i = (J/τ) Σ_j sin(α_j - α_i)
//
// Charge topological measured by winding one contour englobant :
//   W = (1/2π) ∮ wrap(dα),  wrap ∈ (-π, π]
// (the measure plaquette 1x1 reruns 0 here because none lien does not carries
//  of saut > π — l'angle varie too much slowly between nodes neighbors ;
//  it is the measure who must s'adapter at the scale, not the physique)
//
// Boundary Dirichlet : one freezes α aux boundaries with the winding cible
// → analogue of the buffer of the simu gravity, prevents the dissolution.
//
// Initialization : α_i = q · atan2(i-i0, j-j0)
// Test : Q remains = q, energy se stabilise, profile radial ~1/r²
// ============================================================

const N = 121;
const J = 1.0;            // coupling of alignement
const TAU = 1.0;          // relaxation time oriented
const DT = 0.15;          // not d'integration (stability Euler explicite : dt < 2τ/(zJ))
const BORDER = 3;         // thickness of the Dirichlet boundary
const Q_INIT = 1;         // topological charge initiale (±1)
const I0 = (N - 1) / 2;   // center of the vortex
const J0 = (N - 1) / 2;
const BATCH = 30;

const TWO_PI = 2 * Math.PI;
const PI = Math.PI;

// Brings back a angle in (-π, π]
function wrap(x) {
  let y = x - TWO_PI * Math.floor((x + PI) / TWO_PI);
  if (y <= -PI) y += TWO_PI;
  return y;
}

// State initial : winding pur around the center
function initAlpha() {
  const a = new Float64Array(N * N);
  for (let i = 0; i < N; i++) {
    for (let j = 0; j < N; j++) {
      const di = i - I0, dj = j - J0;
      a[i * N + j] = Q_INIT * Math.atan2(di, dj);
    }
  }
  return a;
}

// Masque of the boundary : true = node frozen (Dirichlet)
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

// Neighbors precomputed (4-connectivity, without boundary cyclique)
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

// A not of relaxation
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
    for (let n = 0; n < cnt; n++) {
      force += Math.sin(alpha[_nbIdx[base + n]] - ak);
    }
    // Euler explicite : α += dt * (J/τ) * Σ sin(...)
    na[k] = ak + DT * (J / TAU) * force;
  }
  return na;
}

// === OBSERVABLES ===

// Energy totale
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

// Density d'energy at the node (mean one the liens incidents)
function energyDensity(alpha) {
  const nn = N * N;
  initNB();
  const e = new Float64Array(nn);
  for (let k = 0; k < nn; k++) {
    const cnt = _nbCnt[k], base = k * 4;
    let s = 0;
    const ak = alpha[k];
    for (let n = 0; n < cnt; n++) {
      s += J * (1 - Math.cos(alpha[_nbIdx[base + n]] - ak));
    }
    e[k] = s * 0.5; // each lien shared between 2 nodes
  }
  return e;
}

// Winding one a contour squared centered one (I0,J0), demi-side `half`.
// The measure plaquette 1x1 reruns 0 here because qu'none plaquette elementary
// does not contient of saut > π (l'angle varie too much slowly between nodes neighbors).
// The true observable topological is the winding one a contour englobant :
//   W = (1/2π) ∮ wrap(dα)
function windingOnSquare(alpha, half) {
  const iMin = Math.floor(I0 - half), iMax = Math.floor(I0 + half);
  const jMin = Math.floor(J0 - half), jMax = Math.floor(J0 + half);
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

// Several contours for verify that W is independent of the scale
function windingProfile(alpha) {
  const halves = [5, 10, 15, 20, 30, 40, 50];
  const out = [];
  const maxHalf = Math.floor(N / 2) - BORDER - 1;
  for (const h of halves) {
    if (h <= maxHalf) out.push({ h, W: windingOnSquare(alpha, h) });
  }
  return out;
}

// Profile radial of the density d'energy around the center
function radialProfile(eDens) {
  const bins = [];
  const counts = [];
  const RMAX = Math.floor(N / 2) - BORDER - 1;
  for (let r = 0; r <= RMAX; r++) { bins.push(0); counts.push(0); }
  for (let i = BORDER; i < N - BORDER; i++) {
    for (let j = BORDER; j < N - BORDER; j++) {
      const di = i - I0, dj = j - J0;
      const r = Math.round(Math.sqrt(di * di + dj * dj));
      if (r <= RMAX) {
        bins[r] += eDens[i * N + j];
        counts[r] += 1;
      }
    }
  }
  const prof = [];
  for (let r = 1; r <= RMAX; r++) { // r=0 mis to part (singular)
    if (counts[r] > 0) prof.push({ r, e: bins[r] / counts[r] });
  }
  return prof;
}

// Fit log-log of e(r) ~ A / r^p one the region "field fartain"
// log(e) = log(A) - p log(r)
function fitPowerLaw(prof, rMin, rMax) {
  const pts = prof.filter(p => p.r >= rMin && p.r <= rMax && p.e > 1e-15);
  if (pts.length < 4) return null;
  const n = pts.length;
  let sx = 0, sy = 0, sxx = 0, sxy = 0;
  for (const p of pts) {
    const x = Math.log(p.r), y = Math.log(p.e);
    sx += x; sy += y; sxx += x * x; sxy += x * y;
  }
  const slope = (n * sxy - sx * sy) / (n * sxx - sx * sx);
  const intercept = (sy - slope * sx) / n;
  // R²
  const yMean = sy / n;
  let ssTot = 0, ssRes = 0;
  for (const p of pts) {
    const x = Math.log(p.r), y = Math.log(p.e);
    const yp = intercept + slope * x;
    ssTot += (y - yMean) ** 2;
    ssRes += (y - yp) ** 2;
  }
  return { p: -slope, A: Math.exp(intercept), r2: 1 - ssRes / ssTot, n };
}

// ============================================================
// COMPONENT REACT
// ============================================================

export default function VortexIsole() {
  const [tick, setTick] = useState(0);
  const [running, setRunning] = useState(false);
  const [tab, setTab] = useState("alpha");
  const [stats, setStats] = useState(null);
  const [fit, setFit] = useState(null);

  const aR = useRef(initAlpha());
  const cvA = useRef(null);
  const cvE = useRef(null);
  const cvQ = useRef(null);
  const cvP = useRef(null);

  const analyze = useCallback((alpha) => {
    const E = totalEnergy(alpha);
    const eDens = energyDensity(alpha);
    const wProf = windingProfile(alpha);
    // winding "principal" = the one one the contour the more large dispo
    const W = wProf.length > 0 ? wProf[wProf.length - 1].W : 0;
    let eMax = 0;
    for (let k = 0; k < eDens.length; k++) if (eDens[k] > eMax) eMax = eDens[k];
    const prof = radialProfile(eDens);
    const rMaxFit = Math.floor(N / 2) - BORDER - 2;
    const f = fitPowerLaw(prof, 4, rMaxFit);
    setStats({ E, W, wProf, eMax });
    setFit({ ...f, prof });
    aR.eDens = eDens;
  }, []);

  const reset = useCallback(() => {
    aR.current = initAlpha();
    setTick(0);
    setRunning(false);
    analyze(aR.current);
  }, [analyze]);

  useEffect(() => { analyze(aR.current); }, [analyze]);

  // Loop d'integration
  useEffect(() => {
    if (!running) return;
    let id = 0;
    const loop = () => {
      let a = aR.current;
      for (let b = 0; b < BATCH; b++) a = step(a);
      aR.current = a;
      setTick(t => t + BATCH);
      analyze(a);
      id = requestAnimationFrame(loop);
    };
    id = requestAnimationFrame(loop);
    return () => cancelAnimationFrame(id);
  }, [running, analyze]);

  const stepN = (n) => {
    let a = aR.current;
    for (let b = 0; b < n; b++) a = step(a);
    aR.current = a;
    setTick(t => t + n);
    analyze(a);
  };

  // ===== MAP α(x,y) — couleurs HSV by angle =====
  useEffect(() => {
    if (tab !== "alpha") return;
    const cv = cvA.current; if (!cv) return;
    const ctx = cv.getContext("2d");
    const W = cv.width, H = cv.height;
    const cell = Math.min(W, H) / N;
    const img = ctx.createImageData(W, H);
    const a = aR.current;
    for (let py = 0; py < H; py++) {
      const i = Math.floor(py / cell);
      if (i >= N) continue;
      for (let px = 0; px < W; px++) {
        const j = Math.floor(px / cell);
        if (j >= N) continue;
        const ang = a[i * N + j];
        // HSV: h = angle normalized, s=v=1
        const h = ((ang % TWO_PI) + TWO_PI) % TWO_PI / TWO_PI;
        const k = (px + py * W) * 4;
        const [r, g, b] = hsv2rgb(h, 0.85, 1.0);
        img.data[k] = r; img.data[k + 1] = g; img.data[k + 2] = b; img.data[k + 3] = 255;
      }
    }
    ctx.putImageData(img, 0, 0);
    // marqueur center
    ctx.strokeStyle = "#000"; ctx.lineWidth = 2;
    ctx.beginPath();
    ctx.arc(J0 * cell + cell / 2, I0 * cell + cell / 2, 6, 0, TWO_PI);
    ctx.stroke();
    ctx.strokeStyle = "#fff"; ctx.lineWidth = 1;
    ctx.beginPath();
    ctx.arc(J0 * cell + cell / 2, I0 * cell + cell / 2, 6, 0, TWO_PI);
    ctx.stroke();
  }, [tab, tick]);

  // ===== MAP DENSITÉ D'ENERGY =====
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
        // log scale for see the field fartain
        const v = Math.log(1 + 50 * e[i * N + j] / mx) / Math.log(51);
        const k = (px + py * W) * 4;
        // viridis-ish
        const [r, g, bl] = viridis(v);
        img.data[k] = r; img.data[k + 1] = g; img.data[k + 2] = bl; img.data[k + 3] = 255;
      }
    }
    ctx.putImageData(img, 0, 0);
  }, [tab, tick]);

  // ===== WINDING ON CONTOURS — visualisation =====
  useEffect(() => {
    if (tab !== "winding" || !stats) return;
    const cv = cvQ.current; if (!cv) return;
    const ctx = cv.getContext("2d");
    const W = cv.width, H = cv.height;
    const cell = Math.min(W, H) / N;
    ctx.fillStyle = "#080c18"; ctx.fillRect(0, 0, W, H);

    // fond : carte α en weak opacity for situer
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
        const [r, g, b] = hsv2rgb(h, 0.4, 0.5);
        img.data[k] = r; img.data[k + 1] = g; img.data[k + 2] = b; img.data[k + 3] = 255;
      }
    }
    ctx.putImageData(img, 0, 0);

    // contours measured
    const colors = ["#ff5252", "#ff9800", "#ffeb3b", "#4caf50", "#00e5ff", "#3f51b5", "#9c27b0"];
    stats.wProf.forEach(({ h, W: ww }, idx) => {
      const px = (J0 - h) * cell, py = (I0 - h) * cell;
      const sz = (2 * h) * cell;
      ctx.strokeStyle = colors[idx % colors.length];
      ctx.lineWidth = 2;
      ctx.strokeRect(px, py, sz, sz);
      // label
      ctx.fillStyle = colors[idx % colors.length];
      ctx.font = "bold 10px 'IBM Plex Mono',monospace";
      ctx.textAlign = "left";
      ctx.fillText(`h=${h}: W=${ww.toFixed(8)}`, px + sz + 4, py + 10);
    });

    // box recap
    ctx.fillStyle = "rgba(8,12,24,0.92)";
    ctx.fillRect(10, 10, 220, 60);
    ctx.strokeStyle = "#1a2540";
    ctx.strokeRect(10, 10, 220, 60);
    const ok = Math.abs(stats.W - Q_INIT) < 1e-6;
    ctx.fillStyle = ok ? "#4caf50" : "#f44336";
    ctx.font = "bold 18px 'IBM Plex Mono',monospace";
    ctx.textAlign = "left";
    ctx.fillText(`W = ${stats.W.toFixed(8)}`, 20, 36);
    ctx.fillStyle = "#7888a8";
    ctx.font = "11px 'IBM Plex Mono',monospace";
    ctx.fillText(`expected : ${Q_INIT.toFixed(1)}  (winding contour)`, 20, 56);
  }, [tab, tick, stats]);

  // ===== PROFILE RADIAL log-log =====
  useEffect(() => {
    if (tab !== "profile" || !fit || !fit.prof) return;
    const cv = cvP.current; if (!cv) return;
    const ctx = cv.getContext("2d");
    const W = cv.width, H = cv.height;
    const P = { t: 50, r: 30, b: 55, l: 75 };
    const pw = W - P.l - P.r, ph = H - P.t - P.b;
    ctx.fillStyle = "#080c18"; ctx.fillRect(0, 0, W, H);

    const prof = fit.prof.filter(p => p.e > 1e-15);
    if (prof.length === 0) return;
    const xs = prof.map(p => Math.log(p.r));
    const ys = prof.map(p => Math.log(p.e));
    const xMin = Math.min(...xs), xMax = Math.max(...xs);
    const yMin = Math.min(...ys), yMax = Math.max(...ys);
    const xRange = xMax - xMin || 1;
    const yRange = yMax - yMin || 1;
    const X = x => P.l + ((x - xMin) / xRange) * pw;
    const Y = y => P.t + ph - ((y - yMin) / yRange) * ph;

    // grid
    ctx.strokeStyle = "#151e30"; ctx.lineWidth = 0.5;
    for (let g = 0; g <= 4; g++) {
      const xx = P.l + (g / 4) * pw;
      const yy = P.t + (g / 4) * ph;
      ctx.beginPath(); ctx.moveTo(xx, P.t); ctx.lineTo(xx, P.t + ph); ctx.stroke();
      ctx.beginPath(); ctx.moveTo(P.l, yy); ctx.lineTo(P.l + pw, yy); ctx.stroke();
    }
    // axes
    ctx.strokeStyle = "#2a3a55"; ctx.lineWidth = 1;
    ctx.beginPath();
    ctx.moveTo(P.l, P.t); ctx.lineTo(P.l, P.t + ph); ctx.lineTo(P.l + pw, P.t + ph);
    ctx.stroke();

    // right of fit
    if (fit.p) {
      const slope = -fit.p, intercept = Math.log(fit.A);
      ctx.strokeStyle = "#ff9800"; ctx.lineWidth = 2; ctx.setLineDash([6, 3]);
      ctx.beginPath();
      ctx.moveTo(X(xMin), Y(intercept + slope * xMin));
      ctx.lineTo(X(xMax), Y(intercept + slope * xMax));
      ctx.stroke();
      ctx.setLineDash([]);
    }

    // points
    ctx.fillStyle = "#00e5ff";
    for (let i = 0; i < prof.length; i++) {
      ctx.beginPath();
      ctx.arc(X(xs[i]), Y(ys[i]), 3, 0, TWO_PI);
      ctx.fill();
    }

    // labels axes
    ctx.fillStyle = "#7888a8";
    ctx.font = "11px 'IBM Plex Mono',monospace";
    ctx.textAlign = "center";
    ctx.fillText("ln(r)", P.l + pw / 2, H - 12);
    ctx.save();
    ctx.translate(18, P.t + ph / 2); ctx.rotate(-Math.PI / 2);
    ctx.fillText("ln(e(r))", 0, 0);
    ctx.restore();

    // box metrics
    if (fit.p !== undefined) {
      const bx = P.l + 12, by = P.t + 12;
      ctx.fillStyle = "rgba(8,12,24,0.92)";
      ctx.fillRect(bx, by, 230, 95);
      ctx.strokeStyle = "#1a2540";
      ctx.strokeRect(bx, by, 230, 95);
      ctx.textAlign = "left";
      const ok = Math.abs(fit.p - 2) < 0.2;
      ctx.fillStyle = ok ? "#4caf50" : "#ff9800";
      ctx.font = "bold 18px 'IBM Plex Mono',monospace";
      ctx.fillText(`p = ${fit.p.toFixed(4)}`, bx + 12, by + 28);
      ctx.fillStyle = "#8899aa";
      ctx.font = "11px 'IBM Plex Mono',monospace";
      ctx.fillText(`expected : 2.0 (vortex 2D)`, bx + 12, by + 46);
      ctx.fillStyle = fit.r2 > 0.99 ? "#4caf50" : "#ff9800";
      ctx.fillText(`R² = ${fit.r2.toFixed(5)}`, bx + 12, by + 64);
      ctx.fillStyle = "#7888a8";
      ctx.fillText(`N = ${fit.n} points`, bx + 12, by + 82);
    }

    ctx.fillStyle = "#c8d4e8";
    ctx.font = "bold 13px 'IBM Plex Mono',monospace";
    ctx.textAlign = "center";
    ctx.fillText("Profile radial e(r) — log-log", W / 2, 28);
  }, [tab, fit]);

  return (
    <div style={{ fontFamily: "'IBM Plex Mono','Fira Code',monospace", background: "#060a14", color: "#b8c8e0", minHeight: "100vh", padding: "16px 20px" }}>
      <div style={{ borderBottom: "1px solid #1a2540", paddingBottom: 12, marginBottom: 14 }}>
        <h1 style={{ fontSize: 18, fontWeight: 700, color: "#dce4f0", margin: 0 }}>Drainage Lattice — Vortex isolated (Ch. 26)</h1>
        <p style={{ fontSize: 10, color: "#4a5a78", margin: "4px 0 0" }}>
          {N}×{N} · J={J} · τ={TAU} · dt={DT} · Q_init={Q_INIT} · Dirichlet boundary={BORDER} · α_i ∈ ℝ mod 2π
        </p>
      </div>
      <div style={{ display: "flex", gap: 8, marginBottom: 12, flexWrap: "wrap" }}>
        <Btn onClick={() => setRunning(true)} off={running}>{running ? "▶ Computation…" : "▶ Relaxer"}</Btn>
        <Btn onClick={() => setRunning(false)} off={!running}>⏸</Btn>
        <Btn onClick={() => stepN(500)} off={running}>+500</Btn>
        <Btn onClick={() => stepN(2000)} off={running}>+2000</Btn>
        <Btn onClick={() => analyze(aR.current)}>Analyser</Btn>
        <Btn onClick={reset}>↺</Btn>
      </div>
      <div style={{ display: "flex", gap: 0, marginBottom: 12 }}>
        {[
          ["alpha", "Carte α(x,y)"],
          ["energy", "Density e(x,y)"],
          ["winding", "Winding ∮"],
          ["profile", "Profile radial"],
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
        <div style={{ flex: "1 1 480px", minWidth: 320, maxWidth: 660 }}>
          {tab === "alpha"   && <canvas ref={cvA} width={600} height={600} style={{ width: "100%", maxWidth: 600, border: "1px solid #1a2540", borderRadius: 3, background: "#080c18" }} />}
          {tab === "energy"  && <canvas ref={cvE} width={600} height={600} style={{ width: "100%", maxWidth: 600, border: "1px solid #1a2540", borderRadius: 3, background: "#080c18" }} />}
          {tab === "winding" && <canvas ref={cvQ} width={600} height={600} style={{ width: "100%", maxWidth: 600, border: "1px solid #1a2540", borderRadius: 3, background: "#080c18" }} />}
          {tab === "profile" && <canvas ref={cvP} width={760} height={520} style={{ width: "100%", maxWidth: 760, border: "1px solid #1a2540", borderRadius: 3 }} />}
        </div>
        <div style={{ flex: "0 0 260px", fontSize: 11 }}>
          <Pn t="ÉTAT">
            <Rw l="Tick" v={tick} />
            <Rw l="dt × tick" v={(tick * DT).toFixed(2)} />
          </Pn>
          <Pn t="ENERGY">
            {stats && <>
              <Rw l="E_total" v={stats.E.toFixed(4)} />
              <Rw l="e_max" v={stats.eMax.toExponential(3)} />
            </>}
          </Pn>
          <Pn t="WINDING TOPOLOGICAL">
            <div style={{ fontSize: 9, color: "#4a5a78", marginBottom: 5 }}>
              W = (1/2π) ∮ wrap(dα) one contour
            </div>
            {stats && <>
              <Rw l="W (large contour)" v={stats.W.toFixed(8)} c={Math.abs(stats.W - Q_INIT) < 1e-6 ? "#4caf50" : "#f44336"} b />
              <Rw l="W expected" v={Q_INIT.toFixed(1)} c="#ff9800" />
              <div style={{ fontSize: 9, color: "#4a5a78", marginTop: 6, lineHeight: 1.5 }}>
                Independent of the scale : the winding is the same one all the contours englobant the center (see onglet Winding).
              </div>
            </>}
          </Pn>
          <Pn t="PROFILE e(r) ~ A/r^p">
            <div style={{ fontSize: 9, color: "#4a5a78", marginBottom: 5 }}>
              Vortex XY 2D : p = 2 expected
            </div>
            {fit && fit.p !== undefined && <>
              <Rw l="p measured" v={fit.p.toFixed(4)} c={Math.abs(fit.p - 2) < 0.2 ? "#4caf50" : "#ff9800"} b />
              <Rw l="A" v={fit.A.toExponential(3)} />
              <Rw l="R²" v={fit.r2.toFixed(5)} c={fit.r2 > 0.99 ? "#4caf50" : "#ff9800"} />
              <Rw l="Points fit" v={fit.n} />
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
        <span style={{ color: "#5a7aa0", fontWeight: 700 }}>Test 1 of the oriented sector (Ch. 26)</span> — A winding ±1 of α is it a stable state, localized, to conserved topological charge ?
        The seules rules are the relaxation locale dα/dt ∝ Σ sin(Δα) (descente of the gradient of E_orient) and the Dirichlet boundary who maintient the winding.
        Criteria of success : <span style={{ color: "#7aa0c0" }}>(1)</span> W = {Q_INIT} one all contours englobant the center, <span style={{ color: "#7aa0c0" }}>(2)</span> E_total decreases then se stabilise, <span style={{ color: "#7aa0c0" }}>(3)</span> e(r) ∼ 1/r² far of the center.
        If all three are verified, the vortex is a excitation stable of the oriented sector — building block for what follows (Coulomb, B, charge dynamics).
      </div>
    </div>
  );
}

// === HELPERS COLOR ===
function hsv2rgb(h, s, v) {
  const i = Math.floor(h * 6);
  const f = h * 6 - i;
  const p = v * (1 - s);
  const q = v * (1 - f * s);
  const t = v * (1 - (1 - f) * s);
  let r, g, b;
  switch (i % 6) {
    case 0: r = v; g = t; b = p; break;
    case 1: r = q; g = v; b = p; break;
    case 2: r = p; g = v; b = t; break;
    case 3: r = p; g = q; b = v; break;
    case 4: r = t; g = p; b = v; break;
    case 5: r = v; g = p; b = q; break;
    default: r = 0; g = 0; b = 0;
  }
  return [Math.round(r * 255), Math.round(g * 255), Math.round(b * 255)];
}

function viridis(t) {
  // approx viridis simple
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

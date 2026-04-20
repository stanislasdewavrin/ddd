// ============================================================
// Original author: Stanislas Dewavrin
// Discrete Dynamic Drainage (DDD) — https://github.com/stanislasdewavrin/ddd
// ============================================================

import { useState, useEffect, useRef, useCallback } from "react";

// ============================================================
// DRAINAGE LATTICE — VORTEX: 5 INITIALIZATION SCENARIOS
// ============================================================
//
// Objectif : show thau vortex does not are not a construction
// artificielle flat by l'init analytical, but of the objects
// topologically forced from than a constrained the requests.
//
// Sc.1 — Analytical + coherent boundary (W=1)
//        Baseline. Vortex pur, equilibrium immediate, p≈2.
//
// Sc.2 — Disorder + coherent boundary (W=1)
//        Test crucial : the lattice MUST generate a vortex for
//        satisfaire the topological constraint of the boundary.
//        One observe a energy descent spectaculaire and
//        l'self-organization of the defects.
//
// Sc.3 — Disorder + free boundary
//        Contre-test : without constrained, the system s'uniformise.
//        The winding global drifts (the defects sortent by the boundary).
//
// Sc.4 — Disorder + free boundary + tracking
//        Variant of 3 with curve N_vortex(t).
//
// Sc.5 — Disorder + coherent boundary (W=2)
//        Test of quantization : the boundary imposes W=2. The system
//        does not fewt not reach W=1.5. The charge totale is integer
//        by construction topological.
//
// NB : the dynamics of gradient descent pur remains often trapped
// in of the states metastable (pairs vortex/antivortex distant who
// does not fewvent not se meet). It is physique, not a bug — it
// confirme thau defects are topologically protected.
// ============================================================

const N = 121;
const J = 1.0;
const TAU = 1.0;
const DT = 0.15;
const BORDER = 4;
const TWO_PI = 2 * Math.PI;
const PI = Math.PI;

const I0 = (N - 1) / 2;
const J0 = (N - 1) / 2;

const SCENARIOS = {
  s1: { label: "1. Analytical + boundary W=1",   desc: "Vortex pur. Baseline." },
  s2: { label: "2. Chaos + boundary W=1",        desc: "Emergence forced by the topology of the boundary." },
  s3: { label: "3. Chaos + free boundary",      desc: "Without constrained → uniformisation. Winding drifts." },
  s4: { label: "4. Chaos libre + tracking",  desc: "Like 3, with curve N_vortex(t)." },
  s5: { label: "5. Chaos + boundary W=2",        desc: "Quantization : the system does not fewt not avoir W=1.5." },
};

// PRNG deterministic (mulberry32) — so thau runs soient reproductibles
function makeRng(seed) {
  let s = seed >>> 0;
  return () => {
    s += 0x6D2B79F5;
    let t = s;
    t = Math.imul(t ^ (t >>> 15), t | 1);
    t ^= t + Math.imul(t ^ (t >>> 7), t | 61);
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

function wrap(x) {
  let y = x - TWO_PI * Math.floor((x + PI) / TWO_PI);
  if (y <= -PI) y += TWO_PI;
  return y;
}

// Init : per scenario, reruns {alpha, bd}
function initScenario(s, seed) {
  const rng = makeRng(seed);
  const a = new Float64Array(N * N);
  const bd = new Uint8Array(N * N);
  const W = (s === "s5") ? 2 : 1;
  const useBorder = (s !== "s3" && s !== "s4");
  const useChaos = (s !== "s1");

  for (let i = 0; i < N; i++) {
    for (let j = 0; j < N; j++) {
      const k = i * N + j;
      const onBorder = (i < BORDER || j < BORDER || i >= N - BORDER || j >= N - BORDER);
      if (useBorder && onBorder) {
        a[k] = W * Math.atan2(i - I0, j - J0);
        bd[k] = 1;
      } else if (useChaos) {
        a[k] = (rng() - 0.5) * TWO_PI;
      } else {
        a[k] = W * Math.atan2(i - I0, j - J0);
      }
    }
  }
  return { alpha: a, bd };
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

function step(alpha, bd, T) {
  const nn = N * N;
  initNB();
  const na = new Float64Array(nn);
  // amplitude of the bruit Langevin (Euler-Maruyama) : √(2 T dt / τ)
  const sigma = T > 0 ? Math.sqrt(2 * T * DT / TAU) : 0;
  for (let k = 0; k < nn; k++) {
    if (bd[k]) { na[k] = alpha[k]; continue; }
    const cnt = _nbCnt[k], base = k * 4;
    let force = 0;
    const ak = alpha[k];
    for (let n = 0; n < cnt; n++) force += Math.sin(alpha[_nbIdx[base + n]] - ak);
    let v = ak + DT * (J / TAU) * force;
    if (sigma > 0) {
      // Box-Muller for a sample gaussian
      const u1 = Math.random() || 1e-12;
      const u2 = Math.random();
      const g = Math.sqrt(-2 * Math.log(u1)) * Math.cos(2 * Math.PI * u2);
      v += sigma * g;
    }
    na[k] = v;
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

// Charges of plaquette : detects the vortex localized (sauts of phase > π)
// This measure RETURNS 0 one a vortex spread/smooth (cf. discussion test 1)
// but reruns ±1 one the defects ponctuels who apparaissent in the chaos initial.
function plaquetteCharges(alpha) {
  const M = N - 1;
  const q = new Float64Array(M * M);
  for (let i = 0; i < M; i++) {
    for (let j = 0; j < M; j++) {
      const a00 = alpha[i * N + j];
      const a01 = alpha[i * N + (j + 1)];
      const a11 = alpha[(i + 1) * N + (j + 1)];
      const a10 = alpha[(i + 1) * N + j];
      const s = wrap(a01 - a00) + wrap(a11 - a01) + wrap(a10 - a11) + wrap(a00 - a10);
      q[i * M + j] = s / TWO_PI;
    }
  }
  return q;
}

function countVortices(qPlaq) {
  let n = 0;
  for (let k = 0; k < qPlaq.length; k++) if (Math.abs(qPlaq[k]) > 0.5) n++;
  return n;
}

// Winding one contour englobant — capture also the vortex spread
function windingOnSquare(alpha, half) {
  const iMin = Math.floor(I0 - half), iMax = Math.floor(I0 + half);
  const jMin = Math.floor(J0 - half), jMax = Math.floor(J0 + half);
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

// Profile radial averaged around the center of the grid
function radialProfile(eDens) {
  const RMAX = Math.floor(N / 2) - BORDER - 1;
  const sum = new Float64Array(RMAX + 1);
  const cnt = new Int32Array(RMAX + 1);
  for (let i = BORDER; i < N - BORDER; i++) {
    for (let j = BORDER; j < N - BORDER; j++) {
      const di = i - I0, dj = j - J0;
      const r = Math.round(Math.sqrt(di * di + dj * dj));
      if (r <= RMAX) { sum[r] += eDens[i * N + j]; cnt[r]++; }
    }
  }
  const prof = [];
  for (let r = 1; r <= RMAX; r++) if (cnt[r] > 0) prof.push({ r, e: sum[r] / cnt[r] });
  return prof;
}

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
// COMPONENT
// ============================================================

export default function VortexScenarios() {
  const [scenario, setScenario] = useState("s1");
  const [seed, setSeed] = useState(42);
  const [temperature, setTemperature] = useState(0);
  const [tab, setTab] = useState("alpha");
  const [tick, setTick] = useState(0);
  const [running, setRunning] = useState(false);
  const [stats, setStats] = useState(null);
  const [fit, setFit] = useState(null);
  const [history, setHistory] = useState([]); // for scenario 4

  const aR = useRef(null);
  const bdR = useRef(null);
  const cvA = useRef(null);
  const cvE = useRef(null);
  const cvW = useRef(null);
  const cvP = useRef(null);

  const analyze = useCallback((alpha) => {
    const E = totalEnergy(alpha);
    const eDens = energyDensity(alpha);
    const qPlaq = plaquetteCharges(alpha);
    const nVortex = countVortices(qPlaq);
    // winding one large contour : capte the topological charge globale
    const halfMax = Math.floor(N / 2) - BORDER - 1;
    const Wglobal = windingOnSquare(alpha, halfMax);
    let eMax = 0;
    for (let k = 0; k < eDens.length; k++) if (eDens[k] > eMax) eMax = eDens[k];
    const prof = radialProfile(eDens);
    const f = fitPowerLaw(prof, 4, halfMax - 1);
    setStats({ E, eMax, nVortex, Wglobal });
    setFit({ ...f, prof });
    aR.eDens = eDens;
    aR.qPlaq = qPlaq;
  }, []);

  const reinit = useCallback(() => {
    const { alpha, bd } = initScenario(scenario, seed);
    aR.current = alpha;
    bdR.current = bd;
    setTick(0);
    setRunning(false);
    setHistory([]);
    analyze(alpha);
  }, [scenario, seed, analyze]);

  useEffect(() => { reinit(); }, [reinit]);

  // Loop of relaxation
  useEffect(() => {
    if (!running) return;
    let id = 0;
    const loop = () => {
      let a = aR.current;
      const bd = bdR.current;
      const BATCH = 30;
      for (let b = 0; b < BATCH; b++) a = step(a, bd, temperature);
      aR.current = a;
      const newTick = tick + BATCH;
      setTick(newTick);
      analyze(a);
      // historique for scenario 4
      if (scenario === "s4") {
        const q = plaquetteCharges(a);
        const nv = countVortices(q);
        setHistory(h => {
          const nh = [...h, { t: newTick, n: nv }];
          if (nh.length > 500) nh.shift();
          return nh;
        });
      }
      id = requestAnimationFrame(loop);
    };
    id = requestAnimationFrame(loop);
    return () => cancelAnimationFrame(id);
  }, [running, tick, scenario, temperature, analyze]);

  const stepN = (n) => {
    let a = aR.current;
    const bd = bdR.current;
    for (let b = 0; b < n; b++) a = step(a, bd, temperature);
    aR.current = a;
    setTick(t => t + n);
    analyze(a);
  };

  // ===== MAP α(x,y) =====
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

    // arrows under-sampled
    const stride = 7;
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
    // marquer the vortex detected
    if (aR.qPlaq) {
      const M = N - 1;
      for (let i = 0; i < M; i++) {
        for (let j = 0; j < M; j++) {
          const v = aR.qPlaq[i * M + j];
          if (Math.abs(v) > 0.5) {
            const cx = (j + 0.5) * cell + cell / 2;
            const cy = (i + 0.5) * cell + cell / 2;
            ctx.strokeStyle = v > 0 ? "#ff0040" : "#00aaff";
            ctx.lineWidth = 2;
            ctx.beginPath(); ctx.arc(cx, cy, 5, 0, TWO_PI); ctx.stroke();
          }
        }
      }
    }
  }, [tab, tick]);

  // ===== DENSITÉ =====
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
  }, [tab, tick]);

  // ===== WINDING — for s4 it is the curve N_vortex(t), otherwise display of Wglobal =====
  useEffect(() => {
    if (tab !== "winding") return;
    const cv = cvW.current; if (!cv) return;
    const ctx = cv.getContext("2d");
    const W = cv.width, H = cv.height;
    ctx.fillStyle = "#080c18"; ctx.fillRect(0, 0, W, H);

    if (scenario === "s4" && history.length > 1) {
      // curve N_vortex(t)
      const P = { t: 50, r: 30, b: 50, l: 70 };
      const pw = W - P.l - P.r, ph = H - P.t - P.b;
      const xMin = 0, xMax = history[history.length - 1].t || 1;
      const yMax = Math.max(...history.map(h => h.n), 10);
      const X = x => P.l + (x / xMax) * pw;
      const Y = y => P.t + ph - (y / yMax) * ph;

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

      ctx.strokeStyle = "#00e5ff"; ctx.lineWidth = 2;
      ctx.beginPath();
      history.forEach((h, i) => {
        const x = X(h.t), y = Y(h.n);
        if (i === 0) ctx.moveTo(x, y); else ctx.lineTo(x, y);
      });
      ctx.stroke();

      ctx.fillStyle = "#7888a8";
      ctx.font = "11px 'IBM Plex Mono',monospace";
      ctx.textAlign = "center";
      ctx.fillText("tick", P.l + pw / 2, H - 12);
      ctx.save();
      ctx.translate(18, P.t + ph / 2); ctx.rotate(-Math.PI / 2);
      ctx.fillText("N_vortex", 0, 0);
      ctx.restore();

      ctx.fillStyle = "#c8d4e8";
      ctx.font = "bold 13px 'IBM Plex Mono',monospace";
      ctx.textAlign = "center";
      ctx.fillText("Decay of the vortex transitoires (Sc.4)", W / 2, 28);
      ctx.font = "11px 'IBM Plex Mono',monospace";
      ctx.fillStyle = "#5878a0";
      ctx.fillText(`N_vortex current : ${history[history.length-1].n}`, W / 2, H - 30);
    } else {
      // display simple of the winding global
      ctx.fillStyle = "#c8d4e8";
      ctx.font = "bold 14px 'IBM Plex Mono',monospace";
      ctx.textAlign = "center";
      ctx.fillText("Winding one large contour", W / 2, 60);
      ctx.font = "bold 60px 'IBM Plex Mono',monospace";
      const W_target = scenario === "s5" ? 2 : (scenario === "s3" || scenario === "s4") ? null : 1;
      const Wval = stats ? stats.Wglobal : null;
      const ok = Wval !== null && W_target !== null && Math.abs(Wval - W_target) < 0.05;
      ctx.fillStyle = ok ? "#4caf50" : (W_target === null ? "#00e5ff" : "#ff9800");
      ctx.fillText(Wval !== null ? Wval.toFixed(4) : "—", W / 2, H / 2);
      ctx.font = "13px 'IBM Plex Mono',monospace"; ctx.fillStyle = "#5878a0";
      ctx.fillText(W_target !== null ? `expected : ${W_target}` : "free boundary — not of winding constrained", W / 2, H / 2 + 50);
      // n vortex
      ctx.font = "12px 'IBM Plex Mono',monospace"; ctx.fillStyle = "#7888a8";
      ctx.fillText(`Defects ponctuels detected (plaquette) : ${stats ? stats.nVortex : 0}`, W / 2, H - 40);
    }
  }, [tab, tick, scenario, history, stats]);

  // ===== PROFILE RADIAL =====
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
    const X = x => P.l + ((x - xMin) / (xMax - xMin || 1)) * pw;
    const Y = y => P.t + ph - ((y - yMin) / (yMax - yMin || 1)) * ph;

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

    if (fit.p !== undefined) {
      const slope = -fit.p, intercept = Math.log(fit.A);
      ctx.strokeStyle = "#ff9800"; ctx.lineWidth = 2; ctx.setLineDash([6, 3]);
      ctx.beginPath();
      ctx.moveTo(X(xMin), Y(intercept + slope * xMin));
      ctx.lineTo(X(xMax), Y(intercept + slope * xMax));
      ctx.stroke();
      ctx.setLineDash([]);
    }
    ctx.fillStyle = "#00e5ff";
    for (let i = 0; i < prof.length; i++) {
      ctx.beginPath();
      ctx.arc(X(xs[i]), Y(ys[i]), 3, 0, TWO_PI); ctx.fill();
    }
    ctx.fillStyle = "#7888a8"; ctx.font = "11px 'IBM Plex Mono',monospace"; ctx.textAlign = "center";
    ctx.fillText("ln(r)", P.l + pw / 2, H - 12);
    ctx.save();
    ctx.translate(18, P.t + ph / 2); ctx.rotate(-Math.PI / 2);
    ctx.fillText("ln(e(r))", 0, 0);
    ctx.restore();

    if (fit.p !== undefined) {
      const bx = P.l + 12, by = P.t + 12;
      ctx.fillStyle = "rgba(8,12,24,0.94)";
      ctx.fillRect(bx, by, 240, 95);
      ctx.strokeStyle = "#1a2540";
      ctx.strokeRect(bx, by, 240, 95);
      ctx.textAlign = "left";
      const expectedP = scenario === "s5" ? "≈ 2 (×4 prefac.)" : "≈ 2";
      const ok = scenario !== "s3" && scenario !== "s4" && Math.abs(fit.p - 2) < 0.4;
      ctx.fillStyle = ok ? "#4caf50" : "#ff9800";
      ctx.font = "bold 18px 'IBM Plex Mono',monospace";
      ctx.fillText(`p = ${fit.p.toFixed(4)}`, bx + 12, by + 28);
      ctx.fillStyle = "#8899aa";
      ctx.font = "11px 'IBM Plex Mono',monospace";
      ctx.fillText(`expected : ${expectedP}`, bx + 12, by + 46);
      ctx.fillStyle = fit.r2 > 0.99 ? "#4caf50" : fit.r2 > 0.9 ? "#ff9800" : "#f44336";
      ctx.fillText(`R² = ${fit.r2.toFixed(5)}`, bx + 12, by + 64);
      ctx.fillStyle = "#7888a8";
      ctx.fillText(`N = ${fit.n} points`, bx + 12, by + 82);
    }
    ctx.fillStyle = "#c8d4e8"; ctx.font = "bold 13px 'IBM Plex Mono',monospace"; ctx.textAlign = "center";
    ctx.fillText("Profile radial e(r) — log-log", W / 2, 28);
  }, [tab, fit, scenario]);

  return (
    <div style={{ fontFamily: "'IBM Plex Mono','Fira Code',monospace", background: "#060a14", color: "#b8c8e0", minHeight: "100vh", padding: "16px 20px" }}>
      <div style={{ borderBottom: "1px solid #1a2540", paddingBottom: 12, marginBottom: 14 }}>
        <h1 style={{ fontSize: 18, fontWeight: 700, color: "#dce4f0", margin: 0 }}>Drainage Lattice — Vortex : 5 scenarios d'init (Ch. 26)</h1>
        <p style={{ fontSize: 10, color: "#4a5a78", margin: "4px 0 0" }}>
          {N}×{N} · J={J} · τ={TAU} · dt={DT} · boundary={BORDER} · {SCENARIOS[scenario].desc}
        </p>
      </div>

      {/* Selector of scenario */}
      <div style={{ display: "flex", gap: 6, marginBottom: 10, flexWrap: "wrap" }}>
        {Object.entries(SCENARIOS).map(([k, { label }]) => (
          <button key={k} onClick={() => setScenario(k)} disabled={running} style={{
            padding: "8px 12px",
            background: scenario === k ? "#1a2540" : "#0a0e1a",
            color: scenario === k ? "#00e5ff" : "#5878a0",
            border: scenario === k ? "1px solid #00e5ff" : "1px solid #1a2540",
            cursor: running ? "default" : "pointer",
            fontSize: 11,
            fontFamily: "inherit",
            borderRadius: 3,
          }}>{label}</button>
        ))}
      </div>

      <div style={{ display: "flex", gap: 8, marginBottom: 12, flexWrap: "wrap", alignItems: "center" }}>
        <Btn onClick={() => setRunning(true)} off={running}>{running ? "▶ Computation…" : "▶ Relaxer"}</Btn>
        <Btn onClick={() => setRunning(false)} off={!running}>⏸</Btn>
        <Btn onClick={() => stepN(500)} off={running}>+500</Btn>
        <Btn onClick={() => stepN(2000)} off={running}>+2000</Btn>
        <Btn onClick={reinit} off={running}>↺ Reset</Btn>
        <div style={{ width: 1, height: 24, background: "#1a2540", margin: "0 4px" }} />
        <span style={{ fontSize: 11, color: "#5878a0" }}>Seed :</span>
        <input type="number" value={seed} onChange={e => setSeed(parseInt(e.target.value) || 0)}
          disabled={running}
          style={{
            width: 70, padding: "5px 8px",
            background: "#0a0e1a", color: "#7aa0c0",
            border: "1px solid #1a2540", borderRadius: 3,
            fontFamily: "inherit", fontSize: 11
          }} />
        <div style={{ width: 1, height: 24, background: "#1a2540", margin: "0 4px" }} />
        <span style={{ fontSize: 11, color: "#5878a0" }}>T = {temperature.toFixed(2)}</span>
        <input type="range" min="0" max="0.6" step="0.01" value={temperature}
          onChange={e => setTemperature(parseFloat(e.target.value))}
          style={{ width: 140 }} />
        <button onClick={() => setTemperature(0)} disabled={temperature === 0} style={{
          padding: "5px 10px",
          background: temperature === 0 ? "#0a0e1a" : "#141e34",
          color: temperature === 0 ? "#2a3a50" : "#7aa0c0",
          border: "1px solid #1a2540", borderRadius: 3,
          cursor: temperature === 0 ? "default" : "pointer",
          fontSize: 10, fontFamily: "inherit"
        }}>T=0</button>
      </div>

      <div style={{ display: "flex", gap: 0, marginBottom: 12 }}>
        {[
          ["alpha",   "Carte α(x,y)"],
          ["energy",  "Density e(x,y)"],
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
          {tab === "winding" && <canvas ref={cvW} width={600} height={600} style={{ width: "100%", maxWidth: 600, border: "1px solid #1a2540", borderRadius: 3, background: "#080c18" }} />}
          {tab === "profile" && <canvas ref={cvP} width={760} height={520} style={{ width: "100%", maxWidth: 760, border: "1px solid #1a2540", borderRadius: 3 }} />}
        </div>
        <div style={{ flex: "0 0 280px", fontSize: 11 }}>
          <Pn t="ÉTAT">
            <Rw l="Tick" v={tick} />
            <Rw l="Scenario" v={scenario.toUpperCase()} c="#00e5ff" />
            <Rw l="Temperature" v={temperature.toFixed(3)} c={temperature === 0 ? "#5878a0" : "#ff9800"} />
          </Pn>
          <Pn t="ENERGY">
            {stats && <>
              <Rw l="E_total" v={stats.E.toFixed(4)} b />
              <Rw l="e_max" v={stats.eMax.toExponential(3)} />
            </>}
          </Pn>
          <Pn t="DÉFAUTS TOPOLOGICAL">
            <div style={{ fontSize: 9, color: "#4a5a78", marginBottom: 5 }}>
              vortex localized (plaquette) + winding global (contour)
            </div>
            {stats && <>
              <Rw l="N_vortex (plaq.)" v={stats.nVortex} c={stats.nVortex > 5 ? "#ff9800" : "#4caf50"} b />
              <Rw l="W global (∮)" v={stats.Wglobal !== null ? stats.Wglobal.toFixed(4) : "—"} c="#00e5ff" b />
            </>}
          </Pn>
          <Pn t="PROFILE e(r) ~ A/r^p">
            <div style={{ fontSize: 9, color: "#4a5a78", marginBottom: 5 }}>
              p ≈ 2 expected for vortex pur
            </div>
            {fit && fit.p !== undefined && <>
              <Rw l="p measured" v={fit.p.toFixed(4)} c={Math.abs(fit.p - 2) < 0.4 ? "#4caf50" : "#ff9800"} b />
              <Rw l="R²" v={fit.r2.toFixed(5)} c={fit.r2 > 0.99 ? "#4caf50" : "#ff9800"} />
              <Rw l="N points" v={fit.n} />
            </>}
          </Pn>
          <Pn t="READING DU SCENARIO">
            <div style={{ fontSize: 10, color: "#7898b8", lineHeight: 1.5 }}>
              {scenario === "s1" && "Reference. Init analytical pure. The profile 1/r² is presque immediate, juste smoothed by the dynamics."}
              {scenario === "s2" && "Init disordered to the interior, boundary frozen en winding 1. The lattice MUST create a vortex for respecter the topology. Many of defects at the start, who s'annihilent by pairs. Remains a fond metastable because the pairs distant does not se rencontrent not."}
              {scenario === "s3" && "Boundary libre. Without constrained, the system s'uniformise. The winding global drifts : the defects s'evacuate by the boundaries."}
              {scenario === "s4" && "Like 3, but l'onglet Winding shows the curve N_vortex(t). Demo visuelle of the annihilation by pairs en regime XY classical."}
              {scenario === "s5" && "Boundary frozen en winding 2. The system does not fewt not reach W=1.5. The quantization of the charge totale is imposed by the topology."}
            </div>
          </Pn>
          <Pn t="LOCAL PHYSICS">
            <div style={{ fontSize: 9, color: "#5a7a98", lineHeight: 1.7, fontStyle: "italic" }}>
              E = Σ J[1−cos(α_j−α_i)]<br />
              dα/dt = (J/τ) Σ sin(Δα)<br />
              {scenario !== "s3" && scenario !== "s4" ? "Boundary α frozen (Dirichlet)" : "Boundary libre (relaxe)"}<br />
              None autre rule
            </div>
          </Pn>
        </div>
      </div>

      <div style={{ marginTop: 16, padding: 12, background: "#0a0e1c", border: "1px solid #151e30", borderRadius: 3, fontSize: 10, color: "#3a5070", lineHeight: 1.7 }}>
        <span style={{ color: "#5a7aa0", fontWeight: 700 }}>Test : the vortex are-they of the artefacts d'init or of the objects natifs ?</span> — Sc.1 (analytical) sert of reference.
        Sc.2 shows thau lattice creates d'itself a vortex from than a boundary topologically no trivial the requests, to partir of a chaos absolute.
        Sc.3/4 montrent qu'at the inverse, without constrained, the system relaxe toward the oneiforme. Sc.5 shows the quantization : not of winding fractionnaire possible.
        <br /><br />
        <span style={{ color: "#5a7aa0", fontWeight: 700 }}>Bruit thermique (T)</span> — incarne the fluctuations of the empty of the §24.6 : the lattice is not never silencieuse.
        À T=0 the dynamics is a gradient descent pure and remains trapped in of the states metastable. Increase T permet aux pairs
        vortex/antivortex distant of se meet and s'annihiler, and of converger toward the true state fundamental. One the Sc.5 to T≈0.30,
        the system reaches the prediction theoretical : <span style={{ color: "#7aa0c0" }}>2 vortex of charge 1 chacun</span>, never 1 vortex of charge 2 (because E ∝ q²).
        À T too much high, one between in the regime disordered of Kosterlitz-Thouless where the vortex se dissocient.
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

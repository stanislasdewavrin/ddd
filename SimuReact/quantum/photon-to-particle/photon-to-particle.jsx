// ============================================================
// Original author: Stanislas Dewavrin
// Discrete Dynamic Drainage (DDD) — https://github.com/stanislasdewavrin/ddd
// ============================================================

import { useState, useEffect, useRef, useCallback } from "react";

// ============================================================
// WAVE DRAINAGE LATTICE — FROM PHOTON TO PARTICLE
// ============================================================
//
// The lattice propagates by default. A excitation localized (wave packet
// gaussian) travels to c = √J when it has low amplitude.
//
// When one increases l'amplitude, l'excitation drains the scalar R
// (the "reserve" of the lattice). The stiffness locale c²(R) = J·χ(R)² baisse
// in the drained regions, so the propagation y slows.
//
// Per l'amplitude initiale :
//   - weak (~0.1)  : photon light who travels presque librement
//   - mean (~0.3) : photon "heavy" who slows progressively
//   - strong (~0.8)   : self-trapping, l'excitation devient stationary
//
// The mass is not postulated. It emerges of the resistance thau lattice
// oppose to its propre propagation, there where it is appauvrie.
// ============================================================

const N = 201;
const J = 1.0;
const DT = 0.05;
const BORDER = 4;

const R0 = 1.0;
const R_MIN = 0.005;
const ALPHA_R = 0.15;
const F_MAX = 0.02;
const BUFFER_WIDTH = 30;
const BUFFER_RATE = 0.1;
const BATCH = 4;

const TWO_PI = 2 * Math.PI;
const I0 = (N - 1) / 2;
const J0_INIT = 50;          // initial position of the packet
const K0_PORT = TWO_PI / 12; // carrier wavelength
const SIGMA_INIT = 10;       // width of the packet
const C_THEO = Math.sqrt(J);

// ===== PRECOMPUTED STRUCTURES =====
let _br = null;
function bufferRates() {
  if (_br) return _br;
  _br = new Float64Array(N * N);
  for (let i = 0; i < N; i++)
    for (let j = 0; j < N; j++) {
      const d = Math.min(i, j, N - 1 - i, N - 1 - j);
      if (d < BUFFER_WIDTH) {
        const t = 1 - d / BUFFER_WIDTH;
        _br[i * N + j] = BUFFER_RATE * t * t;
      }
    }
  return _br;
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

// ===== INIT =====
// Packet 2D really localized : envelope gaussianne one i ET one j,
// carrier cos(k0·(j−j0)) who propagates toward +j to c=√J
function initPacket(amp, k0, j0, i0, sigma) {
  const a = new Float64Array(N * N);
  const v = new Float64Array(N * N);
  // for l'momentum initial : v = -∂α/∂j · c (propagates toward +j)
  // ∂α/∂j of a product env_i(i)·env_j(j)·cos(k0(j-j0)) 
  //   = env_i(i) · [env_j'(j)·cos + env_j(j)·(-k0·sin)]
  // env_j(j) = exp(-(j-j0)²/(2σ²))
  // env_j'(j) = -(j-j0)/σ² · env_j(j)
  for (let i = 0; i < N; i++) {
    const env_i = Math.exp(-Math.pow(i - i0, 2) / (2 * sigma * sigma));
    for (let j = 0; j < N; j++) {
      const dj = j - j0;
      const env_j = Math.exp(-dj * dj / (2 * sigma * sigma));
      const env = env_i * env_j;
      const cs = Math.cos(k0 * dj);
      const sn = Math.sin(k0 * dj);
      a[i * N + j] = amp * env * cs;
      // derivative with respect to j (analytical for bonne precision)
      const denvdj = (-dj / (sigma * sigma)) * env;
      const dadj = amp * (denvdj * cs - env * k0 * sn);
      v[i * N + j] = -dadj * C_THEO;
    }
  }
  return { a, v };
}

function initR() {
  const r = new Float64Array(N * N);
  r.fill(R0);
  return r;
}

function chi(R) {
  const c = (R - R_MIN) / (R0 - R_MIN);
  return c < 0 ? 0 : c;
}

// ===== DYNAMICS α (equation d'wave, coupling modulated by R) =====
function stepWave(a, v, R, dt, kappa, periodic) {
  const nn = N * N;
  // precomputation of chi(R) one all the nodes
  const g = new Float64Array(nn);
  for (let k = 0; k < nn; k++) {
    let c = (R[k] - R_MIN) / (R0 - R_MIN);
    if (c < 0) c = 0;
    g[k] = c;
  }
  // force locale = Σ J_lien · sin(α_voisin − α_self)
  // J_lien = J · g(self) · g(neighbor)
  const f = new Float64Array(nn);
  for (let i = 0; i < N; i++) {
    for (let j = 0; j < N; j++) {
      const k = i * N + j;
      const ak = a[k];
      const gk = g[k];
      let force = 0;
      // neighbor top
      if (i > 0) {
        const nk = (i - 1) * N + j;
        force += J * gk * g[nk] * Math.sin(a[nk] - ak);
      } else if (periodic) {
        const nk = (N - 1) * N + j;
        force += J * gk * g[nk] * Math.sin(a[nk] - ak);
      }
      // neighbor bottom
      if (i < N - 1) {
        const nk = (i + 1) * N + j;
        force += J * gk * g[nk] * Math.sin(a[nk] - ak);
      } else if (periodic) {
        const nk = 0 * N + j;
        force += J * gk * g[nk] * Math.sin(a[nk] - ak);
      }
      // neighbor left
      if (j > 0) {
        const nk = i * N + (j - 1);
        force += J * gk * g[nk] * Math.sin(a[nk] - ak);
      } else if (periodic) {
        const nk = i * N + (N - 1);
        force += J * gk * g[nk] * Math.sin(a[nk] - ak);
      }
      // neighbor droit
      if (j < N - 1) {
        const nk = i * N + (j + 1);
        force += J * gk * g[nk] * Math.sin(a[nk] - ak);
      } else if (periodic) {
        const nk = i * N + 0;
        force += J * gk * g[nk] * Math.sin(a[nk] - ak);
      }
      f[k] = force;
    }
  }
  // integration symplectique : v += dt·f, then a += dt·v
  const v_new = new Float64Array(nn);
  const a_new = new Float64Array(nn);
  for (let k = 0; k < nn; k++) {
    v_new[k] = v[k] + dt * f[k];
    a_new[k] = a[k] + dt * v_new[k];
  }
  return { a: a_new, v: v_new };
}

// density d'energy of alignement (by node)
function alphaEnergyDensity(a, periodic) {
  const nn = N * N;
  const e = new Float64Array(nn);
  for (let i = 0; i < N; i++) {
    for (let j = 0; j < N; j++) {
      const k = i * N + j;
      let s = 0;
      // 4 neighbors, periodic si requested
      const im = i > 0 ? i - 1 : (periodic ? N - 1 : -1);
      const ip = i < N - 1 ? i + 1 : (periodic ? 0 : -1);
      const jm = j > 0 ? j - 1 : (periodic ? N - 1 : -1);
      const jp = j < N - 1 ? j + 1 : (periodic ? 0 : -1);
      if (im >= 0) s += J * (1 - Math.cos(a[im * N + j] - a[k]));
      if (ip >= 0) s += J * (1 - Math.cos(a[ip * N + j] - a[k]));
      if (jm >= 0) s += J * (1 - Math.cos(a[i * N + jm] - a[k]));
      if (jp >= 0) s += J * (1 - Math.cos(a[i * N + jp] - a[k]));
      e[k] = s * 0.5;
    }
  }
  return e;
}

// ===== DYNAMICS R =====
function rStep(R, eAlpha, kappa, dt, periodic) {
  const nn = N * N;
  const brs = bufferRates();
  const delta = new Float64Array(nn);
  for (let k = 0; k < nn; k++) delta[k] = R0 - R[k];

  const drain = new Float64Array(nn);
  for (let k = 0; k < nn; k++) {
    let cR = (R[k] - R_MIN) / (R0 - R_MIN);
    if (cR < 0) cR = 0;
    drain[k] = kappa * eAlpha[k] * cR * cR * dt;
  }

  // flux locaux : each even processed once
  const fn = new Float64Array(nn);
  for (let i = 0; i < N; i++) {
    for (let j = 0; j < N; j++) {
      const k = i * N + j;
      const dk = delta[k];
      // neighbor top
      let nk;
      if (i > 0) nk = (i - 1) * N + j;
      else if (periodic) nk = (N - 1) * N + j;
      else nk = -1;
      if (nk >= 0) {
        const diff = dk - delta[nk];
        if (diff > 0) {
          let ff = diff * ALPHA_R;
          if (ff > F_MAX) ff = F_MAX;
          fn[k] += ff; fn[nk] -= ff;
        }
      }
      // neighbor bottom
      if (i < N - 1) nk = (i + 1) * N + j;
      else if (periodic) nk = 0 * N + j;
      else nk = -1;
      if (nk >= 0) {
        const diff = dk - delta[nk];
        if (diff > 0) {
          let ff = diff * ALPHA_R;
          if (ff > F_MAX) ff = F_MAX;
          fn[k] += ff; fn[nk] -= ff;
        }
      }
      // neighbor left
      if (j > 0) nk = i * N + (j - 1);
      else if (periodic) nk = i * N + (N - 1);
      else nk = -1;
      if (nk >= 0) {
        const diff = dk - delta[nk];
        if (diff > 0) {
          let ff = diff * ALPHA_R;
          if (ff > F_MAX) ff = F_MAX;
          fn[k] += ff; fn[nk] -= ff;
        }
      }
      // neighbor droit
      if (j < N - 1) nk = i * N + (j + 1);
      else if (periodic) nk = i * N + 0;
      else nk = -1;
      if (nk >= 0) {
        const diff = dk - delta[nk];
        if (diff > 0) {
          let ff = diff * ALPHA_R;
          if (ff > F_MAX) ff = F_MAX;
          fn[k] += ff; fn[nk] -= ff;
        }
      }
    }
  }

  const ng = new Float64Array(nn);
  for (let k = 0; k < nn; k++) ng[k] = R[k] + fn[k] - drain[k];
  // buffer of boundary only in mode rebond (not en periodic)
  if (!periodic) {
    for (let k = 0; k < nn; k++) {
      const r = brs[k];
      if (r > 0) ng[k] += r * (R0 - ng[k]);
    }
  }
  for (let k = 0; k < nn; k++) {
    if (ng[k] < R_MIN) ng[k] = R_MIN;
    else if (ng[k] > R0) ng[k] = R0;
  }
  return ng;
}

// ===== OBSERVABLES =====
function measurePacket(a) {
  // intensity = α² one every the grid
  let total = 0, sumJ = 0, ampMax = 0;
  for (let i = 0; i < N; i++) {
    for (let j = 0; j < N; j++) {
      const v = a[i * N + j];
      const inten = v * v;
      total += inten;
      sumJ += inten * j;
      const av = Math.abs(v);
      if (av > ampMax) ampMax = av;
    }
  }
  if (total < 1e-15) return { centroid: null, ampMax: 0, total: 0 };
  const centroid = sumJ / total;
  return { centroid, ampMax, total };
}

function totalDeficit(R) {
  let s = 0;
  for (let k = 0; k < R.length; k++) s += R0 - R[k];
  return s;
}

function rMin(R) {
  let m = R0;
  for (let k = 0; k < R.length; k++) if (R[k] < m) m = R[k];
  return m;
}

// ============================================================
// COMPONENT
// ============================================================

export default function PhotonToParticle() {
  const [amp, setAmp] = useState(0.1);
  const [kappa, setKappa] = useState(10.0);
  const [sigma, setSigma] = useState(12);
  const [periodic, setPeriodic] = useState(false);
  const [tab, setTab] = useState("alpha");
  const [tick, setTick] = useState(0);
  const [running, setRunning] = useState(false);
  const [stats, setStats] = useState(null);
  const [trajectory, setTrajectory] = useState([]); // [{t, x, ampMax, defR}]

  const aR = useRef(null);
  const vR = useRef(null);
  const RR = useRef(null);
  const cvA = useRef(null);
  const cvR = useRef(null);
  const cvT = useRef(null);  // trajectory plot

  const reinit = useCallback(() => {
    const { a, v } = initPacket(amp, K0_PORT, J0_INIT, I0, sigma);
    aR.current = a;
    vR.current = v;
    RR.current = initR();
    setTick(0);
    setRunning(false);
    setTrajectory([]);
    const m = measurePacket(a);
    setStats({
      centroid: m.centroid,
      ampMax: m.ampMax,
      defR: 0,
      rMin: R0,
      vInst: 0,
    });
  }, [amp, sigma]);

  useEffect(() => { reinit(); }, [reinit]);

  // loop of animation
  useEffect(() => {
    if (!running) return;
    let id;
    const loop = () => {
      let a = aR.current;
      let v = vR.current;
      let R = RR.current;
      for (let b = 0; b < BATCH; b++) {
        const e_a = alphaEnergyDensity(a, periodic);
        R = rStep(R, e_a, kappa, DT, periodic);
        const next = stepWave(a, v, R, DT, kappa, periodic);
        a = next.a;
        v = next.v;
      }
      aR.current = a;
      vR.current = v;
      RR.current = R;
      setTick(t => {
        const newTick = t + BATCH;
        const m = measurePacket(a);
        const dR = totalDeficit(R);
        const rmin = rMin(R);
        // mise to jour stats and trajectoire
        setStats(prev => {
          let vInst = 0;
          if (prev && prev.centroid !== null && m.centroid !== null) {
            vInst = (m.centroid - prev.centroid) / (BATCH * DT);
          }
          return {
            centroid: m.centroid,
            ampMax: m.ampMax,
            defR: dR,
            rMin: rmin,
            vInst,
          };
        });
        setTrajectory(traj => {
          const nt = [...traj, { t: newTick * DT, x: m.centroid, ampMax: m.ampMax, defR: dR }];
          if (nt.length > 600) nt.shift();
          return nt;
        });
        return newTick;
      });
      id = requestAnimationFrame(loop);
    };
    id = requestAnimationFrame(loop);
    return () => cancelAnimationFrame(id);
  }, [running, kappa, periodic]);

  // ===== MAP α =====
  useEffect(() => {
    if (tab !== "alpha" || !aR.current) return;
    const cv = cvA.current; if (!cv) return;
    const ctx = cv.getContext("2d");
    const W = cv.width, H = cv.height;
    const cell = Math.min(W, H) / N;
    const a = aR.current;
    // scale of amplitude : one prend max global for normaliser
    let mx = 0;
    for (let k = 0; k < a.length; k++) {
      const v = Math.abs(a[k]);
      if (v > mx) mx = v;
    }
    if (mx < 1e-10) mx = 1;
    const img = ctx.createImageData(W, H);
    for (let py = 0; py < H; py++) {
      const i = Math.floor(py / cell);
      if (i >= N) continue;
      for (let px = 0; px < W; px++) {
        const j = Math.floor(px / cell);
        if (j >= N) continue;
        const val = a[i * N + j] / mx; // between -1 and 1
        const k = (px + py * W) * 4;
        // blue for negative, red for positive, black at the milieu
        const intensity = Math.abs(val);
        if (val > 0) {
          img.data[k] = Math.round(255 * intensity);
          img.data[k + 1] = Math.round(150 * intensity * 0.5);
          img.data[k + 2] = 30;
        } else {
          img.data[k] = 30;
          img.data[k + 1] = Math.round(120 * intensity * 0.6);
          img.data[k + 2] = Math.round(255 * intensity);
        }
        img.data[k + 3] = 255;
      }
    }
    ctx.putImageData(img, 0, 0);
    // centroid marker
    if (stats && stats.centroid !== null) {
      const cx = stats.centroid * cell + cell / 2;
      const cy = (N / 2) * cell + cell / 2;
      ctx.strokeStyle = "#00e5ff"; ctx.lineWidth = 2;
      ctx.beginPath(); ctx.arc(cx, cy, 8, 0, TWO_PI); ctx.stroke();
      // line verticale for souligner the position
      ctx.strokeStyle = "rgba(0,229,255,0.3)"; ctx.lineWidth = 1;
      ctx.beginPath();
      ctx.moveTo(cx, 0); ctx.lineTo(cx, H);
      ctx.stroke();
    }
  }, [tab, tick, stats]);

  // ===== MAP R (deficit) =====
  useEffect(() => {
    if (tab !== "rfield" || !RR.current) return;
    const cv = cvR.current; if (!cv) return;
    const ctx = cv.getContext("2d");
    const W = cv.width, H = cv.height;
    const cell = Math.min(W, H) / N;
    const R = RR.current;
    let mx = 0;
    for (let k = 0; k < R.length; k++) {
      const d = R0 - R[k];
      if (d > mx) mx = d;
    }
    if (mx < 1e-15) mx = 1;
    // fond sombre uniform (R intact)
    ctx.fillStyle = "#080c18";
    ctx.fillRect(0, 0, W, H);
    const img = ctx.createImageData(W, H);
    for (let py = 0; py < H; py++) {
      const i = Math.floor(py / cell);
      if (i >= N) continue;
      for (let px = 0; px < W; px++) {
        const j = Math.floor(px / cell);
        if (j >= N) continue;
        const def = R0 - R[i * N + j];
        // intensity linear between 0 and 1
        const v = def / mx;
        const k = (px + py * W) * 4;
        // degraded doux : sombre → orange → jaune chaud
        // without saut brutal ni threshold, with alpha proportionnel for fondu doux
        const r = Math.round(255 * Math.min(1, 0.15 + 1.2 * v));
        const g = Math.round(255 * Math.min(1, 0.05 + 0.95 * v * v));
        const b = Math.round(255 * Math.max(0, 0.25 - 0.25 * v));
        // alpha : commence to 0 (transparent = fond sombre apparent) and monte progressively
        const alpha = Math.round(255 * Math.min(1, v * 1.4));
        img.data[k] = r;
        img.data[k + 1] = g;
        img.data[k + 2] = b;
        img.data[k + 3] = alpha;
      }
    }
    ctx.putImageData(img, 0, 0);
    // centroid marker
    if (stats && stats.centroid !== null) {
      const cx = stats.centroid * cell + cell / 2;
      const cy = (N / 2) * cell + cell / 2;
      ctx.strokeStyle = "#00e5ff"; ctx.lineWidth = 2;
      ctx.beginPath(); ctx.arc(cx, cy, 8, 0, TWO_PI); ctx.stroke();
    }
  }, [tab, tick, stats]);

  // ===== TRAJECTORY =====
  useEffect(() => {
    if (tab !== "traj") return;
    const cv = cvT.current; if (!cv) return;
    const ctx = cv.getContext("2d");
    const W = cv.width, H = cv.height;
    const P = { t: 50, r: 60, b: 55, l: 70 };
    const pw = W - P.l - P.r, ph = H - P.t - P.b;
    ctx.fillStyle = "#080c18"; ctx.fillRect(0, 0, W, H);
    if (trajectory.length < 2) {
      ctx.fillStyle = "#5878a0"; ctx.font = "13px monospace"; ctx.textAlign = "center";
      ctx.fillText("Lancez ▶ Relaxer for see the trajectoire", W / 2, H / 2);
      return;
    }

    const tMin = trajectory[0].t;
    const tMax = trajectory[trajectory.length - 1].t;
    const tRange = tMax - tMin || 1;

    // double scale Y : x (position) to left, ampMax to right
    let xMin = Infinity, xMax = -Infinity;
    let aMin = Infinity, aMax = -Infinity;
    for (const p of trajectory) {
      if (p.x !== null) {
        if (p.x < xMin) xMin = p.x;
        if (p.x > xMax) xMax = p.x;
      }
      if (p.ampMax < aMin) aMin = p.ampMax;
      if (p.ampMax > aMax) aMax = p.ampMax;
    }
    if (xMin === xMax) { xMin -= 1; xMax += 1; }
    if (aMin === aMax) { aMin = 0; aMax = aMax * 1.5 || 1; }
    const xPad = (xMax - xMin) * 0.05;
    xMin -= xPad; xMax += xPad;
    const aPad = (aMax - aMin) * 0.1;
    aMin = Math.max(0, aMin - aPad); aMax += aPad;

    const X = t => P.l + ((t - tMin) / tRange) * pw;
    const Y_x = x => P.t + ph - ((x - xMin) / (xMax - xMin)) * ph;
    const Y_a = a => P.t + ph - ((a - aMin) / (aMax - aMin)) * ph;

    // grid
    ctx.strokeStyle = "#151e30"; ctx.lineWidth = 0.5;
    for (let g = 0; g <= 4; g++) {
      const xx = P.l + (g / 4) * pw;
      const yy = P.t + (g / 4) * ph;
      ctx.beginPath(); ctx.moveTo(xx, P.t); ctx.lineTo(xx, P.t + ph); ctx.stroke();
      ctx.beginPath(); ctx.moveTo(P.l, yy); ctx.lineTo(P.l + pw, yy); ctx.stroke();
    }

    // line of reference : trajectoire libre x = x0 + c·t
    if (trajectory.length > 0 && trajectory[0].x !== null) {
      const x0 = trajectory[0].x;
      const t0 = trajectory[0].t;
      ctx.strokeStyle = "#3a5070"; ctx.setLineDash([4, 4]); ctx.lineWidth = 1;
      ctx.beginPath();
      const xRef0 = x0 + C_THEO * (tMin - t0);
      const xRefEnd = x0 + C_THEO * (tMax - t0);
      // clipper aux limites
      const yA = Math.max(P.t, Math.min(P.t + ph, Y_x(xRef0)));
      const yB = Math.max(P.t, Math.min(P.t + ph, Y_x(xRefEnd)));
      ctx.moveTo(X(tMin), yA);
      ctx.lineTo(X(tMax), yB);
      ctx.stroke();
      ctx.setLineDash([]);
      // label
      ctx.fillStyle = "#3a5070"; ctx.font = "10px monospace"; ctx.textAlign = "left";
      ctx.fillText("trajectoire libre (v=c)", P.l + 8, Y_x(xRef0) - 4);
    }

    ctx.strokeStyle = "#2a3a55"; ctx.lineWidth = 1;
    ctx.beginPath();
    ctx.moveTo(P.l, P.t); ctx.lineTo(P.l, P.t + ph); ctx.lineTo(P.l + pw, P.t + ph);
    ctx.stroke();

    // curve x(t) en cyan
    ctx.strokeStyle = "#00e5ff"; ctx.lineWidth = 2.5;
    ctx.beginPath();
    let started = false;
    for (const p of trajectory) {
      if (p.x === null) continue;
      const x = X(p.t), y = Y_x(p.x);
      if (!started) { ctx.moveTo(x, y); started = true; }
      else ctx.lineTo(x, y);
    }
    ctx.stroke();

    // curve ampMax(t) en orange (one axe droit)
    ctx.strokeStyle = "#ff9800"; ctx.lineWidth = 1.8;
    ctx.beginPath();
    started = false;
    for (const p of trajectory) {
      const x = X(p.t), y = Y_a(p.ampMax);
      if (!started) { ctx.moveTo(x, y); started = true; }
      else ctx.lineTo(x, y);
    }
    ctx.stroke();

    // labels
    ctx.fillStyle = "#7888a8"; ctx.font = "11px 'IBM Plex Mono',monospace"; ctx.textAlign = "center";
    ctx.fillText("time (units t)", P.l + pw / 2, H - 12);
    ctx.save();
    ctx.translate(20, P.t + ph / 2); ctx.rotate(-Math.PI / 2);
    ctx.fillStyle = "#00e5ff";
    ctx.fillText("position x of the packet", 0, 0);
    ctx.restore();
    ctx.save();
    ctx.translate(W - 20, P.t + ph / 2); ctx.rotate(Math.PI / 2);
    ctx.fillStyle = "#ff9800";
    ctx.fillText("amplitude max", 0, 0);
    ctx.restore();

    // legend
    ctx.font = "11px 'IBM Plex Mono',monospace"; ctx.textAlign = "left";
    ctx.fillStyle = "#00e5ff";
    ctx.fillText("■ position x(t)", P.l + 12, P.t + 18);
    ctx.fillStyle = "#ff9800";
    ctx.fillText("■ amplitude max(t)", P.l + 12, P.t + 34);
    ctx.fillStyle = "#3a5070";
    ctx.fillText("┄ trajectoire libre (v=c)", P.l + 12, P.t + 50);

    // titre
    ctx.fillStyle = "#c8d4e8"; ctx.font = "bold 13px 'IBM Plex Mono',monospace"; ctx.textAlign = "center";
    ctx.fillText("Trajectoire of the photon — compared to the propagation libre", W / 2, 28);
  }, [tab, trajectory]);

  // === Regime classification ===
  const regime = (() => {
    if (!stats) return { label: "—", color: "#5878a0", desc: "" };
    const v = Math.abs(stats.vInst);
    if (v > 0.85) return { label: "PHOTON FREE", color: "#00e5ff", desc: "travels to ~c, not of mass" };
    if (v > 0.5) return { label: "PHOTON HEAVY", color: "#ffeb3b", desc: "slows, mass effective" };
    if (v > 0.1) return { label: "PARTICLE SLOW", color: "#ff9800", desc: "fortement slowed" };
    return { label: "AUTO-PIÉGEAGE", color: "#f44336", desc: "stationary, mass maximale" };
  })();

  return (
    <div style={{ fontFamily: "'IBM Plex Mono','Fira Code',monospace", background: "#060a14", color: "#b8c8e0", minHeight: "100vh", padding: "16px 20px" }}>
      <div style={{ borderBottom: "1px solid #1a2540", paddingBottom: 12, marginBottom: 14 }}>
        <h1 style={{ fontSize: 18, fontWeight: 700, color: "#dce4f0", margin: 0 }}>
          Drainage Lattice — Of the photon to the particle
        </h1>
        <p style={{ fontSize: 10, color: "#4a5a78", margin: "4px 0 0" }}>
          {N}×{N} · J={J} · DT={DT} · c=√J={C_THEO.toFixed(3)} · coupling retour : c²(R) = J·χ(R)²
        </p>
      </div>

      <div style={{ display: "flex", gap: 8, marginBottom: 10, flexWrap: "wrap", alignItems: "center" }}>
        <Btn onClick={() => setRunning(true)} off={running}>{running ? "▶ Computation…" : "▶ Relaxer"}</Btn>
        <Btn onClick={() => setRunning(false)} off={!running}>⏸</Btn>
        <Btn onClick={reinit}>↺ Reset</Btn>
      </div>

      <div style={{ display: "flex", gap: 12, marginBottom: 12, flexWrap: "wrap", alignItems: "center" }}>
        <div style={{ display: "flex", alignItems: "center", gap: 6 }}>
          <span style={{ fontSize: 11, color: "#5878a0" }}>amplitude :</span>
          <input type="range" min="0.05" max="1.0" step="0.05" value={amp}
            onChange={e => setAmp(parseFloat(e.target.value))}
            disabled={running}
            style={{ width: 200 }} />
          <span style={{ fontSize: 12, color: "#00e5ff", minWidth: 40 }}>{amp.toFixed(2)}</span>
        </div>
        <div style={{ display: "flex", alignItems: "center", gap: 6 }}>
          <span style={{ fontSize: 11, color: "#5878a0" }}>width σ :</span>
          <input type="range" min="4" max="30" step="1" value={sigma}
            onChange={e => setSigma(parseInt(e.target.value))}
            disabled={running}
            style={{ width: 140 }} />
          <span style={{ fontSize: 12, color: "#00e5ff", minWidth: 30 }}>{sigma}</span>
        </div>
        <div style={{ display: "flex", alignItems: "center", gap: 6 }}>
          <span style={{ fontSize: 11, color: "#5878a0" }}>κ :</span>
          <input type="range" min="0.1" max="20" step="0.5" value={kappa}
            onChange={e => setKappa(parseFloat(e.target.value))}
            disabled={running}
            style={{ width: 140 }} />
          <span style={{ fontSize: 12, color: "#00e5ff", minWidth: 40 }}>{kappa.toFixed(1)}</span>
        </div>
        <div style={{ display: "flex", alignItems: "center", gap: 4, marginLeft: 12 }}>
          <span style={{ fontSize: 11, color: "#5878a0", marginRight: 4 }}>boundary :</span>
          <Btn onClick={() => setPeriodic(false)} off={!periodic || running}>rebond</Btn>
          <Btn onClick={() => setPeriodic(true)} off={periodic || running}>periodic</Btn>
        </div>
      </div>

      <div style={{ display: "flex", gap: 0, marginBottom: 12 }}>
        {[
          ["alpha",  "α(x,y) — the lattice oscille"],
          ["rfield", "Deficit of R — the lattice s'appauvrit"],
          ["traj",   "Trajectoire x(t)"],
        ].map(([k, l]) => (
          <button key={k} onClick={() => setTab(k)} style={{
            padding: "7px 16px",
            background: tab === k ? "#141e34" : "transparent",
            color: tab === k ? "#00e5ff" : "#4a5a78",
            border: "1px solid #1a2540",
            borderBottom: tab === k ? "2px solid #00e5ff" : "1px solid #1a2540",
            cursor: "pointer", fontSize: 12, fontFamily: "inherit"
          }}>{l}</button>
        ))}
      </div>

      <div style={{ display: "flex", gap: 16, flexWrap: "wrap", alignItems: "flex-start" }}>
        <div style={{ flex: "1 1 480px", minWidth: 320, maxWidth: 720 }}>
          {tab === "alpha"  && <canvas ref={cvA} width={700} height={500} style={{ width: "100%", maxWidth: 700, border: "1px solid #1a2540", borderRadius: 3, background: "#080c18" }} />}
          {tab === "rfield" && <canvas ref={cvR} width={700} height={500} style={{ width: "100%", maxWidth: 700, border: "1px solid #1a2540", borderRadius: 3, background: "#080c18" }} />}
          {tab === "traj"   && <canvas ref={cvT} width={760} height={520} style={{ width: "100%", maxWidth: 760, border: "1px solid #1a2540", borderRadius: 3 }} />}
        </div>
        <div style={{ flex: "0 0 280px", fontSize: 11 }}>
          <Pn t="RÉGIME">
            <div style={{ fontSize: 16, fontWeight: 700, color: regime.color, marginBottom: 4 }}>
              {regime.label}
            </div>
            <div style={{ fontSize: 10, color: "#5878a0", lineHeight: 1.4 }}>{regime.desc}</div>
          </Pn>
          <Pn t="ÉTAT">
            <Rw l="Tick" v={tick} />
            <Rw l="Time" v={(tick * DT).toFixed(2)} />
            {stats && stats.centroid !== null && (
              <Rw l="Position x" v={stats.centroid.toFixed(2)} />
            )}
          </Pn>
          <Pn t="PHOTON">
            {stats && (
              <>
                <Rw l="Speed instantaneous" v={stats.vInst.toFixed(4)} c={Math.abs(stats.vInst) > 0.85 ? "#00e5ff" : Math.abs(stats.vInst) > 0.1 ? "#ff9800" : "#f44336"} b />
                <Rw l="Speed theo. (c=√J)" v={C_THEO.toFixed(4)} c="#5878a0" />
                <Rw l="ratio v/c" v={(stats.vInst / C_THEO).toFixed(3)} b />
                <Rw l="Amplitude max" v={stats.ampMax.toFixed(4)} />
              </>
            )}
          </Pn>
          <Pn t="LATTICE (R)">
            {stats && (
              <>
                <Rw l="Deficit total" v={stats.defR.toFixed(2)} b />
                <Rw l="R minimum" v={stats.rMin.toFixed(4)} c={stats.rMin <= R_MIN + 0.01 ? "#f44336" : stats.rMin < 0.5 ? "#ff9800" : "#4caf50"} />
              </>
            )}
          </Pn>
          <Pn t="MÉCANISME">
            <div style={{ fontSize: 9, color: "#5a7a98", lineHeight: 1.6, fontStyle: "italic" }}>
              dα/dt = v<br />
              dv/dt = J · χ²(R) · Σ sin(Δα)<br />
              <br />
              R drained by e_α<br />
              → χ(R) baisse<br />
              → speed locale baisse<br />
              → mass effective emerges
            </div>
          </Pn>
          <Pn t="κ — COUPLING α↔R">
            <div style={{ fontSize: 9, color: "#5a7a98", lineHeight: 1.6 }}>
              <span style={{ color: "#7888a8" }}>D_R = κ · e_α · χ²(R) · dt</span>
              <br /><br />
              κ control the <b style={{ color: "#b0c8e8" }}>force of the coupling</b> between
              the α sector (charges, waves, photons) and the R sector (reserve scalar,
              gravity emergent).
              <br /><br />
              Analogue of the <b style={{ color: "#b0c8e8" }}>constante of coupling gravity-matter</b> (8πG/c⁴ en RG) :
              tells how many units of R are removed per unit of alignment energy.
              <br /><br />
              <span style={{ color: "#7888a8" }}>κ ≪ 1</span> : lattice "rigide", photons glissent dessus, few of mass emergent
              <br />
              <span style={{ color: "#7888a8" }}>κ ≫ 1</span> : lattice "molle", excitations s'enfoncent, self-trapping fast
              <br /><br />
              <span style={{ fontStyle: "italic", color: "#4a5a78" }}>
                Reality physique : κ ~ 10⁻⁴ or less.<br/>
                Here κ large for visualiser l'effet quickly.
              </span>
            </div>
          </Pn>
        </div>
      </div>

      <div style={{ marginTop: 16, padding: 12, background: "#0a0e1c", border: "1px solid #151e30", borderRadius: 3, fontSize: 10, color: "#3a5070", lineHeight: 1.7 }}>
        <span style={{ color: "#5a7aa0", fontWeight: 700 }}>Lattice ondulatoire</span> — the dynamics of α is a equation d'wave (integrator symplectique of Verlet),
        not a gradient descent. The lattice propagates by default : a perturbation se moves librement to c = √J.
        <br /><br />
        <b>Coupling retour</b> : the stiffness locale of the coupling between neighbors is multiplied by χ²(R), where χ(R) is l'state local of the lattice
        (1 si R intact, 0 si saturated). When R is drained, the speed of local propagation baisse — it is l'analogue of a milieu d'indice optique variable.
        <br /><br />
        <b>κ — coupling α↔R</b> : analogue of the constante of coupling gravity-matter. Control l'intensity with which
        l'energy of alignement (the contenu en charge/oscillation) drains the lattice scalar. À κ weak (realistic),
        the effets are infimes ; to κ large (pedagogical), the transition photon→particle devient visible en a few secondes.
        This is not the physique who change with κ, it is seulement l'<i>scale of time</i> one which it se manifeste.
        <br /><br />
        <b>Increases l'amplitude</b> and observe the transition continue : to amp ≲ 0.15 the packet travels to c ; to amp ≈ 0.3 it slows notablement
        en drainant the lattice ; to amp ≳ 0.6 it self-traps and devient a excitation stationary.
        <span style={{ color: "#5a7aa0", fontWeight: 700 }}> The mass is not postulated, it emerges of the resistance thau lattice oppose to its propre propagation</span> there where it is appauvrie.
      </div>
    </div>
  );
}

function Btn({ onClick, off, children }) {
  return <button onClick={onClick} disabled={off} style={{
    padding: "7px 14px",
    background: off ? "#0a0e1a" : "#141e34",
    color: off ? "#2a3a50" : "#7aa0c0",
    border: "1px solid #1a2540", borderRadius: 3,
    cursor: off ? "default" : "pointer",
    fontSize: 12, fontFamily: "'IBM Plex Mono',monospace"
  }}>{children}</button>;
}
function Pn({ t, children }) {
  return <div style={{ background: "#0a0e1c", border: "1px solid #151e30", borderRadius: 3, padding: 10, marginBottom: 8 }}>
    <div style={{ fontSize: 10, color: "#5878a0", fontWeight: 700, marginBottom: 6, letterSpacing: "0.06em" }}>{t}</div>
    {children}
  </div>;
}
function Rw({ l, v, c, b }) {
  return <div style={{ display: "flex", justifyContent: "space-between", marginBottom: 2, color: "#6878a0", fontSize: 11 }}>
    <span>{l}</span>
    <span style={{ color: c || "#b0c8e8", fontWeight: b ? 700 : 500, fontSize: b ? 14 : 11 }}>{v}</span>
  </div>;
}

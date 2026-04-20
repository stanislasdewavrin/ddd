// ============================================================
// Original author: Stanislas Dewavrin
// Discrete Dynamic Drainage (DDD) — https://github.com/stanislasdewavrin/ddd
// ============================================================

import { useState, useEffect, useRef, useCallback } from "react";

// ============================================================
// DOUBLE-SLIT EXPERIMENT — WAVE DRAINAGE LATTICE
// ============================================================
//
// A wave packet (a "photon") is launched toward the right and crosses
// a wall pierced by two slits. Behind the wall, one observes the profile
// of intensity one a screen.
//
// At weak amplitude, the packet behaves like a wave and produces
// interference fringes. At strong amplitude, it self-traps and
// behaves like a classical particle who passes by a single
// slit (or rebounds off the wall).
//
// The wall is implemented like a region where R is saturated to R_min, which
// gives c²(R) = J·χ²(R) → 0 and prevents local propagation.
// It is consistent with the rest of the theory : no ad hoc object.
// ============================================================

const NJ = 251;  // horizontal (direction of propagation)
const NI = 161;  // vertical (perpendicular)
const J = 1.0;
const DT = 0.05;
const BORDER = 4;

const R0 = 1.0;
const R_MIN = 0.005;
const ALPHA_R = 0.15;
const F_MAX = 0.02;
const BUFFER_WIDTH = 20;
const BUFFER_RATE = 0.1;
const BATCH = 4;

const TWO_PI = 2 * Math.PI;
const I_CENTER = (NI - 1) / 2;
const J_SOURCE = 30;     // initial position of the packet
const SIGMA_INIT = 18;   // width of the packet
const K0_PORT = TWO_PI / 8; // carrier wavelength 8
const C_THEO = Math.sqrt(J);

// Geometry of the wall
const J_WALL = 110;        // column of the wall
const WALL_THICKNESS = 4;  // thickness

// ===== PRECOMPUTED STRUCTURES =====
let _br = null;
function bufferRates() {
  if (_br) return _br;
  _br = new Float64Array(NI * NJ);
  for (let i = 0; i < NI; i++)
    for (let j = 0; j < NJ; j++) {
      const d = Math.min(i, j, NI - 1 - i, NJ - 1 - j);
      if (d < BUFFER_WIDTH) {
        const t = 1 - d / BUFFER_WIDTH;
        _br[i * NJ + j] = BUFFER_RATE * t * t;
      }
    }
  return _br;
}

// Absorbing layers (PML) : damps the wave dynamics near of the boundaries
// to prevent the reflections from coming back to pollute the observation region.
// gamma = 0 to the interior, grows quadratically over PML_WIDTH nodes toward the boundaries.
const PML_WIDTH = 18;
const PML_STRENGTH = 0.35;
let _pml = null;
function pmlGamma() {
  if (_pml) return _pml;
  _pml = new Float64Array(NI * NJ);
  for (let i = 0; i < NI; i++)
    for (let j = 0; j < NJ; j++) {
      const d = Math.min(i, j, NI - 1 - i, NJ - 1 - j);
      if (d < PML_WIDTH) {
        const t = 1 - d / PML_WIDTH;
        _pml[i * NJ + j] = PML_STRENGTH * t * t;
      }
    }
  return _pml;
}

let _border = null;
function borderMask() {
  if (_border) return _border;
  _border = new Uint8Array(NI * NJ);
  for (let i = 0; i < NI; i++)
    for (let j = 0; j < NJ; j++)
      if (i < BORDER || j < BORDER || i >= NI - BORDER || j >= NJ - BORDER)
        _border[i * NJ + j] = 1;
  return _border;
}

// Build the wall mask as a function of the separation and width of the slits
function buildWallMask(slitSep, slitWidth) {
  const mask = new Uint8Array(NI * NJ);
  const slit1Center = Math.floor(I_CENTER - slitSep / 2);
  const slit2Center = Math.floor(I_CENTER + slitSep / 2);
  const halfSlit = Math.floor(slitWidth / 2);
  const halfThick = Math.floor(WALL_THICKNESS / 2);
  for (let jc = J_WALL - halfThick; jc <= J_WALL + halfThick; jc++) {
    if (jc < 0 || jc >= NJ) continue;
    for (let i = 0; i < NI; i++) {
      const inSlit1 = Math.abs(i - slit1Center) <= halfSlit;
      const inSlit2 = Math.abs(i - slit2Center) <= halfSlit;
      if (!inSlit1 && !inSlit2) {
        mask[i * NJ + jc] = 1;
      }
    }
  }
  return mask;
}

// ===== INIT =====
function initPacket(amp, j0, i0, sigma) {
  const a = new Float64Array(NI * NJ);
  const v = new Float64Array(NI * NJ);
  for (let i = 0; i < NI; i++) {
    const env_i = Math.exp(-Math.pow(i - i0, 2) / (2 * sigma * sigma));
    for (let j = 0; j < NJ; j++) {
      const dj = j - j0;
      const env_j = Math.exp(-(dj * dj) / (2 * sigma * sigma));
      const env = env_i * env_j;
      const cs = Math.cos(K0_PORT * dj);
      const sn = Math.sin(K0_PORT * dj);
      a[i * NJ + j] = amp * env * cs;
      const denvdj = (-dj / (sigma * sigma)) * env;
      const dadj = amp * (denvdj * cs - env * K0_PORT * sn);
      v[i * NJ + j] = -dadj * C_THEO;
    }
  }
  return { a, v };
}

function initR(wallMask, rWall) {
  const r = new Float64Array(NI * NJ);
  r.fill(R0);
  for (let k = 0; k < r.length; k++) {
    if (wallMask[k]) r[k] = rWall;
  }
  return r;
}

// ===== DYNAMICS α =====
function stepWave(a, v, R, dt) {
  const nn = NI * NJ;
  const g = new Float64Array(nn);
  for (let k = 0; k < nn; k++) {
    let c = (R[k] - R_MIN) / (R0 - R_MIN);
    if (c < 0) c = 0;
    g[k] = c;
  }
  const f = new Float64Array(nn);
  for (let i = 0; i < NI; i++) {
    for (let j = 0; j < NJ; j++) {
      const k = i * NJ + j;
      const ak = a[k];
      const gk = g[k];
      let force = 0;
      if (i > 0) {
        const nk = (i - 1) * NJ + j;
        force += J * gk * g[nk] * Math.sin(a[nk] - ak);
      }
      if (i < NI - 1) {
        const nk = (i + 1) * NJ + j;
        force += J * gk * g[nk] * Math.sin(a[nk] - ak);
      }
      if (j > 0) {
        const nk = i * NJ + (j - 1);
        force += J * gk * g[nk] * Math.sin(a[nk] - ak);
      }
      if (j < NJ - 1) {
        const nk = i * NJ + (j + 1);
        force += J * gk * g[nk] * Math.sin(a[nk] - ak);
      }
      f[k] = force;
    }
  }
  const pml = pmlGamma();
  const v_new = new Float64Array(nn);
  const a_new = new Float64Array(nn);
  for (let k = 0; k < nn; k++) {
    // Verlet + PML : v <- v + dt·f - dt·γ·v ; a <- a + dt·v
    v_new[k] = v[k] + dt * f[k] - dt * pml[k] * v[k];
    a_new[k] = a[k] + dt * v_new[k];
    // Also damp α in the region PML to avoid static accumulation
    if (pml[k] > 0) {
      a_new[k] *= (1 - dt * pml[k] * 0.5);
    }
  }
  return { a: a_new, v: v_new };
}

function alphaEnergyDensity(a) {
  const nn = NI * NJ;
  const e = new Float64Array(nn);
  for (let i = 0; i < NI; i++) {
    for (let j = 0; j < NJ; j++) {
      const k = i * NJ + j;
      let s = 0;
      if (i > 0) s += J * (1 - Math.cos(a[(i - 1) * NJ + j] - a[k]));
      if (i < NI - 1) s += J * (1 - Math.cos(a[(i + 1) * NJ + j] - a[k]));
      if (j > 0) s += J * (1 - Math.cos(a[i * NJ + (j - 1)] - a[k]));
      if (j < NJ - 1) s += J * (1 - Math.cos(a[i * NJ + (j + 1)] - a[k]));
      e[k] = s * 0.5;
    }
  }
  return e;
}

function rStep(R, eAlpha, kappa, dt, wallMask, rWall) {
  const nn = NI * NJ;
  const brs = bufferRates();
  const delta = new Float64Array(nn);
  for (let k = 0; k < nn; k++) delta[k] = R0 - R[k];

  const drain = new Float64Array(nn);
  for (let k = 0; k < nn; k++) {
    let cR = (R[k] - R_MIN) / (R0 - R_MIN);
    if (cR < 0) cR = 0;
    drain[k] = kappa * eAlpha[k] * cR * cR * dt;
  }

  const fn = new Float64Array(nn);
  for (let i = 0; i < NI; i++) {
    for (let j = 0; j < NJ; j++) {
      const k = i * NJ + j;
      const dk = delta[k];
      if (i > 0) {
        const nk = (i - 1) * NJ + j;
        const diff = dk - delta[nk];
        if (diff > 0) {
          let ff = diff * ALPHA_R;
          if (ff > F_MAX) ff = F_MAX;
          fn[k] += ff; fn[nk] -= ff;
        }
      }
      if (i < NI - 1) {
        const nk = (i + 1) * NJ + j;
        const diff = dk - delta[nk];
        if (diff > 0) {
          let ff = diff * ALPHA_R;
          if (ff > F_MAX) ff = F_MAX;
          fn[k] += ff; fn[nk] -= ff;
        }
      }
      if (j > 0) {
        const nk = i * NJ + (j - 1);
        const diff = dk - delta[nk];
        if (diff > 0) {
          let ff = diff * ALPHA_R;
          if (ff > F_MAX) ff = F_MAX;
          fn[k] += ff; fn[nk] -= ff;
        }
      }
      if (j < NJ - 1) {
        const nk = i * NJ + (j + 1);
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
  for (let k = 0; k < nn; k++) {
    const r = brs[k];
    if (r > 0) ng[k] += r * (R0 - ng[k]);
  }
  for (let k = 0; k < nn; k++) {
    if (ng[k] < R_MIN) ng[k] = R_MIN;
    else if (ng[k] > R0) ng[k] = R0;
  }
  // Wall : R force a rWall
  for (let k = 0; k < nn; k++) {
    if (wallMask[k]) ng[k] = rWall;
  }
  return ng;
}

// ===== OBSERVABLES =====
// Measure of the intensity physique : local energy α² + (v/c)²
// This width is invariante by phase of the carrier, so convergence fast
// (not besoin of moyenner one of the cycles). For a wave harmonique cos(ωt+φ),
// it vaut |amp|² constante en each point, while α²(t) oscille between 0 and |amp|².
function measureScreen(a, v, jScreen) {
  if (jScreen < 0 || jScreen >= NJ) return null;
  const profile = new Float64Array(NI);
  const cInv2 = 1.0 / J;  // 1/c² with c² = J
  for (let i = 0; i < NI; i++) {
    const k = i * NJ + jScreen;
    const ai = a[k];
    const vi = v[k];
    profile[i] = ai * ai + vi * vi * cInv2;
  }
  return profile;
}

function measurePacket(a) {
  let total = 0, sumJ = 0, sumI = 0, ampMax = 0;
  for (let i = 0; i < NI; i++) {
    for (let j = 0; j < NJ; j++) {
      const v = a[i * NJ + j];
      const inten = v * v;
      total += inten;
      sumJ += inten * j;
      sumI += inten * i;
      const av = Math.abs(v);
      if (av > ampMax) ampMax = av;
    }
  }
  if (total < 1e-15) return { centroidJ: null, centroidI: null, ampMax: 0, total: 0 };
  return { centroidJ: sumJ / total, centroidI: sumI / total, ampMax, total };
}

// ============================================================
// COMPONENT
// ============================================================
export default function DoubleSlitsExperiment() {
  const [amp, setAmp] = useState(0.05);
  const [slitSep, setSlitSep] = useState(28);
  const [slitWidth, setSlitWidth] = useState(9);
  const [jScreen, setJScreen] = useState(190);
  const [kappa, setKappa] = useState(0.0001);
  const [rWall, setRWall] = useState(0.3);
  const [tab, setTab] = useState("alpha");
  const [currentPreset, setCurrentPreset] = useState(null);
  const [tick, setTick] = useState(0);
  const [running, setRunning] = useState(false);
  const [stats, setStats] = useState(null);
  const [screenHistory, setScreenHistory] = useState(null); // accumulation one l'screen

  const aR = useRef(null);
  const vR = useRef(null);
  const RR = useRef(null);
  const wallR = useRef(null);
  const cvA = useRef(null);
  const cvR = useRef(null);
  const cvS = useRef(null);

  const reinit = useCallback(() => {
    const wall = buildWallMask(slitSep, slitWidth);
    wallR.current = wall;
    const { a, v } = initPacket(amp, J_SOURCE, I_CENTER, SIGMA_INIT);
    aR.current = a;
    vR.current = v;
    RR.current = initR(wall, rWall);
    setTick(0);
    setRunning(false);
    setScreenHistory(null);
    const m = measurePacket(a);
    setStats({
      centroidJ: m.centroidJ,
      centroidI: m.centroidI,
      ampMax: m.ampMax,
      total: m.total,
    });
  }, [amp, slitSep, slitWidth, rWall]);

  useEffect(() => { reinit(); }, [reinit]);

  // loop of animation
  useEffect(() => {
    if (!running) return;
    let id;
    const loop = () => {
      let a = aR.current;
      let v = vR.current;
      let R = RR.current;
      const wall = wallR.current;
      for (let b = 0; b < BATCH; b++) {
        const e_a = alphaEnergyDensity(a);
        R = rStep(R, e_a, kappa, DT, wall, rWall);
        const next = stepWave(a, v, R, DT);
        a = next.a;
        v = next.v;
      }
      aR.current = a;
      vR.current = v;
      RR.current = R;
      setTick(t => {
        const newTick = t + BATCH;
        const m = measurePacket(a);
        setStats({
          centroidJ: m.centroidJ,
          centroidI: m.centroidI,
          ampMax: m.ampMax,
          total: m.total,
        });
        // Accumuler one l'screen : intensity physique (local energy)
        // Start automatique : one n'integrates that si the packet a really
        // started to arriver (energy totale > threshold).
        const screen = measureScreen(a, vR.current, jScreen);
        if (screen) {
          let totalScreen = 0;
          for (let i = 0; i < NI; i++) totalScreen += screen[i];
          // Threshold : one commence to accumuler when the energy one l'screen
          // exceeds 1e-6 (suffisamment above of the bruit numerical for
          // not pollute the mean with of the ticks "vides")
          const ARRIVAL_THRESHOLD = 1e-6;
          setScreenHistory(prev => {
            const acc = prev ? prev.acc : new Float64Array(NI);
            const samples = prev ? prev.samples : 0;
            const armed = prev ? prev.armed : false;
            const nowArmed = armed || totalScreen > ARRIVAL_THRESHOLD;
            if (nowArmed) {
              for (let i = 0; i < NI; i++) acc[i] += screen[i];
              return { current: screen, acc, samples: samples + 1, armed: true };
            }
            return { current: screen, acc, samples, armed: false };
          });
        }
        return newTick;
      });
      id = requestAnimationFrame(loop);
    };
    id = requestAnimationFrame(loop);
    return () => cancelAnimationFrame(id);
  }, [running, kappa, jScreen, rWall]);

  // ===== MAP α =====
  useEffect(() => {
    if (tab !== "alpha" || !aR.current) return;
    const cv = cvA.current; if (!cv) return;
    const ctx = cv.getContext("2d");
    const W = cv.width, H = cv.height;
    const cellJ = W / NJ;
    const cellI = H / NI;
    const a = aR.current;
    const R = RR.current;
    let mx = 0;
    for (let k = 0; k < a.length; k++) {
      const v = Math.abs(a[k]);
      if (v > mx) mx = v;
    }
    if (mx < 1e-10) mx = 1;
    const img = ctx.createImageData(W, H);
    for (let py = 0; py < H; py++) {
      const i = Math.floor(py / cellI);
      if (i >= NI) continue;
      for (let px = 0; px < W; px++) {
        const j = Math.floor(px / cellJ);
        if (j >= NJ) continue;
        const k = i * NJ + j;
        const val = a[k] / mx;
        const intensity = Math.abs(val);
        const idx = (px + py * W) * 4;
        // Wall en gris
        if (wallR.current && wallR.current[k]) {
          img.data[idx] = 60;
          img.data[idx + 1] = 60;
          img.data[idx + 2] = 75;
          img.data[idx + 3] = 255;
          continue;
        }
        // Field α : red positive, blue negative
        if (val > 0) {
          img.data[idx] = Math.round(255 * intensity);
          img.data[idx + 1] = Math.round(150 * intensity * 0.5);
          img.data[idx + 2] = 30;
        } else {
          img.data[idx] = 30;
          img.data[idx + 1] = Math.round(120 * intensity * 0.6);
          img.data[idx + 2] = Math.round(255 * intensity);
        }
        img.data[idx + 3] = 255;
      }
    }
    ctx.putImageData(img, 0, 0);

    // Line of the screen
    const xScreen = jScreen * cellJ;
    ctx.strokeStyle = "rgba(0, 229, 255, 0.6)";
    ctx.setLineDash([4, 4]);
    ctx.lineWidth = 1.5;
    ctx.beginPath();
    ctx.moveTo(xScreen, 0);
    ctx.lineTo(xScreen, H);
    ctx.stroke();
    ctx.setLineDash([]);

    // Centroid marker
    if (stats && stats.centroidJ !== null) {
      const cx = stats.centroidJ * cellJ + cellJ / 2;
      const cy = stats.centroidI * cellI + cellI / 2;
      ctx.strokeStyle = "#00e5ff";
      ctx.lineWidth = 2;
      ctx.beginPath();
      ctx.arc(cx, cy, 6, 0, TWO_PI);
      ctx.stroke();
    }

    // Labels
    ctx.fillStyle = "rgba(0, 229, 255, 0.7)";
    ctx.font = "10px 'IBM Plex Mono',monospace";
    ctx.textAlign = "left";
    ctx.fillText(`screen j=${jScreen}`, xScreen + 4, 14);
  }, [tab, tick, stats, jScreen]);

  // ===== MAP R =====
  useEffect(() => {
    if (tab !== "rfield" || !RR.current) return;
    const cv = cvR.current; if (!cv) return;
    const ctx = cv.getContext("2d");
    const W = cv.width, H = cv.height;
    const cellJ = W / NJ;
    const cellI = H / NI;
    const R = RR.current;
    let mx = 0;
    for (let k = 0; k < R.length; k++) {
      const d = R0 - R[k];
      if (d > mx) mx = d;
    }
    if (mx < 1e-15) mx = 1;
    ctx.fillStyle = "#080c18";
    ctx.fillRect(0, 0, W, H);
    const img = ctx.createImageData(W, H);
    for (let py = 0; py < H; py++) {
      const i = Math.floor(py / cellI);
      if (i >= NI) continue;
      for (let px = 0; px < W; px++) {
        const j = Math.floor(px / cellJ);
        if (j >= NJ) continue;
        const k = i * NJ + j;
        const def = R0 - R[k];
        const v = def / mx;
        const idx = (px + py * W) * 4;
        if (wallR.current && wallR.current[k]) {
          img.data[idx] = 80; img.data[idx + 1] = 80; img.data[idx + 2] = 100;
          img.data[idx + 3] = 255;
          continue;
        }
        const r = Math.round(255 * Math.min(1, 0.15 + 1.2 * v));
        const g = Math.round(255 * Math.min(1, 0.05 + 0.95 * v * v));
        const b = Math.round(255 * Math.max(0, 0.25 - 0.25 * v));
        const alpha = Math.round(255 * Math.min(1, v * 1.4));
        img.data[idx] = r;
        img.data[idx + 1] = g;
        img.data[idx + 2] = b;
        img.data[idx + 3] = alpha;
      }
    }
    ctx.putImageData(img, 0, 0);
  }, [tab, tick]);

  // ===== SCREEN =====
  useEffect(() => {
    if (tab !== "screen") return;
    const cv = cvS.current; if (!cv) return;
    const ctx = cv.getContext("2d");
    const W = cv.width, H = cv.height;
    const P = { t: 50, r: 50, b: 60, l: 70 };
    const pw = W - P.l - P.r, ph = H - P.t - P.b;
    ctx.fillStyle = "#080c18"; ctx.fillRect(0, 0, W, H);

    if (!screenHistory) {
      ctx.fillStyle = "#5878a0"; ctx.font = "13px monospace"; ctx.textAlign = "center";
      ctx.fillText("Lance the simulation for see the profile one l'screen", W / 2, H / 2);
      return;
    }

    const current = screenHistory.current;
    const acc = screenHistory.acc;
    const samples = screenHistory.samples;
    const accNorm = new Float64Array(NI);
    for (let i = 0; i < NI; i++) accNorm[i] = acc[i] / Math.max(1, samples);

    let curMax = 0, accMax = 0;
    for (let i = 0; i < NI; i++) {
      if (current[i] > curMax) curMax = current[i];
      if (accNorm[i] > accMax) accMax = accNorm[i];
    }
    const yMax = Math.max(curMax, accMax) * 1.1;
    if (yMax < 1e-20) {
      ctx.fillStyle = "#5878a0"; ctx.font = "13px monospace"; ctx.textAlign = "center";
      ctx.fillText("The packet does not have again reaches l'screen", W / 2, H / 2);
      return;
    }

    const X = i => P.l + (i / (NI - 1)) * pw;
    const Y = v => P.t + ph - (v / yMax) * ph;

    // Grid
    ctx.strokeStyle = "#151e30"; ctx.lineWidth = 0.5;
    for (let g = 0; g <= 4; g++) {
      const xx = P.l + (g / 4) * pw;
      const yy = P.t + (g / 4) * ph;
      ctx.beginPath(); ctx.moveTo(xx, P.t); ctx.lineTo(xx, P.t + ph); ctx.stroke();
      ctx.beginPath(); ctx.moveTo(P.l, yy); ctx.lineTo(P.l + pw, yy); ctx.stroke();
    }

    // Marqueurs of the positions of the slits
    const slit1Center = Math.floor(I_CENTER - slitSep / 2);
    const slit2Center = Math.floor(I_CENTER + slitSep / 2);
    ctx.strokeStyle = "rgba(255, 152, 0, 0.4)";
    ctx.setLineDash([3, 3]); ctx.lineWidth = 1;
    [slit1Center, slit2Center].forEach(sc => {
      ctx.beginPath();
      ctx.moveTo(X(sc), P.t);
      ctx.lineTo(X(sc), P.t + ph);
      ctx.stroke();
    });
    ctx.setLineDash([]);

    ctx.strokeStyle = "#2a3a55"; ctx.lineWidth = 1;
    ctx.beginPath();
    ctx.moveTo(P.l, P.t); ctx.lineTo(P.l, P.t + ph); ctx.lineTo(P.l + pw, P.t + ph);
    ctx.stroke();

    // Curve accumulated (figure of diffraction "true", averaged)
    ctx.strokeStyle = "#ff9800"; ctx.lineWidth = 2.5;
    ctx.beginPath();
    for (let i = 0; i < NI; i++) {
      const x = X(i), y = Y(accNorm[i]);
      if (i === 0) ctx.moveTo(x, y); else ctx.lineTo(x, y);
    }
    ctx.stroke();

    // Curve instantaneous
    ctx.strokeStyle = "rgba(0, 229, 255, 0.5)"; ctx.lineWidth = 1.2;
    ctx.beginPath();
    for (let i = 0; i < NI; i++) {
      const x = X(i), y = Y(current[i]);
      if (i === 0) ctx.moveTo(x, y); else ctx.lineTo(x, y);
    }
    ctx.stroke();

    // Legends
    ctx.fillStyle = "#7888a8"; ctx.font = "11px 'IBM Plex Mono',monospace";
    ctx.textAlign = "center";
    ctx.fillText("position i one l'screen", P.l + pw / 2, H - 14);
    ctx.save();
    ctx.translate(20, P.t + ph / 2); ctx.rotate(-Math.PI / 2);
    ctx.fillText("intensity |α|²", 0, 0);
    ctx.restore();

    ctx.font = "11px 'IBM Plex Mono',monospace"; ctx.textAlign = "left";
    ctx.fillStyle = "#ff9800";
    ctx.fillText("■ accumulated (mean)", P.l + 12, P.t + 18);
    ctx.fillStyle = "rgba(0, 229, 255, 0.7)";
    ctx.fillText("■ instantaneous", P.l + 12, P.t + 34);
    ctx.fillStyle = "rgba(255, 152, 0, 0.5)";
    ctx.fillText("┄ position of the slits", P.l + 12, P.t + 50);

    // Pic detection
    let n_peaks = 0;
    const threshold = 0.3 * accMax;
    for (let i = 2; i < NI - 2; i++) {
      if (accNorm[i] > threshold && accNorm[i] >= accNorm[i-1] && accNorm[i] >= accNorm[i+1]) {
        n_peaks++;
      }
    }
    ctx.fillStyle = "#c8d4e8"; ctx.font = "bold 12px 'IBM Plex Mono',monospace";
    ctx.textAlign = "right";
    ctx.fillText(`pics detected : ${n_peaks}`, P.l + pw - 12, P.t + 18);

    ctx.fillStyle = "#c8d4e8"; ctx.font = "bold 13px 'IBM Plex Mono',monospace";
    ctx.textAlign = "center";
    ctx.fillText(`Profile of intensity one l'screen (j=${jScreen})`, W / 2, 28);
  }, [tab, screenHistory, slitSep, jScreen]);

  // === Regime classification ===
  const regime = (() => {
    if (amp < 0.15) return { label: "WAVE", color: "#00e5ff", desc: "the packet must produce fringes" };
    if (amp < 0.4) return { label: "WAVE HEAVY", color: "#ffeb3b", desc: "diffraction perturbed by drainage" };
    if (amp < 0.7) return { label: "TRANSITION", color: "#ff9800", desc: "the packet slows, behavior mixte" };
    return { label: "PARTICLE", color: "#f44336", desc: "self-trapping probable, not of fringes" };
  })();

  // === Presets of demonstration ===
  // Each preset configure all the sliders of a coup and annonce
  // the result expected, so that a observateur exterior puisse test
  // without avoir to comprendre the detail of the simu.
  const PRESETS = {
    A: {
      label: "A — Photon weak (regime wave)",
      params: { amp: 0.05, slitSep: 28, slitWidth: 9, jScreen: 190, rWall: 0.30, kappa: 0.0001 },
      tab: "screen",
      title: "TEST A — Photon of weak amplitude",
      expect: "One must see a figure d'interference d'Young : a pic central brillant between the slits, two pics secondaires symmetric of each side, of the minima nets between. Compteur en top to right : 3 pics minimum.",
      duration: "Let it run ~3000 ticks (≈ 30s)",
      color: "#00e5ff",
    },
    B: {
      label: "B — Photon strong, drainage active",
      params: { amp: 0.30, slitSep: 28, slitWidth: 9, jScreen: 190, rWall: 0.30, kappa: 0.10 },
      tab: "screen",
      title: "TEST B — Photon strong + coupling R enabled",
      expect: "The fringes disappear, replaced by a smooth envelope to a single central lobe. The exact cause (drainage R↔α or pure XY non-linearity) is tested by the control C.",
      duration: "Let it run ~3000 ticks (≈ 30s)",
      color: "#ff9800",
    },
    C: {
      label: "C — Control : photon strong WITHOUT drainage",
      params: { amp: 0.30, slitSep: 28, slitWidth: 9, jScreen: 190, rWall: 0.30, kappa: 0.0001 },
      tab: "screen",
      title: "TEST C — Control : amplitude of the test B but κ ≈ 0",
      expect: "If the fringes remain absentes (like en B), it is thau degradation comes of the no-linearity XY to large amplitude, not of the drainage. If they reviennent, it is the drainage who decoheres.",
      duration: "Let it run ~3000 ticks (≈ 30s)",
      color: "#90ee90",
    },
    D: {
      label: "D — Coupling R strong, photon weak",
      params: { amp: 0.05, slitSep: 28, slitWidth: 9, jScreen: 190, rWall: 0.30, kappa: 5.0 },
      tab: "screen",
      title: "TEST D — Sonde of the coupling R↔α en regime linear pur",
      expect: "Amp identique at the test A (regime linear, not of no-linearity parasite) but κ multiplied by 50000. If the fringes are also nettes qu'en A, the coupling R↔α does not have d'effet decoherent. If they se degrade, one a isolated a effet propre of the coupling to the lattice.",
      duration: "Let it run ~3000 ticks (≈ 30s)",
      color: "#c878ff",
    },
    E: {
      label: "E — Coupling R extreme",
      params: { amp: 0.05, slitSep: 28, slitWidth: 9, jScreen: 190, rWall: 0.30, kappa: 20.0 },
      tab: "screen",
      title: "TEST E — Coupling R↔α pushed at the maximum",
      expect: "Regime no-physique but utile for borner the sensitivity. If same to κ=20 (regime « pedagogical exaggerated ») the fringes of the test A remain intactes, then the dynamics d'wave and the dynamics of R are really decoupled en regime linear — which serait a property structurelle importante of the lattice.",
      duration: "Let it run ~3000 ticks (≈ 30s)",
      color: "#ff5588",
    },
    F: {
      label: "F — Threshold of no-linearity",
      params: { amp: 0.15, slitSep: 28, slitWidth: 9, jScreen: 190, rWall: 0.30, kappa: 0.0001 },
      tab: "screen",
      title: "TEST F — À quelle amplituof the no-linearity XY mord-it ?",
      expect: "Amplitude intermediate (3× more thau test A), κ negligible. Permet of localiser to quelle amp exactement the fringes commencent to se degrade. Testez then manuellement amp=0.10, 0.20, 0.25 with κ≈0 for cartographier the transition.",
      duration: "Let it run ~3000 ticks (≈ 30s)",
      color: "#ffcc00",
    },
    F2: {
      label: "F2 — amp 0,20",
      params: { amp: 0.20, slitSep: 28, slitWidth: 9, jScreen: 190, rWall: 0.30, kappa: 0.0001 },
      tab: "screen",
      title: "TEST F2 — amp=0,20, κ≈0 (cartographie no-linearity)",
      expect: "Between the test F (amp=0,15, fringes nettes) and the test C (amp=0,30, fringes destroyed). This test localise the transition. If the fringes are again present, the no-linearity does not mord not again. If they are degraded, one a past the threshold.",
      duration: "Let it run ~3000 ticks (≈ 30s)",
      color: "#ffaa44",
    },
    F4: {
      label: "F4 — amp 0,22",
      params: { amp: 0.22, slitSep: 28, slitWidth: 9, jScreen: 190, rWall: 0.30, kappa: 0.0001 },
      tab: "screen",
      title: "TEST F4 — amp=0,22, κ≈0 (between F2 and F3)",
      expect: "Affine the cartographie between F2 (0,20) and F3 (0,25). Permet of suivre comment the 1er ordre se deforms/disappears progressively, and si the ordres 2 and 3 resist or not.",
      duration: "Let it run ~3000 ticks (≈ 30s)",
      color: "#ff9933",
    },
    F3: {
      label: "F3 — amp 0,25",
      params: { amp: 0.25, slitSep: 28, slitWidth: 9, jScreen: 190, rWall: 0.30, kappa: 0.0001 },
      tab: "screen",
      title: "TEST F3 — amp=0,25, κ≈0 (cartographie no-linearity)",
      expect: "More close of the test C (amp=0,30) where the fringes are mortes. If to 0,25 the fringes are again there but affaiblies, the transition is progressive. If they are already mortes, the threshold is between 0,20 and 0,25.",
      duration: "Let it run ~3000 ticks (≈ 30s)",
      color: "#ff8822",
    },
    F5: {
      label: "F5 — amp 0,27",
      params: { amp: 0.27, slitSep: 28, slitWidth: 9, jScreen: 190, rWall: 0.30, kappa: 0.0001 },
      tab: "screen",
      title: "TEST F5 — amp=0,27, κ≈0 (between F3 and C)",
      expect: "Before-dernier point before the disparition complete to amp=0,30 (test C). Permet of see si the transition toward the lobe smooth is progressive or si it remains of the structures lateral up to dernier moment.",
      duration: "Let it run ~3000 ticks (≈ 30s)",
      color: "#ff6611",
    },
  };

  const applyPreset = (key) => {
    const p = PRESETS[key];
    if (!p) return;
    setRunning(false);
    setAmp(p.params.amp);
    setSlitSep(p.params.slitSep);
    setSlitWidth(p.params.slitWidth);
    setJScreen(p.params.jScreen);
    setRWall(p.params.rWall);
    setKappa(p.params.kappa);
    setTab(p.tab);
    setCurrentPreset(key);
    // The reinit se fera automatiquement via useEffect when the values changent
  };

  // Wrappers of the setters who disable the preset si modification manuelle
  const clearPreset = () => setCurrentPreset(null);
  const setAmpM = (v) => { clearPreset(); setAmp(v); };
  const setSlitSepM = (v) => { clearPreset(); setSlitSep(v); };
  const setSlitWidthM = (v) => { clearPreset(); setSlitWidth(v); };
  const setRWallM = (v) => { clearPreset(); setRWall(v); };
  const setKappaM = (v) => { clearPreset(); setKappa(v); };

  return (
    <div style={{ fontFamily: "'IBM Plex Mono','Fira Code',monospace", background: "#060a14", color: "#b8c8e0", minHeight: "100vh", padding: "16px 20px" }}>
      <div style={{ borderBottom: "1px solid #1a2540", paddingBottom: 12, marginBottom: 14 }}>
        <h1 style={{ fontSize: 18, fontWeight: 700, color: "#dce4f0", margin: 0 }}>
          Drainage Lattice — Experiment of the doubles slits
        </h1>
        <p style={{ fontSize: 10, color: "#4a5a78", margin: "4px 0 0" }}>
          {NI}×{NJ} · J={J} · DT={DT} · c=√J={C_THEO.toFixed(3)} · wall to j={J_WALL} · σ_paquet={SIGMA_INIT}
        </p>
      </div>

      <div style={{ display: "flex", gap: 8, marginBottom: 10, flexWrap: "wrap", alignItems: "center" }}>
        <Btn onClick={() => setRunning(true)} off={running}>{running ? "▶ Computation…" : "▶ Launch"}</Btn>
        <Btn onClick={() => setRunning(false)} off={!running}>⏸</Btn>
        <Btn onClick={() => { reinit(); setCurrentPreset(null); }}>↺ Reset</Btn>
        <div style={{ width: 1, height: 24, background: "#1a2540", margin: "0 4px" }} />
        <span style={{ fontSize: 10, color: "#5878a0", marginRight: 4 }}>DÉMOS GUIDÉES :</span>
        {Object.keys(PRESETS).map(k => {
          const p = PRESETS[k];
          const active = currentPreset === k;
          return (
            <button key={k} onClick={() => applyPreset(k)} style={{
              padding: "7px 12px",
              background: active ? "#1e2a44" : "#0c1426",
              color: active ? p.color : "#7898b8",
              border: `1px solid ${active ? p.color : "#1a2540"}`,
              borderRadius: 3,
              cursor: "pointer",
              fontSize: 11,
              fontFamily: "'IBM Plex Mono',monospace",
              fontWeight: active ? 700 : 500,
            }}>{p.label}</button>
          );
        })}
      </div>

      {currentPreset && (
        <div style={{
          padding: "12px 16px",
          marginBottom: 12,
          background: "#0c1426",
          border: `1px solid ${PRESETS[currentPreset].color}`,
          borderLeft: `4px solid ${PRESETS[currentPreset].color}`,
          borderRadius: 3,
        }}>
          <div style={{ fontSize: 12, fontWeight: 700, color: PRESETS[currentPreset].color, marginBottom: 6, letterSpacing: "0.04em" }}>
            {PRESETS[currentPreset].title}
          </div>
          <div style={{ fontSize: 11, color: "#b8c8e0", lineHeight: 1.55, marginBottom: 6 }}>
            <span style={{ color: "#7898b8", fontWeight: 700 }}>Result expected : </span>
            {PRESETS[currentPreset].expect}
          </div>
          <div style={{ fontSize: 10, color: "#5878a0", fontStyle: "italic" }}>
            ▶ Clique "Launch" then observe l'onglet "Profile one l'screen". {PRESETS[currentPreset].duration}.
          </div>
        </div>
      )}

      <div style={{ display: "flex", gap: 12, marginBottom: 12, flexWrap: "wrap", alignItems: "center" }}>
        <SliderRow label="amplitude" min={0.02} max={1.0} step={0.02} value={amp} setValue={setAmpM} disabled={running} format={v => v.toFixed(2)} />
        <SliderRow label="sep. slits" min={6} max={60} step={2} value={slitSep} setValue={setSlitSepM} disabled={running} format={v => `${v}`} />
        <SliderRow label="larg. slit" min={3} max={21} step={2} value={slitWidth} setValue={setSlitWidthM} disabled={running} format={v => `${v}`} />
        <SliderRow label="screen j" min={J_WALL + 10} max={NJ - 10} step={2} value={jScreen} setValue={setJScreen} disabled={false} format={v => `${v}`} />
        <SliderRow label="R_mur" min={0.005} max={0.95} step={0.025} value={rWall} setValue={setRWallM} disabled={running} format={v => v.toFixed(3)} />
        <SliderRow label="κ" min={0.0001} max={20.0} step={0.1} value={kappa} setValue={setKappaM} disabled={running} format={v => v < 0.01 ? "≈0" : v.toFixed(2)} />
      </div>

      <div style={{ display: "flex", gap: 0, marginBottom: 12 }}>
        {[
          ["alpha",  "α(x,y) — the lattice oscille"],
          ["rfield", "Deficit of R"],
          ["screen", "Profile one l'screen"],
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
        <div style={{ flex: "1 1 600px", minWidth: 400, maxWidth: 820 }}>
          {tab === "alpha"  && <canvas ref={cvA} width={800} height={520} style={{ width: "100%", maxWidth: 800, border: "1px solid #1a2540", borderRadius: 3, background: "#080c18" }} />}
          {tab === "rfield" && <canvas ref={cvR} width={800} height={520} style={{ width: "100%", maxWidth: 800, border: "1px solid #1a2540", borderRadius: 3, background: "#080c18" }} />}
          {tab === "screen" && <canvas ref={cvS} width={800} height={520} style={{ width: "100%", maxWidth: 800, border: "1px solid #1a2540", borderRadius: 3 }} />}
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
            {stats && stats.centroidJ !== null && (
              <>
                <Rw l="Centroid j" v={stats.centroidJ.toFixed(1)} />
                <Rw l="Centroid i" v={stats.centroidI.toFixed(1)} />
              </>
            )}
            <Rw l="Accumulation" v={
              !screenHistory ? "—" :
              !screenHistory.armed ? "waiting for packet" :
              `${screenHistory.samples} samples`
            } c={screenHistory && screenHistory.armed ? "#90ee90" : "#7a8aa8"} />
          </Pn>
          <Pn t="PACKET">
            {stats && (
              <>
                <Rw l="Amplitude max" v={stats.ampMax.toFixed(4)} />
                <Rw l="Energy totale" v={stats.total.toFixed(2)} />
              </>
            )}
          </Pn>
          <Pn t="GÉOMÉTRIE">
            <Rw l="wall" v={`j=${J_WALL}`} />
            <Rw l="slits en i" v={`${Math.floor(I_CENTER - slitSep / 2)}, ${Math.floor(I_CENTER + slitSep / 2)}`} />
            <Rw l="width slit" v={`${slitWidth}`} />
            <Rw l="separation" v={`${slitSep}`} />
            <Rw l="R_mur" v={rWall.toFixed(3)} />
            <Rw l="c²(wall)" v={`${(((rWall - R_MIN) / (R0 - R_MIN)) ** 2).toFixed(3)}·J`} />
          </Pn>
          <Pn t="MÉCANISME">
            <div style={{ fontSize: 9, color: "#5a7a98", lineHeight: 1.6, fontStyle: "italic" }}>
              The wall is a region where R is forced to R_mur, so χ²(R) is weak, so the local propagation is slowed. À R_mur weak, the wall bloque presque everything ; to R_mur high, it devient transparent.
              <br /><br />
              At weak amplitude (κ negligible), the packet is a true wave linear and produces of the fringes.
              <br /><br />
              At strong amplitude, the drainage rend l'object self-trapped and it behaves like a classical particle.
              <br /><br />
              <span style={{ color: "#7898b8" }}>NB</span> : the boundaries ont a couche absorbante (PML) who prevents the waves of reflect toward the observation region. This is not conservatif, but it is local aux 18 nodes of the pourtour and simule "the exterior s'extends to infinity".
            </div>
          </Pn>
        </div>
      </div>

      <div style={{ marginTop: 16, padding: 12, background: "#0a0e1c", border: "1px solid #151e30", borderRadius: 3, fontSize: 10, color: "#3a5070", lineHeight: 1.7 }}>
        <span style={{ color: "#5a7aa0", fontWeight: 700 }}>Six tests for explorer the transition wave→particle</span>
        <br /><br />
        <b style={{ color: "#7898b8" }}>Triplet original (A, B, C)</b> — test si the degradation of the fringes en B comes of the coupling R↔α or of the no-linearity XY :
        <br />• <span style={{ color: "#00e5ff" }}>A</span> : reference wave linear pure → one sees the fringes
        <br />• <span style={{ color: "#ff9800" }}>B</span> : amp strong + κ enabled → the fringes disappear
        <br />• <span style={{ color: "#90ee90" }}>C</span> : amp strong but κ≈0 → si the fringes remain absentes, it is the no-linearity ; si they reviennent, it is the drainage
        <br /><br />
        <b style={{ color: "#7898b8" }}>Sondes of the coupling R↔α (D, E)</b> — chercher si the coupling to the lattice product *never* a effet decoherent en regime linear pur :
        <br />• <span style={{ color: "#c878ff" }}>D</span> : amp weak + κ=5 (50000× more that A)
        <br />• <span style={{ color: "#ff5588" }}>E</span> : amp weak + κ=20 (regime extreme)
        <br />• If same to κ=20 the fringes remain intactes, then the dynamics d'wave and the dynamics of R are structurellement decoupled en regime linear — a result physique en soi.
        <br /><br />
        <b style={{ color: "#7898b8" }}>Cartographie of the no-linearity (F)</b> — localiser the threshold of amplitude where the fringes commencent to se degrade :
        <br />• <span style={{ color: "#ffcc00" }}>F</span> : amp=0,15, κ≈0 (regime intermediate)
        <br />• Complete manuellement with amp=0,10 ; 0,20 ; 0,25 ; 0,30 for trace the curve of transition.
        <br /><br />
        <b>L'exploration is not finie</b> — each test is a question, not a conclusion. The sliders are there for aller more far thau presets : changer the separation of the slits, the depth of the wall, the position of the screen, it is explorer a space of parameters to 6 dimensions where it remains of the surprises.
      </div>
    </div>
  );
}

function SliderRow({ label, min, max, step, value, setValue, disabled, format }) {
  return (
    <div style={{ display: "flex", alignItems: "center", gap: 6 }}>
      <span style={{ fontSize: 11, color: "#5878a0", minWidth: 60 }}>{label} :</span>
      <input type="range" min={min} max={max} step={step} value={value}
        onChange={e => setValue(parseFloat(e.target.value))}
        disabled={disabled}
        style={{ width: 130 }} />
      <span style={{ fontSize: 12, color: "#00e5ff", minWidth: 36 }}>{format(value)}</span>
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

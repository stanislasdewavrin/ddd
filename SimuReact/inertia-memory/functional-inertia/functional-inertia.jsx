// ============================================================
// Original author: Stanislas Dewavrin
// Discrete Dynamic Drainage (DDD) — https://github.com/stanislasdewavrin/ddd
// ============================================================

import { useState, useEffect, useRef, useCallback } from "react";

// ============================================================
// DRAINAGE LATTICE — IMPULSE AND EMERGENT INERTIA
// ============================================================
//
// KEY FIX : l'asymmetry of retention is computed one
// a ring of radius R_SENSE (not juste the 4 neighbors).
// The source se moves toward the direction of LEAST retention
// (ch.10.3 : n = A_vec / |A_vec|).
//
// The wake laisse a region of weak R behind the source.
// In front, the lattice is intact (R ≈ R_0, strong retention).
// → The direction of least retention = direction of the wake
// → The source continue in the direction of its past motion
// → It is l'EMERGENT INERTIA (ch.19)

const N = 151;
const R_0 = 1.0;
const R_MIN = 0.005;
const KAPPA = 0.015;
const ALPHA = 0.15;
const F_MAX = 0.02;
const E_SOURCE = 1.0;
const BUFFER_WIDTH = 25;
const BUFFER_RATE = 0.1;
const LAMBDA_R = 1.0;
const V_MAX_CAP = 0.95;
const R_SENSE = 5; // radius of the ring of detection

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

function bilinearDrain(grid, si, sj) {
  const i0 = Math.floor(si), j0 = Math.floor(sj);
  const fi = si - i0, fj = sj - j0;
  const corners = [
    { i: i0, j: j0, w: (1 - fi) * (1 - fj) },
    { i: i0, j: j0 + 1, w: (1 - fi) * fj },
    { i: i0 + 1, j: j0, w: fi * (1 - fj) },
    { i: i0 + 1, j: j0 + 1, w: fi * fj },
  ];
  const drains = [];
  for (const c of corners) {
    if (c.i < 0 || c.i >= N || c.j < 0 || c.j >= N || c.w < 1e-10) continue;
    const k = c.i * N + c.j;
    const ch = chi(grid[k]);
    drains.push({ k, d: KAPPA * E_SOURCE * ch * ch * c.w });
  }
  return drains;
}

// Asymmetry of retention one a ring [R_SENSE-1, R_SENSE+1]
// around the source. Exclut the puits central immediate.
//
// Ch.10 : A_vec = -Σ (C_j - C_i) · e_(i→j)
// Here one somme the vecteur weighted by the DEFICIT δ
// one the ring : the nodes fortement drained (wake)
// contribuent a vecteur toward eux, the nodes intacts
// contribuent a vecteur toward eux also but more weak
// because they ont δ ≈ 0.
// The result net pointe toward the wake (strong δ).
// The source se moves in the direction OPPOSÉE :
// it fuit the wake = it continue its motion.
//
// REFORMULATION MORE SIMPLE ET CORRECT :
// One calcule the gradient of δ (deficit) one the ring.
// The gradient pointe toward the wake (region of strong deficit).
// The source se moves IN LE DIRECTION DU GRADIENT of δ ?
// No — relisons ch.10 : "the constrained devient asymmetric,
// and the direction of motion correspond to the direction
// of least retention." Least retention = R weak = δ strong.
// So the source va TOWARDS the δ strong = toward the wake ?
// 
// No ! The source va in the direction OPPOSÉE at the wake.
// The wake is behind it. The direction of least
// retention is FRONT (there where the lattice is less restored
// relatively aux sides, to cause of the speed of propagation).
//
// In fact, the mechanism correct is : the wake DERRIÈRE
// reduces the retention in this direction. The retention is
// MORE STRONG one the sides and in front (lattice intact).
// But the source does not va not toward l'rear — it va toward
// l'before because thau wake behind it "pousse" :
// the gradient of R (no of δ) pointe toward l'before.
// The source suit the gradient of R : ∇R pointe of
// R_faible (wake) toward R_fort (in front).
//
// Let us implement : the source suit ∇R medium one the ring.

function computeMotionVector(grid, si, sj) {
  const ci = Math.round(si), cj = Math.round(sj);
  let gi = 0, gj = 0, w = 0;

  for (let di = -R_SENSE - 1; di <= R_SENSE + 1; di++) {
    for (let dj = -R_SENSE - 1; dj <= R_SENSE + 1; dj++) {
      const r = Math.sqrt(di * di + dj * dj);
      if (r < R_SENSE - 1 || r > R_SENSE + 1) continue; // ring only
      const ni = ci + di, nj = cj + dj;
      if (ni < 0 || ni >= N || nj < 0 || nj >= N) continue;
      const R = grid[ni * N + nj];
      // Weight by the direction
      const ex = di / r, ey = dj / r;
      // The gradient of R pointe toward the regions of R high (lattice intact)
      // = direction of fuite hors of the wake = direction of motion
      gi += R * ex;
      gj += R * ey;
      w += R;
    }
  }

  if (w < 1e-10) return { ai: 0, aj: 0, mag: 0 };

  // Normaliser : si the lattice was parfaitement uniform, gi=gj=0
  // L'asymmetry is the deviation with respect to l'isotropie
  // One does not soustrait not the mean because the signal IS the mean directional
  const mag = Math.sqrt(gi * gi + gj * gj);
  return { ai: gi / w, aj: gj / w, mag: mag / w };
}

function stepGrid(grid, si, sj) {
  const nn = N * N;
  const brs = BR(); initNB();
  const delta = new Float64Array(nn);
  for (let k = 0; k < nn; k++) delta[k] = R_0 - grid[k];
  const drains = bilinearDrain(grid, si, sj);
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
  for (const { k, d } of drains) ng[k] -= d;
  let bi = 0;
  for (let k = 0; k < nn; k++) {
    const r = brs[k];
    if (r > 0) { const c2 = r * (R_0 - ng[k]); ng[k] += c2; bi += c2; }
  }
  for (let k = 0; k < nn; k++) {
    if (ng[k] < R_MIN) ng[k] = R_MIN;
    else if (ng[k] > R_0) ng[k] = R_0;
  }
  return ng;
}

// ---- REACT ----

const ANGLES_DEG = [0, 30, 45, 60, 90];
const startI = 105, startJ = 35;

export default function App() {
  const [grid, setGrid] = useState(null);
  const [tick, setTick] = useState(0);
  const [running, setRunning] = useState(false);
  const [tab, setTab] = useState("grid");
  const [angDeg, setAngDeg] = useState(45);
  const [srcI, setSrcI] = useState(startI);
  const [srcJ, setSrcJ] = useState(startJ);
  const [trail, setTrail] = useState([]);
  const [velHist, setVelHist] = useState([]);
  const [phase, setPhase] = useState("kick");

  const [vCoupling, setVCoupling] = useState(50.0);
  const [tKick, setTKick] = useState(200);
  const [v0, setV0] = useState(0.1);

  const cvG = useRef(null), cvV = useRef(null);
  const anim = useRef(null);
  const gR = useRef(null), tR = useRef(0);
  const siR = useRef(startI), sjR = useRef(startJ);
  const trailR = useRef([]);
  const velHistR = useRef([]);
  const phaseR = useRef("kick");

  const vcR = useRef(50.0);
  const tkR = useRef(200);
  const v0R = useRef(0.1);
  const adR = useRef(45);
  useEffect(() => { vcR.current = vCoupling; }, [vCoupling]);
  useEffect(() => { tkR.current = tKick; }, [tKick]);
  useEffect(() => { v0R.current = v0; }, [v0]);
  useEffect(() => { adR.current = angDeg; }, [angDeg]);

  const doReset = useCallback(() => {
    setRunning(false);
    const g = initG(); gR.current = g; tR.current = 0;
    siR.current = startI; sjR.current = startJ;
    trailR.current = [{ i: startI, j: startJ, t: 0 }];
    velHistR.current = [];
    phaseR.current = "kick";
    setGrid(g); setTick(0); setSrcI(startI); setSrcJ(startJ);
    setTrail([{ i: startI, j: startJ, t: 0 }]);
    setVelHist([]); setPhase("kick");
  }, []);

  const doStep = useCallback(() => {
    let g = gR.current; if (!g) return true;
    let si = siR.current, sj = sjR.current;
    let t = tR.current;
    const aRad = adR.current * Math.PI / 180;
    const vc = vcR.current;
    const tk = tkR.current;
    const v0v = v0R.current;
    initNB();

    const B = 10;
    for (let s = 0; s < B; s++) {
      if (si < BUFFER_WIDTH + 3 || si > N - BUFFER_WIDTH - 3 ||
        sj < BUFFER_WIDTH + 3 || sj > N - BUFFER_WIDTH - 3) {
        setRunning(false); return false;
      }

      let vi, vj, speed;

      if (phaseR.current === "kick" && t < tk) {
        vi = -v0v * Math.sin(aRad);
        vj = v0v * Math.cos(aRad);
        speed = v0v;
      } else {
        if (phaseR.current === "kick") {
          phaseR.current = "free";
          setPhase("free");
        }
        const mv = computeMotionVector(g, si, sj);
        speed = Math.min(V_MAX_CAP, vc * mv.mag);
        if (mv.mag > 1e-14) {
          vi = speed * mv.ai / Math.sqrt(mv.ai * mv.ai + mv.aj * mv.aj);
          vj = speed * mv.aj / Math.sqrt(mv.ai * mv.ai + mv.aj * mv.aj);
        } else {
          vi = 0; vj = 0; speed = 0;
        }
      }

      si += vi; sj += vj;
      g = stepGrid(g, si, sj);
      t++;

      if (t % 5 === 0) {
        trailR.current.push({ i: si, j: sj, t });
        velHistR.current.push({ t, speed, phase: phaseR.current });
      }
    }

    tR.current = t; siR.current = si; sjR.current = sj; gR.current = g;
    setGrid(g); setTick(t); setSrcI(si); setSrcJ(sj);

    if (t % 50 === 0) {
      setTrail([...trailR.current]);
      setVelHist([...velHistR.current]);
    }
    return true;
  }, []);

  useEffect(() => {
    if (!running) { if (anim.current) cancelAnimationFrame(anim.current); return; }
    const loop = () => { if (doStep() && running) anim.current = requestAnimationFrame(loop); };
    anim.current = requestAnimationFrame(loop);
    return () => { if (anim.current) cancelAnimationFrame(anim.current); };
  }, [running, doStep]);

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
        const d = R_0 - grid[i * N + j], t2 = (d - mn) / rng;
        let r, g, b;
        if (t2 < 0.15) { const s = t2 / 0.15; r = 6; g = 10 + 10 * s; b = 30 + 50 * s; }
        else if (t2 < 0.4) { const s = (t2 - 0.15) / 0.25; r = 6 + 10 * s; g = 20 + 120 * s; b = 80 + 130 * s; }
        else if (t2 < 0.65) { const s = (t2 - 0.4) / 0.25; r = 16 + 180 * s; g = 140 + 80 * s; b = 210 - 140 * s; }
        else if (t2 < 0.85) { const s = (t2 - 0.65) / 0.2; r = 196 + 50 * s; g = 220 + 20 * s; b = 70 - 40 * s; }
        else { const s = (t2 - 0.85) / 0.15; r = 246 + 9 * s; g = 240 + 15 * s; b = 30 + 225 * s; }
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

    // Trail
    if (trail.length > 1) {
      ctx.lineWidth = 2;
      let prevK = null;
      for (let t2 = 0; t2 < trail.length; t2++) {
        const p = trail[t2];
        const px = p.j * cw + cw / 2, py = p.i * ch + ch / 2;
        const isK = p.t < tKick;
        if (prevK !== isK || t2 === 0) {
          if (t2 > 0) ctx.stroke();
          ctx.strokeStyle = isK ? "rgba(255,200,50,0.6)" : "rgba(50,255,150,0.7)";
          ctx.beginPath(); ctx.moveTo(px, py);
          prevK = isK;
        } else { ctx.lineTo(px, py); }
      }
      ctx.stroke();
    }

    // Kick→free marker
    const kickEnd = trail.find(p => p.t >= tKick);
    if (kickEnd) {
      const kx = kickEnd.j * cw + cw / 2, ky = kickEnd.i * ch + ch / 2;
      ctx.strokeStyle = "rgba(50,255,150,0.6)"; ctx.lineWidth = 1.5;
      ctx.beginPath(); ctx.arc(kx, ky, 8, 0, Math.PI * 2); ctx.stroke();
      ctx.fillStyle = "rgba(50,255,150,0.6)"; ctx.font = "bold 10px monospace"; ctx.textAlign = "left";
      ctx.fillText("libre", kx + 12, ky + 3);
    }

    // Source
    const cx = srcJ * cw + cw / 2, cy = srcI * ch + ch / 2;
    ctx.strokeStyle = "#ff4444"; ctx.lineWidth = 2;
    ctx.beginPath(); ctx.arc(cx, cy, 6, 0, Math.PI * 2); ctx.stroke();
    ctx.fillStyle = "#ff4444"; ctx.beginPath(); ctx.arc(cx, cy, 2.5, 0, Math.PI * 2); ctx.fill();

    ctx.strokeStyle = "rgba(255,100,100,0.15)"; ctx.setLineDash([4, 4]);
    const bp = BUFFER_WIDTH * cw;
    ctx.strokeRect(bp, bp, W - 2 * bp, H - 2 * bp); ctx.setLineDash([]);

    ctx.fillStyle = phase === "kick" ? "#ffcc00" : "#4caf50";
    ctx.font = "bold 12px monospace"; ctx.textAlign = "left";
    ctx.fillText(phase === "kick" ? `MOMENTUM (${Math.max(0, tKick - Math.min(tick, tKick))})` : "FREE", 10, 18);
  }, [grid, tab, srcI, srcJ, trail, phase, tick, tKick]);

  // ===== VELOCITY =====
  useEffect(() => {
    if (tab !== "vel" || !velHist.length) return;
    const cv = cvV.current; if (!cv) return;
    const ctx = cv.getContext("2d"); const W = cv.width, H = cv.height;
    const P = { t: 55, r: 40, b: 60, l: 85 }, pw = W - P.l - P.r, ph = H - P.t - P.b;
    ctx.fillStyle = "#080c18"; ctx.fillRect(0, 0, W, H);

    const maxT = Math.max(...velHist.map(q => q.t), tKick + 100);
    const maxV = Math.max(...velHist.map(q => q.speed), v0) * 1.15;

    ctx.strokeStyle = "#151e30"; ctx.lineWidth = 0.5;
    for (let i = 1; i <= 5; i++) { const y = P.t + ph - (i / 5) * ph; ctx.beginPath(); ctx.moveTo(P.l, y); ctx.lineTo(P.l + pw, y); ctx.stroke(); }
    ctx.strokeStyle = "#2a3a55"; ctx.lineWidth = 1;
    ctx.beginPath(); ctx.moveTo(P.l, P.t); ctx.lineTo(P.l, P.t + ph); ctx.lineTo(P.l + pw, P.t + ph); ctx.stroke();

    ctx.fillStyle = "#7888a8"; ctx.font = "12px 'IBM Plex Mono',monospace"; ctx.textAlign = "center";
    ctx.fillText("tick", P.l + pw / 2, H - 12);
    ctx.save(); ctx.translate(20, P.t + ph / 2); ctx.rotate(-Math.PI / 2); ctx.fillText("speed (nodes/tick)", 0, 0); ctx.restore();

    ctx.font = "10px 'IBM Plex Mono',monospace"; ctx.fillStyle = "#4a5a78"; ctx.textAlign = "center";
    const tickStep = Math.max(100, Math.round(maxT / 8));
    for (let t2 = 0; t2 <= maxT; t2 += tickStep)
      ctx.fillText(t2 + "", P.l + (t2 / maxT) * pw, P.t + ph + 18);
    ctx.textAlign = "right";
    for (let i = 0; i <= 5; i++) ctx.fillText(((i / 5) * maxV).toFixed(3), P.l - 6, P.t + ph - (i / 5) * ph + 4);

    const xK = P.l + (tKick / maxT) * pw;
    ctx.fillStyle = "rgba(255,200,50,0.06)"; ctx.fillRect(P.l, P.t, xK - P.l, ph);
    ctx.fillStyle = "rgba(50,255,150,0.03)"; ctx.fillRect(xK, P.t, P.l + pw - xK, ph);
    ctx.strokeStyle = "rgba(255,200,50,0.4)"; ctx.setLineDash([3, 3]);
    ctx.beginPath(); ctx.moveTo(xK, P.t); ctx.lineTo(xK, P.t + ph); ctx.stroke(); ctx.setLineDash([]);
    ctx.fillStyle = "rgba(255,200,50,0.5)"; ctx.font = "10px 'IBM Plex Mono',monospace"; ctx.textAlign = "center";
    ctx.fillText("impulse", (P.l + xK) / 2, P.t + 16);
    ctx.fillStyle = "rgba(50,255,150,0.5)";
    ctx.fillText("libre", (xK + P.l + pw) / 2, P.t + 16);

    const yV0 = P.t + ph - (v0 / maxV) * ph;
    ctx.strokeStyle = "rgba(255,200,50,0.2)"; ctx.setLineDash([2, 4]);
    ctx.beginPath(); ctx.moveTo(P.l, yV0); ctx.lineTo(P.l + pw, yV0); ctx.stroke(); ctx.setLineDash([]);
    ctx.fillStyle = "rgba(255,200,50,0.4)"; ctx.font = "9px 'IBM Plex Mono',monospace"; ctx.textAlign = "right";
    ctx.fillText(`v₀=${v0}`, P.l + pw - 5, yV0 - 4);

    ctx.lineWidth = 2; ctx.beginPath();
    let f = true;
    for (const q of velHist) {
      ctx.strokeStyle = q.phase === "kick" ? "#ffcc00" : "#4caf50";
      const x = P.l + (q.t / maxT) * pw;
      const y = P.t + ph - (q.speed / maxV) * ph;
      if (f) { ctx.moveTo(x, y); f = false; } else ctx.lineTo(x, y);
    }
    ctx.stroke();

    const freePts = velHist.filter(q => q.phase === "free");
    if (freePts.length > 5) {
      const lastV = freePts[freePts.length - 1].speed;
      const firstV = freePts[0].speed;
      ctx.fillStyle = "#4caf50"; ctx.font = "bold 13px 'IBM Plex Mono',monospace"; ctx.textAlign = "right";
      ctx.fillText(`v_libre = ${lastV.toFixed(4)}`, P.l + pw - 10, P.t + 40);
      ctx.fillStyle = "#7888a8"; ctx.font = "11px 'IBM Plex Mono',monospace";
      ctx.fillText(`v_ini_libre = ${firstV.toFixed(4)}`, P.l + pw - 10, P.t + 57);
      if (firstV > 1e-6) {
        ctx.fillText(`ratio fin/start = ${(lastV / firstV * 100).toFixed(1)}%`, P.l + pw - 10, P.t + 74);
      }
    }

    ctx.fillStyle = "#c8d4e8"; ctx.font = "bold 14px 'IBM Plex Mono',monospace"; ctx.textAlign = "center";
    ctx.fillText(`Speed — θ=${angDeg}° · coupling=${vCoupling} · R_sense=${R_SENSE}`, W / 2, 28);
  }, [velHist, tab, angDeg, tKick, v0, vCoupling]);

  return (
    <div style={{ fontFamily: "'IBM Plex Mono','Fira Code',monospace", background: "#060a14", color: "#b8c8e0", minHeight: "100vh", padding: "16px 20px" }}>
      <div style={{ borderBottom: "1px solid #1a2540", paddingBottom: 12, marginBottom: 14 }}>
        <h1 style={{ fontSize: 18, fontWeight: 700, color: "#dce4f0", margin: 0 }}>Drainage Lattice — Impulse and inertia</h1>
        <p style={{ fontSize: 10, color: "#4a5a78", margin: "4px 0 0" }}>
          {N}×{N} · κ={KAPPA} · α={ALPHA} · R_sense={R_SENSE} · Ch.10, 19, 20
        </p>
      </div>

      <div style={{ display: "flex", gap: 6, marginBottom: 8, flexWrap: "wrap", alignItems: "center" }}>
        <span style={{ fontSize: 11, color: "#5878a0" }}>Angle :</span>
        {ANGLES_DEG.map(a => (
          <button key={a} onClick={() => { setAngDeg(a); doReset(); }} style={{
            padding: "5px 12px", fontSize: 11, fontFamily: "inherit",
            background: a === angDeg ? "#1a3050" : "transparent",
            color: a === angDeg ? "#00e5ff" : "#4a6080",
            border: `1px solid ${a === angDeg ? "#00e5ff" : "#1a2540"}`,
            borderRadius: 3, cursor: "pointer"
          }}>{a}°</button>
        ))}
      </div>

      <div style={{ display: "flex", gap: 16, marginBottom: 10, flexWrap: "wrap", alignItems: "center" }}>
        <div style={{ display: "flex", alignItems: "center", gap: 6 }}>
          <span style={{ fontSize: 10, color: "#5878a0", minWidth: 65 }}>v₀ = {v0.toFixed(2)}c</span>
          <input type="range" min="0.01" max="0.4" step="0.01" value={v0}
            onChange={e => { setV0(parseFloat(e.target.value)); doReset(); }} style={{ width: 90 }} />
        </div>
        <div style={{ display: "flex", alignItems: "center", gap: 6 }}>
          <span style={{ fontSize: 10, color: "#5878a0", minWidth: 65 }}>kick = {tKick}</span>
          <input type="range" min="20" max="800" step="20" value={tKick}
            onChange={e => { setTKick(parseInt(e.target.value)); doReset(); }} style={{ width: 90 }} />
        </div>
        <div style={{ display: "flex", alignItems: "center", gap: 6 }}>
          <span style={{ fontSize: 10, color: "#ff9800", minWidth: 95 }}>coupling = {vCoupling.toFixed(0)}</span>
          <input type="range" min="1" max="500" step="1" value={vCoupling}
            onChange={e => { setVCoupling(parseFloat(e.target.value)); doReset(); }} style={{ width: 140 }} />
        </div>
      </div>

      <div style={{ display: "flex", gap: 8, marginBottom: 12, flexWrap: "wrap", alignItems: "center" }}>
        <Btn onClick={() => setRunning(true)} off={running}>▶</Btn>
        <Btn onClick={() => setRunning(false)} off={!running}>⏸</Btn>
        <Btn onClick={doReset}>↺</Btn>
        <span style={{ fontSize: 11, color: phase === "kick" ? "#ffcc00" : "#4caf50", fontWeight: 500 }}>
          {phase === "kick" ? `Impulse (${Math.max(0, tKick - tick)})` : "Libre"}
        </span>
        <span style={{ fontSize: 11, color: "#5878a0" }}>
          · t={tick} · ({Math.round(srcI)},{Math.round(srcJ)})
        </span>
      </div>

      <div style={{ display: "flex", gap: 0, marginBottom: 12 }}>
        {[["grid", "Carte + trajectoire"], ["vel", "Speed vs time"]].map(([k, l]) => (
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
          {tab === "vel" && <canvas ref={cvV} width={760} height={480} style={{ width: "100%", maxWidth: 760, border: "1px solid #1a2540", borderRadius: 3 }} />}
        </div>
        <div style={{ flex: "0 0 260px", fontSize: 11 }}>
          <Pn t="PARAMETERS">
            <Rw l="θ" v={`${angDeg}°`} c="#00e5ff" />
            <Rw l="v₀" v={`${v0.toFixed(2)}c`} c="#ffcc00" />
            <Rw l="Kick" v={`${tKick} ticks`} />
            <Rw l="Coupling" v={vCoupling.toFixed(0)} c="#ff9800" />
            <Rw l="R_sense" v={R_SENSE} />
          </Pn>
          <Pn t="MÉCANISME">
            <div style={{ fontSize: 9, color: "#5a7a98", lineHeight: 1.8 }}>
              The source calcule ∇R medium one a ring
              of radius {R_SENSE} around d'it.<br /><br />
              ∇R pointe of the wake (R weak) toward
              the lattice intact (R high) = direction of motion.<br /><br />
              The speed libre = coupling × |∇R|.
              When the wake se absorbs, |∇R| decreases,
              the source slows = inertia finie.
            </div>
          </Pn>
          <Pn t="OBSERVER">
            <div style={{ fontSize: 9, color: "#5a7a98", lineHeight: 1.8 }}>
              <span style={{ color: "#ff9800" }}>1.</span> Direction conserved after kick ?<br />
              <span style={{ color: "#ff9800" }}>2.</span> Speed decreases progressively ?<br />
              <span style={{ color: "#ff9800" }}>3.</span> Coupling weak → stop fast<br />
              <span style={{ color: "#ff9800" }}>4.</span> Coupling strong → longue inertia
            </div>
          </Pn>
        </div>
      </div>
      <div style={{ marginTop: 16, padding: 12, background: "#0a0e1c", border: "1px solid #151e30", borderRadius: 3, fontSize: 10, color: "#3a5070", lineHeight: 1.7 }}>
        <span style={{ color: "#5a7aa0", fontWeight: 700 }}>Gradient of R one ring</span> — The source "sent" the lattice
        one a radius of {R_SENSE} nodes. The gradient ∇R integrated one the ring pointe toward the lattice intact
        (direction of motion past). The wake behind (R weak) creates the biais directional.
        More the wake is profond and extended, more |∇R| is large, more l'inertia persiste.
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

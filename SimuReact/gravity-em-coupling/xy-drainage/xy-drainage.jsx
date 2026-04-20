// ============================================================
// Original author: Stanislas Dewavrin
// Discrete Dynamic Drainage (DDD) — https://github.com/stanislasdewavrin/ddd
// ============================================================

import { useState, useEffect, useRef, useCallback } from "react";

const N = 50;
const R0 = 1.0;
const R_MIN = 0.005;
const KAPPA = 0.08;
const ALPHA_FLUX = 0.25;
const F_MAX = 0.05;

function idx(x, y) { return y * N + x; }

const DIRS = [
  [1, 0, 1.0], [-1, 0, 1.0], [0, 1, 1.0], [0, -1, 1.0],
  [1, 1, 0.7071067811865476], [1, -1, 0.7071067811865476],
  [-1, 1, 0.7071067811865476], [-1, -1, 0.7071067811865476],
];

function initGrid() {
  return { R: new Float64Array(N * N).fill(R0), phase: new Float64Array(N * N).fill(0) };
}

function computeChi(r) {
  return Math.max(0, Math.min(1, (r - R_MIN) / (R0 - R_MIN)));
}

function getR(R, x, y) {
  if (x < 0 || x >= N || y < 0 || y >= N) return R0;
  return R[idx(x, y)];
}

function getDelta(R, x, y) {
  if (x < 0 || x >= N || y < 0 || y >= N) return 0;
  return R0 - R[idx(x, y)];
}

function stepSimulation(state, sources) {
  const { R, phase } = state;
  const delta = new Float64Array(N * N);
  const chi = new Float64Array(N * N);
  const R_next = new Float64Array(R);
  const phase_next = new Float64Array(phase);

  for (let i = 0; i < N * N; i++) {
    chi[i] = computeChi(R[i]);
    delta[i] = R0 - R[i];
  }

  for (const s of sources) {
    const si = idx(s.x, s.y);
    const drain = KAPPA * s.energy * chi[si] * chi[si];
    R_next[si] = Math.max(R_MIN, R_next[si] - drain);
  }

  for (let y = 0; y < N; y++) {
    for (let x = 0; x < N; x++) {
      const i = idx(x, y);
      const di = delta[i];
      let bestDiff = 0, bestJ = -1, bestIsGhost = false;

      for (let d = 0; d < 8; d++) {
        const nx = x + DIRS[d][0], ny = y + DIRS[d][1], w = DIRS[d][2];
        const dj = getDelta(R, nx, ny);
        const diff = (di - dj) * w;
        if (diff > bestDiff) {
          bestDiff = diff;
          bestIsGhost = (nx < 0 || nx >= N || ny < 0 || ny >= N);
          bestJ = bestIsGhost ? -1 : idx(nx, ny);
        }
      }

      if (bestDiff > 1e-12) {
        const flux = Math.min(F_MAX, ALPHA_FLUX * bestDiff);
        R_next[i] += flux;
        if (!bestIsGhost && bestJ >= 0) R_next[bestJ] -= flux;
      }
    }
  }

  for (let i = 0; i < N * N; i++) {
    R_next[i] = Math.min(R0, Math.max(R_MIN, R_next[i]));
  }

  for (let y = 0; y < N; y++) {
    for (let x = 0; x < N; x++) {
      const i = idx(x, y);
      const ri = R_next[i];
      let ax = 0, ay = 0;
      for (let d = 0; d < 8; d++) {
        const rj = getR(R_next, x + DIRS[d][0], y + DIRS[d][1]);
        const w = DIRS[d][2];
        ax += (rj - ri) * w * DIRS[d][0];
        ay += (rj - ri) * w * DIRS[d][1];
      }
      const norm = Math.sqrt(ax * ax + ay * ay);
      if (norm > 1e-14) phase_next[i] = Math.atan2(ay, ax);
    }
  }

  return { R: R_next, phase: phase_next };
}

// Heatmap: deficit 0→1 mapped through blue → cyan → green → yellow → red
function heatmapColor(t) {
  // t in [0,1] where 0 = no deficit, 1 = max deficit
  let r, g, b;
  if (t < 0.25) {
    const s = t / 0.25;
    r = 10; g = Math.floor(40 + s * 200); b = Math.floor(80 + s * 175);
  } else if (t < 0.5) {
    const s = (t - 0.25) / 0.25;
    r = Math.floor(10 + s * 40); g = Math.floor(210 + s * 45); b = Math.floor(255 - s * 155);
  } else if (t < 0.75) {
    const s = (t - 0.5) / 0.25;
    r = Math.floor(50 + s * 205); g = Math.floor(255 - s * 30); b = Math.floor(100 - s * 80);
  } else {
    const s = (t - 0.75) / 0.25;
    r = 255; g = Math.floor(225 - s * 200); b = Math.floor(20 - s * 20);
  }
  return [r, g, b];
}

export default function TrameXY() {
  const [state, setState] = useState(null);
  const [sources, setSources] = useState([]);
  const [tick, setTick] = useState(0);
  const [running, setRunning] = useState(false);
  const [speed, setSpeed] = useState(5);
  const [mode, setMode] = useState("heatmap");
  const [showArrows, setShowArrows] = useState(true);
  const canvasRef = useRef(null);
  const animRef = useRef(null);
  const stateRef = useRef(null);
  const srcRef = useRef([]);

  const CELL = Math.max(8, Math.floor(
    Math.min(560, typeof window !== "undefined" ? window.innerWidth - 60 : 560) / N
  ));
  const SIZE = CELL * N;

  useEffect(() => {
    const g = initGrid();
    setState(g);
    stateRef.current = g;
    const def = [
      { x: 15, y: 25, energy: 2.0 },
      { x: 35, y: 25, energy: 1.5 },
    ];
    setSources(def);
    srcRef.current = def;
  }, []);

  const draw = useCallback(() => {
    const canvas = canvasRef.current;
    const st = stateRef.current;
    const srcs = srcRef.current;
    if (!canvas || !st) return;
    const ctx = canvas.getContext("2d");
    const imgData = ctx.createImageData(SIZE, SIZE);
    const pix = imgData.data;

    // Find max deficit for normalization
    let maxDef = 0;
    for (let i = 0; i < N * N; i++) {
      const d = R0 - st.R[i];
      if (d > maxDef) maxDef = d;
    }
    if (maxDef < 1e-10) maxDef = 1;

    for (let y = 0; y < N; y++) {
      for (let x = 0; x < N; x++) {
        const i = idx(x, y);
        const chi = computeChi(st.R[i]);
        const ph = st.phase[i];
        const deficit = R0 - st.R[i];
        let cr, cg, cb;

        if (mode === "heatmap") {
          const t = Math.min(1, deficit / maxDef);
          [cr, cg, cb] = heatmapColor(t);
          // darken background (no deficit)
          if (t < 0.01) { cr = 12; cg = 14; cb = 22; }
        } else if (mode === "deficit") {
          const v = Math.floor(18 + chi * 225);
          cr = v; cg = v; cb = v;
        } else {
          const hue = ((ph * 180 / Math.PI) + 360) % 360;
          const h6 = hue / 60;
          const s = 0.82;
          const l = 0.10 + chi * 0.58;
          const C2 = (1 - Math.abs(2 * l - 1)) * s;
          const X = C2 * (1 - Math.abs(h6 % 2 - 1));
          const m = l - C2 / 2;
          let r1 = 0, g1 = 0, b1 = 0;
          if (h6 < 1) { r1 = C2; g1 = X; }
          else if (h6 < 2) { r1 = X; g1 = C2; }
          else if (h6 < 3) { g1 = C2; b1 = X; }
          else if (h6 < 4) { g1 = X; b1 = C2; }
          else if (h6 < 5) { r1 = X; b1 = C2; }
          else { r1 = C2; b1 = X; }
          cr = Math.floor((r1 + m) * 255);
          cg = Math.floor((g1 + m) * 255);
          cb = Math.floor((b1 + m) * 255);
        }

        for (let py = 0; py < CELL; py++) {
          for (let px = 0; px < CELL; px++) {
            const off = ((y * CELL + py) * SIZE + (x * CELL + px)) * 4;
            pix[off] = cr; pix[off+1] = cg; pix[off+2] = cb; pix[off+3] = 255;
          }
        }
      }
    }
    ctx.putImageData(imgData, 0, 0);

    // Grid
    if (CELL >= 10) {
      ctx.strokeStyle = mode === "heatmap" ? "rgba(255,255,255,0.06)" : "rgba(255,255,255,0.035)";
      ctx.lineWidth = 0.5;
      for (let i = 0; i <= N; i++) {
        ctx.beginPath(); ctx.moveTo(i*CELL,0); ctx.lineTo(i*CELL,SIZE); ctx.stroke();
        ctx.beginPath(); ctx.moveTo(0,i*CELL); ctx.lineTo(SIZE,i*CELL); ctx.stroke();
      }
    }

    // Arrows
    if (showArrows && CELL >= 8) {
      for (let y = 0; y < N; y++) {
        for (let x = 0; x < N; x++) {
          const i = idx(x, y);
          const chi = computeChi(st.R[i]);
          if (chi > 0.998) continue;

          const ri = st.R[i];
          let ax = 0, ay = 0;
          for (let d = 0; d < 8; d++) {
            const rj = getR(st.R, x+DIRS[d][0], y+DIRS[d][1]);
            const w = DIRS[d][2];
            ax += (rj - ri) * w * DIRS[d][0];
            ay += (rj - ri) * w * DIRS[d][1];
          }
          const mag = Math.sqrt(ax * ax + ay * ay);
          if (mag < 1e-8) continue;

          const ph = st.phase[i];
          const cx = x * CELL + CELL / 2;
          const cy = y * CELL + CELL / 2;
          const len = CELL * 0.38 * Math.min(1, mag * 60);
          const ddx = Math.cos(ph) * len;
          const ddy = Math.sin(ph) * len;

          const deficit = 1 - chi;
          const arrowAlpha = mode === "heatmap"
            ? (deficit > 0.1 ? 0.7 : 0.3)
            : (deficit > 0.1 ? 0.55 : 0.22);
          ctx.strokeStyle = `rgba(255,255,255,${arrowAlpha})`;
          ctx.lineWidth = Math.max(0.7, CELL / 14);
          ctx.beginPath();
          ctx.moveTo(cx - ddx*0.45, cy - ddy*0.45);
          ctx.lineTo(cx + ddx*0.45, cy + ddy*0.45);
          ctx.stroke();

          const hl = len * 0.26;
          ctx.beginPath();
          ctx.moveTo(cx + ddx*0.45, cy + ddy*0.45);
          ctx.lineTo(cx + ddx*0.45 - hl*Math.cos(ph-0.55), cy + ddy*0.45 - hl*Math.sin(ph-0.55));
          ctx.moveTo(cx + ddx*0.45, cy + ddy*0.45);
          ctx.lineTo(cx + ddx*0.45 - hl*Math.cos(ph+0.55), cy + ddy*0.45 - hl*Math.sin(ph+0.55));
          ctx.stroke();
        }
      }
    }

    // Sources
    ctx.strokeStyle = "#ffffff";
    ctx.lineWidth = 1.5;
    for (const s of srcs) {
      ctx.beginPath();
      ctx.arc(s.x*CELL+CELL/2, s.y*CELL+CELL/2, CELL*0.35, 0, Math.PI*2);
      ctx.stroke();
    }

    // Heatmap legend bar
    if (mode === "heatmap") {
      const lw = 160, lh = 10, lx = SIZE - lw - 12, ly = SIZE - lh - 12;
      for (let px = 0; px < lw; px++) {
        const t = px / lw;
        const [r, g, b] = heatmapColor(t);
        ctx.fillStyle = `rgb(${r},${g},${b})`;
        ctx.fillRect(lx + px, ly, 1, lh);
      }
      ctx.strokeStyle = "rgba(255,255,255,0.2)";
      ctx.lineWidth = 0.5;
      ctx.strokeRect(lx, ly, lw, lh);
      ctx.fillStyle = "rgba(255,255,255,0.5)";
      ctx.font = "9px monospace";
      ctx.fillText("δ=0", lx, ly - 3);
      ctx.fillText(`δ=${maxDef.toFixed(3)}`, lx + lw - 48, ly - 3);
    }
  }, [CELL, SIZE, mode, showArrows]);

  useEffect(() => { draw(); }, [state, draw]);

  const doStep = useCallback(() => {
    stateRef.current = stepSimulation(stateRef.current, srcRef.current);
    setState(stateRef.current);
    setTick(t => t + 1);
  }, []);

  const doN = useCallback((n) => {
    for (let i = 0; i < n; i++) {
      stateRef.current = stepSimulation(stateRef.current, srcRef.current);
    }
    setState(stateRef.current);
    setTick(t => t + n);
  }, []);

  useEffect(() => {
    if (!running) { if (animRef.current) clearInterval(animRef.current); return; }
    animRef.current = setInterval(() => {
      for (let i = 0; i < speed; i++) {
        stateRef.current = stepSimulation(stateRef.current, srcRef.current);
      }
      setState(stateRef.current);
      setTick(t => t + speed);
    }, 30);
    return () => clearInterval(animRef.current);
  }, [running, speed]);

  const handleClick = useCallback((e) => {
    const rect = canvasRef.current.getBoundingClientRect();
    const x = Math.floor((e.clientX - rect.left) / CELL);
    const y = Math.floor((e.clientY - rect.top) / CELL);
    if (x >= 0 && x < N && y >= 0 && y < N) {
      setSources(prev => {
        const next = [...prev, { x, y, energy: 1.5 }];
        srcRef.current = next;
        return next;
      });
    }
  }, [CELL]);

  const reset = useCallback(() => {
    setRunning(false);
    const g = initGrid();
    setState(g);
    stateRef.current = g;
    setTick(0);
    const def = [{ x: 15, y: 25, energy: 2.0 }, { x: 35, y: 25, energy: 1.5 }];
    setSources(def);
    srcRef.current = def;
  }, []);

  let minR = R0, maxD = 0, avgChi = 0, affected = 0;
  if (state) {
    for (let i = 0; i < N*N; i++) {
      if (state.R[i] < minR) minR = state.R[i];
      const d = R0 - state.R[i];
      if (d > maxD) maxD = d;
      avgChi += computeChi(state.R[i]);
      if (computeChi(state.R[i]) < 0.999) affected++;
    }
    avgChi /= N*N;
  }

  const B = {
    background: "#111318", border: "1px solid #252830", color: "#b0b8c8",
    padding: "5px 12px", borderRadius: 3, fontSize: 11.5, cursor: "pointer",
    fontFamily: "inherit",
  };
  const BA = { ...B, background: "#162244", borderColor: "#3a6acc" };

  return (
    <div style={{
      fontFamily: "'IBM Plex Mono', monospace",
      background: "#06070b", color: "#a0a8b8",
      minHeight: "100vh", padding: 18,
    }}>
      <div style={{ maxWidth: 680, margin: "0 auto" }}>
        <h1 style={{ fontSize: 16, fontWeight: 700, color: "#d8dde8", margin: "0 0 2px" }}>
          Drainage Lattice — Phases XY · 8 neighbors
        </h1>
        <p style={{ fontSize: 10, color: "#50586a", margin: "0 0 16px" }}>
          {N}×{N} · Moore (8-connexe) · Mono-transfert/tick · Boundaries ghosts R=R₀
        </p>

        <div style={{ display: "flex", flexWrap: "wrap", gap: 5, marginBottom: 8, alignItems: "center" }}>
          <button onClick={() => setRunning(!running)} style={B}>{running ? "⏸ Pause" : "▶ Run"}</button>
          <button onClick={doStep} style={B}>+1</button>
          <button onClick={() => doN(50)} style={B}>+50</button>
          <button onClick={() => doN(200)} style={B}>+200</button>
          <button onClick={reset} style={B}>↺</button>
          <button onClick={() => { setSources([]); srcRef.current = []; }} style={B}>✕ src</button>
          <span style={{ fontSize: 9.5, color: "#3e4656", margin: "0 4px" }}>|</span>
          <input type="range" min={1} max={30} value={speed} onChange={e => setSpeed(+e.target.value)}
            style={{ width: 65, accentColor: "#4a7fdf" }} />
          <span style={{ fontSize: 9.5, color: "#50586a" }}>×{speed}</span>
        </div>
        <div style={{ display: "flex", flexWrap: "wrap", gap: 5, marginBottom: 12, alignItems: "center" }}>
          <button onClick={() => setMode("heatmap")} style={mode==="heatmap"?BA:B}>🌡 Heatmap δ</button>
          <button onClick={() => setMode("phase")} style={mode==="phase"?BA:B}>Phase θ</button>
          <button onClick={() => setMode("deficit")} style={mode==="deficit"?BA:B}>Deficit N&B</button>
          <label style={{ fontSize: 10, color: "#50586a", display: "flex", alignItems: "center", gap: 3, cursor: "pointer", marginLeft: 6 }}>
            <input type="checkbox" checked={showArrows} onChange={e => setShowArrows(e.target.checked)} style={{ accentColor: "#4a7fdf" }} />
            n̂_i
          </label>
        </div>

        <div style={{ border: "1px solid #181c24", borderRadius: 3, overflow: "hidden", display: "inline-block", cursor: "crosshair" }}>
          <canvas ref={canvasRef} width={SIZE} height={SIZE} onClick={handleClick}
            style={{ display: "block", width: SIZE, height: SIZE }} />
        </div>
        <p style={{ fontSize: 9, color: "#333a48", margin: "3px 0 12px" }}>Cliquer = ajouter source (E=1.5)</p>

        <div style={{ display: "grid", gridTemplateColumns: "repeat(auto-fit, minmax(100px, 1fr))", gap: 6, marginBottom: 14 }}>
          {[["Tick", tick], ["R_min", minR.toFixed(4)], ["δ_max", maxD.toFixed(4)], ["χ̄", avgChi.toFixed(4)], ["Affected", affected], ["Src", sources.length]].map(([l,v]) => (
            <div key={l} style={{ background: "#0b0d12", border: "1px solid #181c24", borderRadius: 3, padding: "5px 8px" }}>
              <div style={{ fontSize: 8.5, color: "#3e4656" }}>{l}</div>
              <div style={{ fontSize: 13, fontWeight: 600, color: "#d0d6e2" }}>{v}</div>
            </div>
          ))}
        </div>

        <div style={{ background: "#0a0c10", border: "1px solid #181c24", borderRadius: 3, padding: 10, fontSize: 10, lineHeight: 1.8, color: "#5a6478" }}>
          <div style={{ fontWeight: 700, color: "#8890a4", marginBottom: 3 }}>Mechanism · 8-connexe</div>
          <div>1. D_i = κ·E_i·χ²_i — drainage</div>
          <div>2. j* = argmax₈(w·(δ_i−δ_j)) — <span style={{color:"#7aafff"}}>mono-transfer</span></div>
          <div>3. w = 1 (cardinal) | 1/√2 (diagonal)</div>
          <div>4. θ_i = atan2(A_i) — phase emergent</div>
          <div style={{ marginTop: 4, color: "#3a4258", fontStyle: "italic" }}>
            Heatmap : normalisation dynamics one δ_max current
          </div>
        </div>
      </div>
    </div>
  );
}

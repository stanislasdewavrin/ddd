// ============================================================
// Original author: Stanislas Dewavrin
// Discrete Dynamic Drainage (DDD) — https://github.com/stanislasdewavrin/ddd
// ============================================================

import { useState, useEffect, useRef, useCallback } from "react";

// ============================================================
// DRAINAGE LATTICE — ℤ_N simulation one irregular lattice
// Blocs 1 & 2 : frustration spectrum + stability of defects
// ============================================================

// --- Graph generation (Delaunay one random points) ---
function generatePoints(count, w, h, margin) {
  const pts = [];
  for (let i = 0; i < count; i++) {
    pts.push([margin + Math.random() * (w - 2 * margin), margin + Math.random() * (h - 2 * margin)]);
  }
  return pts;
}

// Simple Delaunay via Bowyer-Watson
function delaunay(points) {
  const n = points.length;
  const coords = new Float64Array(n * 2);
  for (let i = 0; i < n; i++) {
    coords[i * 2] = points[i][0];
    coords[i * 2 + 1] = points[i][1];
  }

  // Super triangle
  const minX = Math.min(...points.map(p => p[0]));
  const minY = Math.min(...points.map(p => p[1]));
  const maxX = Math.max(...points.map(p => p[0]));
  const maxY = Math.max(...points.map(p => p[1]));
  const dx = maxX - minX, dy = maxY - minY;
  const dmax = Math.max(dx, dy) * 10;

  const st = [
    [minX - dmax, minY - dmax],
    [minX + dmax * 3, minY - dmax],
    [minX - dmax, minY + dmax * 3]
  ];
  const allPts = [...points, ...st];

  let triangles = [{ v: [n, n + 1, n + 2] }];
  computeCircumcircles(triangles, allPts);

  for (let i = 0; i < n; i++) {
    const p = points[i];
    const bad = [];
    const good = [];

    for (let t = 0; t < triangles.length; t++) {
      const tri = triangles[t];
      const ddx = p[0] - tri.cx;
      const ddy = p[1] - tri.cy;
      if (ddx * ddx + ddy * ddy < tri.cr2) {
        bad.push(t);
      }
    }

    const edges = [];
    for (const bi of bad) {
      const tri = triangles[bi];
      for (let e = 0; e < 3; e++) {
        const a = tri.v[e], b = tri.v[(e + 1) % 3];
        const edgeKey = Math.min(a, b) + "," + Math.max(a, b);
        let shared = false;
        for (const bj of bad) {
          if (bj === bi) continue;
          const t2 = triangles[bj];
          for (let e2 = 0; e2 < 3; e2++) {
            const a2 = t2.v[e2], b2 = t2.v[(e2 + 1) % 3];
            const ek2 = Math.min(a2, b2) + "," + Math.max(a2, b2);
            if (ek2 === edgeKey) { shared = true; break; }
          }
          if (shared) break;
        }
        if (!shared) edges.push([a, b]);
      }
    }

    const newTris = [];
    for (const tri of triangles) {
      if (!bad.includes(triangles.indexOf(tri))) newTris.push(tri);
    }
    triangles = newTris;

    for (const [a, b] of edges) {
      triangles.push({ v: [i, a, b] });
    }
    computeCircumcircles(triangles, allPts);
  }

  // Remove super triangle vertices
  triangles = triangles.filter(t => t.v.every(v => v < n));

  // Extract edges
  const edgeSet = new Set();
  const edgeList = [];
  for (const t of triangles) {
    for (let e = 0; e < 3; e++) {
      const a = t.v[e], b = t.v[(e + 1) % 3];
      const key = Math.min(a, b) + "," + Math.max(a, b);
      if (!edgeSet.has(key)) {
        edgeSet.add(key);
        edgeList.push([a, b]);
      }
    }
  }

  // Adjacency
  const adj = Array.from({ length: n }, () => []);
  for (const [a, b] of edgeList) {
    adj[a].push(b);
    adj[b].push(a);
  }

  return { edges: edgeList, adj, triangles };
}

function computeCircumcircles(tris, pts) {
  for (const t of tris) {
    if (t.cx !== undefined) continue;
    const [a, b, c] = t.v;
    const ax = pts[a][0], ay = pts[a][1];
    const bx = pts[b][0], by = pts[b][1];
    const cx = pts[c][0], cy = pts[c][1];
    const D = 2 * (ax * (by - cy) + bx * (cy - ay) + cx * (ay - by));
    if (Math.abs(D) < 1e-10) {
      t.cx = (ax + bx + cx) / 3;
      t.cy = (ay + by + cy) / 3;
      t.cr2 = 1e18;
    } else {
      t.cx = ((ax * ax + ay * ay) * (by - cy) + (bx * bx + by * by) * (cy - ay) + (cx * cx + cy * cy) * (ay - by)) / D;
      t.cy = ((ax * ax + ay * ay) * (cx - bx) + (bx * bx + by * by) * (ax - cx) + (cx * cx + cy * cy) * (bx - ax)) / D;
      const ddx = ax - t.cx, ddy = ay - t.cy;
      t.cr2 = ddx * ddx + ddy * ddy;
    }
  }
}

// --- Z_N projection ---
function projectZN(angle, N) {
  if (N === 0) return angle; // continuous
  const step = (2 * Math.PI) / N;
  return Math.round(angle / step) * step;
}

function angleDiff(a, b) {
  let d = a - b;
  while (d > Math.PI) d -= 2 * Math.PI;
  while (d < -Math.PI) d += 2 * Math.PI;
  return d;
}

// --- Vortex creation ---
function createVortex(points, cx, cy, charge) {
  return points.map(p => {
    const dx = p[0] - cx, dy = p[1] - cy;
    return Math.atan2(dy, dx) * charge;
  });
}

// --- Energy & defect computation ---
function computeEnergy(angles, edges) {
  let E = 0;
  for (const [i, j] of edges) {
    const d = angleDiff(angles[i], angles[j]);
    E += 1 - Math.cos(d);
  }
  return E;
}

function computeDefects(angles, triangles) {
  const defects = [];
  for (const t of triangles) {
    const [a, b, c] = t.v;
    let wind = 0;
    wind += angleDiff(angles[b], angles[a]);
    wind += angleDiff(angles[c], angles[b]);
    wind += angleDiff(angles[a], angles[c]);
    const charge = wind / (2 * Math.PI);
    if (Math.abs(charge) > 0.3) {
      defects.push({ tri: t.v, charge });
    }
  }
  return defects;
}

function computePerLinkHistogram(angles, edges, N) {
  const bins = new Map();
  for (const [i, j] of edges) {
    const d = angleDiff(angles[i], angles[j]);
    const cost = +(1 - Math.cos(d)).toFixed(6);
    bins.set(cost, (bins.get(cost) || 0) + 1);
  }
  return [...bins.entries()].sort((a, b) => a[0] - b[0]);
}

// --- Relaxation step ---
function relaxStep(angles, adj, edges, N, tauAlign, J) {
  const next = [...angles];
  for (let i = 0; i < angles.length; i++) {
    let sum = 0;
    for (const j of adj[i]) {
      sum += Math.sin(angleDiff(angles[j], angles[i]));
    }
    let newAngle = angles[i] + (J * sum) / tauAlign;
    if (N > 0) newAngle = projectZN(newAngle, N);
    next[i] = newAngle;
  }
  return next;
}

// --- Colors ---
const COLORS = {
  bg: "#0a0a0f",
  panel: "#12121a",
  panelBorder: "#1e1e2e",
  text: "#c8c8d8",
  textDim: "#6a6a8a",
  accent: "#7b68ee",
  accentDim: "#4a3cb8",
  link: "#2a2a45",
  linkStress: "#ff4466",
  nodeBase: "#5555aa",
  nodeHigh: "#ee6688",
  defectPos: "#ff3355",
  defectNeg: "#33aaff",
  chart: ["#7b68ee", "#ff6b8a", "#44ddaa", "#ffaa33", "#44aaff", "#ff44aa"],
};

const W = 700, H = 440;
const NODE_COUNT = 80;

export default function TrameZNSimulation() {
  const canvasRef = useRef(null);
  const [N, setN] = useState(4);
  const [mode, setMode] = useState("random"); // random, vortex, halfvortex
  const [running, setRunning] = useState(false);
  const [tick, setTick] = useState(0);
  const [energy, setEnergy] = useState(0);
  const [defectCount, setDefectCount] = useState(0);
  const [seed, setSeed] = useState(0);
  const [speed, setSpeed] = useState(1);
  const [histogram, setHistogram] = useState([]);
  const [energyHistory, setEnergyHistory] = useState([]);

  const stateRef = useRef(null);

  // Initialize graph + angles
  const init = useCallback(() => {
    const points = generatePoints(NODE_COUNT, W, H, 30);
    const { edges, adj, triangles } = delaunay(points);

    let angles;
    const cx = W / 2, cy = H / 2;

    if (mode === "vortex") {
      angles = createVortex(points, cx, cy, 1.0);
    } else if (mode === "halfvortex") {
      angles = createVortex(points, cx, cy, 0.5);
    } else {
      angles = points.map(() => Math.random() * 2 * Math.PI);
    }

    // Project to Z_N si needed
    if (N > 0) {
      angles = angles.map(a => projectZN(a, N));
    }

    stateRef.current = { points, edges, adj, triangles, angles };
    const E = computeEnergy(angles, edges);
    const defs = computeDefects(angles, triangles);
    setEnergy(E);
    setDefectCount(defs.length);
    setTick(0);
    setHistogram(computePerLinkHistogram(angles, edges, N));
    setEnergyHistory([{ t: 0, E }]);
    setRunning(false);
  }, [N, mode, seed]);

  useEffect(() => { init(); }, [init]);

  // Animation loop
  useEffect(() => {
    if (!running || !stateRef.current) return;
    let raf;
    let localTick = tick;

    const step = () => {
      if (!stateRef.current) return;
      const s = stateRef.current;
      for (let k = 0; k < speed; k++) {
        s.angles = relaxStep(s.angles, s.adj, s.edges, N, 3.0, 1.0);
        localTick++;
      }
      const E = computeEnergy(s.angles, s.edges);
      const defs = computeDefects(s.angles, s.triangles);
      setEnergy(E);
      setDefectCount(defs.length);
      setTick(localTick);
      setHistogram(computePerLinkHistogram(s.angles, s.edges, N));
      setEnergyHistory(prev => {
        const next = [...prev, { t: localTick, E }];
        if (next.length > 200) return next.slice(-200);
        return next;
      });
      raf = requestAnimationFrame(step);
    };
    raf = requestAnimationFrame(step);
    return () => cancelAnimationFrame(raf);
  }, [running, N, speed]);

  // Canvas rendering
  useEffect(() => {
    const canvas = canvasRef.current;
    if (!canvas || !stateRef.current) return;
    const ctx = canvas.getContext("2d");
    const s = stateRef.current;
    const dpr = window.devicePixelRatio || 1;
    canvas.width = W * dpr;
    canvas.height = H * dpr;
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);

    // Background
    ctx.fillStyle = COLORS.bg;
    ctx.fillRect(0, 0, W, H);

    // Edges with stress coloring
    for (const [i, j] of s.edges) {
      const d = angleDiff(s.angles[i], s.angles[j]);
      const stress = (1 - Math.cos(d)) / 2; // 0 to 1
      const r = Math.floor(42 + stress * 213);
      const g = Math.floor(42 - stress * 20);
      const b = Math.floor(69 + stress * 30);
      ctx.strokeStyle = `rgba(${r},${g},${b},${0.3 + stress * 0.5})`;
      ctx.lineWidth = 0.8 + stress * 1.5;
      ctx.beginPath();
      ctx.moveTo(s.points[i][0], s.points[i][1]);
      ctx.lineTo(s.points[j][0], s.points[j][1]);
      ctx.stroke();
    }

    // Defects
    const defs = computeDefects(s.angles, s.triangles);
    for (const def of defs) {
      const [a, b, c] = def.tri;
      const cx = (s.points[a][0] + s.points[b][0] + s.points[c][0]) / 3;
      const cy = (s.points[a][1] + s.points[b][1] + s.points[c][1]) / 3;
      ctx.fillStyle = def.charge > 0 ? COLORS.defectPos + "40" : COLORS.defectNeg + "40";
      ctx.beginPath();
      ctx.arc(cx, cy, 14, 0, Math.PI * 2);
      ctx.fill();
      ctx.fillStyle = def.charge > 0 ? COLORS.defectPos : COLORS.defectNeg;
      ctx.font = "bold 9px monospace";
      ctx.textAlign = "center";
      ctx.fillText(def.charge > 0 ? "+" : "−", cx, cy + 3);
    }

    // Nodes + arrows
    for (let i = 0; i < s.points.length; i++) {
      const [x, y] = s.points[i];
      const a = s.angles[i];

      // Node stress (average with neighbors)
      let avgStress = 0;
      for (const j of s.adj[i]) {
        avgStress += 1 - Math.cos(angleDiff(s.angles[i], s.angles[j]));
      }
      avgStress /= Math.max(1, s.adj[i].length);
      const t = Math.min(1, avgStress);

      const nr = Math.floor(85 + t * 153);
      const ng = Math.floor(85 - t * 30);
      const nb = Math.floor(170 - t * 50);

      // Arrow
      const arrowLen = 12;
      const ax = x + Math.cos(a) * arrowLen;
      const ay = y + Math.sin(a) * arrowLen;
      ctx.strokeStyle = `rgb(${nr},${ng},${nb})`;
      ctx.lineWidth = 1.8;
      ctx.beginPath();
      ctx.moveTo(x, y);
      ctx.lineTo(ax, ay);
      ctx.stroke();

      // Arrowhead
      const headLen = 4;
      const ha1 = a + 2.6;
      const ha2 = a - 2.6;
      ctx.beginPath();
      ctx.moveTo(ax, ay);
      ctx.lineTo(ax + Math.cos(ha1) * headLen, ay + Math.sin(ha1) * headLen);
      ctx.moveTo(ax, ay);
      ctx.lineTo(ax + Math.cos(ha2) * headLen, ay + Math.sin(ha2) * headLen);
      ctx.stroke();

      // Node dot
      ctx.fillStyle = `rgb(${nr},${ng},${nb})`;
      ctx.beginPath();
      ctx.arc(x, y, 3, 0, Math.PI * 2);
      ctx.fill();
    }

    // Z_N indicator
    ctx.fillStyle = COLORS.accent;
    ctx.font = "bold 13px 'JetBrains Mono', monospace";
    ctx.textAlign = "left";
    ctx.fillText(N === 0 ? "U(1) continu" : `ℤ${N} — ${N} angles`, 12, 20);
    ctx.fillStyle = COLORS.textDim;
    ctx.font = "11px monospace";
    ctx.fillText(`tick ${tick}`, 12, 36);

  }, [tick, energy, N, seed, mode]);

  // Energy chart (small)
  const chartW = 200, chartH = 60;
  const renderChart = () => {
    if (energyHistory.length < 2) return null;
    const maxE = Math.max(...energyHistory.map(h => h.E), 1);
    const pts = energyHistory.map((h, i) => {
      const x = (i / (energyHistory.length - 1)) * chartW;
      const y = chartH - (h.E / maxE) * (chartH - 4);
      return `${x},${y}`;
    }).join(" ");
    return (
      <svg width={chartW} height={chartH} style={{ display: "block" }}>
        <polyline points={pts} fill="none" stroke={COLORS.accent} strokeWidth="1.5" />
      </svg>
    );
  };

  // Histogram bars
  const renderHistogram = () => {
    if (histogram.length === 0) return null;
    const maxCount = Math.max(...histogram.map(h => h[1]));
    const barW = Math.max(4, Math.min(20, 180 / histogram.length));
    return (
      <svg width={Math.min(200, histogram.length * (barW + 2))} height={50} style={{ display: "block" }}>
        {histogram.map(([cost, count], i) => {
          const h = (count / maxCount) * 44;
          return (
            <g key={i}>
              <rect
                x={i * (barW + 2)}
                y={50 - h}
                width={barW}
                height={h}
                fill={COLORS.accent}
                opacity={0.8}
              />
              <title>{`cost=${cost.toFixed(3)} × ${count}`}</title>
            </g>
          );
        })}
      </svg>
    );
  };

  const btnStyle = (active) => ({
    padding: "6px 14px",
    border: `1px solid ${active ? COLORS.accent : COLORS.panelBorder}`,
    borderRadius: "4px",
    background: active ? COLORS.accentDim + "60" : COLORS.panel,
    color: active ? "#fff" : COLORS.textDim,
    cursor: "pointer",
    fontSize: "12px",
    fontFamily: "'JetBrains Mono', monospace",
    transition: "all 0.15s",
  });

  return (
    <div style={{
      background: COLORS.bg,
      color: COLORS.text,
      fontFamily: "'JetBrains Mono', 'Fira Code', monospace",
      minHeight: "100vh",
      padding: "16px",
      boxSizing: "border-box",
    }}>
      {/* Title */}
      <div style={{ marginBottom: "12px" }}>
        <div style={{ fontSize: "15px", fontWeight: 700, color: COLORS.accent, letterSpacing: "0.5px" }}>
          DRAINAGE LATTICE — Dynamics ℤ<sub>N</sub> one network irregular
        </div>
        <div style={{ fontSize: "10px", color: COLORS.textDim, marginTop: "2px" }}>
          Blocs 1 & 2 : frustration spectrum, stability of defects topological
        </div>
      </div>

      {/* Controls row */}
      <div style={{
        display: "flex",
        gap: "8px",
        flexWrap: "wrap",
        marginBottom: "10px",
        alignItems: "center",
      }}>
        {/* N selector */}
        <div style={{ display: "flex", gap: "3px", alignItems: "center" }}>
          <span style={{ fontSize: "10px", color: COLORS.textDim, marginRight: "4px" }}>N :</span>
          {[2, 3, 4, 6, 0].map(n => (
            <button key={n} style={btnStyle(N === n)} onClick={() => setN(n)}>
              {n === 0 ? "U(1)" : `${n}`}
            </button>
          ))}
        </div>

        <div style={{ width: "1px", height: "24px", background: COLORS.panelBorder }} />

        {/* Mode */}
        <div style={{ display: "flex", gap: "3px", alignItems: "center" }}>
          <span style={{ fontSize: "10px", color: COLORS.textDim, marginRight: "4px" }}>init :</span>
          {[
            ["random", "random"],
            ["vortex", "vortex +1"],
            ["halfvortex", "½ vortex"],
          ].map(([m, label]) => (
            <button key={m} style={btnStyle(mode === m)} onClick={() => setMode(m)}>
              {label}
            </button>
          ))}
        </div>

        <div style={{ width: "1px", height: "24px", background: COLORS.panelBorder }} />

        {/* Actions */}
        <button style={btnStyle(running)} onClick={() => setRunning(!running)}>
          {running ? "⏸ pause" : "▶ relaxer"}
        </button>
        <button style={btnStyle(false)} onClick={() => setSeed(s => s + 1)}>
          ↻ nouveau network
        </button>
        <button style={btnStyle(false)} onClick={init}>
          ↺ reset
        </button>

        {/* Speed */}
        <div style={{ display: "flex", gap: "3px", alignItems: "center" }}>
          <span style={{ fontSize: "10px", color: COLORS.textDim }}>×</span>
          {[1, 5, 20].map(s => (
            <button key={s} style={btnStyle(speed === s)} onClick={() => setSpeed(s)}>
              {s}
            </button>
          ))}
        </div>
      </div>

      {/* Main layout */}
      <div style={{ display: "flex", gap: "12px", flexWrap: "wrap" }}>
        {/* Canvas */}
        <div style={{
          border: `1px solid ${COLORS.panelBorder}`,
          borderRadius: "6px",
          overflow: "hidden",
          background: COLORS.bg,
          flexShrink: 0,
        }}>
          <canvas
            ref={canvasRef}
            style={{ width: W, height: H, display: "block" }}
          />
        </div>

        {/* Side panel */}
        <div style={{
          display: "flex",
          flexDirection: "column",
          gap: "10px",
          minWidth: "210px",
          flex: 1,
        }}>
          {/* Metrics */}
          <div style={{
            background: COLORS.panel,
            border: `1px solid ${COLORS.panelBorder}`,
            borderRadius: "6px",
            padding: "10px",
          }}>
            <div style={{ fontSize: "10px", color: COLORS.textDim, marginBottom: "6px", textTransform: "uppercase", letterSpacing: "1px" }}>
              Metrics
            </div>
            <div style={{ display: "flex", justifyContent: "space-between", marginBottom: "4px" }}>
              <span style={{ fontSize: "11px", color: COLORS.textDim }}>Energy E</span>
              <span style={{ fontSize: "13px", fontWeight: 700, color: COLORS.accent }}>
                {energy.toFixed(2)}
              </span>
            </div>
            <div style={{ display: "flex", justifyContent: "space-between", marginBottom: "4px" }}>
              <span style={{ fontSize: "11px", color: COLORS.textDim }}>E / lien</span>
              <span style={{ fontSize: "13px", color: COLORS.text }}>
                {stateRef.current ? (energy / stateRef.current.edges.length).toFixed(4) : "—"}
              </span>
            </div>
            <div style={{ display: "flex", justifyContent: "space-between", marginBottom: "4px" }}>
              <span style={{ fontSize: "11px", color: COLORS.textDim }}>Defects</span>
              <span style={{ fontSize: "13px", fontWeight: 700, color: defectCount > 0 ? COLORS.defectPos : "#44ddaa" }}>
                {defectCount}
              </span>
            </div>
            <div style={{ display: "flex", justifyContent: "space-between" }}>
              <span style={{ fontSize: "11px", color: COLORS.textDim }}>Liens</span>
              <span style={{ fontSize: "12px", color: COLORS.text }}>
                {stateRef.current ? stateRef.current.edges.length : "—"}
              </span>
            </div>
          </div>

          {/* Energy curve */}
          <div style={{
            background: COLORS.panel,
            border: `1px solid ${COLORS.panelBorder}`,
            borderRadius: "6px",
            padding: "10px",
          }}>
            <div style={{ fontSize: "10px", color: COLORS.textDim, marginBottom: "6px", textTransform: "uppercase", letterSpacing: "1px" }}>
              E(t) — Relaxation
            </div>
            {renderChart()}
          </div>

          {/* Histogram */}
          <div style={{
            background: COLORS.panel,
            border: `1px solid ${COLORS.panelBorder}`,
            borderRadius: "6px",
            padding: "10px",
          }}>
            <div style={{ fontSize: "10px", color: COLORS.textDim, marginBottom: "6px", textTransform: "uppercase", letterSpacing: "1px" }}>
              Distribution cost / lien
            </div>
            {renderHistogram()}
            <div style={{ fontSize: "9px", color: COLORS.textDim, marginTop: "4px" }}>
              {N > 0
                ? `${histogram.length} values discrete possibles`
                : "spectre continu"}
            </div>
          </div>

          {/* Interpretation */}
          <div style={{
            background: COLORS.panel,
            border: `1px solid ${COLORS.panelBorder}`,
            borderRadius: "6px",
            padding: "10px",
            fontSize: "10px",
            lineHeight: "1.5",
            color: COLORS.textDim,
          }}>
            <div style={{ fontSize: "10px", color: COLORS.accent, marginBottom: "4px", textTransform: "uppercase", letterSpacing: "1px" }}>
              Lecture
            </div>
            {N === 0 && "U(1) continu : relaxation complete, defects ± paired, energy → 0 si not of charge nette."}
            {N === 2 && "ℤ₂ : model d'Ising. Murs of domaine stable. The demi-vortex is a default naturel."}
            {N === 3 && "ℤ₃ : model of Potts to 3 states. Frustration residual possible one mailles impaires."}
            {N === 4 && "ℤ₄ : threshold d'emergence U(1) for z=4. Vortex ±1/4 possibles, quantization of the energy by lien."}
            {N === 6 && "ℤ₆ : quasi-continu. Few of frustration residual, transition toward U(1) effectif."}
          </div>
        </div>
      </div>
    </div>
  );
}

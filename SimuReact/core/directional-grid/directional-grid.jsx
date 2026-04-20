// ============================================================
// Original author: Stanislas Dewavrin
// Discrete Dynamic Drainage (DDD) — https://github.com/stanislasdewavrin/ddd
// ============================================================

import { useState, useRef, useCallback, useEffect } from "react";

// --- Constants ---
const DIRS = [
  { name: "N", dx: 0, dy: -1 },
  { name: "E", dx: 1, dy: 0 },
  { name: "S", dx: 0, dy: 1 },
  { name: "W", dx: -1, dy: 0 },
];
const DIR_OPPOSITE = [2, 3, 0, 1]; // N->S, E->W, S->N, W->E

// --- Grid helpers ---
function createGrid(N) {
  const size = N * N;
  return {
    E: new Float64Array(size),
    phi: new Float64Array(size).map(() => Math.random() * Math.PI * 2),
    D: new Uint8Array(size).map(() => Math.floor(Math.random() * 4)),
    Dprev: new Uint8Array(size),
  };
}

function idx(x, y, N) {
  return ((y % N + N) % N) * N + ((x % N + N) % N);
}

function stepGrid(grid, N, params) {
  const { alpha, dissipation, memoryWeight, phaseCoupling, phaseSpeed } = params;
  const size = N * N;
  const outgoing = new Float64Array(size);
  const incoming = new Float64Array(size);
  const incomingDirWeight = new Float64Array(size * 4); // per-node per-dir incoming weight

  // Phase 1: compute all transfers
  for (let y = 0; y < N; y++) {
    for (let x = 0; x < N; x++) {
      const i = idx(x, y, N);
      const dir = DIRS[grid.D[i]];
      const tx = x + dir.dx;
      const ty = y + dir.dy;
      const j = idx(tx, ty, N);
      const dphi = grid.phi[i] - grid.phi[j];
      const C = Math.max(0, Math.cos(dphi));
      const T = alpha * grid.E[i] * C;
      outgoing[i] += T;
      incoming[j] += T;
      // Record that j received from the opposite direction of grid.D[i]
      const fromDir = DIR_OPPOSITE[grid.D[i]];
      incomingDirWeight[j * 4 + fromDir] += T;
    }
  }

  // Phase 2: update energies
  const newE = new Float64Array(size);
  for (let i = 0; i < size; i++) {
    newE[i] = (grid.E[i] - outgoing[i] + incoming[i]) * (1 - dissipation);
    if (newE[i] < 0) newE[i] = 0;
  }

  // Phase 3: update directions (weighted between memory and dominant incoming)
  const newD = new Uint8Array(size);
  for (let i = 0; i < size; i++) {
    // Find dominant incoming direction
    let maxIn = 0;
    let domDir = grid.D[i];
    for (let d = 0; d < 4; d++) {
      if (incomingDirWeight[i * 4 + d] > maxIn) {
        maxIn = incomingDirWeight[i * 4 + d];
        // If flux comes FROM west (d=3), the node should orient EAST (d=1) — opposite
        domDir = DIR_OPPOSITE[d];
      }
    }
    // Weighted choice: memory vs flux
    if (maxIn > 1e-12) {
      // Use vector blending for smoother transitions
      const memDir = DIRS[grid.D[i]];
      const fluxDir = DIRS[domDir];
      const vx = memoryWeight * memDir.dx + (1 - memoryWeight) * fluxDir.dx;
      const vy = memoryWeight * memDir.dy + (1 - memoryWeight) * fluxDir.dy;
      const angle = Math.atan2(vy, vx);
      // Map angle to nearest cardinal
      if (Math.abs(vx) >= Math.abs(vy)) {
        newD[i] = vx > 0 ? 1 : 3; // E or W
      } else {
        newD[i] = vy > 0 ? 2 : 0; // S or N
      }
    } else {
      newD[i] = grid.D[i]; // keep current
    }
  }

  // Phase 4: update phases
  const newPhi = new Float64Array(size);
  for (let y = 0; y < N; y++) {
    for (let x = 0; x < N; x++) {
      const i = idx(x, y, N);
      let sumSin = 0, sumCos = 0;
      for (const d of DIRS) {
        const j = idx(x + d.dx, y + d.dy, N);
        sumSin += Math.sin(grid.phi[j]);
        sumCos += Math.cos(grid.phi[j]);
      }
      const avgPhi = Math.atan2(sumSin, sumCos);
      // Blend: rotate + couple to neighbors
      let p = grid.phi[i] + phaseSpeed;
      // Phase coupling toward neighbor average
      let diff = avgPhi - p;
      // Normalize diff to [-pi, pi]
      diff = ((diff + Math.PI) % (Math.PI * 2) + Math.PI * 2) % (Math.PI * 2) - Math.PI;
      p += phaseCoupling * diff;
      newPhi[i] = ((p % (Math.PI * 2)) + Math.PI * 2) % (Math.PI * 2);
    }
  }

  return {
    E: newE,
    phi: newPhi,
    D: newD,
    Dprev: grid.D,
  };
}

// --- Color utils ---
function energyColor(e, maxE) {
  const t = Math.min(1, e / (maxE || 1));
  // Dark navy -> teal -> gold -> white
  const r = Math.floor(t < 0.5 ? t * 2 * 80 : 80 + (t - 0.5) * 2 * 175);
  const g = Math.floor(t < 0.33 ? t * 3 * 120 : t < 0.66 ? 120 + (t - 0.33) * 3 * 80 : 200 + (t - 0.66) * 3 * 55);
  const b = Math.floor(t < 0.5 ? 40 + t * 2 * 120 : 160 - (t - 0.5) * 2 * 120);
  return `rgb(${r},${g},${b})`;
}

function phaseColor(phi) {
  const h = (phi / (Math.PI * 2)) * 360;
  return `hsl(${h}, 70%, 55%)`;
}

// --- Main Component ---
export default function TrameDiscreteSim() {
  const [N, setN] = useState(48);
  const [alpha, setAlpha] = useState(0.15);
  const [dissipation, setDissipation] = useState(0.002);
  const [memoryWeight, setMemoryWeight] = useState(0.6);
  const [phaseCoupling, setPhaseCoupling] = useState(0.05);
  const [phaseSpeed, setPhaseSpeed] = useState(0.02);
  const [running, setRunning] = useState(false);
  const [viewMode, setViewMode] = useState("energy"); // energy | phase | combined
  const [showArrows, setShowArrows] = useState(true);
  const [tick, setTick] = useState(0);
  const [totalEnergy, setTotalEnergy] = useState(0);
  const [impulseRadius, setImpulseRadius] = useState(3);
  const [impulseStrength, setImpulseStrength] = useState(10);

  const gridRef = useRef(null);
  const canvasRef = useRef(null);
  const animRef = useRef(null);
  const runningRef = useRef(false);

  // Init grid
  const initGrid = useCallback(() => {
    gridRef.current = createGrid(N);
    setTick(0);
    setTotalEnergy(0);
    drawGrid();
  }, [N]);

  useEffect(() => {
    initGrid();
  }, [initGrid]);

  // Inject impulse
  const injectImpulse = useCallback((cx, cy, dir) => {
    const g = gridRef.current;
    if (!g) return;
    const r = impulseRadius;
    for (let dy = -r; dy <= r; dy++) {
      for (let dx = -r; dx <= r; dx++) {
        if (dx * dx + dy * dy <= r * r) {
          const i = idx(cx + dx, cy + dy, N);
          g.E[i] += impulseStrength * (1 - Math.sqrt(dx * dx + dy * dy) / (r + 1));
          if (dir !== undefined) g.D[i] = dir;
        }
      }
    }
    drawGrid();
  }, [N, impulseRadius, impulseStrength]);

  // Canvas click handler
  const handleCanvasClick = useCallback((e) => {
    const canvas = canvasRef.current;
    if (!canvas) return;
    const rect = canvas.getBoundingClientRect();
    const scaleX = canvas.width / rect.width;
    const scaleY = canvas.height / rect.height;
    const mx = (e.clientX - rect.left) * scaleX;
    const my = (e.clientY - rect.top) * scaleY;
    const cellSize = canvas.width / N;
    const cx = Math.floor(mx / cellSize);
    const cy = Math.floor(my / cellSize);
    // Direction: right-click or shift for directional, default east
    const dir = e.shiftKey ? 0 : e.ctrlKey ? 2 : e.altKey ? 3 : 1;
    injectImpulse(cx, cy, dir);
  }, [N, injectImpulse]);

  // Draw
  const drawGrid = useCallback(() => {
    const canvas = canvasRef.current;
    const g = gridRef.current;
    if (!canvas || !g) return;
    const ctx = canvas.getContext("2d");
    const W = canvas.width;
    const cellSize = W / N;

    let maxE = 0;
    let sumE = 0;
    for (let i = 0; i < N * N; i++) {
      if (g.E[i] > maxE) maxE = g.E[i];
      sumE += g.E[i];
    }
    setTotalEnergy(sumE);

    ctx.clearRect(0, 0, W, W);

    // Draw cells
    for (let y = 0; y < N; y++) {
      for (let x = 0; x < N; x++) {
        const i = idx(x, y, N);
        let color;
        if (viewMode === "energy") {
          color = energyColor(g.E[i], maxE);
        } else if (viewMode === "phase") {
          color = phaseColor(g.phi[i]);
        } else {
          // Combined: hue from phase, lightness from energy
          const h = (g.phi[i] / (Math.PI * 2)) * 360;
          const l = 10 + Math.min(70, (g.E[i] / (maxE || 1)) * 70);
          color = `hsl(${h}, 75%, ${l}%)`;
        }
        ctx.fillStyle = color;
        ctx.fillRect(x * cellSize, y * cellSize, cellSize, cellSize);
      }
    }

    // Draw arrows
    if (showArrows && cellSize >= 4) {
      ctx.strokeStyle = "rgba(255,255,255,0.6)";
      ctx.fillStyle = "rgba(255,255,255,0.6)";
      ctx.lineWidth = Math.max(0.5, cellSize * 0.08);
      const arrowLen = cellSize * 0.35;
      const headSize = cellSize * 0.12;

      for (let y = 0; y < N; y++) {
        for (let x = 0; x < N; x++) {
          const i = idx(x, y, N);
          if (g.E[i] < 0.01 * maxE && maxE > 0.1) continue; // skip near-zero
          const cx = (x + 0.5) * cellSize;
          const cy2 = (y + 0.5) * cellSize;
          const dir = DIRS[g.D[i]];
          const ex = cx + dir.dx * arrowLen;
          const ey = cy2 + dir.dy * arrowLen;
          ctx.beginPath();
          ctx.moveTo(cx - dir.dx * arrowLen * 0.3, cy2 - dir.dy * arrowLen * 0.3);
          ctx.lineTo(ex, ey);
          ctx.stroke();
          // Arrowhead
          ctx.beginPath();
          ctx.moveTo(ex + dir.dx * headSize, ey + dir.dy * headSize);
          ctx.lineTo(ex - dir.dy * headSize, ey + dir.dx * headSize);
          ctx.lineTo(ex + dir.dy * headSize, ey - dir.dx * headSize);
          ctx.fill();
        }
      }
    }
  }, [N, viewMode, showArrows]);

  // Simulation loop
  const step = useCallback(() => {
    if (!gridRef.current) return;
    gridRef.current = stepGrid(gridRef.current, N, {
      alpha, dissipation, memoryWeight, phaseCoupling, phaseSpeed,
    });
    setTick((t) => t + 1);
    drawGrid();
  }, [N, alpha, dissipation, memoryWeight, phaseCoupling, phaseSpeed, drawGrid]);

  useEffect(() => {
    runningRef.current = running;
    if (running) {
      const loop = () => {
        if (!runningRef.current) return;
        step();
        animRef.current = requestAnimationFrame(loop);
      };
      animRef.current = requestAnimationFrame(loop);
    }
    return () => {
      if (animRef.current) cancelAnimationFrame(animRef.current);
    };
  }, [running, step]);

  // Redraw one param change
  useEffect(() => { drawGrid(); }, [drawGrid]);

  const canvasSize = 600;

  return (
    <div style={{
      background: "#0a0e17",
      color: "#c8d6e5",
      minHeight: "100vh",
      fontFamily: "'JetBrains Mono', 'Fira Code', 'SF Mono', monospace",
      padding: "20px",
      boxSizing: "border-box",
    }}>
      <div style={{ maxWidth: 1100, margin: "0 auto" }}>
        {/* Header */}
        <div style={{
          borderBottom: "1px solid #1e2a3a",
          paddingBottom: 14,
          marginBottom: 20,
          display: "flex",
          justifyContent: "space-between",
          alignItems: "baseline",
          flexWrap: "wrap",
          gap: 8,
        }}>
          <div>
            <h1 style={{
              margin: 0,
              fontSize: 18,
              fontWeight: 600,
              color: "#e8f0fe",
              letterSpacing: "0.04em",
            }}>
              DRAINAGE LATTICE — Simulateur of network
            </h1>
            <span style={{ fontSize: 11, color: "#5a7a9a", letterSpacing: "0.06em" }}>
              Transfert d'energy directional · phases locales · memory directional
            </span>
          </div>
          <div style={{ fontSize: 11, color: "#3a5a7a", textAlign: "right" }}>
            <div>tick <span style={{ color: "#7ab8e0" }}>{tick}</span></div>
            <div>Σ E = <span style={{ color: "#7ab8e0" }}>{totalEnergy.toFixed(2)}</span></div>
          </div>
        </div>

        <div style={{ display: "flex", gap: 24, flexWrap: "wrap" }}>
          {/* Canvas area */}
          <div style={{ flex: "0 0 auto" }}>
            <canvas
              ref={canvasRef}
              width={canvasSize}
              height={canvasSize}
              onClick={handleCanvasClick}
              style={{
                width: Math.min(canvasSize, 520),
                height: Math.min(canvasSize, 520),
                border: "1px solid #1e2a3a",
                cursor: "crosshair",
                borderRadius: 2,
                imageRendering: "pixelated",
              }}
            />
            <div style={{
              marginTop: 8,
              fontSize: 10,
              color: "#3a5a7a",
              lineHeight: 1.6,
            }}>
              Clic = impulse Is · Shift+clic = Nord · Ctrl+clic = Sud · Alt+clic = Ouest
            </div>

            {/* Controls row */}
            <div style={{
              display: "flex",
              gap: 6,
              marginTop: 12,
              flexWrap: "wrap",
            }}>
              <Btn onClick={() => setRunning(!running)} accent>
                {running ? "⏸ Pause" : "▶ Launch"}
              </Btn>
              <Btn onClick={step}>1 Tick</Btn>
              <Btn onClick={initGrid}>Reset</Btn>
              <Btn onClick={() => {
                const cx = Math.floor(N / 2);
                injectImpulse(cx, cx, 1);
              }}>
                Impulse center
              </Btn>
            </div>

            {/* View mode */}
            <div style={{ display: "flex", gap: 4, marginTop: 10 }}>
              {[
                ["energy", "Energy"],
                ["phase", "Phase"],
                ["combined", "Combined"],
              ].map(([v, label]) => (
                <Btn
                  key={v}
                  onClick={() => setViewMode(v)}
                  active={viewMode === v}
                  small
                >
                  {label}
                </Btn>
              ))}
              <Btn
                onClick={() => setShowArrows(!showArrows)}
                active={showArrows}
                small
              >
                Arrows
              </Btn>
            </div>
          </div>

          {/* Parameters panel */}
          <div style={{
            flex: "1 1 260px",
            minWidth: 240,
            background: "#0d1320",
            border: "1px solid #1e2a3a",
            borderRadius: 2,
            padding: 16,
          }}>
            <div style={{
              fontSize: 11,
              fontWeight: 600,
              color: "#5a7a9a",
              letterSpacing: "0.1em",
              marginBottom: 14,
              textTransform: "uppercase",
            }}>
              Parameters
            </div>

            <Slider label="Grid size (N)" value={N} min={8} max={96} step={4}
              onChange={(v) => { setN(v); setRunning(false); }} />
            <Slider label="α (transfer)" value={alpha} min={0.01} max={0.5} step={0.01}
              onChange={setAlpha} fmt={(v) => v.toFixed(2)} />
            <Slider label="Dissipation" value={dissipation} min={0} max={0.05} step={0.001}
              onChange={setDissipation} fmt={(v) => v.toFixed(3)} />
            <Slider label="Memory directional" value={memoryWeight} min={0} max={1} step={0.05}
              onChange={setMemoryWeight} fmt={(v) => v.toFixed(2)} />
            <Slider label="Phase coupling" value={phaseCoupling} min={0} max={0.5} step={0.01}
              onChange={setPhaseCoupling} fmt={(v) => v.toFixed(2)} />
            <Slider label="Phase speed" value={phaseSpeed} min={0} max={0.2} step={0.005}
              onChange={setPhaseSpeed} fmt={(v) => v.toFixed(3)} />

            <div style={{
              borderTop: "1px solid #1e2a3a",
              marginTop: 14,
              paddingTop: 14,
            }}>
              <div style={{
                fontSize: 11,
                fontWeight: 600,
                color: "#5a7a9a",
                letterSpacing: "0.1em",
                marginBottom: 10,
                textTransform: "uppercase",
              }}>
                Impulse
              </div>
              <Slider label="Radius" value={impulseRadius} min={1} max={12} step={1}
                onChange={setImpulseRadius} />
              <Slider label="Intensity" value={impulseStrength} min={1} max={50} step={1}
                onChange={setImpulseStrength} />
            </div>

            <div style={{
              borderTop: "1px solid #1e2a3a",
              marginTop: 14,
              paddingTop: 14,
            }}>
              <div style={{
                fontSize: 11,
                fontWeight: 600,
                color: "#5a7a9a",
                letterSpacing: "0.1em",
                marginBottom: 10,
                textTransform: "uppercase",
              }}>
                Scenarios
              </div>
              <div style={{ display: "flex", flexDirection: "column", gap: 4 }}>
                <Btn small onClick={() => {
                  initGrid();
                  setTimeout(() => {
                    const g = gridRef.current;
                    const cx = Math.floor(N / 2);
                    // Two counter-propagating pulses
                    for (let dy = -2; dy <= 2; dy++) {
                      for (let dx = -2; dx <= 2; dx++) {
                        if (dx * dx + dy * dy <= 4) {
                          const str = 8 * (1 - Math.sqrt(dx * dx + dy * dy) / 3);
                          g.E[idx(cx - 8 + dx, cx + dy, N)] += str;
                          g.D[idx(cx - 8 + dx, cx + dy, N)] = 1; // East
                          g.E[idx(cx + 8 + dx, cx + dy, N)] += str;
                          g.D[idx(cx + 8 + dx, cx + dy, N)] = 3; // West
                        }
                      }
                    }
                    drawGrid();
                  }, 50);
                }}>
                  Collision frontale
                </Btn>
                <Btn small onClick={() => {
                  initGrid();
                  setTimeout(() => {
                    const g = gridRef.current;
                    const cx = Math.floor(N / 2);
                    // Rotating source — 4 jets
                    for (let d = 0; d < 4; d++) {
                      const dir = DIRS[d];
                      for (let r = 1; r <= 4; r++) {
                        const i = idx(cx + dir.dx * r, cx + dir.dy * r, N);
                        g.E[i] = 12;
                        g.D[i] = d;
                      }
                    }
                    drawGrid();
                  }, 50);
                }}>
                  Jet cruciforme
                </Btn>
                <Btn small onClick={() => {
                  initGrid();
                  setTimeout(() => {
                    const g = gridRef.current;
                    // Random hot spots
                    for (let k = 0; k < 12; k++) {
                      const rx = Math.floor(Math.random() * N);
                      const ry = Math.floor(Math.random() * N);
                      const rd = Math.floor(Math.random() * 4);
                      for (let dy = -1; dy <= 1; dy++) {
                        for (let dx = -1; dx <= 1; dx++) {
                          const i = idx(rx + dx, ry + dy, N);
                          g.E[i] = 5 + Math.random() * 10;
                          g.D[i] = rd;
                        }
                      }
                    }
                    drawGrid();
                  }, 50);
                }}>
                  Chaos initial
                </Btn>
              </div>
            </div>

            {/* Legend */}
            <div style={{
              borderTop: "1px solid #1e2a3a",
              marginTop: 14,
              paddingTop: 14,
              fontSize: 10,
              color: "#3a5a7a",
              lineHeight: 1.8,
            }}>
              <div style={{ marginBottom: 4, color: "#5a7a9a", fontWeight: 600, textTransform: "uppercase", letterSpacing: "0.1em" }}>Legend</div>
              <div><span style={{ color: "#50c8a0" }}>■</span> Energy basse → <span style={{ color: "#ffd080" }}>■</span> high</div>
              <div>🔵🟢🟡🔴 Phase φ ∈ [0, 2π]</div>
              <div>→ Direction active D of the node</div>
              <div style={{ marginTop: 6 }}>
                Boundaries periodic (tore). Mise to jour synchrone.
                The coefficient of compatibility C = max(0, cos(φ_i − φ_j)) module each transfert.
              </div>
            </div>
          </div>
        </div>
      </div>
    </div>
  );
}

// --- UI Components ---
function Btn({ children, onClick, accent, active, small }) {
  return (
    <button
      onClick={onClick}
      style={{
        background: active ? "#1a3a5a" : accent ? "#14304a" : "#0d1320",
        color: active ? "#7ab8e0" : accent ? "#5ac8fa" : "#5a7a9a",
        border: `1px solid ${active ? "#2a5a8a" : "#1e2a3a"}`,
        borderRadius: 2,
        padding: small ? "4px 10px" : "6px 14px",
        fontSize: small ? 10 : 11,
        fontFamily: "inherit",
        cursor: "pointer",
        letterSpacing: "0.04em",
        transition: "all 0.15s",
      }}
    >
      {children}
    </button>
  );
}

function Slider({ label, value, min, max, step, onChange, fmt }) {
  return (
    <div style={{ marginBottom: 12 }}>
      <div style={{
        display: "flex",
        justifyContent: "space-between",
        fontSize: 10,
        marginBottom: 3,
      }}>
        <span style={{ color: "#5a7a9a" }}>{label}</span>
        <span style={{ color: "#7ab8e0", fontVariantNumeric: "tabular-nums" }}>
          {fmt ? fmt(value) : value}
        </span>
      </div>
      <input
        type="range"
        min={min}
        max={max}
        step={step}
        value={value}
        onChange={(e) => onChange(Number(e.target.value))}
        style={{
          width: "100%",
          height: 3,
          appearance: "none",
          background: "#1e2a3a",
          outline: "none",
          borderRadius: 2,
          accentColor: "#2a6a9a",
        }}
      />
    </div>
  );
}

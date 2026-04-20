// ============================================================
// Original author: Stanislas Dewavrin
// Discrete Dynamic Drainage (DDD) — https://github.com/stanislasdewavrin/ddd
// ============================================================

import { useState, useEffect, useRef, useCallback } from "react";

const OBJECTS = [
  { name: "GPS",        A: 3.34e-10, B: 1.67e-10 },
  { name: "ISS",        A: 1.31e-9,  B: 6.53e-10 },
  { name: "Mercury",    A: 6.42e-8,  B: 3.87e-8  },
  { name: "PSR J0737",  A: 5.20e-6,  B: 4.45e-1  },
  { name: "Neutron Star",  A: 3.47e-1,  B: 1.11e-1  },
];

function fmtSci(x) {
  if (x === 0 || !isFinite(x)) return "0";
  const e = Math.floor(Math.log10(Math.abs(x)));
  const m = x / Math.pow(10, e);
  const sup = {"0":"⁰","1":"¹","2":"²","3":"³","4":"⁴","5":"⁵","6":"⁶","7":"⁷","8":"⁸","9":"⁹","-":"⁻"};
  const eStr = String(e).split("").map(c => sup[c]||c).join("");
  return m.toFixed(2) + "×10" + eStr;
}

function fmtR2(r2) {
  if (r2 >= 1 - 1e-14) return "1.000 000 000 000";
  const s = r2.toFixed(15);
  const dec = (s.split(".")[1] || "").slice(0, 12);
  const groups = [];
  for (let i = 0; i < dec.length; i += 3) groups.push(dec.slice(i, i+3));
  return "0." + groups.join(" ");
}

function computeR2(A) {
  const N = 200;
  const pts = [];
  for (let i = 0; i < N; i++) {
    const Bi = (i / (N-1)) * A * 10;
    const argGR = 1 - A - Bi;
    if (argGR <= 0) continue;
    pts.push({
      gr: Math.sqrt(argGR),
      tr: Math.sqrt(Math.max(1-A,0)) * Math.sqrt(Math.max(1-Bi,0))
    });
  }
  if (!pts.length) return 1;
  const mean = pts.reduce((s,p) => s+p.gr, 0) / pts.length;
  const ssTot = pts.reduce((s,p) => s+(p.gr-mean)**2, 0);
  const ssRes = pts.reduce((s,p) => s+(p.gr-p.tr)**2, 0);
  return ssTot > 0 ? 1 - ssRes/ssTot : 1;
}

function ecartColor(e) {
  if (!isFinite(e) || isNaN(e)) return "#888899";
  if (e < 1e-10) return "#4ecdc4";
  if (e < 1e-4)  return "#f0a500";
  return "#ff6b6b";
}

function MiniChart({ A }) {
  const canvasRef = useRef(null);
  useEffect(() => {
    const canvas = canvasRef.current;
    if (!canvas) return;
    const ctx = canvas.getContext("2d");
    const W = canvas.width, H = canvas.height;
    const PAD = { top: 12, right: 12, bottom: 32, left: 42 };
    ctx.clearRect(0, 0, W, H);

    const pts = [];
    const N = 120;
    for (let i = 0; i <= N; i++) {
      const v = i / N * 0.99;
      const B = v * v;
      const argGR = 1 - A - B;
      pts.push({
        v,
        gr: argGR > 0 ? Math.sqrt(argGR) : null,
        tr: Math.sqrt(Math.max(1-A,0)) * Math.sqrt(Math.max(1-B,0))
      });
    }

    const allVals = pts.flatMap(p => [p.gr, p.tr]).filter(v => v !== null);
    const yMin = Math.max(0, Math.min(...allVals) - 0.02);
    const yMax = Math.min(1, Math.max(...allVals) + 0.02);

    const xS = v => PAD.left + (v / 0.99) * (W - PAD.left - PAD.right);
    const yS = y => PAD.top + (1 - (y - yMin)/(yMax - yMin)) * (H - PAD.top - PAD.bottom);

    // Grid
    ctx.strokeStyle = "#1e1e2e";
    ctx.lineWidth = 0.5;
    for (let g = 0; g <= 4; g++) {
      const y = yMin + g/4*(yMax-yMin);
      ctx.beginPath(); ctx.moveTo(PAD.left, yS(y)); ctx.lineTo(W-PAD.right, yS(y)); ctx.stroke();
    }
    for (let g = 0; g <= 4; g++) {
      const x = PAD.left + g/4*(W-PAD.left-PAD.right);
      ctx.beginPath(); ctx.moveTo(x, PAD.top); ctx.lineTo(x, H-PAD.bottom); ctx.stroke();
    }

    // Axes labels
    ctx.fillStyle = "#888899";
    ctx.font = "10px monospace";
    ctx.textAlign = "right";
    for (let g = 0; g <= 4; g++) {
      const y = yMin + g/4*(yMax-yMin);
      ctx.fillText(y.toFixed(3), PAD.left - 4, yS(y) + 3);
    }
    ctx.textAlign = "center";
    for (let g = 0; g <= 4; g++) {
      const v = g/4*0.99;
      ctx.fillText(v.toFixed(2), xS(v), H - 8);
    }
    ctx.fillStyle = "#666677";
    ctx.font = "10px monospace";
    ctx.textAlign = "center";
    ctx.fillText("v/c", W/2, H - 1);

    // GR curve
    ctx.strokeStyle = "#378ADD";
    ctx.lineWidth = 2;
    ctx.setLineDash([]);
    ctx.beginPath();
    let first = true;
    pts.forEach(p => {
      if (p.gr === null) { first = true; return; }
      if (first) { ctx.moveTo(xS(p.v), yS(p.gr)); first = false; }
      else ctx.lineTo(xS(p.v), yS(p.gr));
    });
    ctx.stroke();

    // Lattice curve
    ctx.strokeStyle = "#4ecdc4";
    ctx.lineWidth = 2;
    ctx.setLineDash([6, 3]);
    ctx.beginPath();
    pts.forEach((p, i) => {
      if (i === 0) ctx.moveTo(xS(p.v), yS(p.tr));
      else ctx.lineTo(xS(p.v), yS(p.tr));
    });
    ctx.stroke();
    ctx.setLineDash([]);

    // Axes border
    ctx.strokeStyle = "#2a2a3a";
    ctx.lineWidth = 1;
    ctx.strokeRect(PAD.left, PAD.top, W-PAD.left-PAD.right, H-PAD.top-PAD.bottom);
  }, [A]);

  return <canvas ref={canvasRef} width={480} height={180} style={{ width: "100%", height: 180 }} />;
}

export default function App() {
  const [logA, setLogA] = useState(-4);
  const [logB, setLogB] = useState(-4);

  const A = Math.pow(10, logA);
  const B = Math.pow(10, logB);
  const argGR = 1 - A - B;
  const grVal = argGR > 0 ? Math.sqrt(argGR) : null;
  const trVal = Math.sqrt(Math.max(1-A,0)) * Math.sqrt(Math.max(1-B,0));
  const tc = A * B / 4;
  const ecRel = grVal !== null ? Math.abs(trVal - grVal) / Math.abs(grVal) * 100 : NaN;

  const S = {
    wrap: {
      background: "#0a0a0f",
      minHeight: "100vh",
      color: "#e8e4d9",
      fontFamily: "monospace",
      padding: "16px",
      boxSizing: "border-box",
    },
    title: {
      fontSize: 13,
      fontWeight: 500,
      color: "#f0a500",
      letterSpacing: "0.08em",
      marginBottom: 16,
      borderBottom: "1px solid #1e1e2e",
      paddingBottom: 10,
    },
    eq: {
      fontSize: 11,
      color: "#888899",
      marginBottom: 16,
      lineHeight: 1.7,
    },
    sliderRow: {
      background: "#0f0f1a",
      border: "0.5px solid #1e1e2e",
      borderRadius: 8,
      padding: "10px 14px",
      marginBottom: 10,
    },
    sliderLabel: { fontSize: 11, color: "#888899", marginBottom: 6 },
    sliderFlex: { display: "flex", alignItems: "center", gap: 10 },
    sliderVal: { fontSize: 14, fontWeight: 500, minWidth: 80, textAlign: "right", color: "#e8e4d9", fontFamily: "monospace" },
    metricGrid: {
      display: "grid",
      gridTemplateColumns: "repeat(4, 1fr)",
      gap: 8,
      marginBottom: 14,
    },
    metric: {
      background: "#0f0f1a",
      border: "0.5px solid #1e1e2e",
      borderRadius: 8,
      padding: "8px 10px",
      textAlign: "center",
    },
    metricLabel: { fontSize: 10, color: "#888899", marginBottom: 4 },
    metricVal: { fontSize: 13, fontWeight: 500, fontFamily: "monospace", color: "#e8e4d9" },
    chartWrap: {
      background: "#0f0f1a",
      border: "0.5px solid #1e1e2e",
      borderRadius: 8,
      padding: "10px 12px",
      marginBottom: 14,
    },
    legendRow: {
      display: "flex", gap: 20, marginBottom: 8
    },
    legendItem: { display: "flex", alignItems: "center", gap: 6, fontSize: 11, color: "#888899" },
    legendDot: { width: 18, height: 2, borderRadius: 1 },
    tableWrap: {
      border: "0.5px solid #1e1e2e",
      borderRadius: 8,
      overflow: "hidden",
      marginBottom: 14,
    },
    tableHead: {
      display: "grid",
      gridTemplateColumns: "1fr 1fr 1fr 1fr 1fr 1.8fr",
      background: "#0f0f1a",
      borderBottom: "0.5px solid #1e1e2e",
      padding: "6px 0",
    },
    thCell: { padding: "0 8px", fontSize: 10, color: "#888899", fontWeight: 500 },
    tableRow: (i) => ({
      display: "grid",
      gridTemplateColumns: "1fr 1fr 1fr 1fr 1fr 1.8fr",
      background: i % 2 === 0 ? "#0a0a0f" : "#0d0d16",
      borderBottom: "0.5px solid #1e1e2e",
      padding: "5px 0",
    }),
    tdCell: { padding: "0 8px", fontSize: 11, fontFamily: "monospace", color: "#e8e4d9", display: "flex", alignItems: "center" },
    note: { fontSize: 10, color: "#555566", lineHeight: 1.6, borderTop: "0.5px solid #1e1e2e", paddingTop: 8 },
  };

  const sliderStyle = {
    flex: 1,
    accentColor: "#f0a500",
    height: 4,
    cursor: "pointer",
    background: "transparent",
  };

  return (
    <div style={S.wrap}>
      <div style={S.title}>DRAINAGE LATTICE — Comparaison with Schwarzschild</div>
      <div style={S.eq}>
        GR : dτ/dt = √(1 − A − B)&nbsp;&nbsp;·&nbsp;&nbsp;
        Lattice : dτ/dt = √(1−A) · √(1−B)&nbsp;&nbsp;·&nbsp;&nbsp;
        Difference = +A·B/4
      </div>

      <div style={S.sliderRow}>
        <div style={S.sliderLabel}>Parameter gravitational  A = 2GM/rc²  (log₁₀)</div>
        <div style={S.sliderFlex}>
          <input type="range" min={-10} max={-0.5} step={0.05} value={logA}
            onChange={e => setLogA(parseFloat(e.target.value))} style={sliderStyle} />
          <span style={S.sliderVal}>{fmtSci(A)}</span>
        </div>
      </div>

      <div style={S.sliderRow}>
        <div style={S.sliderLabel}>Parameter kinematic  B = v²/c²  (log₁₀)</div>
        <div style={S.sliderFlex}>
          <input type="range" min={-10} max={-0.02} step={0.05} value={logB}
            onChange={e => setLogB(parseFloat(e.target.value))} style={sliderStyle} />
          <span style={S.sliderVal}>{fmtSci(B)}</span>
        </div>
      </div>

      <div style={S.metricGrid}>
        {[
          { label: "dτ/dt  Schwarzschild", val: grVal !== null ? grVal.toFixed(10) : "undefined", color: "#378ADD" },
          { label: "dτ/dt  Lattice", val: trVal.toFixed(10), color: "#4ecdc4" },
          { label: "Term crossed A·B/4", val: fmtSci(tc), color: "#f0a500" },
          { label: "Deviation relative", val: isNaN(ecRel) ? "—" : fmtSci(ecRel)+"%", color: ecartColor(ecRel) },
        ].map((m, i) => (
          <div key={i} style={S.metric}>
            <div style={S.metricLabel}>{m.label}</div>
            <div style={{ ...S.metricVal, color: m.color }}>{m.val}</div>
          </div>
        ))}
      </div>

      <div style={S.chartWrap}>
        <div style={S.legendRow}>
          <div style={S.legendItem}>
            <div style={{ ...S.legendDot, background: "#378ADD" }} />
            Schwarzschild GR
          </div>
          <div style={S.legendItem}>
            <div style={{ ...S.legendDot, background: "#4ecdc4", borderTop: "2px dashed #4ecdc4", height: 0 }} />
            Lattice √(1−A)·√(1−B)
          </div>
        </div>
        <MiniChart A={A} />
      </div>

      <div style={S.tableWrap}>
        <div style={S.tableHead}>
          {["Object","A","B","dτ/dt GR","Deviation %","Accord R²"].map((h,i) => (
            <div key={i} style={S.thCell}>{h}</div>
          ))}
        </div>
        {OBJECTS.map((o, i) => {
          const aGR = 1 - o.A - o.B;
          const gv = aGR > 0 ? Math.sqrt(aGR) : null;
          const tv = Math.sqrt(Math.max(1-o.A,0)) * Math.sqrt(Math.max(1-o.B,0));
          const er = gv !== null ? Math.abs(tv-gv)/Math.abs(gv)*100 : NaN;
          const r2 = computeR2(o.A);
          return (
            <div key={i} style={S.tableRow(i)}>
              <div style={{ ...S.tdCell, fontWeight: 500 }}>{o.name}</div>
              <div style={{ ...S.tdCell, color: "#888899" }}>{fmtSci(o.A)}</div>
              <div style={{ ...S.tdCell, color: "#888899" }}>{fmtSci(o.B)}</div>
              <div style={S.tdCell}>{gv !== null ? gv.toFixed(8) : "n/a"}</div>
              <div style={{ ...S.tdCell, color: ecartColor(er), fontWeight: 500 }}>
                {isNaN(er) ? "—" : fmtSci(er)+"%"}
              </div>
              <div style={{ ...S.tdCell, color: "#888899", fontSize: 10 }}>
                R² = {fmtR2(r2)}
              </div>
            </div>
          );
        })}
      </div>

      <div style={S.note}>
        Lattice &gt; GR at 2nd order — the crossed term A·B/4 is always positive.
        The Lattice slows slightly less than Schwarzschild when gravity and speed act together.
        Deviation only testable in the strong-field + relativistic regime (neutron stars, pulsars).
      </div>
    </div>
  );
}
